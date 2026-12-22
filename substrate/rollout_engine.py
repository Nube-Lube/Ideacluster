"""Continuous-batching bf16 rollout engine with CUDA graphs and amortized EOS sync.

Implements:
  - Once-per-step native bf16 rollout weight copy (no per-token fp32->bf16 cast,
    CUDA graphs stay valid across optimizer steps without re-capture).
  - Fixed-slot continuous batching (independent per-row KV write_pos, RoPE pos,
    and attention masks) so finished rollouts immediately refill with new work.
  - Inline multi-turn tool execution inside the decode loop (no Turn 2 wait/re-prefill).
  - In-graph top-k / top-p Gumbel-max sampling + ring-buffered GPU->CPU sync every
    `sync_every` tokens (eliminates per-token WDDM sync stalls).
  - On-policy verbatim loop early-abort via RepeatDetector (never alters logits).
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .chat_format import CALL_CLOSE, CALL_OPEN, END, ROLE_TOKENS, SPECIALS, THINK_CLOSE, THINK_OPEN, tools_text
from .loopguard import RepeatDetector
from .model import (
    StaticKVCache,
    SubstrateLM,
    apply_rope,
    build_model,
    get_rope_table,
    sample_token,
)
from .rl_tasks import NonAgenticTaskPool, RLTask, split_rollout


class PromptSession:
    """Minimal chat_format prompt/tool builder matching scripts/chat.py."""

    def __init__(self, tok, seq_len: int, system: Optional[str] = None, tools: Optional[List[dict]] = None):
        self.tok = tok
        self.seq_len = int(seq_len)
        vocab = tok.tok.get_vocab()
        self.role_tokens = {r: vocab[t] for r, t in ROLE_TOKENS.items()}
        self.end_id = vocab[END]
        sys_txt = (system or "").strip()
        if tools:
            t_str = tools_text(tools)
            sys_txt = (sys_txt + "\n\n" if sys_txt else "") + t_str
        self.prefix = self._turn("system", sys_txt) if sys_txt else []
        self.turns: List[List[int]] = []
        self._cur: List[int] = []

    def _enc(self, text: str) -> List[int]:
        return [int(x) for x in self.tok.encode(text)]

    def _turn(self, role: str, text: str) -> List[int]:
        return [self.role_tokens[role]] + self._enc(text.strip()) + [self.end_id]

    def reset(self):
        self.turns = []
        self._cur = []

    def prompt(self, user_text: str, max_new: int) -> Tuple[List[int], bool]:
        return self._prompt(self._turn("user", user_text), max_new)

    def tool_prompt(self, results: List[str], max_new: int) -> Tuple[List[int], bool]:
        cur: List[int] = []
        for r in results:
            cur += self._turn("tool", r)
        return self._prompt(cur, max_new)

    def _prompt(self, cur: List[int], max_new: int) -> Tuple[List[int], bool]:
        cur = cur + [self.role_tokens["assistant"]]
        budget = self.seq_len - max_new - len(self.prefix) - len(cur)
        hist: List[int] = []
        for t in reversed(self.turns):
            if len(t) > budget:
                break
            hist = t + hist
            budget -= len(t)
        self._cur = cur
        return self.prefix + hist + cur, budget < 0

    def commit(self, gen: List[int]):
        if not gen or gen[-1] != self.end_id:
            gen = list(gen) + [self.end_id]
        self.turns.append(self._cur + gen)


@dataclass
class EngineRollout:
    task: RLTask
    tokens: List[int]
    gen_mask: List[int]
    correct: bool
    closed_think: bool
    ended: bool
    loop_aborted: bool
    gen_tokens: int
    think_tokens: int
    reward: float
    note: str
    tool_calls: List[str]


@dataclass
class _SlotState:
    group_id: int
    task: RLTask
    sess: PromptSession
    tokens: List[int]
    gen_mask: List[int]
    turn_gen: List[int]
    turn_idx: int
    calls: List[dict]
    think_tokens: int
    ans: str
    closed: bool
    next_write_pos: int          # KV column where current tok_in will be written
    detector: RepeatDetector
    cross_detector: RepeatDetector = field(default_factory=lambda: RepeatDetector(128, 24, specials=()))
    seen_calls: Dict[str, int] = field(default_factory=dict)
    total_gen: int = 0
    loop_aborted: bool = False
    ended: bool = False
    bad_logits: bool = False


def _call_sig(call: dict) -> str:
    """Canonical signature for detecting verbatim repeated (tool_name, args) loops."""
    try:
        return json.dumps(
            [str(call.get("name", "")), call.get("arguments") or {}],
            sort_keys=True, ensure_ascii=False,
        )
    except Exception:
        return repr((call.get("name"), call.get("arguments")))


def _gumbel_sample_in_graph(logits_2d: torch.Tensor, temperature: float,
                            top_k: int, top_p: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Branchless CUDA-graph-safe top-k/top-p sampling via Gumbel-max.

    Returns (next_tok [S, 1] long, is_bad [S] bool).
    """
    is_bad = ~torch.isfinite(logits_2d).all(dim=-1)
    safe_logits = torch.nan_to_num(logits_2d.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    if temperature <= 0:
        return safe_logits.argmax(dim=-1, keepdim=True), is_bad
    scaled = safe_logits / temperature
    if top_k and top_k > 0:
        k = min(int(top_k), scaled.size(-1))
        vals, idx = torch.topk(scaled, k, dim=-1)
        if top_p and 0.0 < top_p < 1.0:
            probs = torch.softmax(vals, dim=-1)
            cut = (torch.cumsum(probs, dim=-1) - probs) > top_p
            vals = vals.masked_fill(cut, float("-inf"))
        u = torch.empty_like(vals).uniform_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        picked = (vals + g).argmax(dim=-1, keepdim=True)
        return idx.gather(-1, picked), is_bad
    if top_p and 0.0 < top_p < 1.0:
        vals, idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        cut = (torch.cumsum(probs, dim=-1) - probs) > top_p
        vals = vals.masked_fill(cut, float("-inf"))
        u = torch.empty_like(vals).uniform_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        picked = (vals + g).argmax(dim=-1, keepdim=True)
        return idx.gather(-1, picked), is_bad
    u = torch.empty_like(scaled).uniform_(1e-6, 1.0 - 1e-6)
    g = -torch.log(-torch.log(u))
    return (scaled + g).argmax(dim=-1, keepdim=True), is_bad


class ContinuousBatchEngine:
    """Persistent bf16 rollout engine with continuous slot refill & inline tool calls."""

    def __init__(
        self,
        train_model: SubstrateLM,
        tok,
        num_slots: int = 32,
        max_len: int = 10240,
        sync_every: int = 8,
        loop_threshold: int = 128,
        loop_anchor: int = 24,
        max_tool_turns: Optional[int] = None,
        repeat_call_limit: int = 3,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
    ):
        self.device = next(train_model.parameters()).device
        self.tok = tok
        self.vocab = tok.tok.get_vocab()
        self.end_id = int(self.vocab[END])
        self.specials = frozenset(self.vocab[s] for s in SPECIALS if s in self.vocab) | {self.end_id}
        self.cross_specials = frozenset({self.vocab[THINK_CLOSE]}) if THINK_CLOSE in self.vocab else frozenset()
        self.num_slots = int(num_slots)
        self.max_len = int(max_len)
        self.sync_every = int(sync_every)
        self.loop_threshold = int(loop_threshold)
        self.loop_anchor = int(loop_anchor)
        self.max_tool_turns = None if max_tool_turns is None else int(max_tool_turns)
        self.repeat_call_limit = int(repeat_call_limit)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)

        # Native bf16 shadow model (1.31 GiB at 700m): zero per-token fp32->bf16 cast,
        # CUDA graphs stay valid across optimizer steps without re-capture.
        native_gqa = train_model.blocks[0].attn.native_gqa
        self.roll_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.roll_model = SubstrateLM(train_model.m, native_gqa=native_gqa).to(
            device=self.device, dtype=self.roll_dtype
        )
        self.roll_model.eval()
        for p in self.roll_model.parameters():
            p.requires_grad_(False)
        self.refresh_weights(train_model)

        head_dim = self.roll_model.blocks[0].attn.head_dim
        self.kv = StaticKVCache(
            n_layers=len(self.roll_model.blocks),
            max_batch=self.num_slots,
            n_kv_heads=self.roll_model.m.n_kv_heads,
            max_len=self.max_len,
            head_dim=head_dim,
            device=self.device,
            dtype=self.roll_dtype,
        )
        self.cos_t, self.sin_t = (
            get_rope_table(
                self.max_len, head_dim, self.roll_model.m.rope_theta,
                self.device, self.roll_dtype, self.roll_model.m.rope_style,
            )
            if any(b.use_rope for b in self.roll_model.blocks) else (None, None)
        )
        self.kv_buckets = sorted(
            {b for b in (1024, 2048, 4096, 8192) if b < self.max_len} | {self.max_len}
        )

        # Persistent CUDA-graph IO buffers
        self.tok_in = torch.full((self.num_slots, 1), self.end_id, dtype=torch.long, device=self.device)
        self.write_pos = torch.zeros((self.num_slots,), dtype=torch.long, device=self.device)
        self.mask_full = torch.full(
            (self.num_slots, 1, 1, self.max_len), float("-inf"), dtype=self.roll_dtype, device=self.device
        )
        self.mask_full[:, :, :, 0] = 0.0
        self.zero_mask_val = torch.zeros((self.num_slots, 1, 1, 1), dtype=self.roll_dtype, device=self.device)
        self.out_tok = torch.empty((self.num_slots, 1), dtype=torch.long, device=self.device)
        self.out_bad = torch.empty((self.num_slots,), dtype=torch.bool, device=self.device)
        self.out_ring = torch.empty((self.sync_every, self.num_slots), dtype=torch.long, device=self.device)
        self.bad_ring = torch.empty((self.sync_every, self.num_slots), dtype=torch.bool, device=self.device)

        self.use_graph = (self.device.type == "cuda")
        self.pool = torch.cuda.graph_pool_handle() if self.use_graph else None
        self.graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        # Partial-rollout carry-over buffer (lives purely in CPU RAM across optimizer steps)
        self._carry: Dict[str, Any] = self._empty_carry()

    @staticmethod
    def _empty_carry() -> Dict[str, Any]:
        return {
            "active": [],         # List[_SlotState]
            "pending": [],        # List[Tuple[int, RLTask, List[int]]]
            "kept": [],           # List[Tuple[int, RLTask, List[EngineRollout]]]
            "tasks": {},          # Dict[int, RLTask]
            "results": {},        # Dict[int, List[EngineRollout]]
            "expected": {},       # Dict[int, int]
            "born": {},           # Dict[int, int]
            "next_gid": 0,
        }

    def clear_carry(self):
        self._carry = self._empty_carry()

    @property
    def carry_group_count(self) -> int:
        c = self._carry
        return len(c["tasks"]) + len(c["kept"])

    def refresh_weights(self, train_model: SubstrateLM):
        """Copy updated fp32 training weights into the native bf16 rollout copy in-place."""
        with torch.no_grad():
            for p_dst, p_src in zip(self.roll_model.parameters(), train_model.parameters()):
                p_dst.copy_(p_src)

    def free_kv_cache(self):
        """Release persistent KV cache & CUDA graphs so backward/update has full VRAM."""
        self.graphs.clear()
        # Destroying the last graph of a private pool frees the pool itself; a
        # later capture_begin(pool=<old handle>) then trips the allocator's
        # "use_count > 0" internal assert. Re-captures need a fresh handle.
        self.pool = torch.cuda.graph_pool_handle() if self.use_graph else None
        self.kv.release()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def ensure_kv_cache(self):
        """Reallocate persistent KV cache if it was freed before a backward pass."""
        if self.kv.buf is not None:
            return
        head_dim = self.roll_model.blocks[0].attn.head_dim
        self.kv = StaticKVCache(
            n_layers=len(self.roll_model.blocks),
            max_batch=self.num_slots,
            n_kv_heads=self.roll_model.m.n_kv_heads,
            max_len=self.max_len,
            head_dim=head_dim,
            device=self.device,
            dtype=self.roll_dtype,
        )

    def close(self):
        self.graphs.clear()
        self.pool = None
        self.kv.release()
        self.clear_carry()
        self.roll_model.clear_decode_cache()

    def _bucket(self, val: int) -> int:
        for b in self.kv_buckets:
            if b >= val:
                return b
        return self.kv_buckets[-1]

    def _capture(self, kv_cap: int):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        m = self.roll_model
        S = self.num_slots
        H_q = m.m.n_heads
        H_kv = m.m.n_kv_heads
        n_rep = H_q // H_kv
        D = m.blocks[0].attn.head_dim
        kb = [k[:, :, :kv_cap, :] for k in self.kv.k]
        vb = [v[:, :, :kv_cap, :] for v in self.kv.v]
        mask_buf = self.mask_full[:, :, :, :kv_cap]
        max_col = kv_cap - 1

        def step_fn():
            h = m.tok_emb(self.tok_in)
            wp = self.write_pos.clamp(0, max_col)
            if self.cos_t is not None:
                c = self.cos_t[wp].unsqueeze(1).unsqueeze(2)
                s = self.sin_t[wp].unsqueeze(1).unsqueeze(2)
            idx_kv = wp.view(S, 1, 1, 1).expand(S, H_kv, 1, D)
            idx_m = wp.view(S, 1, 1, 1)
            mask_buf.scatter_(3, idx_m, self.zero_mask_val)
            for i, blk in enumerate(m.blocks):
                attn = blk.attn
                hn = blk.attn_norm(h)
                q1 = attn._split(attn.wq(hn), H_q)
                k1 = attn._split(attn.wk(hn), H_kv)
                v1 = attn._split(attn.wv(hn), H_kv)
                if attn.q_norm is not None:
                    q1, k1 = attn.q_norm(q1), attn.k_norm(k1)
                if attn.use_rope:
                    q1, k1 = apply_rope(q1, k1, c, s, attn.rope_style)
                kb[i].scatter_(2, idx_kv, k1)
                vb[i].scatter_(2, idx_kv, v1)
                qg = q1.view(S, H_kv, n_rep, D)
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    y = F.scaled_dot_product_attention(
                        qg, kb[i], vb[i], attn_mask=mask_buf, is_causal=False
                    )
                y = y.reshape(S, 1, H_q * D)
                h = h + attn.wo(y)
                h = h + blk.ffn(blk.ffn_norm(h), h, return_stats=False)
            logits = m.lm_head(m.final_norm(h))[:, 0, :]
            nxt, bad = _gumbel_sample_in_graph(logits, self.temperature, self.top_k, self.top_p)
            self.out_tok.copy_(nxt)
            self.out_bad.copy_(bad)
            self.tok_in.copy_(nxt)
            self.write_pos.copy_((wp + 1).clamp_max_(max_col))

        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                step_fn()
        torch.cuda.current_stream().wait_stream(st)
        # Restore write_pos/mask side effects from warmup via caller; caller sets state before replay.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            step_fn()
        self.graphs[kv_cap] = g
        return g

    def _eager_step(self, kv_cap: int):
        m = self.roll_model
        S = self.num_slots
        H_q = m.m.n_heads
        H_kv = m.m.n_kv_heads
        n_rep = H_q // H_kv
        D = m.blocks[0].attn.head_dim
        max_col = kv_cap - 1
        h = m.tok_emb(self.tok_in)
        wp = self.write_pos.clamp(0, max_col)
        if self.cos_t is not None:
            c = self.cos_t[wp].unsqueeze(1).unsqueeze(2)
            s = self.sin_t[wp].unsqueeze(1).unsqueeze(2)
        idx_kv = wp.view(S, 1, 1, 1).expand(S, H_kv, 1, D)
        idx_m = wp.view(S, 1, 1, 1)
        mask_buf = self.mask_full[:, :, :, :kv_cap]
        mask_buf.scatter_(3, idx_m, self.zero_mask_val)
        for i, blk in enumerate(m.blocks):
            attn = blk.attn
            hn = blk.attn_norm(h)
            q1 = attn._split(attn.wq(hn), H_q)
            k1 = attn._split(attn.wk(hn), H_kv)
            v1 = attn._split(attn.wv(hn), H_kv)
            if attn.q_norm is not None:
                q1, k1 = attn.q_norm(q1), attn.k_norm(k1)
            if attn.use_rope:
                q1, k1 = apply_rope(q1, k1, c, s, attn.rope_style)
            kb = self.kv.k[i][:, :, :kv_cap, :]
            vb = self.kv.v[i][:, :, :kv_cap, :]
            kb.scatter_(2, idx_kv, k1)
            vb.scatter_(2, idx_kv, v1)
            y = F.scaled_dot_product_attention(
                q1, kb, vb, attn_mask=mask_buf, is_causal=False, enable_gqa=(n_rep > 1)
            )
            y = y.transpose(1, 2).reshape(S, 1, H_q * D)
            h = h + attn.wo(y)
            h = h + blk.ffn(blk.ffn_norm(h), h, return_stats=False)
        logits = m.lm_head(m.final_norm(h))[:, 0, :]
        nxt, bad = _gumbel_sample_in_graph(logits, self.temperature, self.top_k, self.top_p)
        self.out_tok.copy_(nxt)
        self.out_bad.copy_(bad)
        self.tok_in.copy_(nxt)
        self.write_pos.copy_((wp + 1).clamp_max_(max_col))

    @torch.no_grad()
    def _prefill_tokens(self, slot_idx: int, start_pos: int, token_ids: List[int]) -> torch.Tensor:
        """Write `token_ids` causally into `self.kv[slot_idx, :, start_pos:start_pos+L]`."""
        m = self.roll_model
        L = len(token_ids)
        end_pos = start_pos + L
        assert end_pos < self.max_len, f"prefill overflow: {end_pos} >= {self.max_len}"
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        H_q = m.m.n_heads
        H_kv = m.m.n_kv_heads
        n_rep = H_q // H_kv
        h = m.tok_emb(ids)
        if self.cos_t is not None:
            c = self.cos_t[start_pos:end_pos]
            s = self.sin_t[start_pos:end_pos]
        attn_mask = None
        if start_pos > 0 and L > 1:
            q_idx = torch.arange(L, device=self.device)[:, None] + start_pos
            kv_idx = torch.arange(end_pos, device=self.device)[None, :]
            attn_mask = (kv_idx <= q_idx).view(1, 1, L, end_pos)
        for i, blk in enumerate(m.blocks):
            attn = blk.attn
            hn = blk.attn_norm(h)
            q1 = attn._split(attn.wq(hn), H_q)
            k1 = attn._split(attn.wk(hn), H_kv)
            v1 = attn._split(attn.wv(hn), H_kv)
            if attn.q_norm is not None:
                q1, k1 = attn.q_norm(q1), attn.k_norm(k1)
            if attn.use_rope:
                q1, k1 = apply_rope(q1, k1, c, s, attn.rope_style)
            kb = self.kv.k[i][slot_idx:slot_idx + 1]
            vb = self.kv.v[i][slot_idx:slot_idx + 1]
            kb[:, :, start_pos:end_pos, :].copy_(k1)
            vb[:, :, start_pos:end_pos, :].copy_(v1)
            k_att = kb[:, :, :end_pos, :]
            v_att = vb[:, :, :end_pos, :]
            use_gqa = (n_rep > 1)
            if start_pos == 0 and L > 1:
                y = F.scaled_dot_product_attention(q1, k_att, v_att, is_causal=True, enable_gqa=use_gqa)
            elif L == 1:
                y = F.scaled_dot_product_attention(q1, k_att, v_att, is_causal=False, enable_gqa=use_gqa)
            else:
                y = F.scaled_dot_product_attention(q1, k_att, v_att, attn_mask=attn_mask, enable_gqa=use_gqa)
            y = y.transpose(1, 2).reshape(1, L, H_q * attn.head_dim)
            h = h + attn.wo(y)
            h = h + blk.ffn(blk.ffn_norm(h), h, return_stats=False)
        return m.lm_head(m.final_norm(h[:, -1:, :]))[:, 0, :]

    def _set_slot_mask(self, slot_idx: int, valid_len: int):
        self.mask_full[slot_idx, :, :, :valid_len] = 0.0
        if valid_len < self.max_len:
            self.mask_full[slot_idx, :, :, valid_len:] = float("-inf")

    def _park_slot(self, slot_idx: int):
        self.tok_in[slot_idx, 0] = self.end_id
        self.write_pos[slot_idx] = 0
        self._set_slot_mask(slot_idx, 1)

    @torch.no_grad()
    def _launch_group_into_slots(
        self,
        group_id: int,
        task: RLTask,
        prompt_ids: List[int],
        free_slots: List[int],
        n_rollouts: int,
        turn1_max: int,
    ) -> Tuple[List[Tuple[int, _SlotState]], int]:
        """Prefill `prompt_ids` ONCE and broadcast KV prefix across up to `n_rollouts` free slots."""
        use_slots = free_slots[:n_rollouts]
        s0 = use_slots[0]
        Lp = len(prompt_ids)
        logits0 = self._prefill_tokens(s0, 0, prompt_ids)
        if len(use_slots) > 1:
            src_k = [self.kv.k[i][s0:s0 + 1, :, :Lp, :] for i in range(len(self.roll_model.blocks))]
            src_v = [self.kv.v[i][s0:s0 + 1, :, :Lp, :] for i in range(len(self.roll_model.blocks))]
            for s in use_slots[1:]:
                for i in range(len(self.roll_model.blocks)):
                    self.kv.k[i][s:s + 1, :, :Lp, :].copy_(src_k[i])
                    self.kv.v[i][s:s + 1, :, :Lp, :].copy_(src_v[i])

        launched = []
        toks_row = sample_token(
            logits0.expand(len(use_slots), -1), self.temperature, self.top_k, self.top_p
        ).squeeze(1).tolist()
        for s, t0 in zip(use_slots, toks_row):
            t0_i = int(t0)
            sess = PromptSession(self.tok, self.max_len, system=task.system, tools=task.tools)
            sess.prompt(task.prompt, turn1_max)
            det = RepeatDetector(self.loop_threshold, self.loop_anchor, specials=self.specials)
            det.push(t0_i)
            xdet = RepeatDetector(self.loop_threshold, self.loop_anchor, specials=self.cross_specials)
            xdet.push(t0_i)
            ended0 = (t0_i == self.end_id)
            if ended0:
                self._park_slot(s)
            else:
                self.tok_in[s, 0] = t0_i
                self.write_pos[s] = Lp
                self._set_slot_mask(s, Lp)
            st = _SlotState(
                group_id=group_id,
                task=task,
                sess=sess,
                tokens=list(prompt_ids) + [t0_i],
                gen_mask=[0] * Lp + [1],
                turn_gen=[t0_i],
                turn_idx=0,
                calls=[],
                think_tokens=0,
                ans="",
                closed=False,
                next_write_pos=Lp,
                detector=det,
                cross_detector=xdet,
                total_gen=1,
                ended=ended0,
            )
            launched.append((s, st))
        return launched, len(use_slots)

    def _run_block(self, kv_cap: int) -> Tuple[List[List[int]], List[List[bool]]]:
        """Run `sync_every` decode steps on GPU back-to-back with a single CPU sync."""
        if self.use_graph:
            g = self.graphs.get(kv_cap)
            if g is None:
                # Snapshot live state because warmup inside _capture executes step_fn() 3 times
                saved_tok = self.tok_in.clone()
                saved_wp = self.write_pos.clone()
                saved_mask = self.mask_full[:, :, :, :kv_cap].clone()
                g = self._capture(kv_cap)
                self.tok_in.copy_(saved_tok)
                self.write_pos.copy_(saved_wp)
                self.mask_full[:, :, :, :kv_cap].copy_(saved_mask)
            for j in range(self.sync_every):
                g.replay()
                self.out_ring[j].copy_(self.out_tok[:, 0])
                self.bad_ring[j].copy_(self.out_bad)
        else:
            for j in range(self.sync_every):
                self._eager_step(kv_cap)
                self.out_ring[j].copy_(self.out_tok[:, 0])
                self.bad_ring[j].copy_(self.out_bad)
        return self.out_ring.cpu().tolist(), self.bad_ring.cpu().tolist()

    @torch.no_grad()
    def _reprefill_slot(self, slot_idx: int, st: _SlotState) -> bool:
        """Re-prefill a carried-over partial rollout into `slot_idx`.

        Invariant: `st.tokens[:-1]` are written to KV [0 .. L-2] and `st.tokens[-1]`
        becomes `tok_in[slot_idx, 0]` at `write_pos = L - 1` (never double-written).
        """
        if len(st.tokens) < 2:
            return False
        prefix = st.tokens[:-1]
        if len(prefix) >= self.max_len - 2:
            return False
        t_last = int(st.tokens[-1])
        self._prefill_tokens(slot_idx, 0, prefix)
        st.next_write_pos = len(prefix)
        self.tok_in[slot_idx, 0] = t_last
        self.write_pos[slot_idx] = len(prefix)
        self._set_slot_mask(slot_idx, len(prefix))
        return True

    @torch.no_grad()
    def collect_dapo_step(
        self,
        pool: NonAgenticTaskPool,
        prompts_per_step: int,
        group_size: int,
        max_new: int,
        len_penalty: float,
        max_attempts: int,
        step_num: int,
        tool_penalty: float = 4e-3,
        max_stale_steps: int = 2,
        on_group_done: Optional[Callable[[int, int, int, int, int, float], None]] = None,
        fallback_fn: Optional[Callable[[RLTask], Tuple[List[EngineRollout], int, float]]] = None,
        stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[Tuple[RLTask, List[EngineRollout]]], List[EngineRollout], Dict[str, Any]]:
        """Continuously fill slots until `prompts_per_step` usable DAPO groups finish.

        When `max_stale_steps > 0`, unfinished groups (and bonus mixed groups completed
        in the final sync block) are carried in CPU RAM into the next step and re-prefilled
        before launching fresh prompts (Kimi k1.5 partial rollouts).
        """
        self.ensure_kv_cache()
        t0 = time.perf_counter()
        max_prompt_in_engine = max(64, self.max_len - max_new - 512)
        slots: List[Optional[_SlotState]] = [None] * self.num_slots

        # Restore carried-over state, expiring groups older than max_stale_steps
        prev = self._carry
        self.clear_carry()
        stale_gids = {
            gid for gid, born in prev["born"].items()
            if max_stale_steps <= 0 or (step_num - born) > max_stale_steps
        }
        stale_dropped = len(stale_gids)

        gid_counter = int(prev["next_gid"])
        group_tasks: Dict[int, RLTask] = {
            g: t for g, t in prev["tasks"].items() if g not in stale_gids
        }
        group_results: Dict[int, List[EngineRollout]] = {
            g: list(rs) for g, rs in prev["results"].items() if g not in stale_gids
        }
        group_expected: Dict[int, int] = {
            g: e for g, e in prev["expected"].items() if g not in stale_gids
        }
        group_born: Dict[int, int] = {
            g: b for g, b in prev["born"].items() if g not in stale_gids
        }
        pending_queue: List[Tuple[int, RLTask, List[int]]] = [
            item for item in prev["pending"] if item[0] not in stale_gids
        ]
        carry_active: List[_SlotState] = [
            st for st in prev["active"] if st.group_id not in stale_gids
        ]
        carry_active.sort(key=lambda st: (group_born.get(st.group_id, step_num), st.group_id))
        carry_kept_in: List[Tuple[int, RLTask, List[EngineRollout]]] = [
            item for item in prev["kept"] if item[0] not in stale_gids
        ]
        carry_in_groups = len(group_tasks) + len(carry_kept_in)
        carry_in_rolls = len(carry_active) + len(pending_queue)
        carry_kept_used = 0
        carry_kept_out: List[Tuple[int, RLTask, List[EngineRollout]]] = []
        group_results_done = set()

        kept: List[Tuple[RLTask, List[EngineRollout]]] = []
        all_rollouts: List[EngineRollout] = []
        attempted = 0
        zero_groups = 0
        all_groups = 0
        loop_aborts = 0
        tot_gen_tok = 0
        tool_prefill_sec = 0.0

        # Consume any pre-completed bonus mixed groups from the end of the previous step
        for gid, task, grp in carry_kept_in:
            if len(kept) < prompts_per_step:
                kept.append((task, grp))
                all_rollouts.extend(grp)
                carry_kept_used += 1
            else:
                carry_kept_out.append((gid, task, grp))

        def _enqueue_if_needed():
            nonlocal gid_counter, attempted, zero_groups, all_groups, tot_gen_tok
            while (
                len(kept) < prompts_per_step
                and attempted < max_attempts
                and len(pending_queue) < group_size
                and (len(group_tasks) - len(group_results_done)) < max(8, self.num_slots)
            ):
                task = pool.sample_task()
                ps = PromptSession(self.tok, self.max_len, system=task.system, tools=task.tools)
                p_ids, overflow = ps.prompt(task.prompt, max_new)
                if overflow or len(p_ids) > max_prompt_in_engine:
                    # Rare long format prompt: handle cleanly via fallback outside engine's max_len
                    if fallback_fn is not None:
                        attempted += 1
                        f_rolls, f_tok, _ = fallback_fn(task)
                        tot_gen_tok += f_tok
                        all_rollouts.extend(f_rolls)
                        n_ok = sum(1 for r in f_rolls if r.correct)
                        pool.record_group(task, n_ok, len(f_rolls), step_num)
                        if 0 < n_ok < len(f_rolls) and len(kept) < prompts_per_step:
                            kept.append((task, f_rolls))
                        elif n_ok == 0:
                            zero_groups += 1
                        elif n_ok == len(f_rolls):
                            all_groups += 1
                        if on_group_done:
                            on_group_done(len(kept), attempted, zero_groups, all_groups, tot_gen_tok, time.perf_counter() - t0)
                    continue
                attempted += 1
                gid = gid_counter
                gid_counter += 1
                group_tasks[gid] = task
                group_results[gid] = []
                group_expected[gid] = group_size
                group_born[gid] = step_num
                for _ in range(group_size):
                    pending_queue.append((gid, task, p_ids))

        def _refill_free_slots():
            nonlocal tot_gen_tok
            free = [i for i, st in enumerate(slots) if st is None]
            # Prioritize carried-over partial rollouts before launching fresh prompts
            while free and carry_active:
                s_idx = free.pop(0)
                st = carry_active.pop(0)
                if self._reprefill_slot(s_idx, st):
                    slots[s_idx] = st
                else:
                    st.ended = False
                    _finalize_slot(s_idx, st)
                    free.append(s_idx)
            while free and pending_queue:
                gid, task, p_ids = pending_queue[0]
                # Batch contiguous siblings of the same prompt to share a single prefill!
                cnt = 0
                while cnt < len(pending_queue) and cnt < len(free) and pending_queue[cnt][0] == gid:
                    cnt += 1
                turn1_max = min(max_new, max(64, self.max_len - len(p_ids) - 1))
                launched, used = self._launch_group_into_slots(gid, task, p_ids, free, cnt, turn1_max)
                del pending_queue[:used]
                free = free[used:]
                for s_idx, st in launched:
                    tot_gen_tok += 1
                    if st.ended:
                        _finalize_slot(s_idx, st)
                        free.append(s_idx)
                    else:
                        slots[s_idx] = st
            for s_idx in free:
                self._park_slot(s_idx)

        def _finalize_slot(s_idx: int, st: _SlotState):
            nonlocal zero_groups, all_groups, loop_aborts
            ans, closed, tlen, calls = split_rollout(self.tok, st.turn_gen, vocab=self.vocab)
            st.think_tokens += tlen
            st.calls.extend(calls)
            st.ans = ans
            st.closed = closed
            if st.loop_aborted:
                ok, note = False, "loop_abort"
                loop_aborts += 1
            elif st.bad_logits:
                ok, note = False, "nonfinite_logits"
            else:
                ok, note = st.task.verify(st.ans, st.calls, st.closed)
            n_tool_calls = sum(1 for c in st.calls if isinstance(c, dict) and "name" in c)
            reward = (
                max(0.0, 1.0 - len_penalty * st.total_gen - tool_penalty * n_tool_calls)
                if ok else 0.0
            )
            ro = EngineRollout(
                task=st.task,
                tokens=st.tokens,
                gen_mask=st.gen_mask,
                correct=bool(ok),
                closed_think=bool(st.closed),
                ended=bool(st.ended),
                loop_aborted=bool(st.loop_aborted),
                gen_tokens=st.total_gen,
                think_tokens=st.think_tokens,
                reward=reward,
                note=note,
                tool_calls=[c.get("name", "raw") for c in st.calls if isinstance(c, dict)],
            )
            all_rollouts.append(ro)
            slots[s_idx] = None
            gid = st.group_id
            group_results[gid].append(ro)
            if len(group_results[gid]) == group_expected[gid]:
                group_results_done.add(gid)
                grp = group_results[gid]
                n_ok = sum(1 for r in grp if r.correct)
                pool.record_group(st.task, n_ok, len(grp), step_num)
                if 0 < n_ok < len(grp):
                    if len(kept) < prompts_per_step:
                        kept.append((st.task, grp))
                    elif max_stale_steps > 0:
                        carry_kept_out.append((gid, st.task, grp))
                elif n_ok == 0:
                    zero_groups += 1
                elif n_ok == len(grp):
                    all_groups += 1
                if on_group_done:
                    on_group_done(len(kept), attempted, zero_groups, all_groups, tot_gen_tok, time.perf_counter() - t0)

        def _try_tool_continue(s_idx: int, st: _SlotState, eos_kv_pos: int) -> bool:
            nonlocal tool_prefill_sec
            if (
                st.loop_aborted or st.bad_logits
                or (self.max_tool_turns is not None and st.turn_idx + 1 >= self.max_tool_turns)
                or st.task.tool_env is None
                or st.total_gen >= max_new - 32
                or eos_kv_pos + 128 >= self.max_len
            ):
                return False
            ans, closed, tlen, calls = split_rollout(self.tok, st.turn_gen, vocab=self.vocab)
            valid_calls = [c for c in calls if isinstance(c, dict) and "name" in c]
            if not valid_calls:
                return False
            # Cross-turn duplicate tool-call loop detection (never limits distinct tool calls)
            if self.repeat_call_limit > 0:
                for c in valid_calls:
                    sig = _call_sig(c)
                    cnt = st.seen_calls.get(sig, 0) + 1
                    st.seen_calls[sig] = cnt
                    if cnt >= self.repeat_call_limit:
                        st.calls.extend(calls)
                        st.think_tokens += tlen
                        st.loop_aborted = True
                        st.ended = False
                        return False
            st.think_tokens += tlen
            st.calls.extend(calls)
            st.sess.commit(st.turn_gen)
            t_tp = time.perf_counter()
            tool_outs = [st.task.tool_env(c["name"], c.get("arguments") or {}) for c in valid_calls]
            rem_b = min(max_new - st.total_gen, self.max_len - eos_kv_pos - 256)
            ids2, overflow = st.sess.tool_prompt(tool_outs, max(32, rem_b))
            if overflow or len(ids2) + 8 >= self.max_len or len(ids2) <= len(st.tokens):
                return False
            if st.tokens[-1] != self.end_id or ids2[len(st.tokens) - 1] != self.end_id:
                return False
            delta = ids2[len(st.tokens):]
            # end_id at st.tokens[-1] has NOT been written into KV column eos_kv_pos yet!
            kv_delta = [self.end_id] + delta
            if eos_kv_pos + len(kv_delta) + 4 >= self.max_len:
                return False
            logits_t2 = self._prefill_tokens(s_idx, eos_kv_pos, kv_delta)
            tok0 = int(sample_token(logits_t2, self.temperature, self.top_k, self.top_p).item())
            tool_prefill_sec += time.perf_counter() - t_tp
            new_wp = eos_kv_pos + len(kv_delta)
            st.tokens.extend(delta)
            st.gen_mask.extend([0] * len(delta))
            st.tokens.append(tok0)
            st.gen_mask.append(1)
            st.turn_gen = [tok0]
            st.turn_idx += 1
            st.total_gen += 1
            st.next_write_pos = new_wp
            st.detector.reset()
            st.detector.push(tok0)
            if st.cross_detector.push(tok0):
                st.loop_aborted = True
                st.ended = False
                return False
            if tok0 == self.end_id:
                st.ended = True
                return False
            self.tok_in[s_idx, 0] = tok0
            self.write_pos[s_idx] = new_wp
            self._set_slot_mask(s_idx, new_wp)
            return True

        _enqueue_if_needed()
        _refill_free_slots()

        stopped = False
        while any(st is not None for st in slots) or carry_active or pending_queue:
            if len(kept) >= prompts_per_step:
                break
            if stop_fn is not None and stop_fn():
                stopped = True
                break
            max_wp = max((st.next_write_pos for st in slots if st is not None), default=1)
            kv_cap = self._bucket(min(self.max_len, max_wp + self.sync_every + 1))
            host_toks, host_bad = self._run_block(kv_cap)

            for s_idx in range(self.num_slots):
                st = slots[s_idx]
                if st is None:
                    continue
                base_wp = st.next_write_pos
                done_now = False
                for j in range(self.sync_every):
                    tid = int(host_toks[j][s_idx])
                    is_bad = bool(host_bad[j][s_idx])
                    if is_bad:
                        st.bad_logits = True
                        st.ended = True
                        done_now = True
                        break
                    st.turn_gen.append(tid)
                    st.tokens.append(tid)
                    st.gen_mask.append(1)
                    st.total_gen += 1
                    tot_gen_tok += 1
                    if st.detector.push(tid) or st.cross_detector.push(tid):
                        st.loop_aborted = True
                        st.ended = False
                        done_now = True
                        break
                    if tid == self.end_id:
                        st.ended = True
                        # Column base_wp + j holds previous token; eos hasn't been written into KV yet.
                        eos_kv_pos = base_wp + j + 1
                        if _try_tool_continue(s_idx, st, eos_kv_pos):
                            tot_gen_tok += 1
                            done_now = False
                            break  # stop reading stale trailing ring entries for old turn
                        if st.turn_idx > 0 and len(st.turn_gen) == 1 and st.turn_gen[0] == self.end_id:
                            tot_gen_tok += 1
                        done_now = True
                        break
                    if st.total_gen >= max_new or (base_wp + j + 2) >= self.max_len:
                        st.ended = False
                        done_now = True
                        break
                else:
                    # Full sync_every tokens consumed cleanly
                    st.next_write_pos = base_wp + self.sync_every
                    continue
                if done_now:
                    _finalize_slot(s_idx, st)

            if len(kept) < prompts_per_step:
                _enqueue_if_needed()
                _refill_free_slots()

        carry_out_groups = 0
        carry_out_rolls = 0
        if max_stale_steps > 0 and not stopped:
            rem_active = [st for st in slots if st is not None] + carry_active
            rem_gids = (
                {st.group_id for st in rem_active}
                | {item[0] for item in pending_queue}
            ) - group_results_done
            self._carry = {
                "active": rem_active,
                "pending": list(pending_queue),
                "kept": list(carry_kept_out),
                "tasks": {g: group_tasks[g] for g in rem_gids},
                "results": {g: group_results[g] for g in rem_gids},
                "expected": {g: group_expected[g] for g in rem_gids},
                "born": {g: group_born[g] for g in rem_gids},
                "next_gid": gid_counter,
            }
            carry_out_groups = len(rem_gids) + len(carry_kept_out)
            carry_out_rolls = len(rem_active) + len(pending_queue)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        meta = {
            "attempted_groups": attempted,
            "zero_groups": zero_groups,
            "all_groups": all_groups,
            "loop_aborts": loop_aborts,
            "roll_tok": tot_gen_tok,
            "roll_sec": dt,
            "tool_prefill_sec": tool_prefill_sec,
            "carry_in_groups": carry_in_groups,
            "carry_in_rolls": carry_in_rolls,
            "carry_kept_used": carry_kept_used,
            "carry_out_groups": carry_out_groups,
            "carry_out_rolls": carry_out_rolls,
            "carry_kept_out": len(carry_kept_out),
            "stale_dropped": stale_dropped,
        }
        return kept, all_rollouts, meta

    @torch.no_grad()
    def eval_tasks(
        self,
        tasks: List[RLTask],
        group_size: int = 4,
        max_new: int = 8192,
    ) -> Tuple[List[EngineRollout], int, float]:
        """Evaluate a fixed list of tasks using the persistent KV cache & CUDA graphs."""
        self.ensure_kv_cache()
        t0 = time.perf_counter()
        max_prompt_in_engine = max(64, self.max_len - max_new - 512)
        slots: List[Optional[_SlotState]] = [None] * self.num_slots
        pending_queue: List[Tuple[int, RLTask, List[int]]] = []
        all_rollouts: List[EngineRollout] = []
        tot_gen_tok = 0

        for gid, task in enumerate(tasks):
            ps = PromptSession(self.tok, self.max_len, system=task.system, tools=task.tools)
            p_ids, overflow = ps.prompt(task.prompt, max_new)
            if overflow or len(p_ids) > max_prompt_in_engine:
                continue
            for _ in range(group_size):
                pending_queue.append((gid, task, p_ids))

        def _finalize_eval(s_idx: int, st: _SlotState):
            ans, closed, tlen, calls = split_rollout(self.tok, st.turn_gen, vocab=self.vocab)
            st.think_tokens += tlen
            st.calls.extend(calls)
            st.ans = ans
            st.closed = closed
            if st.loop_aborted:
                ok, note = False, "loop_abort"
            elif st.bad_logits:
                ok, note = False, "nonfinite_logits"
            else:
                ok, note = st.task.verify(st.ans, st.calls, st.closed)
            all_rollouts.append(EngineRollout(
                task=st.task,
                tokens=st.tokens,
                gen_mask=st.gen_mask,
                correct=bool(ok),
                closed_think=bool(st.closed),
                ended=bool(st.ended),
                loop_aborted=bool(st.loop_aborted),
                gen_tokens=st.total_gen,
                think_tokens=st.think_tokens,
                reward=1.0 if ok else 0.0,
                note=note,
                tool_calls=[c.get("name", "raw") for c in st.calls if isinstance(c, dict)],
            ))
            slots[s_idx] = None

        def _refill_eval():
            nonlocal tot_gen_tok
            free = [i for i, st in enumerate(slots) if st is None]
            while free and pending_queue:
                gid, task, p_ids = pending_queue[0]
                cnt = 0
                while cnt < len(pending_queue) and cnt < len(free) and pending_queue[cnt][0] == gid:
                    cnt += 1
                turn1_max = min(max_new, max(64, self.max_len - len(p_ids) - 1))
                launched, used = self._launch_group_into_slots(gid, task, p_ids, free, cnt, turn1_max)
                del pending_queue[:used]
                free = free[used:]
                for s_idx, st in launched:
                    tot_gen_tok += 1
                    if st.ended:
                        _finalize_eval(s_idx, st)
                        free.append(s_idx)
                    else:
                        slots[s_idx] = st
            for s_idx in free:
                self._park_slot(s_idx)

        def _try_tool_eval(s_idx: int, st: _SlotState, eos_kv_pos: int) -> bool:
            if (
                st.loop_aborted or st.bad_logits
                or (self.max_tool_turns is not None and st.turn_idx + 1 >= self.max_tool_turns)
                or st.task.tool_env is None
                or st.total_gen >= max_new - 32
                or eos_kv_pos + 128 >= self.max_len
            ):
                return False
            ans, closed, tlen, calls = split_rollout(self.tok, st.turn_gen, vocab=self.vocab)
            valid_calls = [c for c in calls if isinstance(c, dict) and "name" in c]
            if not valid_calls:
                return False
            if self.repeat_call_limit > 0:
                for c in valid_calls:
                    sig = _call_sig(c)
                    cnt = st.seen_calls.get(sig, 0) + 1
                    st.seen_calls[sig] = cnt
                    if cnt >= self.repeat_call_limit:
                        st.calls.extend(calls)
                        st.think_tokens += tlen
                        st.loop_aborted = True
                        st.ended = False
                        return False
            st.think_tokens += tlen
            st.calls.extend(calls)
            st.sess.commit(st.turn_gen)
            tool_outs = [st.task.tool_env(c["name"], c.get("arguments") or {}) for c in valid_calls]
            rem_b = min(max_new - st.total_gen, self.max_len - eos_kv_pos - 256)
            ids2, overflow = st.sess.tool_prompt(tool_outs, max(32, rem_b))
            if overflow or len(ids2) + 8 >= self.max_len or len(ids2) <= len(st.tokens):
                return False
            if st.tokens[-1] != self.end_id or ids2[len(st.tokens) - 1] != self.end_id:
                return False
            delta = ids2[len(st.tokens):]
            kv_delta = [self.end_id] + delta
            if eos_kv_pos + len(kv_delta) + 4 >= self.max_len:
                return False
            logits_t2 = self._prefill_tokens(s_idx, eos_kv_pos, kv_delta)
            tok0 = int(sample_token(logits_t2, self.temperature, self.top_k, self.top_p).item())
            new_wp = eos_kv_pos + len(kv_delta)
            st.tokens.extend(delta)
            st.gen_mask.extend([0] * len(delta))
            st.tokens.append(tok0)
            st.gen_mask.append(1)
            st.turn_gen = [tok0]
            st.turn_idx += 1
            st.total_gen += 1
            st.next_write_pos = new_wp
            st.detector.reset()
            st.detector.push(tok0)
            if st.cross_detector.push(tok0):
                st.loop_aborted = True
                st.ended = False
                return False
            if tok0 == self.end_id:
                st.ended = True
                return False
            self.tok_in[s_idx, 0] = tok0
            self.write_pos[s_idx] = new_wp
            self._set_slot_mask(s_idx, new_wp)
            return True

        _refill_eval()
        while any(st is not None for st in slots) or pending_queue:
            max_wp = max((st.next_write_pos for st in slots if st is not None), default=1)
            kv_cap = self._bucket(min(self.max_len, max_wp + self.sync_every + 1))
            host_toks, host_bad = self._run_block(kv_cap)
            for s_idx in range(self.num_slots):
                st = slots[s_idx]
                if st is None:
                    continue
                base_wp = st.next_write_pos
                done_now = False
                for j in range(self.sync_every):
                    tid = int(host_toks[j][s_idx])
                    if bool(host_bad[j][s_idx]):
                        st.bad_logits = True
                        st.ended = True
                        done_now = True
                        break
                    st.turn_gen.append(tid)
                    st.tokens.append(tid)
                    st.gen_mask.append(1)
                    st.total_gen += 1
                    tot_gen_tok += 1
                    if st.detector.push(tid) or st.cross_detector.push(tid):
                        st.loop_aborted = True
                        st.ended = False
                        done_now = True
                        break
                    if tid == self.end_id:
                        st.ended = True
                        eos_kv_pos = base_wp + j + 1
                        if _try_tool_eval(s_idx, st, eos_kv_pos):
                            tot_gen_tok += 1
                            done_now = False
                            break
                        if st.turn_idx > 0 and len(st.turn_gen) == 1 and st.turn_gen[0] == self.end_id:
                            tot_gen_tok += 1
                        done_now = True
                        break
                    if st.total_gen >= max_new or (base_wp + j + 2) >= self.max_len:
                        st.ended = False
                        done_now = True
                        break
                else:
                    st.next_write_pos = base_wp + self.sync_every
                    continue
                if done_now:
                    _finalize_eval(s_idx, st)
            _refill_eval()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return all_rollouts, tot_gen_tok, time.perf_counter() - t0
