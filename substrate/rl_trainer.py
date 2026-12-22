"""Dr. GRPO + DAPO dynamic-sampling RLVR trainer for SubstrateLM.

Implements:
  - Left-padded multi-prompt batched rollout generation (`generate_batch`)
  - Batched multi-turn tool continuation with token-exact loss masking
  - Dr. GRPO advantage centering (no std division, no 1/|o| length normalization)
  - DAPO dynamic sampling (drop all-pass / all-fail / zero-variance groups and refill)
  - Correct-only length penalty (docs/pipeline.md: 2e-5 per generated token)
  - Clean KV cache teardown before backward pass so 32k RL fits in 32 GB VRAM
  - Periodic held-out LM loss + held-out RLVR validation + atomic checkpoint IO
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .chat_format import END, ROLE_TOKENS, tools_text
from .config import SubstrateConfig, config_stable_hash
from .data import build_heldout
from .graceful import InterruptGuard
from .model import build_model, count_params, left_pad_prompts
from .rl_tasks import NonAgenticTaskPool, RLTask, split_rollout
from .rollout_engine import ContinuousBatchEngine, EngineRollout, PromptSession
from .trainer import eval_heldout
from .utils import (
    latest_ckpt, load_ckpt, lr_at, param_groups, save_ckpt, unwrap,
)


def _opt_state_to(opt: torch.optim.Optimizer, device: torch.device):
    """Move AdamW moment tensors (exp_avg, exp_avg_sq) between GPU and CPU.

    Leaves scalar `step` untouched so fused=True AdamW never fails on step device.
    """
    for st in opt.state.values():
        for k, v in st.items():
            if k == "step":
                continue
            if torch.is_tensor(v) and v.device != device:
                st[k] = v.to(device=device)


def _auto_engine_slots(model, engine_max_len: int, offload_opt: bool,
                       amp: bool, default_cap: int = 32) -> int:
    """Byte-accurate slot count for ContinuousBatchEngine inside 32 GB VRAM."""
    head_dim = model.blocks[0].attn.head_dim
    bytes_per_el = 2 if (amp and next(model.parameters()).device.type == "cuda") else next(model.parameters()).element_size()
    kv_bytes_per_tok = 2 * len(model.blocks) * model.m.n_kv_heads * head_dim * bytes_per_el
    # 700m: train_model (2.63 GiB) + roll_model (1.31 GiB) = 3.94 GiB (+ ~5.26 GiB if opt on GPU)
    # 20.5 GiB KV with offload -> 24.44 GiB total (~5.8 GiB headroom under 30.23 GiB cap for CUDA graphs/prefill)
    kv_budget_gb = 20.5 if offload_opt else 15.0
    kv_budget_bytes = int(kv_budget_gb * (1024 ** 3))
    by_mem = max(1, kv_budget_bytes // max(1, engine_max_len * kv_bytes_per_tok))
    return max(1, min(default_cap, by_mem))


def _engine_rollout_to_trace(ro: EngineRollout) -> RolloutTrace:
    return RolloutTrace(
        task_id=ro.task.task_id,
        family=ro.task.family,
        tokens=ro.tokens,
        gen_mask=ro.gen_mask,
        correct=ro.correct,
        closed_think=ro.closed_think,
        ended=ro.ended,
        gen_tokens=ro.gen_tokens,
        think_tokens=ro.think_tokens,
        reward=ro.reward,
        note=ro.note,
        tool_calls=ro.tool_calls,
        loop_aborted=ro.loop_aborted,
    )


@dataclass
class RolloutTrace:
    task_id: str
    family: str
    tokens: List[int]
    gen_mask: List[int]       # 1 on model-generated tokens across turns, 0 on prompt/tool turns
    correct: bool
    closed_think: bool
    ended: bool
    gen_tokens: int
    think_tokens: int
    reward: float
    note: str
    tool_calls: List[str]
    loop_aborted: bool = False


def _prompt_tokens(tok, task: RLTask, seq_len: int, max_new: int, tools_fmt_cache: dict):
    """Build exact prompt token ids matching chat_format without mutable state."""
    key = (task.system or "", bool(task.tools))
    sess = tools_fmt_cache.get(key)
    if sess is None:
        sess = PromptSession(tok, seq_len, system=task.system, tools=task.tools)
        tools_fmt_cache[key] = sess
    else:
        sess.reset()
    ids, overflow = sess.prompt(task.prompt, max_new)
    return ids, overflow, sess


def _max_concurrent_seqs(model, max_l0: int, gen_budget: int, seq_len: int,
                         max_seqs: int, amp: bool, tool_headroom: int = 768) -> int:
    """Cap concurrent StaticKVCache rows to keep aligned KV + weights/Adam inside 32 GB."""
    raw_need = min(seq_len, max_l0 + gen_budget + tool_headroom)
    need = min(seq_len, ((raw_need + 1023) // 1024) * 1024)
    head_dim = model.blocks[0].attn.head_dim
    bytes_per_el = 2 if (amp and next(model.parameters()).device.type == "cuda") else next(model.parameters()).element_size()
    kv_bytes_per_tok = 2 * len(model.blocks) * model.m.n_kv_heads * head_dim * bytes_per_el
    # Keep <= 16.0 GiB for StaticKVCache (weights+Adam ~8.5 GiB + CUDA graph pool/scratch ~5.5 GiB)
    kv_budget_bytes = int(16.0 * (1024 ** 3))
    by_mem = max(1, kv_budget_bytes // max(1, need * kv_bytes_per_tok))
    return max(1, min(max_seqs, by_mem))


@torch.no_grad()
def sample_prompt_groups(
    model,
    tok,
    tasks: List[RLTask],
    seq_len: int,
    max_new: int,
    group_size: int,
    temperature: float,
    top_k: int,
    top_p: float,
    len_penalty: float,
    tool_penalty: float = 4e-3,
    prompts_per_call: int = 2,
    max_tool_turns: Optional[int] = None,
    use_cudagraph: bool = True,
    amp: bool = True,
) -> Tuple[List[List[RolloutTrace]], int, float]:
    """Generate `group_size` rollouts for each task in `tasks` using multi-prompt batching."""
    device = next(model.parameters()).device
    use_amp = bool(amp and device.type == "cuda")
    model.eval()
    vocab = tok.tok.get_vocab()

    # Prepare initial prompts cleanly
    prepared = []
    sess_cache: dict = {}
    for t in tasks:
        ids, overflow, sess = _prompt_tokens(tok, t, seq_len, max_new, sess_cache)
        if overflow or len(ids) >= seq_len - 32:
            # Truncate cleanly only if extreme; normally pool filters by max_prompt_tokens
            ids = ids[-(seq_len - min(max_new, 512)):]
        prepared.append((t, ids, sess))

    groups: List[List[RolloutTrace]] = [[] for _ in tasks]
    tot_gen_tokens = 0
    t0 = time.perf_counter()

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        # Sort longest-first so same-batch prompts allocate max need_len once instead of
        # reallocating/recapturing as prompt lengths creep upward across chunks.
        order = sorted(range(len(prepared)), key=lambda i: -len(prepared[i][1]))
        max_seqs_total = max(group_size, prompts_per_call * group_size)
        pos = 0
        while pos < len(order):
            step_cap = max(1, _max_concurrent_seqs(
                model, len(prepared[order[pos]][1]), max_new, seq_len, max_seqs_total, use_amp,
            ) // group_size)
            chunk_idx = []
            max_len_chunk = 0
            while pos < len(order) and len(chunk_idx) < step_cap:
                nxt_len = len(prepared[order[pos]][1])
                cand_max = max(max_len_chunk, nxt_len)
                allowed = max(1, _max_concurrent_seqs(
                    model, cand_max, max_new, seq_len, max_seqs_total, use_amp,
                ) // group_size)
                if chunk_idx and len(chunk_idx) + 1 > allowed:
                    break
                chunk_idx.append(order[pos])
                max_len_chunk = cand_max
                pos += 1

            prompt_seqs = [prepared[i][1] for i in chunk_idx]
            eos_id = prepared[chunk_idx[0]][2].end_id
            x_in, p_lens = left_pad_prompts(prompt_seqs, pad_id=eos_id)
            x_in = x_in.to(device)
            turn1_max = min(max_new, max(64, seq_len - max_len_chunk))
            has_tools = any(prepared[i][0].tool_env is not None for i in chunk_idx)
            min_kv = min(seq_len, max_len_chunk + turn1_max + (768 if has_tools else 0))
            res1 = model.generate_batch(
                x_in,
                max_new_tokens=turn1_max,
                num_return_sequences=group_size,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_id=eos_id,
                use_cudagraph=use_cudagraph,
                prompt_lens=p_lens,
                min_kv_len=min_kv,
            )

            # Build active multi-turn states per rollout
            states = []
            for k_pos, orig_idx in enumerate(chunk_idx):
                t, p_ids, base_sess = prepared[orig_idx]
                for r_i in range(group_size):
                    seq_out = res1["sequences"][k_pos * group_size + r_i]
                    ended = bool(res1["eos_reached"][k_pos * group_size + r_i])
                    tot_gen_tokens += len(seq_out)
                    tokens = list(p_ids) + list(seq_out)
                    gmask = [0] * len(p_ids) + [1] * len(seq_out)
                    states.append({
                        "orig": orig_idx,
                        "task": t,
                        "prompt_len": len(p_ids),
                        "tokens": tokens,
                        "gen_mask": gmask,
                        "last_gen": seq_out,
                        "ended": ended,
                        "calls": [],
                        "think_tokens": 0,
                        "ans": "",
                        "closed": False,
                        "done": False,
                        "sess": PromptSession(tok, seq_len, system=t.system, tools=t.tools),
                    })
                    states[-1]["sess"].prompt(t.prompt, turn1_max)

            # Iterative batched multi-turn tool continuation (unlimited unless max_tool_turns is set)
            turn_idx = 0
            while True:
                pending_idx = []
                pending_prompts = []
                for s_idx, st in enumerate(states):
                    if st["done"]:
                        continue
                    ans, closed, tlen, calls = split_rollout(tok, st["last_gen"], vocab=vocab)
                    st["think_tokens"] += tlen
                    st["calls"].extend(calls)
                    st["ans"] = ans
                    st["closed"] = closed
                    valid_calls = [c for c in calls if isinstance(c, dict) and "name" in c]
                    need_tool = (
                        (max_tool_turns is None or turn_idx + 1 < max_tool_turns)
                        and st["task"].tool_env is not None
                        and bool(valid_calls)
                        and len(st["tokens"]) + 128 < seq_len
                        and sum(st["gen_mask"]) < max_new - 32
                    )
                    if not need_tool:
                        st["done"] = True
                        continue
                    st["sess"].commit(st["last_gen"])
                    tool_outs = [st["task"].tool_env(c["name"], c.get("arguments") or {}) for c in valid_calls]
                    rem_budget = min(max_new - sum(st["gen_mask"]), seq_len - len(st["tokens"]) - 256)
                    ids2, overflow = st["sess"].tool_prompt(tool_outs, max(64, rem_budget))
                    if overflow or len(ids2) >= seq_len - 32:
                        st["done"] = True
                        continue
                    tool_delta = ids2[len(st["tokens"]):]
                    st["tokens"].extend(tool_delta)
                    st["gen_mask"].extend([0] * len(tool_delta))
                    pending_idx.append(s_idx)
                    pending_prompts.append(ids2)

                if not pending_idx:
                    break
                turn_idx += 1

                # Run Turn 2+ continuations in batches sized cleanly to fit VRAM
                sub_pos = 0
                while sub_pos < len(pending_idx):
                    sub_ids = []
                    sub_prompts = []
                    sub_max = 0
                    sub_rem_est = max(64, max_new - sum(states[pending_idx[sub_pos]]["gen_mask"]))
                    sub_cap = _max_concurrent_seqs(
                        model, len(pending_prompts[sub_pos]), sub_rem_est, seq_len, max_seqs_total, use_amp,
                        tool_headroom=0,
                    )
                    while sub_pos < len(pending_idx) and len(sub_ids) < sub_cap:
                        p_seq = pending_prompts[sub_pos]
                        st_cand = states[pending_idx[sub_pos]]
                        cand_max = max(sub_max, len(p_seq))
                        cand_rem = max(sub_rem_est, max_new - sum(st_cand["gen_mask"]))
                        allowed = _max_concurrent_seqs(
                            model, cand_max, cand_rem, seq_len, max_seqs_total, use_amp,
                            tool_headroom=0,
                        )
                        if sub_ids and len(sub_ids) + 1 > allowed:
                            break
                        sub_max = cand_max
                        sub_rem_est = cand_rem
                        sub_ids.append(pending_idx[sub_pos])
                        sub_prompts.append(p_seq)
                        sub_pos += 1
                    sub_rem = min(
                        max(max_new - sum(states[i]["gen_mask"]) for i in sub_ids),
                        seq_len - sub_max,
                    )
                    if sub_rem <= 0:
                        continue
                    tx, tl = left_pad_prompts(sub_prompts, pad_id=eos_id)
                    tx = tx.to(device)
                    res_n = model.generate_batch(
                        tx,
                        max_new_tokens=sub_rem,
                        num_return_sequences=1,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        eos_id=eos_id,
                        use_cudagraph=use_cudagraph,
                        prompt_lens=tl,
                    )
                    for j, st_i in enumerate(sub_ids):
                        g_next = res_n["sequences"][j]
                        tot_gen_tokens += len(g_next)
                        st = states[st_i]
                        st["last_gen"] = g_next
                        st["tokens"].extend(g_next)
                        st["gen_mask"].extend([1] * len(g_next))
                        st["ended"] = bool(res_n["eos_reached"][j])

            # Verify & score all rollouts in chunk
            for st in states:
                ok, note = st["task"].verify(st["ans"], st["calls"], st["closed"])
                gen_len = sum(st["gen_mask"])
                n_tool_calls = sum(1 for c in st["calls"] if isinstance(c, dict) and "name" in c)
                reward = (
                    max(0.0, 1.0 - len_penalty * gen_len - tool_penalty * n_tool_calls)
                    if ok else 0.0
                )
                groups[st["orig"]].append(RolloutTrace(
                    task_id=st["task"].task_id,
                    family=st["task"].family,
                    tokens=st["tokens"],
                    gen_mask=st["gen_mask"],
                    correct=bool(ok),
                    closed_think=bool(st["closed"]),
                    ended=bool(st["ended"]),
                    gen_tokens=gen_len,
                    think_tokens=st["think_tokens"],
                    reward=reward,
                    note=note,
                    tool_calls=[c.get("name", "raw") for c in st["calls"] if isinstance(c, dict)],
                ))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return groups, tot_gen_tokens, time.perf_counter() - t0


def compute_dr_grpo_advantages(group: List[RolloutTrace]) -> Optional[List[float]]:
    """Center rewards without std division (Dr. GRPO). Returns None if zero variance (DAPO)."""
    if not group:
        return None
    n_ok = sum(1 for r in group if r.correct)
    if n_ok == 0 or n_ok == len(group):
        return None
    mean_r = sum(r.reward for r in group) / len(group)
    advs = [r.reward - mean_r for r in group]
    if max(abs(a) for a in advs) < 1e-9:
        return None
    return advs


def dr_grpo_step(
    model,
    opt,
    kept_groups: List[Tuple[List[RolloutTrace], List[float]]],
    lr: float,
    grad_clip: float,
    amp: bool,
    loss_norm: str = "dapo",
    norm_const: int = 1024,
    offload_opt: bool = False,
) -> Dict[str, float]:
    """Perform one on-policy Dr. GRPO optimizer update over kept DAPO groups."""
    device = next(model.parameters()).device
    for g in opt.param_groups:
        g["lr"] = lr

    flat: List[Tuple[RolloutTrace, float]] = [
        (r, a) for grp, advs in kept_groups for r, a in zip(grp, advs) if r.gen_tokens > 0
    ]
    if not flat:
        return {"loss": 0.0, "grad_norm": 0.0, "train_tokens": 0}

    if loss_norm == "dapo":
        denom = float(max(1, sum(r.gen_tokens for r, _ in flat)))
    else:
        denom = float(max(1, len(flat) * norm_const))

    model.train()
    opt.zero_grad(set_to_none=True)
    total_pg_loss = 0.0
    train_tokens = 0

    for r, adv in flat:
        if len(r.tokens) < 2 or abs(adv) < 1e-12:
            continue
        ids = torch.tensor(r.tokens, dtype=torch.long, device=device).unsqueeze(0)
        gmask = torch.tensor(r.gen_mask[1:], dtype=torch.bool, device=device)
        if not bool(gmask.any().item()):
            continue
        train_tokens += int(gmask.sum().item())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(ids)
        sel_logits = logits[0, :-1][gmask].float()
        sel_targets = ids[0, 1:][gmask]
        nll = F.cross_entropy(sel_logits, sel_targets, reduction="sum")
        scaled_loss = (adv / denom) * nll
        scaled_loss.backward()
        total_pg_loss += float(scaled_loss.detach().item())

    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    gnorm_f = float(gnorm)
    if math.isfinite(gnorm_f):
        if offload_opt and device.type == "cuda":
            _opt_state_to(opt, device)
        opt.step()
    else:
        print(f"[rl] warning: non-finite grad_norm ({gnorm_f}), skipping optimizer step", flush=True)
    opt.zero_grad(set_to_none=True)
    if offload_opt and device.type == "cuda":
        _opt_state_to(opt, torch.device("cpu"))
        torch.cuda.empty_cache()
    return {
        "loss": total_pg_loss,
        "grad_norm": gnorm_f,
        "train_tokens": train_tokens,
    }


def _summarize_eval_rollouts(all_rolls: List[RolloutTrace], tot_tok: int, dt: float) -> Dict[str, Any]:
    by_fam: Dict[str, List[RolloutTrace]] = {}
    for r in all_rolls:
        by_fam.setdefault(r.family, []).append(r)

    def _stats(rs: List[RolloutTrace]) -> Dict[str, Any]:
        if not rs:
            return {"n": 0, "pass": 0.0, "closed": 0.0, "ended": 0.0, "med_len": 0}
        return {
            "n": len(rs),
            "pass": sum(1 for x in rs if x.correct) / len(rs),
            "closed": sum(1 for x in rs if x.closed_think) / len(rs),
            "ended": sum(1 for x in rs if x.ended) / len(rs),
            "med_len": int(statistics.median([x.gen_tokens for x in rs])),
        }

    return {
        "overall": _stats(all_rolls),
        "by_family": {k: _stats(v) for k, v in sorted(by_fam.items())},
        "tokens": tot_tok,
        "sec": round(dt, 2),
        "tok_s": round(tot_tok / max(dt, 1e-6), 1),
    }


@torch.no_grad()
def eval_rlvr_suite(
    model,
    tok,
    suite: List[RLTask],
    seq_len: int,
    max_new: int,
    group_size: int = 4,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    prompts_per_call: int = 2,
    use_cudagraph: bool = True,
    amp: bool = True,
    engine: Optional[ContinuousBatchEngine] = None,
) -> Dict[str, Any]:
    """Evaluate held-out RLVR accuracy, closure rates, and lengths by family."""
    if engine is not None:
        e_rolls, tot_tok, dt = engine.eval_tasks(suite, group_size=group_size, max_new=max_new)
        all_rolls = [_engine_rollout_to_trace(r) for r in e_rolls]
        return _summarize_eval_rollouts(all_rolls, tot_tok, dt)
    groups, tot_tok, dt = sample_prompt_groups(
        model, tok, suite, seq_len=seq_len, max_new=max_new,
        group_size=group_size, temperature=temperature, top_k=top_k, top_p=top_p,
        len_penalty=0.0, prompts_per_call=prompts_per_call, use_cudagraph=use_cudagraph,
        amp=amp,
    )
    all_rolls = [r for grp in groups for r in grp]
    return _summarize_eval_rollouts(all_rolls, tot_tok, dt)


def fit_rl(
    cfg: SubstrateConfig,
    tok,
    pool: NonAgenticTaskPool,
    run_dir: str,
    steps: int,
    init_from: str,
    prompts_per_step: int = 16,
    group_size: int = 8,
    max_new: int = 8192,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    len_penalty: float = 2e-5,
    tool_penalty: float = 4e-3,
    loss_norm: str = "dapo",
    prompts_per_call: int = 2,
    max_dapo_attempts_mult: int = 4,
    eval_every: int = 20,
    save_every: int = 20,
    log_every: int = 1,
    eval_n_per_family: int = 6,
    eval_group_size: int = 4,
    use_cudagraph: bool = True,
    use_continuous: bool = True,
    engine_slots: Optional[int] = None,
    sync_every: int = 8,
    loop_threshold: int = 128,
    offload_opt: bool = True,
    max_stale_steps: int = 2,
):
    """Run Dr. GRPO RLVR training loop starting fresh AdamW from `init_from` (or auto-resume)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.95)
    amp = (device.type == "cuda") and bool(cfg.train.bf16)
    do_offload = bool(offload_opt and device.type == "cuda")

    model = build_model(cfg.model).to(device)
    if cfg.train.grad_ckpt:
        model.grad_ckpt = True
        model.grad_ckpt_layers = cfg.train.grad_ckpt_layers

    opt = torch.optim.AdamW(
        param_groups(model, cfg.train.weight_decay),
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        eps=cfg.train.adam_eps,
        fused=(cfg.train.fused_adam and device.type == "cuda"),
    )

    cfg_hash = config_stable_hash(cfg)
    last = latest_ckpt(run_dir, cfg.name)
    start_step = 0
    if last:
        pl = load_ckpt(last, model, opt)
        if pl.get("cfg_hash") != cfg_hash:
            raise SystemExit(f"[rl] config mismatch with checkpoint {last}; start --new run")
        start_step = int(pl["step"])
        if pl.get("pool_state"):
            pool.load_state_dict(pl["pool_state"])
            print(f"[rl] restored task pool state (history={len(pool.prompt_history)})")
        print(f"[rl] resumed from {last} at step {start_step}")
    else:
        if not os.path.isfile(init_from):
            raise SystemExit(f"[rl] --init-from checkpoint not found: {init_from}")
        pl = torch.load(init_from, map_location="cpu", weights_only=False)
        sd = pl["model"]
        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k[len("_orig_mod."):]: v for k, v in sd.items()}
        unwrap(model).load_state_dict(sd, strict=True)
        print(f"[rl] initialized weights from {init_from} (source step {pl.get('step', '?')}) with fresh optimizer")

    # Free ~5.26 GiB of Adam moments from GPU immediately before allocating rollout KV cache
    if do_offload:
        _opt_state_to(opt, torch.device("cpu"))
        torch.cuda.empty_cache()

    heldout = build_heldout(
        list(cfg.data.heldout_glob), tok, cfg.data.heldout_seq_len or cfg.model.seq_len,
        cfg.data.text_key, cfg.data.heldout_windows,
    )
    eval_suite = pool.build_eval_suite(n_per_family=eval_n_per_family)

    engine: Optional[ContinuousBatchEngine] = None
    # Give >= 2048 tokens above max_new (so 8192 -> 10240, leaving 1536 prompt tokens instead of 512)
    engine_max_len = min(cfg.model.seq_len, ((max_new + 2048 + 1023) // 1024) * 1024)
    if use_continuous and device.type == "cuda":
        n_slots = int(engine_slots) if engine_slots else _auto_engine_slots(
            model, engine_max_len, do_offload, amp=True,
        )
        engine = ContinuousBatchEngine(
            train_model=model,
            tok=tok,
            num_slots=n_slots,
            max_len=engine_max_len,
            sync_every=sync_every,
            loop_threshold=loop_threshold,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        if not use_cudagraph:
            engine.use_graph = False

    writer = None
    if cfg.train.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            logdir = os.path.join(cfg.train.tb_dir, cfg.name)
            os.makedirs(logdir, exist_ok=True)
            writer = SummaryWriter(logdir)
            writer.add_text("rl_config", "```json\n" + json.dumps(dataclasses.asdict(cfg), indent=2, default=str) + "\n```")
        except ImportError:
            pass

    os.makedirs(run_dir, exist_ok=True)
    jsonl_log = os.path.join(run_dir, "rl_log.jsonl")
    np_count = count_params(model)["total"]
    eng_info = (
        f"engine=cont({engine.num_slots}x{engine.max_len} sync={sync_every} loop={loop_threshold} "
        f"offload={do_offload} stale={max_stale_steps})"
        if engine is not None else "engine=batch_fallback"
    )
    print(f"[rl] {cfg.name}: {np_count/1e6:.1f}M params | seq={cfg.model.seq_len} max_new={max_new} | "
          f"G={group_size} prompts/step={prompts_per_step} | lr={cfg.train.lr:.2e} norm={loss_norm} | "
          f"len_pen={len_penalty:.1e} tool_pen={tool_penalty:.1e} | "
          f"dyn={pool.dynamic_balance} sym_taper(low={pool.dyn_f_low},p0={pool.dyn_p0},k={pool.dyn_k},hi={pool.dyn_f_hi},gap={pool.dyn_max_gap}) | {eng_info}", flush=True)

    guard = InterruptGuard(quiet=False)
    guard.install()

    def _ckpt_extra() -> Dict[str, Any]:
        return {
            "cfg_hash": cfg_hash,
            "rl_mix": pool.weights,
            "pool_state": pool.state_dict(),
        }

    try:
        # Baseline check before step 0
        if start_step == 0:
            h_loss, h_ppl = eval_heldout(model, heldout, device, amp)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            ev = eval_rlvr_suite(
                model, tok, eval_suite, seq_len=cfg.model.seq_len, max_new=max_new,
                group_size=eval_group_size, temperature=temperature, top_k=top_k, top_p=top_p,
                prompts_per_call=prompts_per_call, use_cudagraph=use_cudagraph, amp=amp,
                engine=engine,
            )
            if engine is None:
                model.clear_decode_cache()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[rl] baseline | heldout_loss={h_loss if h_loss is not None else 'n/a'} | "
                  f"rlvr_pass={100*ev['overall']['pass']:.1f}% | closed={100*ev['overall']['closed']:.1f}% | "
                  f"eval={ev['sec']:.0f}s ({ev['tok_s']:.0f} tok/s) | "
                  + " ".join(f"{k}:{100*v['pass']:.0f}%" for k, v in ev["by_family"].items()),
                  flush=True)

        for step in range(start_step, steps):
            if guard.requested:
                p = save_ckpt(run_dir, cfg.name, step, model, opt, cfg, _ckpt_extra())
                print(f"[rl] paused cleanly at step {step}: {p}", flush=True)
                break

            pool.current_step = step
            lr = lr_at(step, steps, cfg.train)
            t_step = time.perf_counter()

            # 1. Rollout phase with DAPO dynamic sampling refill
            kept_groups: List[Tuple[List[RolloutTrace], List[float]]] = []
            attempted = 0
            zero_groups = 0
            all_groups = 0
            loop_aborts = 0
            roll_tok = 0
            roll_sec = 0.0
            tool_prefill_sec = 0.0
            carry_in_g = 0
            carry_out_g = 0
            carry_kept_u = 0
            carry_kept_o = 0
            stale_drop = 0
            max_attempts = prompts_per_step * max_dapo_attempts_mult
            all_traces: List[RolloutTrace] = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            if engine is not None:
                def _on_grp(n_kept, n_tried, n_zero, n_all, n_tok, dt_s):
                    print(
                        f"  [step {step + 1}] dapo {n_kept}/{prompts_per_step} "
                        f"(tried={n_tried}, 0:{n_zero}, all:{n_all}) | "
                        f"{n_tok:,} tok in {dt_s:.0f}s",
                        flush=True,
                    )

                kept_raw, all_raw, emeta = engine.collect_dapo_step(
                    pool=pool,
                    prompts_per_step=prompts_per_step,
                    group_size=group_size,
                    max_new=max_new,
                    len_penalty=len_penalty,
                    tool_penalty=tool_penalty,
                    max_attempts=max_attempts,
                    step_num=step,
                    max_stale_steps=max_stale_steps,
                    on_group_done=_on_grp,
                    fallback_fn=None,
                    stop_fn=lambda: guard.requested,
                )
                if guard.requested:
                    p = save_ckpt(run_dir, cfg.name, step, model, opt, cfg, _ckpt_extra())
                    print(f"[rl] paused cleanly mid-step before update at step {step}: {p}", flush=True)
                    break
                attempted = emeta["attempted_groups"]
                zero_groups = emeta["zero_groups"]
                all_groups = emeta["all_groups"]
                loop_aborts = emeta["loop_aborts"]
                roll_tok = emeta["roll_tok"]
                roll_sec = emeta["roll_sec"]
                tool_prefill_sec = emeta.get("tool_prefill_sec", 0.0)
                carry_in_g = emeta["carry_in_groups"]
                carry_out_g = emeta["carry_out_groups"]
                carry_kept_u = emeta["carry_kept_used"]
                carry_kept_o = emeta["carry_kept_out"]
                stale_drop = emeta["stale_dropped"]
                all_traces = [_engine_rollout_to_trace(r) for r in all_raw]
                for _task, grp_raw in kept_raw:
                    grp = [_engine_rollout_to_trace(r) for r in grp_raw]
                    advs = compute_dr_grpo_advantages(grp)
                    if advs is not None:
                        kept_groups.append((grp, advs))
            else:
                while len(kept_groups) < prompts_per_step and attempted < max_attempts:
                    if guard.requested:
                        break
                    need = prompts_per_step - len(kept_groups)
                    batch_n = min(need, prompts_per_call)
                    cands = [pool.sample_task() for _ in range(batch_n)]
                    attempted += len(cands)
                    groups, rtok, rdt = sample_prompt_groups(
                        model, tok, cands, seq_len=cfg.model.seq_len, max_new=max_new,
                        group_size=group_size, temperature=temperature, top_k=top_k, top_p=top_p,
                        len_penalty=len_penalty, tool_penalty=tool_penalty, prompts_per_call=prompts_per_call,
                        use_cudagraph=use_cudagraph, amp=amp,
                    )
                    roll_tok += rtok
                    roll_sec += rdt
                    for task, grp in zip(cands, groups):
                        all_traces.extend(grp)
                        n_ok = sum(1 for r in grp if r.correct)
                        pool.record_group(task, n_ok, len(grp), step)
                        advs = compute_dr_grpo_advantages(grp)
                        if advs is None:
                            if n_ok == 0:
                                zero_groups += 1
                            elif n_ok == len(grp):
                                all_groups += 1
                            continue
                        if len(kept_groups) < prompts_per_step:
                            kept_groups.append((grp, advs))
                    print(
                        f"  [step {step + 1}] dapo {len(kept_groups)}/{prompts_per_step} "
                        f"(tried={attempted}, 0:{zero_groups}, all:{all_groups}) | "
                        f"{roll_tok:,} tok in {roll_sec:.0f}s",
                        flush=True,
                    )
                if guard.requested:
                    p = save_ckpt(run_dir, cfg.name, step, model, opt, cfg, _ckpt_extra())
                    print(f"[rl] paused cleanly mid-step before update at step {step}: {p}", flush=True)
                    break
                # Swap VRAM cleanly: release rollout KV buffers before backward pass
                model.clear_decode_cache()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # 2. Free rollout KV cache so backward has full VRAM headroom (~20 GiB reclaimed)
            if engine is not None:
                engine.free_kv_cache()

            # 3. Dr. GRPO update phase (Adam stays on CPU during backward if offload_opt=True)
            t_upd = time.perf_counter()
            upd = dr_grpo_step(
                model, opt, kept_groups, lr=lr, grad_clip=cfg.train.grad_clip,
                amp=amp, loss_norm=loss_norm, offload_opt=do_offload,
            )
            if engine is not None:
                engine.refresh_weights(model)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            upd_sec = time.perf_counter() - t_upd
            step_sec = time.perf_counter() - t_step

            raw_pass = sum(1 for r in all_traces if r.correct) / max(1, len(all_traces))
            closed_rate = sum(1 for r in all_traces if r.closed_think) / max(1, len(all_traces))
            ended_rate = sum(1 for r in all_traces if r.ended) / max(1, len(all_traces))
            mean_len = sum(r.gen_tokens for r in all_traces) / max(1, len(all_traces))
            ok_lens = [r.gen_tokens for r in all_traces if r.correct]
            ok_med_len = int(statistics.median(ok_lens)) if ok_lens else 0
            ok_max_len = max(ok_lens) if ok_lens else 0
            ok_gt_4k = sum(1 for x in ok_lens if x > 4096)
            call_lens = [len(r.tool_calls) for r in all_traces]
            mean_calls = sum(call_lens) / max(1, len(call_lens))
            max_calls = max(call_lens) if call_lens else 0
            call_counts: Dict[str, int] = {}
            for r in all_traces:
                for cn in r.tool_calls:
                    call_counts[cn] = call_counts.get(cn, 0) + 1
            full_lens = [len(r.tokens) for r in all_traces]
            mean_full_len = sum(full_lens) / max(1, len(full_lens))
            max_full_len = max(full_lens) if full_lens else 0
            alloc_gb = torch.cuda.memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
            res_gb = torch.cuda.memory_reserved() / 1024**3 if device.type == "cuda" else 0.0
            peak_res_gb = torch.cuda.max_memory_reserved() / 1024**3 if device.type == "cuda" else 0.0
            dyn_sum = pool.dyn_summary()

            rec = {
                "step": step + 1,
                "lr": lr,
                "kept_groups": len(kept_groups),
                "attempted_groups": attempted,
                "zero_groups": zero_groups,
                "all_groups": all_groups,
                "loop_aborts": loop_aborts,
                "carry_in": carry_in_g,
                "carry_out": carry_out_g,
                "carry_kept_used": carry_kept_u,
                "carry_kept_out": carry_kept_o,
                "stale_dropped": stale_drop,
                "raw_pass": round(raw_pass, 4),
                "closed_rate": round(closed_rate, 4),
                "ended_rate": round(ended_rate, 4),
                "mean_gen_tok": round(mean_len, 1),
                "mean_full_len": round(mean_full_len, 1),
                "max_full_len": max_full_len,
                "mean_calls": round(mean_calls, 2),
                "max_calls": max_calls,
                "call_counts": call_counts,
                "tool_prefill_sec": round(tool_prefill_sec, 2),
                "alloc_gb": round(alloc_gb, 2),
                "res_gb": round(res_gb, 2),
                "peak_res_gb": round(peak_res_gb, 2),
                "ok_med_len": ok_med_len,
                "ok_max_len": ok_max_len,
                "ok_gt_4k": ok_gt_4k,
                "ok_n": len(ok_lens),
                "roll_tok": roll_tok,
                "roll_tok_s": round(roll_tok / max(roll_sec, 1e-6), 1),
                "roll_sec": round(roll_sec, 2),
                "upd_sec": round(upd_sec, 2),
                "pg_loss": round(upd["loss"], 6),
                "grad_norm": round(upd["grad_norm"], 4),
                "step_sec": round(step_sec, 2),
                "dyn": dyn_sum,
            }
            with open(jsonl_log, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(rec) + "\n")

            # Write a compact rolling snapshot of live rollouts for inspection in VS Code
            try:
                trace_md = os.path.join(run_dir, "latest_traces.md")
                picks: List[RolloutTrace] = []
                seen_obj = set()
                def _add(tr):
                    if tr is not None and id(tr) not in seen_obj:
                        seen_obj.add(id(tr))
                        picks.append(tr)
                for tr in sorted(all_traces, key=lambda x: (-len(x.tool_calls), -len(x.tokens)))[:2]:
                    _add(tr)
                for tr in sorted(all_traces, key=lambda x: -len(x.tokens))[:1]:
                    _add(tr)
                _add(next((x for x in all_traces if x.loop_aborted), None))
                _add(next((x for x in all_traces if x.correct), None))
                _add(next((x for x in all_traces if not x.correct and not x.loop_aborted), None))
                tmp_md = trace_md + ".tmp"
                with open(tmp_md, "w", encoding="utf-8") as mf:
                    mf.write(
                        f"# {cfg.name} step {step + 1}/{steps} traces\n"
                        f"pass={100*raw_pass:.1f}% loops={loop_aborts} "
                        f"calls={mean_calls:.2f}/{max_calls} {call_counts} "
                        f"full={mean_full_len:.0f}/{max_full_len} "
                        f"mem={alloc_gb:.2f}/{peak_res_gb:.2f}GiB\n\n"
                    )
                    for ti, tr in enumerate(picks, 1):
                        gtxt = tok.decode([t for t, g in zip(tr.tokens, tr.gen_mask) if g == 1])
                        if len(gtxt) > 2200:
                            gtxt = gtxt[:800] + "\n...[TRUNC]...\n" + gtxt[-1200:]
                        mf.write(
                            f"## #{ti} `{tr.task_id}` ({tr.family}) ok={tr.correct} note=`{tr.note}` "
                            f"calls={len(tr.tool_calls)} gen={tr.gen_tokens} full={len(tr.tokens)} "
                            f"loop={tr.loop_aborted}\n\n```\n{gtxt}\n```\n\n"
                        )
                os.replace(tmp_md, trace_md)
            except Exception:
                pass

            if (step + 1) % log_every == 0:
                carry_str = f" carry={carry_in_g}->{carry_out_g}" + (f"(stale:{stale_drop})" if stale_drop else "")
                print(
                    f"step {step + 1:4d}/{steps} | pass={100*raw_pass:4.1f}% "
                    f"dapo={len(kept_groups)}/{attempted} (0:{zero_groups} all:{all_groups} loop:{loop_aborts}){carry_str} | "
                    f"closed={100*closed_rate:4.0f}% len={mean_len:5.0f} "
                    f"ok_len={ok_med_len}/{ok_max_len}(>4k:{ok_gt_4k}/{len(ok_lens)}) | "
                    f"calls={mean_calls:.1f}/{max_calls} mem={alloc_gb:.1f}/{peak_res_gb:.1f}G | "
                    f"loss={upd['loss']:+.4f} gnorm={upd['grad_norm']:.3f} | "
                    f"{rec['roll_tok_s']:.0f} tok/s | roll={roll_sec:.1f}s(tp={tool_prefill_sec:.1f}s) upd={upd_sec:.1f}s",
                    flush=True,
                )

            if writer is not None:
                writer.add_scalar("rl/raw_pass", raw_pass, step + 1)
                writer.add_scalar("rl/closed_rate", closed_rate, step + 1)
                writer.add_scalar("rl/ended_rate", ended_rate, step + 1)
                writer.add_scalar("rl/mean_gen_tok", mean_len, step + 1)
                writer.add_scalar("rl/ok_med_len", ok_med_len, step + 1)
                writer.add_scalar("rl/loop_aborts", loop_aborts, step + 1)
                writer.add_scalar("rl/kept_frac", len(kept_groups) / max(1, attempted), step + 1)
                writer.add_scalar("rl/pg_loss", upd["loss"], step + 1)
                writer.add_scalar("rl/grad_norm", upd["grad_norm"], step + 1)
                writer.add_scalar("rl/roll_tok_s", rec["roll_tok_s"], step + 1)

            if (step + 1) % eval_every == 0 or step + 1 == steps:
                h_loss, h_ppl = eval_heldout(model, heldout, device, amp)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                ev = eval_rlvr_suite(
                    model, tok, eval_suite, seq_len=cfg.model.seq_len, max_new=max_new,
                    group_size=eval_group_size, temperature=temperature, top_k=top_k, top_p=top_p,
                    prompts_per_call=prompts_per_call, use_cudagraph=use_cudagraph, amp=amp,
                    engine=engine,
                )
                if engine is None:
                    model.clear_decode_cache()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                fam_str = " ".join(f"{k}:{100*v['pass']:.0f}%" for k, v in ev["by_family"].items())
                print(f"  [eval step {step + 1}] heldout={h_loss:.3f} (ppl {h_ppl:.1f}) | "
                      f"rlvr={100*ev['overall']['pass']:.1f}% ({ev['sec']:.0f}s) | {fam_str}", flush=True)
                if writer is not None:
                    if h_loss is not None:
                        writer.add_scalar("eval/heldout_loss", h_loss, step + 1)
                        writer.add_scalar("eval/heldout_ppl", h_ppl, step + 1)
                    writer.add_scalar("eval/rlvr_pass", ev["overall"]["pass"], step + 1)
                    for k, v in ev["by_family"].items():
                        writer.add_scalar(f"eval/rlvr_{k}", v["pass"], step + 1)
                    writer.flush()

            if (step + 1) % save_every == 0 or step + 1 == steps:
                p = save_ckpt(run_dir, cfg.name, step + 1, model, opt, cfg, _ckpt_extra())
                print(f"  saved {p}", flush=True)
    finally:
        if engine is not None:
            engine.close()
        guard.restore()
        if writer is not None:
            writer.close()
    return model
