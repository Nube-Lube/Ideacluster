"""SubstrateLM: GQA + RoPE/noPE + RMSNorm + SwiGLU, pre-norm, packed-sequence training.

Packing convention (GPT-2 style): documents are concatenated with EOS into
fixed windows; attention may cross document boundaries. Simple, fast, works
fine at this scale. (Block-diagonal varlen attention is a later optimization.)

Loss convention: model returns next-token logits: logits[t] predicts ids[t+1].
Trainer computes CE(model(ids[:, :-1]), ids[:, 1:]).
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .ffns import build_ffn


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * inv).type_as(x) * self.weight


def rope_cos_sin(total_len: int, head_dim: int, theta: float, device, dtype,
                 style: str = "interleaved"):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(total_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                 # [L, hd/2]
    if style == "half":
        # HuggingFace/Qwen layout: cos[c] == cos[c + hd/2], i.e. frequency c
        # rotates the pair (c, c + hd/2) -- see _rotate_half_hf.
        cos = torch.cat([freqs.cos()] * 2, dim=-1)   # [L, hd]
        sin = torch.cat([freqs.sin()] * 2, dim=-1)
    else:
        # "interleaved": frequency c rotates the adjacent pair (2c, 2c+1).
        cos = freqs.cos().repeat_interleave(2, dim=-1)   # [L, hd]
        sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos.to(dtype), sin.to(dtype)


def _rotate_half(x):
    """Interleaved pairs: (x0,x1), (x2,x3), ..."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _rotate_half_hf(x):
    """HuggingFace halves: (x[c], x[c + hd/2]) -- what Qwen3/Llama weights
    were trained with. Same math as _rotate_half under a permutation of the
    head-dim axes, so the two are NOT interchangeable for a given checkpoint
    (scripts/convert_qwen.py reorders q/k rows to convert between them)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat((-x2, x1), dim=-1)


_ROTATORS = {"interleaved": _rotate_half, "half": _rotate_half_hf}


def rope_for_positions(pos, head_dim: int, theta: float, dtype,
                       style: str = "interleaved"):
    """cos/sin for explicit per-token positions pos [B, L] -> [B, 1, L, hd]
    (broadcasts over heads). Used with document masking, where positions
    restart at 0 for every document in a packed window."""
    # positions restart inside a window, so they are always < its length; a
    # static table size keeps torch.compile free of data-dependent shapes
    cos, sin = rope_cos_sin(pos.shape[-1], head_dim, theta, pos.device, dtype, style)
    return cos[pos].unsqueeze(1), sin[pos].unsqueeze(1)


def doc_attention_mask(seg, dense: bool = None):
    """Causal attention restricted to equal segment ids. seg: [B, L] long.

    Returns a FlexAttention BlockMask on CUDA (O(L) memory, skips whole
    blocks of cross-document attention) or a dense bool mask [B, 1, L, L] for
    plain SDPA (CPU / tests). Build it ONCE per batch and pass it to the model;
    every layer shares it.
    """
    if dense is None:
        dense = seg.device.type != "cuda"
    if dense:
        L = seg.shape[1]
        causal = torch.ones(L, L, dtype=torch.bool, device=seg.device).tril()
        return ((seg[:, :, None] == seg[:, None, :]) & causal).unsqueeze(1)
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(b, h, q_idx, kv_idx):
        return (seg[b, q_idx] == seg[b, kv_idx]) & (q_idx >= kv_idx)

    B, L = seg.shape
    # compiled on CUDA: never materializes the L x L mask (1G entries at 32k)
    return create_block_mask(mask_mod, B, None, L, L, device=seg.device,
                             _compile=seg.device.type == "cuda")


_FLEX = None


def _flex_attention(q, k, v, block_mask, enable_gqa):
    """flex_attention compiled once per process (eager flex is a slow
    reference implementation)."""
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX = (torch.compile(flex_attention, dynamic=False)
                 if q.device.type == "cuda" else flex_attention)
    return _FLEX(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)


def apply_rope(q, k, cos, sin, style: str = "interleaved"):
    rot = _ROTATORS[style]
    q2 = q.float() * cos + rot(q.float()) * sin
    k2 = k.float() * cos + rot(k.float()) * sin
    return q2.type_as(q), k2.type_as(k)


def _sdpa_supports_gqa() -> bool:
    """Whether this torch build's SDPA accepts enable_gqa (2.5+). Probed once
    at import on tiny CPU tensors. On its own this is not enough: the kernel
    that ends up running must also implement GQA (see set_attn_backend)."""
    try:
        q = torch.zeros(2, 2, 1, 4)
        F.scaled_dot_product_attention(q, q[:, :1], q[:, :1], enable_gqa=True)
        return True
    except TypeError:
        return False


_HAS_GQA = _sdpa_supports_gqa()


def _backend_ids() -> dict:
    from torch.nn.attention import SDPBackend
    return {"cudnn": int(SDPBackend.CUDNN_ATTENTION),
            "flash": int(SDPBackend.FLASH_ATTENTION),
            "efficient": int(SDPBackend.EFFICIENT_ATTENTION),
            "math": int(SDPBackend.MATH)}


def set_attn_backend(name: str):
    """Order SDPA's backends by preference; returns the order that took,
    or None if this torch build refuses the hook (dispatch left untouched).

    Why cuDNN-first is the default: SDPA's stock order is
    [flash, efficient, math, cudnn]. sm120 (RTX 50xx) has no flash kernel, so
    the cutlass "efficient" kernel wins - and it cannot do GQA without
    materializing n_rep copies of K/V. Asking it for native GQA silently drops
    to the reference "math" kernel: ~5x slower and ~16x the attention memory.
    cuDNN's Blackwell kernel does native GQA and is measurably faster:
      5090, bs4, per layer fwd+bwd:  2048  11.1 -> 9.8 ms
                                     4096  28.4 -> 23.0 ms
    i.e. ~12% (2048) and ~19% (4096) less wall time per training step.

    Which backend actually wins is a property of the torch build, and the
    Windows and Linux builds do not ship the same kernel set - so the choice
    is model.attn_backend ("cudnn_first" | "flash_first" | "efficient_first"
    | "default") rather than a hard-coded order. Set it by measuring tok/s on
    your own machine; the trainer prints which one it got.

    torch._C._set_sdp_priority_order is a private hook. Every failure path
    returns None and leaves dispatch exactly as it was.
    """
    if not torch.cuda.is_available():
        return None
    try:
        ids = _backend_ids()
        head = {"cudnn_first": "cudnn", "flash_first": "flash",
                "efficient_first": "efficient"}.get(name)
        if head is None:
            return None                      # "default": touch nothing
        rest = [k for k in ("flash", "efficient", "cudnn", "math") if k != head]
        torch._C._set_sdp_priority_order([ids[head]] + [ids[k] for k in rest])
        order = [int(x) for x in torch._C._get_sdp_priority_order()]
        return order if order and order[0] == ids[head] else None
    except Exception:
        return None


class Attention(nn.Module):
    """GQA attention with optional append-style KV cache."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 rope_theta: float, use_rope: bool = True,
                 native_gqa: bool = False, head_dim: int = None,
                 rope_style: str = "interleaved", qk_norm: bool = False):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        # head_dim is NOT always d_model / n_heads: Qwen3-0.6B is d_model 1024
        # with 16 heads and head_dim 128 (q_proj -> 2048). Default keeps the
        # original square-shape behaviour for every existing config.
        self.head_dim = int(head_dim) if head_dim else d_model // n_heads
        self.rope_style = rope_style
        self.n_rep = n_heads // n_kv_heads
        self.rope_theta = rope_theta
        self.use_rope = use_rope
        # Native GQA only pays off when the selected kernel implements it.
        # With cutlass "efficient" SDPA falls back to the math kernel instead
        # (~5x slower), so build_model() decides and passes it in.
        self.native_gqa = native_gqa and self.n_rep > 1
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        nn.init.zeros_(self.wo.weight)  # residual-stream writer starts at zero
        # Qwen3 normalizes each head's q and k (per-head RMSNorm over head_dim,
        # weight of size head_dim) before RoPE. Off by default: every existing
        # config trains without it, and the parameter names must not appear in
        # a checkpoint that never had them.
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def _split(self, x, n_heads):
        B, L, _ = x.shape
        return x.view(B, L, n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, pos_offset: int = 0, kv_cache: Optional[list] = None,
                pos=None, attn_mask=None):
        q = self._split(self.wq(x), self.n_heads)
        k = self._split(self.wk(x), self.n_kv_heads)
        v = self._split(self.wv(x), self.n_kv_heads)

        if self.q_norm is not None:      # Qwen3 QK-norm, before RoPE
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_rope and pos is not None:
            cos, sin = rope_for_positions(pos, self.head_dim, self.rope_theta,
                                          q.dtype, self.rope_style)
            q, k = apply_rope(q, k, cos, sin, self.rope_style)
        elif self.use_rope:
            cos, sin = rope_cos_sin(pos_offset + x.shape[1], self.head_dim,
                                    self.rope_theta, x.device, q.dtype,
                                    self.rope_style)
            cos = cos[pos_offset:pos_offset + x.shape[1]]
            sin = sin[pos_offset:pos_offset + x.shape[1]]
            q, k = apply_rope(q, k, cos, sin, self.rope_style)

        if attn_mask is not None:
            # document-masked training (no KV cache on this path)
            if isinstance(attn_mask, torch.Tensor):
                if self.n_rep > 1:
                    k = k.repeat_interleave(self.n_rep, dim=1)
                    v = v.repeat_interleave(self.n_rep, dim=1)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            else:
                y = _flex_attention(q, k, v, attn_mask, self.n_rep > 1)
            y = y.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
            return self.wo(y)

        if kv_cache is not None:
            if len(kv_cache) == 2:  # [k_hist, v_hist]
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache.clear()
            kv_cache.extend([k, v])

        if self.n_rep > 1 and not self.native_gqa:
            # No GQA-capable kernel: expand K/V by hand (the pre-existing path).
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        causal = (pos_offset == 0 and x.shape[1] > 1)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, enable_gqa=self.native_gqa)
        y = y.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.wo(y)


class Block(nn.Module):
    """x + attn(norm x); then x + ffn(norm x, stream=x) — the second half is the
    pluggable part (dense now, idea cluster later)."""

    def __init__(self, m: ModelConfig, layer_idx: int = 0,
                 native_gqa: bool = False):
        super().__init__()
        # Hybrid positional encoding: with nope_every=4, layers 3, 7, 11, ...
        # (0-indexed) skip RoPE -> 3 RoPE layers for every 1 noPE layer.
        self.use_rope = not (m.nope_every and (layer_idx + 1) % m.nope_every == 0)
        self.attn_norm = RMSNorm(m.d_model)
        self.attn = Attention(m.d_model, m.n_heads, m.n_kv_heads, m.rope_theta,
                              use_rope=self.use_rope, native_gqa=native_gqa,
                              head_dim=m.head_dim, rope_style=m.rope_style,
                              qk_norm=m.qk_norm)
        self.ffn_norm = RMSNorm(m.d_model)
        self.ffn = build_ffn(m.ffn, m.d_model, m.seq_len, m.ffn_kwargs)

    def forward(self, h, pos_offset=0, kv_cache=None, return_stats=False,
                pos=None, attn_mask=None):
        h = h + self.attn(self.attn_norm(h), pos_offset, kv_cache,
                          pos=pos, attn_mask=attn_mask)
        if return_stats:
            delta, stats = self.ffn(self.ffn_norm(h), h, return_stats=True)
            return h + delta, stats
        return h + self.ffn(self.ffn_norm(h), h, return_stats=False)


class SubstrateLM(nn.Module):
    def __init__(self, m: ModelConfig, native_gqa: bool = False):
        super().__init__()
        self.m = m
        self.tok_emb = nn.Embedding(m.vocab_size, m.d_model)
        self.blocks = nn.ModuleList([Block(m, i, native_gqa=native_gqa)
                                     for i in range(m.n_layers)])
        self.final_norm = RMSNorm(m.d_model)
        self.lm_head = nn.Linear(m.d_model, m.vocab_size, bias=False)
        if m.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.grad_ckpt = False
        self.grad_ckpt_layers = 0      # 0 = checkpoint every block
        self._init_weights()

    def _init_weights(self):
        self.apply(lambda mod: setattr(mod, "_done", True))  # no-op guard
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=0.02)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, std=0.02)
        # zero the residual-stream writers (stability; identity at t=0)
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.wo.weight)
            if hasattr(blk.ffn, "w_down"):
                nn.init.zeros_(blk.ffn.w_down.weight)
        if self.m.tie_embeddings:  # re-tie after loop above (same tensor by ref)
            self.lm_head.weight = self.tok_emb.weight

    def _ckpt(self, i: int) -> bool:
        n = self.grad_ckpt_layers
        return self.grad_ckpt and self.training and (n <= 0 or i < n)

    def forward(self, ids, pos_offset=0, kv_caches=None, pos=None, attn_mask=None):
        """pos [B, L] / attn_mask (see doc_attention_mask): document-masked
        training. Both None = the original packed-causal path, unchanged."""
        h = self.tok_emb(ids)
        if pos is None and attn_mask is None:
            for i, blk in enumerate(self.blocks):
                cache = kv_caches[i] if kv_caches is not None else None
                if self._ckpt(i):
                    h = checkpoint(blk, h, pos_offset, cache, use_reentrant=False)
                else:
                    h = blk(h, pos_offset, cache)
            return self.lm_head(self.final_norm(h))
        assert kv_caches is None, "document masking is a training path (no KV cache)"
        for i, blk in enumerate(self.blocks):
            if self._ckpt(i):
                h = checkpoint(blk, h, 0, None, False, pos, attn_mask,
                               use_reentrant=False)
            else:
                h = blk(h, 0, None, False, pos, attn_mask)
        return self.lm_head(self.final_norm(h))

    def forward_with_stats(self, ids, pos_offset=0):
        """Forward that gathers per-block FFN aux stats (idea cluster will use this)."""
        h = self.tok_emb(ids)
        all_stats = []
        for blk in self.blocks:
            h, stats = blk(h, pos_offset, None, return_stats=True)
            all_stats.append(stats)
        return self.lm_head(self.final_norm(h)), all_stats

    @torch.no_grad()
    def generate(self, ids, max_new_tokens: int, temperature=0.8, top_k=0,
                 top_p=0.0, eos_id: Optional[int] = None,
                 repetition_penalty: float = 1.0, guard=None):
        """Sampling with per-layer KV cache. ids: [1, L] on model device.

        repetition_penalty > 1 discourages every token already present in the
        prompt or the generated text (CTRL / HF style: positive logits are
        divided by it, negative ones multiplied). 1.0 = off.

        guard: optional loopguard.LoopGuard (DRY penalty, think limit)."""
        kv = [[] for _ in self.blocks]
        logits = self.forward(ids, pos_offset=0, kv_caches=kv)
        L0 = ids.shape[1]
        seen = None
        if repetition_penalty and repetition_penalty != 1.0:
            seen = torch.zeros(logits.size(-1), dtype=torch.bool, device=logits.device)
            seen[ids.view(-1)] = True
        if guard is not None:
            guard.start(ids.view(-1).tolist())
        out = []
        for step in range(max_new_tokens):
            row = logits[:, -1]
            if seen is not None:
                row = apply_repetition_penalty(row, seen, repetition_penalty)
            forced = None
            if guard is not None:
                forced = guard.forced()
                row = guard.adjust(row)
            if forced is None:
                nxt = sample_token(row, temperature, top_k, top_p)
            else:
                nxt = torch.full((1, 1), forced, dtype=torch.long, device=row.device)
            out.append(nxt)
            if seen is not None:
                seen[nxt.view(-1)] = True
            if guard is not None or eos_id is not None:
                tid = nxt.item()
                if guard is not None:
                    guard.push(tid)
                if eos_id is not None and tid == eos_id:
                    break
            logits = self.forward(nxt.view(1, 1), pos_offset=L0 + step, kv_caches=kv)
        return out


def apply_repetition_penalty(logits_row, seen, penalty: float):
    """logits_row: [1, V]; seen: [V] bool mask of tokens already in context."""
    row = logits_row.float().clone()
    sel = row[:, seen]
    row[:, seen] = torch.where(sel > 0, sel / penalty, sel * penalty)
    return row


def sample_token(logits_row, temperature, top_k, top_p):
    """logits_row: [1, V] -> [1,1] long"""
    if temperature <= 0:
        return torch.argmax(logits_row, dim=-1, keepdim=True)
    logits = logits_row / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p and 0 < top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cut = (torch.cumsum(probs, dim=-1) - probs) > top_p
        sorted_logits[cut] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return torch.multinomial(torch.softmax(logits, dim=-1), 1)


def build_model(m: ModelConfig) -> SubstrateLM:
    # Pick the attention kernel once per process, from model.attn_backend.
    # Native GQA is only worth asking for when the kernel that ends up running
    # implements it (see set_attn_backend).
    order = set_attn_backend(m.attn_backend)
    cudnn_first = bool(order) and order[0] == _backend_ids()["cudnn"]
    return SubstrateLM(m, native_gqa=_HAS_GQA and cudnn_first)


def count_params(model: SubstrateLM) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = model.tok_emb.weight.numel()
    head = 0 if model.m.tie_embeddings else model.lm_head.weight.numel()
    return {
        "total": total,
        "embedding": emb,
        "non_embedding": total - emb - head,
        "ffn": sum(p.numel() for n, p in model.named_parameters() if ".ffn." in n),
    }
