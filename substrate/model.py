"""SubstrateLM: GQA + RoPE/noPE + RMSNorm + SwiGLU, pre-norm, packed-sequence training.

Packing convention (GPT-2 style): documents are concatenated with EOS into
fixed windows; attention may cross document boundaries. Simple, fast, works
fine at this scale. (Block-diagonal varlen attention is a later optimization.)

Loss convention: model returns next-token logits: logits[t] predicts ids[t+1].
Trainer computes CE(model(ids[:, :-1]), ids[:, 1:]).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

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


_ROPE_CACHE: dict = {}


def get_rope_table(min_len: int, head_dim: int, theta: float, device, dtype,
                   style: str = "interleaved"):
    """Cached [L, head_dim] RoPE cos/sin table shared across layers."""
    key = (head_dim, float(theta), style, str(device), dtype)
    entry = _ROPE_CACHE.get(key)
    if entry is None or entry[0].shape[0] < min_len:
        alloc = max(min_len, entry[0].shape[0] * 2 if entry is not None else min_len)
        entry = rope_cos_sin(alloc, head_dim, theta, device, dtype, style)
        _ROPE_CACHE[key] = entry
    return entry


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


class StaticKVCache:
    """Preallocated per-model KV buffers for fast incremental/batched decoding.

    Uses a single contiguous buffer so freeing or replacing the cache releases
    100% of its CUDA reservation without fragmented per-layer holes.
    Active sequences occupy rows [0:n_active]; finished sequences can be retired
    in-place via swap_row() so decoding shrinks as rollouts finish.
    """

    def __init__(self, n_layers: int, max_batch: int, n_kv_heads: int,
                 max_len: int, head_dim: int, device, dtype):
        self.max_batch = int(max_batch)
        self.n_active = int(max_batch)
        self.max_len = int(max_len)
        self.cur_len = 0
        self.buf = torch.zeros(
            (2, n_layers, max_batch, n_kv_heads, max_len, head_dim),
            device=device, dtype=dtype,
        )
        self.k = [self.buf[0, i] for i in range(n_layers)]
        self.v = [self.buf[1, i] for i in range(n_layers)]

    def release(self):
        self.k.clear()
        self.v.clear()
        self.buf = None

    def layer(self, idx: int):
        return _LayerKV(self, idx)

    def broadcast_from_first(self, n: int, length: int):
        """Copy row 0's [0:length] KV prefix into rows 1..n-1."""
        assert n <= self.max_batch and length <= self.max_len
        for kb, vb in zip(self.k, self.v):
            kb[1:n, :, :length, :].copy_(kb[0:1, :, :length, :].expand(n - 1, -1, -1, -1))
            vb[1:n, :, :length, :].copy_(vb[0:1, :, :length, :].expand(n - 1, -1, -1, -1))
        self.n_active = n
        self.cur_len = length

    def swap_row(self, dst: int, src: int):
        """Move active row `src` into `dst` up to cur_len."""
        if dst == src:
            return
        L = self.cur_len
        for kb, vb in zip(self.k, self.v):
            kb[dst, :, :L, :].copy_(kb[src, :, :L, :])
            vb[dst, :, :L, :].copy_(vb[src, :, :L, :])


class _LayerKV:
    __slots__ = ("cache", "idx")

    def __init__(self, cache: StaticKVCache, idx: int):
        self.cache = cache
        self.idx = idx


class Attention(nn.Module):
    """GQA attention with optional append-style or static KV cache."""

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

        if self.use_rope and pos is not None and not isinstance(kv_cache, _LayerKV):
            cos, sin = rope_for_positions(pos, self.head_dim, self.rope_theta,
                                          q.dtype, self.rope_style)
            q, k = apply_rope(q, k, cos, sin, self.rope_style)
        elif self.use_rope and pos is not None:
            end_pos = int(pos.max().item()) + 1
            cos, sin = get_rope_table(end_pos, self.head_dim, self.rope_theta,
                                      x.device, q.dtype, self.rope_style)
            q, k = apply_rope(q, k, cos[pos].unsqueeze(1), sin[pos].unsqueeze(1),
                              self.rope_style)
        elif self.use_rope:
            end = pos_offset + x.shape[1]
            cos, sin = get_rope_table(end, self.head_dim, self.rope_theta,
                                      x.device, q.dtype, self.rope_style)
            cos = cos[pos_offset:end]
            sin = sin[pos_offset:end]
            q, k = apply_rope(q, k, cos, sin, self.rope_style)

        if attn_mask is not None and kv_cache is None:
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

        if isinstance(kv_cache, _LayerKV):
            B, L = x.shape[0], x.shape[1]
            end = pos_offset + L
            kb = kv_cache.cache.k[kv_cache.idx]
            vb = kv_cache.cache.v[kv_cache.idx]
            kb[:B, :, pos_offset:end, :].copy_(k)
            vb[:B, :, pos_offset:end, :].copy_(v)
            k = kb[:B, :, :end, :]
            v = vb[:B, :, :end, :]
            if L == 1 and x.device.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                qg = q.view(B, self.n_kv_heads, self.n_rep, self.head_dim)
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    y = F.scaled_dot_product_attention(
                        qg, k, v, attn_mask=attn_mask, is_causal=False)
                y = y.reshape(B, 1, self.n_heads * self.head_dim)
                return self.wo(y)
        elif kv_cache is not None:
            if len(kv_cache) == 2:  # [k_hist, v_hist]
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache.clear()
            kv_cache.extend([k, v])

        if self.n_rep > 1 and not self.native_gqa:
            # No GQA-capable kernel: expand K/V by hand (the pre-existing path).
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        causal = (pos_offset == 0 and x.shape[1] > 1 and attn_mask is None)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=causal,
            enable_gqa=self.native_gqa and attn_mask is None)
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


class _DecodeGraphRunner:
    """CUDA-graph-accelerated 1-token decode over a persistent StaticKVCache.

    Uses bucketed KV capacities (256, 512, ..., max_len) and grouped-head GQA
    so cuDNN never recompiles plans per token and Python dispatch overhead drops
    to a single graph replay per decode step.
    """

    def __init__(self, model: "SubstrateLM", max_batch: int, max_len: int,
                 device: torch.device, kv_dtype: torch.dtype):
        self.model = model
        self.max_batch = int(max_batch)
        self.max_len = int(max_len)
        self.device = device
        self.dtype = kv_dtype
        self.weight_dtype = model.tok_emb.weight.dtype
        self.kv = model.alloc_kv_cache(max_batch, max_len, device=device)
        head_dim = model.blocks[0].attn.head_dim
        self.cos_t, self.sin_t = (
            get_rope_table(max_len, head_dim, model.m.rope_theta,
                           device, kv_dtype, model.m.rope_style)
            if any(b.use_rope for b in model.blocks) else (None, None)
        )
        self.kv_buckets = sorted({b for b in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
                                  if b < max_len} | {max_len})
        self.batch_buckets = sorted({b for b in (1, 2, 4, 8, 12, 16, 20, 24)
                                     if b < max_batch} | {max_batch})
        self.tok_in = torch.zeros((max_batch, 1), dtype=torch.long, device=device)
        self.kv_pos = torch.zeros((1,), dtype=torch.long, device=device)
        self.pos_idx = torch.zeros((max_batch,), dtype=torch.long, device=device)
        self.mask_full = torch.zeros((max_batch, 1, 1, max_len), dtype=kv_dtype, device=device)
        self.logits_full = torch.empty((max_batch, 1, model.m.vocab_size),
                                       dtype=kv_dtype, device=device)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: dict = {}

    def close(self):
        self.graphs.clear()
        if self.kv is not None:
            self.kv.release()
            self.kv = None

    def prepare(self, L0: int, pad_lens: Optional[List[int]] = None):
        self.mask_full[:, :, :, :L0] = 0.0
        if L0 < self.max_len:
            self.mask_full[:, :, :, L0:] = float("-inf")
        if pad_lens is not None:
            for i, p in enumerate(pad_lens):
                if p > 0:
                    self.mask_full[i, :, :, :p] = float("-inf")

    def copy_mask_row(self, dst: int, src: int):
        if dst != src:
            self.mask_full[dst].copy_(self.mask_full[src])

    def _bucket(self, val: int, choices: list) -> int:
        for c in choices:
            if c >= val:
                return c
        return choices[-1]

    def _capture(self, batch_b: int, kv_cap: int):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        m = self.model
        H_q = m.m.n_heads
        H_kv = m.m.n_kv_heads
        n_rep = H_q // H_kv
        D = m.blocks[0].attn.head_dim
        tok_in = self.tok_in[:batch_b]
        kv_pos = self.kv_pos
        pos_idx = self.pos_idx[:batch_b]
        mask_buf = self.mask_full[:batch_b, :, :, :kv_cap]
        logits_out = self.logits_full[:batch_b]
        kb = [k[:batch_b, :, :kv_cap, :] for k in self.kv.k]
        vb = [v[:batch_b, :, :kv_cap, :] for v in self.kv.v]
        use_amp = self.dtype != self.weight_dtype

        def step_fn():
            # cache_enabled=False: the fp32->bf16 weight casts must be captured
            # INTO the graph. Under an outer autocast (rl_trainer wraps rollouts
            # in one), the cast cache would instead hand the capture the cached
            # bf16 copies made during warm-up; the graph then keeps their raw
            # pointers, the outer block's exit frees them, and later replays read
            # reused memory (non-finite logits, then illegal memory access).
            with torch.autocast("cuda", dtype=self.dtype, enabled=use_amp,
                                cache_enabled=False):
                h = m.tok_emb(tok_in)
                if self.cos_t is not None:
                    c = self.cos_t[pos_idx].unsqueeze(1).unsqueeze(2)
                    s = self.sin_t[pos_idx].unsqueeze(1).unsqueeze(2)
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
                    kb[i].index_copy_(2, kv_pos, k1)
                    vb[i].index_copy_(2, kv_pos, v1)
                    qg = q1.view(batch_b, H_kv, n_rep, D)
                    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                        y = F.scaled_dot_product_attention(
                            qg, kb[i], vb[i], attn_mask=mask_buf, is_causal=False
                        )
                    y = y.reshape(batch_b, 1, H_q * D)
                    h = h + attn.wo(y)
                    h = h + blk.ffn(blk.ffn_norm(h), h, return_stats=False)
                logits_out.copy_(m.lm_head(m.final_norm(h)))

        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                step_fn()
        torch.cuda.current_stream().wait_stream(st)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            step_fn()
        self.graphs[(batch_b, kv_cap)] = g
        return g

    def step(self, tok_ids: torch.Tensor, kv_offset: int,
             rope_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = tok_ids.shape[0]
        batch_b = self._bucket(B, self.batch_buckets)
        kv_cap = self._bucket(kv_offset + 1, self.kv_buckets)
        self.tok_in[:B].copy_(tok_ids)
        self.kv_pos.fill_(kv_offset)
        if rope_pos is None:
            self.pos_idx[:B].fill_(kv_offset)
        else:
            self.pos_idx[:B].copy_(rope_pos[:B])
        self.mask_full[:B, :, :, kv_offset] = 0.0
        g = self.graphs.get((batch_b, kv_cap))
        if g is None:
            g = self._capture(batch_b, kv_cap)
        g.replay()
        return self.logits_full[:B]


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
        training, or per-row position/mask during padded KV-cache decode."""
        h = self.tok_emb(ids)
        is_static = isinstance(kv_caches, StaticKVCache)
        if kv_caches is None and (pos is not None or attn_mask is not None):
            for i, blk in enumerate(self.blocks):
                if self._ckpt(i):
                    h = checkpoint(blk, h, 0, None, False, pos, attn_mask,
                                   use_reentrant=False)
                else:
                    h = blk(h, 0, None, False, pos, attn_mask)
            return self.lm_head(self.final_norm(h))
        for i, blk in enumerate(self.blocks):
            cache = (kv_caches.layer(i) if is_static
                     else (kv_caches[i] if kv_caches is not None else None))
            if self._ckpt(i):
                h = checkpoint(blk, h, pos_offset, cache, False, pos, attn_mask,
                               use_reentrant=False)
            else:
                h = blk(h, pos_offset, cache, False, pos, attn_mask)
        return self.lm_head(self.final_norm(h))

    def forward_with_stats(self, ids, pos_offset=0):
        """Forward that gathers per-block FFN aux stats (idea cluster will use this)."""
        h = self.tok_emb(ids)
        all_stats = []
        for blk in self.blocks:
            h, stats = blk(h, pos_offset, None, return_stats=True)
            all_stats.append(stats)
        return self.lm_head(self.final_norm(h)), all_stats

    def _kv_dtype(self, device):
        if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return self.tok_emb.weight.dtype

    def alloc_kv_cache(self, max_batch: int, max_len: int, device=None) -> StaticKVCache:
        dev = torch.device(device) if device is not None else self.tok_emb.weight.device
        head_dim = self.blocks[0].attn.head_dim
        return StaticKVCache(
            n_layers=len(self.blocks),
            max_batch=max_batch,
            n_kv_heads=self.m.n_kv_heads,
            max_len=max_len,
            head_dim=head_dim,
            device=dev,
            dtype=self._kv_dtype(dev),
        )

    def _decode_step(self, tok_ids, pos_offset: int, kv: StaticKVCache):
        return self.forward(tok_ids, pos_offset=pos_offset, kv_caches=kv)

    def clear_decode_cache(self):
        import gc
        for attr in ("_decode_runner", "_batch_runner"):
            r = getattr(self, attr, None)
            if r is not None:
                r.close()
                setattr(self, attr, None)
            del r
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_runner(self, max_batch: int, need_len: int, device: torch.device,
                    is_batch: bool = False) -> _DecodeGraphRunner:
        import gc
        attr = "_batch_runner" if is_batch else "_decode_runner"
        kv_dtype = self._kv_dtype(device)
        runner = getattr(self, attr, None)
        if (runner is not None and runner.device == device and runner.dtype == kv_dtype
                and runner.weight_dtype == self.tok_emb.weight.dtype
                and runner.max_batch >= max_batch and runner.max_len >= need_len):
            return runner
        # Drop EVERY reference to the old KV cache and CUDA graphs before allocating new ones
        if runner is not None:
            runner.close()
        setattr(self, attr, None)
        del runner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        alloc_len = need_len if is_batch else max(need_len, min(self.m.seq_len, 2048))
        if is_batch:
            alloc_len = min(self.m.seq_len, ((alloc_len + 1023) // 1024) * 1024)
        elif need_len > 2048 and need_len <= self.m.seq_len:
            alloc_len = min(self.m.seq_len, max(need_len, 4096))
        runner = _DecodeGraphRunner(self, max_batch, alloc_len, device, kv_dtype)
        setattr(self, attr, runner)
        return runner

    @torch.no_grad()
    def generate(self, ids, max_new_tokens: int, temperature=0.8, top_k=0,
                 top_p=0.0, eos_id: Optional[int] = None,
                 repetition_penalty: float = 1.0, guard=None,
                 decode_fn=None, use_cudagraph: bool = True):
        """Sampling with static preallocated KV cache (CUDA-graphed on CUDA).

        ids: [1, L] on model device.
        repetition_penalty > 1 discourages every token already present in the
        prompt or the generated text (CTRL / HF style: positive logits are
        divided by it, negative ones multiplied). 1.0 = off.

        guard: optional loopguard.LoopGuard (DRY penalty, think limit).
        decode_fn: optional compiled wrapper around self._decode_step."""
        if max_new_tokens <= 0:
            return []
        L0 = ids.shape[1]
        need_len = L0 + max_new_tokens
        use_graph = (use_cudagraph and decode_fn is None and ids.device.type == "cuda"
                     and max_new_tokens >= 4)
        if use_graph:
            runner = self._get_runner(ids.shape[0], need_len, ids.device, is_batch=False)
            kv = runner.kv
            runner.prepare(L0)
            step_fn = lambda tok, pos, _kv: runner.step(tok, pos)
        else:
            kv = self.alloc_kv_cache(ids.shape[0], need_len, device=ids.device)
            if any(b.use_rope for b in self.blocks):
                get_rope_table(need_len, self.blocks[0].attn.head_dim,
                               self.m.rope_theta, ids.device, self._kv_dtype(ids.device),
                               self.m.rope_style)
            step_fn = decode_fn if decode_fn is not None else self._decode_step

        logits = self.forward(ids, pos_offset=0, kv_caches=kv)
        seen = None
        if repetition_penalty and repetition_penalty != 1.0:
            seen = torch.zeros((1, logits.size(-1)), dtype=torch.bool, device=logits.device)
            seen[0, ids.view(-1)] = True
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
                seen[0, nxt.view(-1)] = True
            if guard is not None or eos_id is not None:
                tid = nxt.item()
                if guard is not None:
                    guard.push(tid)
                if eos_id is not None and tid == eos_id:
                    break
            if step + 1 < max_new_tokens:
                logits = step_fn(nxt.view(1, 1), L0 + step, kv)
        return out

    @torch.no_grad()
    def generate_batch(self, ids, max_new_tokens: int,
                       num_return_sequences: int = 1,
                       temperature: float = 0.8, top_k: int = 0,
                       top_p: float = 0.0, eos_id: Optional[int] = None,
                       repetition_penalty: float = 1.0,
                       retire_finished: bool = True,
                       decode_fn=None, use_cudagraph: bool = True,
                       prompt_lens: Optional[List[int]] = None,
                       min_kv_len: Optional[int] = None):
        """Batched sampling with static KV cache and early retirement of finished rows.

        ids: [1, L0] (replicated `num_return_sequences` times after single prefill)
             or [B, L0] (optionally left-padded when `prompt_lens` lists each row's
             unpadded length, right-aligned at `[L0 - plen : L0]`).
        Returns {"sequences": List[List[int]], "eos_reached": List[bool], "lengths": List[int]}.
        """
        B_in, L0 = ids.shape
        rep = int(num_return_sequences)
        if prompt_lens is not None:
            assert len(prompt_lens) == B_in, "prompt_lens must match ids batch size"
            assert all(1 <= int(l) <= L0 for l in prompt_lens), "invalid prompt_lens"
            pad_in = [L0 - int(l) for l in prompt_lens]
            has_ragged = any(p > 0 for p in pad_in)
        else:
            pad_in = [0] * B_in
            has_ragged = False

        if B_in == 1 and rep > 1:
            N = rep
            single_prefill = not has_ragged
        else:
            N = B_in * rep
            single_prefill = False

        if max_new_tokens <= 0:
            return {"sequences": [[] for _ in range(N)],
                    "eos_reached": [False] * N, "lengths": [0] * N}

        row_pads = [p for p in pad_in for _ in range(rep)]
        need_len = L0 + max_new_tokens
        alloc_need = max(need_len, int(min_kv_len)) if min_kv_len is not None else need_len
        alloc_need = min(self.m.seq_len, alloc_need)
        use_graph = (use_cudagraph and decode_fn is None and ids.device.type == "cuda"
                     and max_new_tokens >= 4)
        runner = None
        if use_graph:
            runner = self._get_runner(N, alloc_need, ids.device, is_batch=True)
            kv = runner.kv
            runner.prepare(L0, pad_lens=row_pads if has_ragged else None)
            step_fn = lambda tok, pos, _kv, rp=None, am=None: runner.step(tok, pos, rp)
        else:
            kv = self.alloc_kv_cache(N, need_len, device=ids.device)
            if any(b.use_rope for b in self.blocks):
                get_rope_table(need_len, self.blocks[0].attn.head_dim,
                               self.m.rope_theta, ids.device, self._kv_dtype(ids.device),
                               self.m.rope_style)
            step_fn = (decode_fn if decode_fn is not None
                       else lambda tok, pos, _kv, rp=None, am=None:
                       self.forward(tok, pos_offset=pos, kv_caches=_kv, pos=rp, attn_mask=am))

        if single_prefill:
            logits1 = self.forward(ids[:, pad_in[0]:L0], pos_offset=0, kv_caches=kv)
            kv.broadcast_from_first(N, int(prompt_lens[0]) if prompt_lens else L0)
            logits = logits1[:, -1:].expand(N, 1, -1)
        elif has_ragged:
            # Prefill each prompt right-aligned into [pad_j : L0] in reverse order so row 0
            # stays scratch-free until prompt 0 copies out cleanly.
            prefill_logits = [None] * B_in
            for j in range(B_in - 1, -1, -1):
                pj = pad_in[j]
                lj = L0 - pj
                lj_out = self.forward(ids[j:j + 1, pj:L0], pos_offset=0, kv_caches=kv)
                prefill_logits[j] = lj_out[:, -1:, :]
                r0, r1 = j * rep, (j + 1) * rep
                for kb, vb in zip(kv.k, kv.v):
                    k_src = kb[0:1, :, :lj, :].clone() if (j == 0 and pj > 0) else kb[0:1, :, :lj, :]
                    v_src = vb[0:1, :, :lj, :].clone() if (j == 0 and pj > 0) else vb[0:1, :, :lj, :]
                    kb[r0:r1, :, pj:L0, :].copy_(k_src.expand(rep, -1, -1, -1))
                    vb[r0:r1, :, pj:L0, :].copy_(v_src.expand(rep, -1, -1, -1))
            logits = torch.cat([pl.expand(rep, -1, -1) for pl in prefill_logits], dim=0)
            kv.cur_len = L0
            kv.n_active = N
        else:
            ids_rep = ids if rep == 1 else ids.repeat_interleave(rep, dim=0)
            logits = self.forward(ids_rep, pos_offset=0, kv_caches=kv)
            kv.cur_len = L0

        eager_mask = None
        if not use_graph and has_ragged:
            eager_mask = torch.zeros((N, 1, 1, need_len), dtype=self._kv_dtype(ids.device),
                                     device=ids.device)
            for r, p in enumerate(row_pads):
                if p > 0:
                    eager_mask[r, :, :, :p] = float("-inf")

        seen = None
        if repetition_penalty and repetition_penalty != 1.0:
            seen = torch.zeros((N, logits.size(-1)), dtype=torch.bool, device=logits.device)
            if single_prefill:
                seen[:, ids[:, pad_in[0]:L0].view(-1)] = True
            else:
                for j in range(B_in):
                    pj = pad_in[j]
                    tok_row = ids[j, pj:L0].view(1, -1).expand(rep, -1)
                    seen[j * rep:(j + 1) * rep].scatter_(1, tok_row, True)

        results: List[List[int]] = [[] for _ in range(N)]
        eos_reached = [False] * N
        slot_to_orig = list(range(N))
        active_pads = list(row_pads)
        active_n = N
        for step in range(max_new_tokens):
            row = logits[:, -1]
            finite_rows = torch.isfinite(row).all(dim=-1)
            bad_rows = None
            if not bool(finite_rows.all().item()):
                bad_rows = (~finite_rows).nonzero(as_tuple=True)[0].tolist()
                print(f"[generate_batch] warning: non-finite logits at step={step} rows={bad_rows}; forcing EOS",
                      flush=True)
                row = torch.where(finite_rows.unsqueeze(1), row, torch.zeros_like(row))
            if seen is not None:
                row = apply_repetition_penalty(row, seen[:active_n], repetition_penalty)
            nxt = sample_token(row, temperature, top_k, top_p)  # [active_n, 1]
            if bad_rows is not None:
                fill_id = eos_id if eos_id is not None else 0
                nxt[bad_rows, 0] = fill_id
            if seen is not None:
                seen[:active_n].scatter_(1, nxt, True)

            tids = nxt.squeeze(1).tolist()
            kv.cur_len = L0 + step + 1
            dead_slots = []
            for s, tid in enumerate(tids):
                orig = slot_to_orig[s]
                if eos_reached[orig]:
                    continue
                results[orig].append(tid)
                if eos_id is not None and tid == eos_id:
                    eos_reached[orig] = True
                    dead_slots.append(s)

            if retire_finished and dead_slots:
                for s in reversed(dead_slots):
                    last = active_n - 1
                    if s != last:
                        kv.swap_row(s, last)
                        if runner is not None:
                            runner.copy_mask_row(s, last)
                        if eager_mask is not None:
                            eager_mask[s].copy_(eager_mask[last])
                        if seen is not None:
                            seen[s].copy_(seen[last])
                        slot_to_orig[s] = slot_to_orig[last]
                        active_pads[s] = active_pads[last]
                    active_n -= 1
                if active_n == 0:
                    break
                nxt = torch.tensor(
                    [results[slot_to_orig[s]][-1] for s in range(active_n)],
                    dtype=torch.long, device=ids.device,
                ).unsqueeze(1)
            elif not retire_finished and eos_id is not None and all(eos_reached):
                break

            if step + 1 < max_new_tokens:
                kv_off = L0 + step
                if has_ragged:
                    rp_vals = [kv_off - active_pads[s] for s in range(active_n)]
                    rp = torch.tensor(rp_vals, dtype=torch.long, device=ids.device)
                    if runner is not None:
                        logits = step_fn(nxt.view(active_n, 1), kv_off, kv, rp, None)
                    else:
                        rp_2d = rp.unsqueeze(1)
                        am = eager_mask[:active_n, :, :, :kv_off + 1]
                        logits = step_fn(nxt.view(active_n, 1), kv_off, kv, rp_2d, am)
                else:
                    logits = step_fn(nxt.view(active_n, 1), kv_off, kv)

        return {
            "sequences": results,
            "eos_reached": eos_reached,
            "lengths": [len(s) for s in results],
        }


def left_pad_prompts(seqs: List[List[int]], pad_id: int = 0) -> Tuple[torch.Tensor, List[int]]:
    """Left-pad ragged token sequences to [B, max_len]; returns (tensor, prompt_lens)."""
    lens = [len(s) for s in seqs]
    width = max(lens)
    x = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
    return x, lens


def apply_repetition_penalty(logits_row, seen, penalty: float):
    """logits_row: [B, V]; seen: [B, V] or [V] bool mask of tokens already in context."""
    row = logits_row.float().clone()
    if seen.dim() == 1:
        sel = row[:, seen]
        row[:, seen] = torch.where(sel > 0, sel / penalty, sel * penalty)
    else:
        sel = row[seen]
        row[seen] = torch.where(sel > 0, sel / penalty, sel * penalty)
    return row


def _safe_multinomial(probs: torch.Tensor) -> torch.Tensor:
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    sums = probs.sum(dim=-1, keepdim=True)
    bad = ~(sums > 0)
    if bool(bad.any().item()):
        fallback = torch.zeros_like(probs)
        fallback[:, 0] = 1.0
        probs = torch.where(bad, fallback, probs)
    return torch.multinomial(probs, 1)


def sample_token(logits_row, temperature, top_k, top_p):
    """logits_row: [B, V] -> [B, 1] long."""
    if temperature <= 0:
        return torch.argmax(logits_row, dim=-1, keepdim=True)
    logits = logits_row.float() / temperature
    if not bool(torch.isfinite(logits).all().item()):
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
    if top_k and top_k > 0:
        k = min(int(top_k), logits.size(-1))
        top_vals, top_idx = torch.topk(logits, k, dim=-1)
        if top_p and 0 < top_p < 1.0:
            probs = torch.softmax(top_vals, dim=-1)
            cut = (torch.cumsum(probs, dim=-1) - probs) > top_p
            top_vals = top_vals.masked_fill(cut, float("-inf"))
        picked = _safe_multinomial(torch.softmax(top_vals, dim=-1))
        return top_idx.gather(-1, picked)
    if top_p and 0 < top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cut = (torch.cumsum(probs, dim=-1) - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(cut, float("-inf"))
        picked = _safe_multinomial(torch.softmax(sorted_logits, dim=-1))
        return idx.gather(-1, picked)
    return _safe_multinomial(torch.softmax(logits, dim=-1))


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
