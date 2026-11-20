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


def rope_cos_sin(total_len: int, head_dim: int, theta: float, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(total_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                 # [L, hd/2]
    cos = freqs.cos().repeat_interleave(2, dim=-1)   # [L, hd]
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos.to(dtype), sin.to(dtype)


def _rotate_half(x):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(q, k, cos, sin):
    q2 = q.float() * cos + _rotate_half(q.float()) * sin
    k2 = k.float() * cos + _rotate_half(k.float()) * sin
    return q2.type_as(q), k2.type_as(k)


class Attention(nn.Module):
    """GQA attention with optional append-style KV cache."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 rope_theta: float, use_rope: bool = True):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.rope_theta = rope_theta
        self.use_rope = use_rope
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        nn.init.zeros_(self.wo.weight)  # residual-stream writer starts at zero

    def _split(self, x, n_heads):
        B, L, _ = x.shape
        return x.view(B, L, n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, pos_offset: int = 0, kv_cache: Optional[list] = None):
        q = self._split(self.wq(x), self.n_heads)
        k = self._split(self.wk(x), self.n_kv_heads)
        v = self._split(self.wv(x), self.n_kv_heads)

        if self.use_rope:
            cos, sin = rope_cos_sin(pos_offset + x.shape[1], self.head_dim,
                                    self.rope_theta, x.device, q.dtype)
            cos = cos[pos_offset:pos_offset + x.shape[1]]
            sin = sin[pos_offset:pos_offset + x.shape[1]]
            q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            if len(kv_cache) == 2:  # [k_hist, v_hist]
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache.clear()
            kv_cache.extend([k, v])

        if self.n_rep > 1:  # GQA
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        causal = (pos_offset == 0 and x.shape[1] > 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        y = y.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.wo(y)


class Block(nn.Module):
    """x + attn(norm x); then x + ffn(norm x, stream=x) — the second half is the
    pluggable part (dense now, idea cluster later)."""

    def __init__(self, m: ModelConfig, layer_idx: int = 0):
        super().__init__()
        # Hybrid positional encoding: with nope_every=4, layers 3, 7, 11, ...
        # (0-indexed) skip RoPE -> 3 RoPE layers for every 1 noPE layer.
        self.use_rope = not (m.nope_every and (layer_idx + 1) % m.nope_every == 0)
        self.attn_norm = RMSNorm(m.d_model)
        self.attn = Attention(m.d_model, m.n_heads, m.n_kv_heads, m.rope_theta,
                              use_rope=self.use_rope)
        self.ffn_norm = RMSNorm(m.d_model)
        self.ffn = build_ffn(m.ffn, m.d_model, m.seq_len, m.ffn_kwargs)

    def forward(self, h, pos_offset=0, kv_cache=None, return_stats=False):
        h = h + self.attn(self.attn_norm(h), pos_offset, kv_cache)
        if return_stats:
            delta, stats = self.ffn(self.ffn_norm(h), h, return_stats=True)
            return h + delta, stats
        return h + self.ffn(self.ffn_norm(h), h, return_stats=False)


class SubstrateLM(nn.Module):
    def __init__(self, m: ModelConfig):
        super().__init__()
        self.m = m
        self.tok_emb = nn.Embedding(m.vocab_size, m.d_model)
        self.blocks = nn.ModuleList([Block(m, i) for i in range(m.n_layers)])
        self.final_norm = RMSNorm(m.d_model)
        self.lm_head = nn.Linear(m.d_model, m.vocab_size, bias=False)
        if m.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.grad_ckpt = False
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

    def forward(self, ids, pos_offset=0, kv_caches=None):
        h = self.tok_emb(ids)
        for i, blk in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if self.grad_ckpt and self.training:
                h = checkpoint(blk, h, pos_offset, cache, use_reentrant=False)
            else:
                h = blk(h, pos_offset, cache)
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
                 top_p=0.0, eos_id: Optional[int] = None):
        """Sampling with per-layer KV cache. ids: [1, L] on model device."""
        kv = [[] for _ in self.blocks]
        logits = self.forward(ids, pos_offset=0, kv_caches=kv)
        L0 = ids.shape[1]
        out = []
        for step in range(max_new_tokens):
            nxt = sample_token(logits[:, -1], temperature, top_k, top_p)
            out.append(nxt)
            if eos_id is not None and nxt.item() == eos_id:
                break
            logits = self.forward(nxt.view(1, 1), pos_offset=L0 + step, kv_caches=kv)
        return out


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
    return SubstrateLM(m)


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
