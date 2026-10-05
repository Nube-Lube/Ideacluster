"""Pluggable token-level modules (the extension point for the idea cluster).

CONTRACT (what a registered module must implement)
--------------------------------------------------
A module is a nn.Module built by a factory registered via
`register_ffn(name, factory)` where

    factory(d_model: int, seq_len: int, kwargs: dict) -> nn.Module

and its forward MUST have the signature

    forward(h_norm, h_stream, return_stats=False) -> Tensor | (Tensor, dict)

with
  h_norm      [B, L, d]  : layer-normed input, the standard FFN input
  h_stream    [B, L, d]  : the FULL residual stream state at this point
                           (pre-block-norm, post-attention). This is the
                           branch point: the idea cluster splits FROM here.
  returns delta [B, L, d]: what the block ADDS to the stream (h + delta).
  return_stats=True additionally returns a dict of scalars/tensors for
  logging (router entropy, active slots, ...). Keep entries small.

The dense FFN below is the reference implementation. The idea cluster
registers e.g. `register_ffn("idea_cluster", IdeaCluster)` and the config
switches it in with `ffn: idea_cluster` — nothing else in the stack changes.
"""
from __future__ import annotations

from typing import Callable, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

FFN_REGISTRY: Dict[str, Callable] = {}


def register_ffn(name: str, factory: Callable) -> None:
    if name in FFN_REGISTRY:
        raise KeyError(f"ffn '{name}' already registered")
    FFN_REGISTRY[name] = factory


def build_ffn(name: str, d_model: int, seq_len: int, kwargs: dict) -> nn.Module:
    if name not in FFN_REGISTRY:
        raise KeyError(
            f"ffn '{name}' not registered. Registered: {list(FFN_REGISTRY)}"
        )
    return FFN_REGISTRY[name](d_model=d_model, seq_len=seq_len, **kwargs)


class DenseSwiGLU(nn.Module):
    """Reference module: standard SwiGLU FFN (Llama-style).

    Demonstrates the contract: reads h_norm, ignores h_stream, returns delta.
    """

    def __init__(self, d_model: int, hidden: int = None, **kw):
        super().__init__()
        hidden = hidden or _default_hidden(d_model)
        # keep GEMM shapes friendly to tensor cores
        hidden = (hidden // 256) * 256 or 256
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.hidden = hidden

    def forward(self, h_norm, h_stream, return_stats=False):
        delta = self.w_down(F.silu(self.w_gate(h_norm)) * self.w_up(h_norm))
        if return_stats:
            return delta, {}
        return delta


def _default_hidden(d_model: int) -> int:
    # ~2.75x expansion rounded to a 256 multiple, ~8/3 ratio like Llama
    return int((8 * d_model // 3 + 255) // 256 * 256)


register_ffn("dense", lambda d_model, seq_len, **kw: DenseSwiGLU(d_model, **kw))
