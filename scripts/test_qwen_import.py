"""Tests for the Qwen3 import path: rope layouts, the row reorder, QK-norm.

    python scripts/test_qwen_import.py            (CPU only, no downloads)

Why these particular tests: substrate rotates adjacent head-dim pairs
(2c, 2c+1) and HuggingFace/Qwen rotates the halves (c, c + hd/2). The two are
the same rotation under a permutation of the head-dim axis, so a converted
checkpoint is only correct if the q/k ROWS were permuted to match the layout
the model now uses. Getting that wrong does not crash anything - it produces a
model that generates fluent gibberish - so it is checked numerically here,
against a reference implementation written straight from
transformers/models/qwen3/modeling_qwen3.py (apply_rotary_pos_emb / rotate_half
/ Qwen3RMSNorm, q_norm and k_norm applied before RoPE).
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from convert_qwen import hf_to_interleaved, hf_vec_to_interleaved  # noqa: E402
from substrate.config import ModelConfig                          # noqa: E402
from substrate.model import (RMSNorm, SubstrateLM, apply_rope,     # noqa: E402
                             rope_cos_sin)

torch.manual_seed(0)
FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILED.append(name)


# ------------------------------------------------- HF reference (from upstream)
def hf_rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def hf_rope(x, pos, theta):
    """apply_rotary_pos_emb for one sequence: x [heads, L, hd]."""
    hd = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    freqs = torch.outer(torch.arange(pos.shape[0]).float(), inv)   # [L, hd/2]
    emb = torch.cat((freqs, freqs), dim=-1)                        # [L, hd]
    cos, sin = emb.cos()[None], emb.sin()[None]
    return (x * cos) + (hf_rotate_half(x) * sin)


def hf_qwen_attention(q_w, k_w, x, pos, theta, qn=None, kn=None, hd=128):
    """Q/K produced by HF weights, HF rope, Qwen3's QK-norms first.

    q_norm/k_norm weights have size head_dim and are SHARED across heads
    (Qwen3RMSNorm(self.head_dim)) - which is exactly substrate's
    RMSNorm(head_dim) applied to a [B, heads, L, head_dim] tensor.
    """
    L = x.shape[0]
    q = (x @ q_w.T).view(L, -1, hd).transpose(0, 1)   # [heads, L, hd]
    k = (x @ k_w.T).view(L, -1, hd).transpose(0, 1)
    if qn is not None:
        q = torch.stack([_hf_rmsnorm(q[i], qn, 1e-6) for i in range(q.shape[0])])
        k = torch.stack([_hf_rmsnorm(k[i], kn, 1e-6) for i in range(k.shape[0])])
    return hf_rope(q, pos, theta), hf_rope(k, pos, theta)


def _hf_rmsnorm(x, weight, eps):
    """Qwen3RMSNorm: x * rsqrt(mean(x^2) + eps) * w  (eps INSIDE the rsqrt)."""
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


# ------------------------------------------------------------------- the tests
def permute_head_dims(t, head_dim):
    """[..., head_dim] -> HF half order to adjacent-pair order, per head.
    Same rule as convert_qwen.hf_to_interleaved, for activation tensors."""
    shape = t.shape
    h = shape[-1]
    assert h == head_dim
    return (t.reshape(*shape[:-1], 2, head_dim // 2)
             .transpose(-2, -1).reshape(shape))


def test_rope_layouts_are_really_different():
    L, hd, heads = 7, 8, 2
    q = torch.randn(heads, L, hd)
    cos, sin = rope_cos_sin(L, hd, 10000.0, "cpu", torch.float32, "half")
    sub_half, _ = apply_rope(q, q, cos, sin, "interleaved")
    sub_int, _ = apply_rope(q, q, cos, sin, "half")
    check("interleaved != half (a real choice, not a no-op)",
          not torch.allclose(sub_half, sub_int),
          f"max diff {(sub_half - sub_int).abs().max():.3f}")


def test_half_style_matches_hf():
    """rope_style='half' + untouched weights == HuggingFace, exactly."""
    L, hd, heads, theta = 9, 64, 3, 1000000.0
    q = torch.randn(heads, L, hd)
    pos = torch.arange(L)
    cos, sin = rope_cos_sin(L, hd, theta, "cpu", torch.float32, "half")
    mine, _ = apply_rope(q, q, cos, sin, "half")
    check("rope_style='half' == HF apply_rotary_pos_emb",
          torch.allclose(mine, hf_rope(q, pos, theta), atol=1e-5),
          f"max diff {(mine - hf_rope(q, pos, theta)).abs().max():.2e}")


def test_reordered_weights_equivalence():
    """The decisive one: HF weights + HF rope  ==  reordered weights + ours.

    This is what makes an imported checkpoint behave like the original while
    the model runs in substrate's interleaved layout.
    """
    for heads, kv_heads, hd, d, theta in ((4, 2, 64, 32, 1000000.0),
                                          (3, 3, 128, 64, 10000.0)):
        L = 11
        x = torch.randn(L, d)
        q_w = torch.randn(heads * hd, d)
        k_w = torch.randn(kv_heads * hd, d)
        qn = torch.randn(hd)          # shared across heads, like Qwen3's
        kn = torch.randn(hd)
        pos = torch.arange(L)

        # (a) HuggingFace, as shipped
        ref_q, ref_k = hf_qwen_attention(q_w, k_w, x, pos, theta, qn, kn, hd)

        # (b) substrate: weights reordered, adjacent-pair rope, our RMSNorm
        sub_q_w = hf_to_interleaved(q_w, heads, hd)
        sub_k_w = hf_to_interleaved(k_w, kv_heads, hd)
        sub_qn = hf_vec_to_interleaved(qn, hd)
        sub_kn = hf_vec_to_interleaved(kn, hd)
        q = (x @ sub_q_w.T).view(L, heads, hd).transpose(0, 1)
        k = (x @ sub_k_w.T).view(L, kv_heads, hd).transpose(0, 1)
        q = torch.stack([_sub_rmsnorm(q[i], sub_qn) for i in range(heads)])
        k = torch.stack([_sub_rmsnorm(k[i], sub_kn) for i in range(kv_heads)])
        cos, sin = rope_cos_sin(L, hd, theta, "cpu", torch.float32, "interleaved")
        mine_q, mine_k = apply_rope(q, k, cos, sin, "interleaved")

        # mine is in substrate's adjacent-pair order, ref in HF's half order:
        # compare after applying the same permutation to the reference, which
        # is the strictest form (element-wise, not just the dot product).
        eq_q = (mine_q - permute_head_dims(ref_q, hd)).abs().max()
        eq_k = (mine_k - permute_head_dims(ref_k, hd)).abs().max()
        check(f"reordered q/k + q_norm/k_norm reproduce HF (h={heads},hd={hd})",
              eq_q < 2e-4 and eq_k < 2e-4, f"q {eq_q:.2e} k {eq_k:.2e}")

        # and the invariance that actually matters at runtime: scores unchanged
        # (q has more heads than k under GQA, so compare one kv-group)
        dots_ref = ref_q[:kv_heads] @ ref_k.transpose(-1, -2)
        dots_sub = mine_q[:kv_heads] @ mine_k.transpose(-1, -2)
        check(f"  attention scores permutation-invariant (hd={hd})",
              torch.allclose(dots_ref, dots_sub, atol=2e-4),
              f"{(dots_ref - dots_sub).abs().max():.2e}")

    # no permutation must NOT reproduce HF (guards a silent no-op)
    L, hd, heads, d = 5, 8, 2, 16
    q_w = torch.randn(heads * hd, d)
    x = torch.randn(L, d)
    pos = torch.arange(L)
    ref_q, _ = hf_qwen_attention(q_w, torch.randn(heads * hd, d), x, pos, 10000.0, hd=hd)
    cos, sin = rope_cos_sin(L, hd, 10000.0, "cpu", torch.float32, "interleaved")
    q = (x @ q_w.T).view(L, heads, hd).transpose(0, 1)
    unpermuted, _ = apply_rope(q, q, cos, sin, "interleaved")
    check("unpermuted weights do NOT match (permutation is load-bearing)",
          not torch.allclose(unpermuted, permute_head_dims(ref_q, hd), atol=1e-3),
          f"max diff {(unpermuted - permute_head_dims(ref_q, hd)).abs().max():.3f}")


def _sub_rmsnorm(x, weight):
    """substrate's RMSNorm applied to one head (weight already sliced)."""
    n = RMSNorm(x.shape[-1], 1e-6)
    n.weight = torch.nn.Parameter(weight, requires_grad=False)
    return n(x)


def test_qk_norm_is_per_head_over_head_dim():
    """substrate's RMSNorm must normalize each head separately (over head_dim),
    not the whole q tensor - Qwen3's q_norm weight has size head_dim."""
    heads, hd = 4, 32
    q = torch.randn(heads, 8, hd) * 5.0        # heads of wildly different scale
    n = RMSNorm(hd)
    out = torch.stack([n(q[i]) for i in range(heads)])
    check("per-head RMSNorm: head scale is normalized away",
          torch.allclose(out.pow(2).mean(-1), torch.ones(heads, 8), atol=1e-4),
          f"mean sq {out.pow(2).mean(-1).mean():.4f}")
    whole = RMSNorm(heads * hd)(q[:, 0, :].reshape(1, -1)).reshape(heads, hd)
    check("whole-tensor norm differs (so per-head scope is required)",
          not torch.allclose(whole, out[:, 0, :], atol=1e-2))


def test_qwen_shaped_model_builds_and_runs():
    """A Qwen3-0.6B-shaped model at small depth: head_dim != d_model/n_heads
    and QK-norm on, forward + KV-cache generation path intact."""
    m = ModelConfig(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, head_dim=32,
                    seq_len=32, vocab_size=97, rope_theta=1000000.0,
                    tie_embeddings=True, qk_norm=True, rope_style="interleaved",
                    attn_backend="default")
    model = SubstrateLM(m)
    names = {n for n, _ in model.named_parameters()}
    check("q_norm/k_norm parameters exist per block",
          all(f"blocks.{i}.attn.q_norm.weight" in names for i in range(3))
          and all(f"blocks.{i}.attn.k_norm.weight" in names for i in range(3)))
    check("q_norm weight is head_dim-sized",
          model.blocks[0].attn.q_norm.weight.shape == (32,))
    check("q_proj is n_heads*head_dim wide (not d_model)",
          model.blocks[0].attn.wq.weight.shape == (4 * 32, 64))
    check("k_proj is n_kv_heads*head_dim wide",
          model.blocks[0].attn.wk.weight.shape == (2 * 32, 64))

    ids = torch.randint(0, 97, (2, 24))
    logits = model(ids)
    check("forward shape", logits.shape == (2, 24, 97) and torch.isfinite(logits).all())

    # cached generation must equal the full forward (greedy), the same property
    # generate.py --selftest checks for the stock model
    model.eval()
    prompt = torch.randint(0, 97, (1, 5))
    with torch.no_grad():
        kv = [[] for _ in model.blocks]
        full = model(prompt, pos_offset=0, kv_caches=kv)[:, -1].argmax(-1).item()
        h = model.tok_emb(prompt)
        for blk in model.blocks:
            h = blk(h, 0, None)
        nocache = model.lm_head(model.final_norm(h))[:, -1].argmax(-1).item()
    check("KV-cache first token == uncached", full == nocache, f"{full} vs {nocache}")


def test_no_qk_norm_leaves_parameters_alone():
    """qk_norm off (every existing config) must not add q_norm/k_norm keys, or
    old checkpoints stop loading."""
    m = ModelConfig(d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, seq_len=16,
                    vocab_size=50, attn_backend="default")
    keys = {n for n, _ in SubstrateLM(m).named_parameters()}
    check("qk_norm=False adds nothing",
          not any("q_norm" in k or "k_norm" in k for k in keys))


def main() -> int:
    for fn in (test_rope_layouts_are_really_different,
               test_half_style_matches_hf,
               test_reordered_weights_equivalence,
               test_qk_norm_is_per_head_over_head_dim,
               test_qwen_shaped_model_builds_and_runs,
               test_no_qk_norm_leaves_parameters_alone):
        print(fn.__name__)
        fn()
    print("\n" + ("FAILED: " + ", ".join(FAILED) if FAILED else "all passed"))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
