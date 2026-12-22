"""Tests for fast bf16 static-KV and batched generation (CPU + CUDA).

    python scripts/test_generate.py
"""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from substrate.config import ModelConfig
from substrate.model import SubstrateLM, build_model, left_pad_prompts, sample_token

FAILS = []


def check(cond: bool, msg: str):
    if cond:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILS.append(msg)


def _tiny_model(qk_norm: bool = False, seq_len: int = 1024, device: str = "cpu",
                dtype: torch.dtype = torch.float32) -> SubstrateLM:
    torch.manual_seed(0)
    m = SubstrateLM(
        ModelConfig(d_model=64, n_layers=4, n_heads=6, n_kv_heads=2,
                    seq_len=seq_len, vocab_size=256, nope_every=4,
                    qk_norm=qk_norm),
        native_gqa=False,
    ).eval()
    with torch.no_grad():
        for b in m.blocks:
            b.attn.wo.weight.normal_(0, 0.05)
            b.ffn.w_down.weight.normal_(0, 0.05)
    return m.to(device=device, dtype=dtype)


def test_device(device: str, dtype: torch.dtype):
    tag = f"{device}/{str(dtype).split('.')[-1]}"
    for qk_norm in (False, True):
        m = _tiny_model(qk_norm=qk_norm, device=device, dtype=dtype)
        ids = torch.tensor([[3, 17, 42, 9, 55]], device=device)
        # 1. Greedy generate vs full forward (crosses bucket boundary 256 when n=270)
        n = 270 if device == "cuda" else 32
        out = m.generate(ids, max_new_tokens=n, temperature=0.0, eos_id=None)
        gen = torch.cat(out, dim=1)
        if device == "cuda":
            out_e = m.generate(ids, max_new_tokens=n, temperature=0.0, eos_id=None,
                               use_cudagraph=False)
            gen_e = torch.cat(out_e, dim=1)
            check(bool((gen == gen_e).all().item()),
                  f"{tag} qk_norm={qk_norm}: CUDA graph({n}) matches eager exactly")
        if dtype == torch.float32 or not qk_norm:
            seq = torch.cat([ids, gen], dim=1)
            with torch.no_grad():
                full = m(seq)
            pred = full[:, ids.shape[1] - 1:-1, :].argmax(-1)
            check(bool((pred == gen).all().item()),
                  f"{tag} qk_norm={qk_norm}: generate({n}) matches full forward")

        # 2. Multi-turn reuse across varying prompt lengths
        ids2 = torch.tensor([[3, 17, 42, 9, 55, 88, 12, 13, 14]], device=device)
        out2 = m.generate(ids2, max_new_tokens=16, temperature=0.0, eos_id=None)
        gen2 = torch.cat(out2, dim=1)
        if device == "cuda":
            out2_e = m.generate(ids2, max_new_tokens=16, temperature=0.0, eos_id=None,
                                use_cudagraph=False)
            gen2_e = torch.cat(out2_e, dim=1)
            check(bool((gen2 == gen2_e).all().item()),
                  f"{tag} qk_norm={qk_norm}: multi-turn CUDA graph matches eager")
        if dtype == torch.float32 or not qk_norm:
            seq2 = torch.cat([ids2, gen2], dim=1)
            with torch.no_grad():
                full2 = m(seq2)
            pred2 = full2[:, ids2.shape[1] - 1:-1, :].argmax(-1)
            check(bool((pred2 == gen2).all().item()),
                  f"{tag} qk_norm={qk_norm}: multi-turn runner reuse matches full forward")

    # 3. Batched generate_batch vs generate (greedy) and early EOS retirement
    m = _tiny_model(qk_norm=False, device=device, dtype=dtype)
    ids = torch.tensor([[3, 17, 42, 9, 55]], device=device)
    ref = [int(t) for t in m.generate(ids, max_new_tokens=30, temperature=0.0, eos_id=None)]
    b_res = m.generate_batch(ids, max_new_tokens=30, num_return_sequences=6,
                             temperature=0.0, eos_id=None)
    check(all(seq == ref for seq in b_res["sequences"]),
          f"{tag}: generate_batch(single_prefill, N=6) matches generate()")

    # Multi-prompt batch with different prompts + EOS retirement + repetition penalty
    prompts = torch.tensor([
        [3, 17, 42, 9, 55],
        [99, 12, 7, 1, 20],
        [4, 5, 6, 7, 8],
        [200, 100, 50, 25, 12],
    ], device=device)
    refs_multi = [
        [int(t) for t in m.generate(prompts[i:i + 1], max_new_tokens=24,
                                    temperature=0.0, eos_id=ref[5],
                                    repetition_penalty=1.15)]
        for i in range(4)
    ]
    res_retire = m.generate_batch(prompts, max_new_tokens=24, temperature=0.0,
                                  eos_id=ref[5], repetition_penalty=1.15,
                                  retire_finished=True)
    res_noretire = m.generate_batch(prompts, max_new_tokens=24, temperature=0.0,
                                    eos_id=ref[5], repetition_penalty=1.15,
                                    retire_finished=False)
    check(res_retire["sequences"] == refs_multi and res_noretire["sequences"] == refs_multi,
          f"{tag}: generate_batch(multi-prompt, retire vs no-retire, rep_pen) matches single")

    # 4. Top-k + top-p sampling works batched without crashing
    torch.manual_seed(123)
    s_res = m.generate_batch(ids, max_new_tokens=20, num_return_sequences=8,
                             temperature=0.8, top_k=10, top_p=0.9, eos_id=1)
    check(len(s_res["sequences"]) == 8 and all(1 <= l <= 20 for l in s_res["lengths"]),
          f"{tag}: generate_batch(N=8, top_k=10, top_p=0.9) produces 8 valid sequences")

    # 4b. sample_token must handle NaN/Inf logits cleanly without CUDA device-side assert
    bad_logits = torch.zeros((2, 64), device=device, dtype=dtype)
    bad_logits[0, 3] = float("nan")
    bad_logits[1, 7] = float("inf")
    st_bad = sample_token(bad_logits, temperature=0.8, top_k=40, top_p=0.95)
    if device == "cuda":
        torch.cuda.synchronize()
    check(tuple(st_bad.shape) == (2, 1) and bool((st_bad >= 0).all().item()),
          f"{tag}: sample_token handles NaN/Inf logits cleanly")

    # 5. Ragged / left-padded multi-prompt batch matches single generate() per prompt
    ragged_seqs = [
        [3, 17, 42, 9, 55, 11, 22, 33, 44],
        [99, 12, 7],
        [4, 5, 6, 7, 8, 9],
        [200, 100],
    ]
    x_pad, p_lens = left_pad_prompts(ragged_seqs, pad_id=0)
    x_pad = x_pad.to(device)
    eos_tok = ref[5]
    refs_rag_probe = m.generate(
        torch.tensor([ragged_seqs[1]], dtype=torch.long, device=device),
        max_new_tokens=16, temperature=0.0, eos_id=None, repetition_penalty=1.15,
    )
    if len(refs_rag_probe) > 4:
        eos_tok = int(refs_rag_probe[4].item())
    refs_rag = [
        [int(t) for t in m.generate(
            torch.tensor([seq], dtype=torch.long, device=device),
            max_new_tokens=24, temperature=0.0, eos_id=eos_tok, repetition_penalty=1.15,
        )]
        for seq in ragged_seqs
    ]
    rag_ret = m.generate_batch(
        x_pad, max_new_tokens=24, num_return_sequences=2, temperature=0.0,
        eos_id=eos_tok, repetition_penalty=1.15, retire_finished=True, prompt_lens=p_lens,
    )
    rag_exp = [r for r in refs_rag for _ in range(2)]
    check(rag_ret["sequences"] == rag_exp,
          f"{tag}: generate_batch(ragged left-pad, rep=2, retire) matches single")
    if device == "cuda":
        rag_eager = m.generate_batch(
            x_pad, max_new_tokens=24, num_return_sequences=2, temperature=0.0,
            eos_id=eos_tok, repetition_penalty=1.15, retire_finished=False,
            use_cudagraph=False, prompt_lens=p_lens,
        )
        check(rag_eager["sequences"] == rag_exp,
              f"{tag}: generate_batch(ragged left-pad, eager, no-retire) matches single")

        # 6. Runner replacement frees previous StaticKVCache before allocating larger one
        m.clear_decode_cache()
        torch.cuda.reset_peak_memory_stats()
        _ = m.generate_batch(ids, max_new_tokens=16, num_return_sequences=4, temperature=0.0)
        p1 = torch.cuda.max_memory_allocated()
        _ = m.generate_batch(ids, max_new_tokens=256, num_return_sequences=8, temperature=0.0)
        p2 = torch.cuda.max_memory_allocated()
        m.clear_decode_cache()
        check(p2 < p1 * 3.5, f"{tag}: _get_runner replaces old cache cleanly (p1={p1}, p2={p2})")


def test_autocast_graph_replay():
    """Regression test: CUDA graph captured under outer autocast stays valid after
    temporary weight cache is freed/overwritten and weights move in place."""
    torch.manual_seed(0)
    m = _tiny_model(qk_norm=False, seq_len=1024, device="cuda", dtype=torch.float32)
    ids = torch.randint(0, 256, (1, 40), device="cuda")

    def _run(graph: bool, outer: bool):
        torch.manual_seed(1)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=outer)
        with torch.no_grad(), ctx:
            return m.generate_batch(
                ids, max_new_tokens=48, num_return_sequences=4,
                temperature=0.0, use_cudagraph=graph,
            )["sequences"]

    for outer in (False, True):
        m.clear_decode_cache()
        ref1 = _run(False, outer)
        got1 = _run(True, outer)
        junk = [torch.randn(1 << 18, device="cuda") for _ in range(16)]
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        del junk
        ref2 = _run(False, outer)
        got2 = _run(True, outer)
        check(got1 == ref1 and got2 == ref2,
              f"cuda/fp32 outer_autocast={outer}: graph matches eager across buffer reuse & weight update")
    m.clear_decode_cache()


def main() -> int:
    test_device("cpu", torch.float32)
    if torch.cuda.is_available():
        test_device("cuda", torch.bfloat16)
        test_autocast_graph_replay()
    print("\n" + (f"{len(FAILS)} FAILED" if FAILS else "all generate tests passed"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
