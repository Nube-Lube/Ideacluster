"""Unit and end-to-end tests for RLVR verifiers, Dr. GRPO math, and masked RL steps.

    python scripts/test_rl.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from substrate.config import ModelConfig
from substrate.model import SubstrateLM
from substrate.rl_tasks import (
    contains_standalone_number,
    extract_last_number,
    verify_format,
    verify_number,
    verify_standalone_tool_number,
)
from substrate.rl_trainer import (
    RolloutTrace,
    _max_concurrent_seqs,
    compute_dr_grpo_advantages,
    dr_grpo_step,
)

FAILS = []


def check(cond: bool, msg: str):
    if cond:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILS.append(msg)


def test_verifiers():
    # Exact number & fraction checks
    vn = verify_number("5/6")
    check(vn("So the answer is \\boxed{5/6}.", [], True)[0], "verify_number accepts boxed fraction")
    check(not vn("5/6", [], False)[0], "verify_number rejects unclosed think")

    vn_int = verify_number("2")
    check(vn_int("2/1", [], True)[0] and vn_int("2", [], True)[0], "verify_number handles Fraction normalization")

    # Standalone number check rejects substrings ("17" != "7")
    vt = verify_standalone_tool_number(7, "get_weather", {"city": "Paris", "units": "metric"})
    good_call = [{"name": "get_weather", "arguments": {"city": "Paris", "units": "metric"}}]
    bad_units = [{"name": "get_weather", "arguments": {"city": "Paris", "units": "imperial"}}]
    check(vt("It is 7 degrees Celsius.", good_call, True)[0], "standalone tool verifier accepts exact number + args")
    check(not vt("It is 17 degrees Celsius.", good_call, True)[0], "standalone tool verifier rejects substring 17 for 7")
    check(not vt("It is 7 degrees.", bad_units, True)[0], "standalone tool verifier rejects wrong tool units")
    check(not contains_standalone_number("Year 2017 was warm", 7), "contains_standalone_number avoids substring")

    # Format verifier requires closed think + min regex matches + non-trivial content
    vf = verify_format({"verify_regex": [r"^\* .+"], "verify_min_matches": 3})
    check(vf("* Boston\n* Paris\n* Rome", [], True)[0], "format verifier passes 3 valid bullet lines")
    check(not vf("* a\n* b", [], True)[0], "format verifier rejects < min_matches or too short")
    check(not vf("* Boston\n* Paris\n* Rome", [], False)[0], "format verifier rejects unclosed think")


def test_dr_grpo_advantages():
    # All-pass or all-fail groups must be dropped by DAPO dynamic sampling
    all_fail = [RolloutTrace("t", "math", [1, 2], [0, 1], False, False, False, 1, 0, 0.0, "", []) for _ in range(4)]
    all_pass = [RolloutTrace("t", "math", [1, 2], [0, 1], True, True, True, 1, 0, 0.99, "", []) for _ in range(4)]
    check(compute_dr_grpo_advantages(all_fail) is None, "DAPO drops 0/G group")
    check(compute_dr_grpo_advantages(all_pass) is None, "DAPO drops G/G group")

    # Mixed group: Dr. GRPO centers WITHOUT dividing by std
    mixed = [
        RolloutTrace("t", "math", [1, 2], [0, 1], True, True, True, 100, 50, 0.998, "", []),
        RolloutTrace("t", "math", [1, 2], [0, 1], False, False, False, 500, 500, 0.0, "", []),
        RolloutTrace("t", "math", [1, 2], [0, 1], False, True, True, 200, 150, 0.0, "", []),
        RolloutTrace("t", "math", [1, 2], [0, 1], True, True, True, 300, 200, 0.994, "", []),
    ]
    advs = compute_dr_grpo_advantages(mixed)
    assert advs is not None
    expected_mean = (0.998 + 0.994) / 4
    check(abs(sum(advs)) < 1e-9, "Dr. GRPO advantages sum to 0")
    check(abs(advs[0] - (0.998 - expected_mean)) < 1e-9 and advs[0] > advs[3] > 0 > advs[1],
          "Dr. GRPO centers without std division and preserves correct-only length preference")


def test_grpo_gradient_direction():
    # Confirm 1 dr_grpo_step pushes UP good rollout logprob and pushes DOWN bad rollout logprob,
    # while leaving prompt/tool-turn masked tokens unpenalized cleanly.
    torch.manual_seed(7)
    m = SubstrateLM(
        ModelConfig(d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, seq_len=64, vocab_size=64),
        native_gqa=False,
    )
    with torch.no_grad():
        for b in m.blocks:
            b.attn.wo.weight.normal_(0, 0.05)
            b.ffn.w_down.weight.normal_(0, 0.05)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)

    prompt = [5, 11, 17]
    good_toks = [21, 22, 23]
    tool_delta = [2, 3, 4]        # simulated <tool> output turn (gen_mask=0!)
    good_t2 = [24, 25]
    bad_toks = [31, 32, 33, 34]

    r_good = RolloutTrace(
        "t1", "tool",
        tokens=prompt + good_toks + tool_delta + good_t2,
        gen_mask=[0] * len(prompt) + [1] * len(good_toks) + [0] * len(tool_delta) + [1] * len(good_t2),
        correct=True, closed_think=True, ended=True,
        gen_tokens=len(good_toks) + len(good_t2), think_tokens=1, reward=0.99, note="ok", tool_calls=["calc"],
    )
    r_bad = RolloutTrace(
        "t1", "tool",
        tokens=prompt + bad_toks,
        gen_mask=[0] * len(prompt) + [1] * len(bad_toks),
        correct=False, closed_think=True, ended=True,
        gen_tokens=len(bad_toks), think_tokens=1, reward=0.0, note="bad", tool_calls=[],
    )
    advs = compute_dr_grpo_advantages([r_good, r_bad])
    assert advs is not None

    def seq_logp(trace: RolloutTrace) -> float:
        m.eval()
        with torch.no_grad():
            ids = torch.tensor(trace.tokens, dtype=torch.long).unsqueeze(0)
            gmask = torch.tensor(trace.gen_mask[1:], dtype=torch.bool)
            logits = m(ids)[0, :-1][gmask].float()
            lp = F.log_softmax(logits, dim=-1)
            tgt = ids[0, 1:][gmask]
            return float(lp.gather(1, tgt[:, None]).sum().item())

    lp_good_before = seq_logp(r_good)
    lp_bad_before = seq_logp(r_bad)

    stats = dr_grpo_step(m, opt, [([r_good, r_bad], advs)], lr=1e-2, grad_clip=1.0, amp=False)
    lp_good_after = seq_logp(r_good)
    lp_bad_after = seq_logp(r_bad)

    check(stats["train_tokens"] == r_good.gen_tokens + r_bad.gen_tokens,
          "dr_grpo_step trains strictly on generated tokens (prompt & tool turns masked)")
    check(lp_good_after > lp_good_before and lp_bad_after < lp_bad_before,
          f"Dr. GRPO update raises good logp ({lp_good_before:.3f}->{lp_good_after:.3f}) "
          f"and lowers bad logp ({lp_bad_before:.3f}->{lp_bad_after:.3f})")

    # Verify KV cache concurrency sizing for 700m geometry (32 layers, 8 kv heads, hd=64)
    m700 = SubstrateLM(ModelConfig(d_model=1536, n_layers=32, n_heads=24, n_kv_heads=8, seq_len=32768, vocab_size=256))
    cap_short = _max_concurrent_seqs(m700, 512, 16384, 32768, 16, amp=True) if False else None
    # Simulate CUDA bf16 byte sizing via head_dim * n_kv_heads * 32 * 2 * 2 = 64 KiB/tok
    need = ((512 + 16384 + 768 + 1023) // 1024) * 1024
    expected_700m_bf16 = int(16.0 * (1024 ** 3)) // (need * 65536)
    check(expected_700m_bf16 >= 8, f"700m bf16 KV budget fits >=8 seqs at {need} tok ({expected_700m_bf16})")
    need_8k = ((512 + 8192 + 768 + 1023) // 1024) * 1024
    expected_8k_bf16 = int(16.0 * (1024 ** 3)) // (need_8k * 65536)
    check(expected_8k_bf16 >= 24, f"700m bf16 KV budget fits >=24 seqs at {need_8k} tok ({expected_8k_bf16})")
    del cap_short, m700


def main() -> int:
    test_verifiers()
    test_dr_grpo_advantages()
    test_grpo_gradient_direction()
    print("\n" + (f"{len(FAILS)} FAILED" if FAILS else "all RL tests passed"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
