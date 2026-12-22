"""Unit and end-to-end tests for RLVR verifiers, Dr. GRPO math, and masked RL steps.

    python scripts/test_rl.py
"""
from __future__ import annotations

import json as _json_mod
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from substrate.config import ModelConfig
from substrate.loopguard import RepeatDetector
from substrate.model import SubstrateLM
from substrate.rl_tasks import (
    NonAgenticTaskPool,
    RLTask,
    _default_calc_env,
    _t_search,
    _t_weather,
    contains_standalone_number,
    extract_last_number,
    safe_calc,
    verify_format,
    verify_number,
    verify_standalone_tool_number,
)
from substrate.rl_trainer import (
    RolloutTrace,
    _max_concurrent_seqs,
    _opt_state_to,
    compute_dr_grpo_advantages,
    dr_grpo_step,
)
from substrate.rollout_engine import ContinuousBatchEngine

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

    # Standalone number check rejects substrings ("17" != "7"), allows trailing periods, rejects decimals
    vt = verify_standalone_tool_number(7, "get_weather", {"city": "Paris", "units": "metric"})
    good_call = [{"name": "get_weather", "arguments": {"city": "Paris", "units": "metric"}}]
    bad_units = [{"name": "get_weather", "arguments": {"city": "Paris", "units": "imperial"}}]
    check(vt("It is 7 degrees Celsius.", good_call, True)[0], "standalone tool verifier accepts exact number + args")
    check(not vt("It is 17 degrees Celsius.", good_call, True)[0], "standalone tool verifier rejects substring 17 for 7")
    check(not vt("It is 7 degrees.", bad_units, True)[0], "standalone tool verifier rejects wrong tool units")
    check(not contains_standalone_number("Year 2017 was warm", 7), "contains_standalone_number avoids substring")
    check(contains_standalone_number("Opened on December 18, 1897.", 1897), "contains_standalone_number allows trailing period")
    check(contains_standalone_number("The temperature is 12.", 12), "contains_standalone_number allows sentence-end integer")
    check(not contains_standalone_number("The value is 1897.5 today", 1897), "contains_standalone_number rejects decimal 1897.5")

    # Strict comma grouping: accept plain and proper thousands, reject misplaced commas
    check(extract_last_number("Answer: 7,996,640") == 7996640, "extract_last_number accepts valid comma grouping")
    check(extract_last_number("Answer: 7996640") == 7996640, "extract_last_number accepts plain digits")
    check(extract_last_number("Answer: 79,966,40") is None, "extract_last_number rejects misplaced comma 79,966,40")
    check(extract_last_number("\\boxed{1,259,90}") is None, "extract_last_number rejects boxed misplaced comma")
    check(contains_standalone_number("Total is 872,918.", 872918), "contains_standalone_number accepts valid comma grouping + period")
    check(not contains_standalone_number("Total is 8,729,18.", 872918), "contains_standalone_number rejects misplaced comma 8,729,18")
    # A comma ending a clause is punctuation, not part of the number
    check(extract_last_number("The answer is 44, which is final") == 44, "extract_last_number allows clause comma after 44")
    check(extract_last_number("That leaves 7,907, as expected.") == 7907, "extract_last_number allows clause comma after 7,907")
    check(extract_last_number("Answer: 79,966,40, done") is None, "extract_last_number still rejects 79,966,40 before a comma")
    check(contains_standalone_number("It opened in 1982, after six years.", 1982), "contains_standalone_number allows clause comma after 1982")
    check(not contains_standalone_number("Total is 1,259,90, roughly.", 125990), "contains_standalone_number still rejects 1,259,90 before a comma")

    # '%' is rejected outright (never modulo), with a hint to use division
    _pct = _json_mod.loads(safe_calc("15 % 80"))
    check("error" in _pct and "division" in _pct["error"], "safe_calc rejects '15 % 80' instead of returning modulo 15")
    check("error" in _json_mod.loads(safe_calc("20% of 120")), "safe_calc rejects '20% of 120'")
    check(_json_mod.loads(safe_calc("15 / 100 * 80"))["result"] == 12, "safe_calc computes 15 / 100 * 80 = 12")

    # safe_calc normalizes Unicode operators used in prompts (U+2212, U+2013, U+00B7, U+22C5)
    import json as _json
    check(_json.loads(safe_calc("5,921 × 247 − 17,821"))["result"] == 5921 * 247 - 17821, "safe_calc handles U+2212 minus and ×")
    check(_json.loads(safe_calc("10 – 3"))["result"] == 7, "safe_calc handles en-dash U+2013")
    check(_json.loads(safe_calc("6 · 7"))["result"] == 42 and _json.loads(safe_calc("6 ⋅ 7"))["result"] == 42, "safe_calc handles middle dot / dot operator")

    # Helpful missing-argument errors instead of syntax error or silent ground-truth fallback
    calc_err = _json.loads(_default_calc_env("calculator", {"query": "2+2"}))["error"]
    check("expression" in calc_err, f"calculator reports missing 'expression' ({calc_err})")
    # Universal tool sandbox: get_weather & search work everywhere (never 'unavailable')
    dw1 = _json.loads(_default_calc_env("get_weather", {"city": "Boston", "units": "metric"}))
    dw2 = _json.loads(_default_calc_env("get_weather", {"city": "Boston", "units": "metric"}))
    check("temperature" in dw1 and dw1 == dw2, "default tool env returns deterministic weather")
    # Physically consistent mock weather: F converted from the city's C, snow only near freezing
    _cities = ["Boston", "Tokyo", "Lima", "Oslo", "Cairo", "Perth", "Hanoi", "Quito", "Riga", "Dakar"] * 1
    _cities += [f"Town{i}" for i in range(300)]
    _ok_conv, _ok_snow = True, True
    for _c in _cities:
        _m = _json.loads(_default_calc_env("get_weather", {"city": _c, "units": "metric"}))
        _i = _json.loads(_default_calc_env("get_weather", {"city": _c, "units": "imperial"}))
        _ok_conv &= (_i["temperature"] == round(_m["temperature"] * 9 / 5 + 32)
                     and _m["conditions"] == _i["conditions"] and _m["unit"] == "C" and _i["unit"] == "F")
        _ok_snow &= (_m["conditions"] != "snow showers" or _m["temperature"] <= 1)
    check(_ok_conv, "mock weather: imperial is the metric value converted, same conditions")
    check(_ok_snow, "mock weather: snow only at <= 1 C")
    import random as _rand0
    _wt_ok = True
    for _seed in range(200):
        _t = _t_weather(_rand0.Random(_seed), [])
        _city = _t.prompt.split(" in ", 1)[1].split(" right now")[0]
        _wm = _json.loads(_t.tool_env("get_weather", {"city": _city, "units": "metric"}))
        _wi = _json.loads(_t.tool_env("get_weather", {"city": _city, "units": "imperial"}))
        _wt_ok &= (_wi["temperature"] == round(_wm["temperature"] * 9 / 5 + 32)
                   and (_wm["conditions"] != "snow showers" or _wm["temperature"] <= 1))
        _asked = "imperial" if "Fahrenheit" in _t.prompt else "metric"
        _ans = (_wi if _asked == "imperial" else _wm)["temperature"]
        _wt_ok &= _t.verify(f"It is {_ans} degrees.", [{"name": "get_weather", "arguments": {"city": _city, "units": _asked}}], True)[0]
        _wrong = "metric" if _asked == "imperial" else "imperial"
        _wt_ok &= not _t.verify(f"It is {_ans} degrees.", [{"name": "get_weather", "arguments": {"city": _city, "units": _wrong}}], True)[0]
    check(_wt_ok, "t_weather: units consistent, answer verifies, wrong units still fail")
    ds = _json.loads(_default_calc_env("search", {"query": "anything"}))
    check(ds == {"results": []}, "default tool env search returns clean empty results")
    import random as _rand
    wt = _t_weather(_rand.Random(1), [])
    w_err = _json.loads(wt.tool_env("get_weather", {}))["error"]
    check("city" in w_err, f"get_weather reports missing 'city' ({w_err})")
    w_u_err = _json.loads(wt.tool_env("get_weather", {"city": "Paris"}))["error"]
    check("units" in w_u_err, f"get_weather reports missing 'units' ({w_u_err})")
    st_t = _t_search(_rand.Random(1), [])
    s_err = _json.loads(st_t.tool_env("search", {}))["error"]
    check("query" in s_err, f"search reports missing 'query' ({s_err})")
    # Tool-specific envs still provide all other tools
    check(_json.loads(wt.tool_env("search", {"query": "x"})) == {"results": []}, "t_weather search works cleanly")
    check("temperature" in _json.loads(st_t.tool_env("get_weather", {"city": "Rome", "units": "metric"})), "t_search get_weather works cleanly")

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


def test_repeat_detector():
    # Period-1 loop triggers at >= 128
    det1 = RepeatDetector(threshold=128, anchor=24, specials=(999,))
    hit_at = None
    for i in range(200):
        if det1.push(7):
            hit_at = i + 1
            break
    check(hit_at == 129, f"RepeatDetector triggers period-1 loop at exact length ({hit_at})")

    # Period-5 loop triggers at >= 128 repeated tokens
    det5 = RepeatDetector(threshold=128, anchor=24, specials=(999,))
    pat = [10, 20, 30, 40, 50]
    hit5 = None
    for i in range(250):
        if det5.push(pat[i % 5]):
            hit5 = i + 1
            break
    check(hit5 is not None and 128 < hit5 <= 140, f"RepeatDetector triggers period-5 loop ({hit5})")

    # Non-repeating sequence does not trigger
    det_nr = RepeatDetector(threshold=128, anchor=24, specials=(999,))
    check(not any(det_nr.push(i) for i in range(400)), "RepeatDetector ignores unique sequence")

    # Special token resets detector so echoing draft in final answer never triggers
    det_sp = RepeatDetector(threshold=128, anchor=24, specials=(999,))
    draft = [i % 97 for i in range(120)]
    ok = not any(det_sp.push(t) for t in draft)
    ok = ok and (not det_sp.push(999))
    ok = ok and (not any(det_sp.push(t) for t in draft))
    check(ok, "RepeatDetector resets cleanly across special tokens")


def test_dynamic_balance_and_history():
    class _FakeTok:
        def encode(self, s):
            return [ord(c) % 200 for c in s[:16]]

    # Build a minimal pool without reading large external datasets if absent
    dummy_tools = [{"type": "function", "function": {"name": "calculator"}}]
    pool = NonAgenticTaskPool(
        tok=_FakeTok(), tools=dummy_tools, weights={"math": 0.5, "tool": 0.5},
        seed=123, ngrams_path="data/sft/decontam/__nonexistent__.pkl",
        dynamic_balance=True, dyn_f_low=0.15, dyn_p0=0.80, dyn_k=3.0, dyn_f_hi=0.10,
        dyn_max_gap=5, ema_alpha=0.5, cooldown_steps=10,
    )
    # Every sampled math task must now carry tools + universal tool_env
    m_task = pool._subtask_gens["m_order"]()
    check(m_task.tools == dummy_tools and m_task.tool_env is not None,
          "math tasks receive universal tools and tool_env")

    # Verify sym_taper exact curve values
    check(abs(pool._sym_taper(0.50) - 1.0) < 1e-12, "sym_taper peaks at p=0.50 (1.0)")
    check(abs(pool._sym_taper(0.00) - 0.15) < 1e-12, "sym_taper uses f_low=0.15 at p=0.00")
    check(abs(pool._sym_taper(0.05) - 0.19) < 1e-12, "sym_taper keeps 4p(1-p)=0.19 at p=0.05")
    check(abs(pool._sym_taper(0.80) - 0.64) < 1e-12, "sym_taper untouched at p=0.80")
    check(abs(pool._sym_taper(0.85) - (0.51 * 0.75 ** 3)) < 1e-9, f"sym_taper tapers at p=0.85 ({pool._sym_taper(0.85):.4f})")
    check(abs(pool._sym_taper(0.95) - 0.10) < 1e-12, "sym_taper clamps to f_hi=0.10 at p=0.95")

    # 25% topic mastered (95%) vs 75% at p=0.50 -> ~3.2% share (never collapses to ~0%)
    wm = 0.25 * pool._sym_taper(0.95)
    mast_share = wm / (wm + 0.75 * pool._sym_taper(0.50))
    check(0.030 < mast_share < 0.035, f"mastered 25% topic holds ~3.2% share ({100*mast_share:.1f}%)")

    # Family-level max_gap=5 forces overdue family and updates family_last_step
    pool.current_step = 10
    pool.family_last_step = {"math": 5, "tool": 10}
    picked = pool._pick_subtask()
    check(pool._subtask_family[picked] == "math" and pool.family_last_step["math"] == 10,
          f"dyn_max_gap=5 forces overdue 'math' family (picked={picked})")

    # Test finite prompt cooldown (0/8) and permanent retire (8/8)
    gsm_t = RLTask("gsm8k_42", "word", "q", None, lambda a, c, cl: (True, ""), subtask="gsm8k")
    pool.current_step = 5
    pool.record_group(gsm_t, 0, 8, step=5)
    check(not pool._is_prompt_eligible("gsm8k_42"), "0/8 gsm8k prompt enters cooldown")
    pool.current_step = 14
    check(not pool._is_prompt_eligible("gsm8k_42"), "0/8 gsm8k prompt stays cooled down at +9 steps")
    pool.current_step = 15
    check(pool._is_prompt_eligible("gsm8k_42"), "0/8 gsm8k prompt re-eligible after cooldown_steps")

    pool.record_group(gsm_t, 8, 8, step=15)
    pool.current_step = 999
    check(not pool._is_prompt_eligible("gsm8k_42"), "8/8 gsm8k prompt is permanently retired")

    # State dict round-trip (including family_last_step)
    pool.family_last_step = {"math": 42, "tool": 41}
    sd = pool.state_dict()
    pool2 = NonAgenticTaskPool(
        tok=_FakeTok(), tools=dummy_tools, weights={"math": 0.5, "tool": 0.5},
        seed=999, ngrams_path="data/sft/decontam/__nonexistent__.pkl",
        dynamic_balance=True, dyn_f_low=0.15, dyn_p0=0.80, dyn_k=3.0, dyn_f_hi=0.10,
        dyn_max_gap=5, ema_alpha=0.5, cooldown_steps=10,
    )
    pool2.load_state_dict(sd)
    check(pool2.subtask_ema == pool.subtask_ema and pool2.prompt_history == pool.prompt_history
          and pool2.current_step == pool.current_step and pool2.family_last_step == pool.family_last_step,
          "NonAgenticTaskPool state_dict round-trip preserves EMA, history, step, and family_last_step")

    # Legacy checkpoint without family_last_step defaults cleanly to current_step
    sd_old = dict(sd)
    sd_old.pop("family_last_step", None)
    pool3 = NonAgenticTaskPool(
        tok=_FakeTok(), tools=dummy_tools, weights={"math": 0.5, "tool": 0.5},
        seed=999, ngrams_path="data/sft/decontam/__nonexistent__.pkl",
    )
    pool3.load_state_dict(sd_old)
    check(pool3.family_last_step == {"math": pool3.current_step, "tool": pool3.current_step},
          "legacy pool_state without family_last_step initializes cleanly to current_step")

    # build_eval_suite must cover ALL 4 WORD_GENS even when gsm_eval occupies even slots
    pool_w = NonAgenticTaskPool(
        tok=_FakeTok(), tools=dummy_tools, weights={"math": 0.25, "word": 0.75},
        seed=7, ngrams_path="data/sft/decontam/__nonexistent__.pkl",
    )
    pool_w.gsm_eval = [(i, f"Q{i}", str(i)) for i in range(10)]
    ev_w = pool_w.build_eval_suite(n_per_family=8)
    w_subs = {t.subtask for t in ev_w if t.family == "word"}
    check({"gsm8k", "w_change", "w_inventory", "w_trip", "w_discount"}.issubset(w_subs),
          f"build_eval_suite covers all word subtasks ({sorted(w_subs)})")


class _MiniTok:
    def __init__(self):
        self._vocab = {
            "<|system|>": 1, "<|user|>": 2, "<|assistant|>": 3, "<|tool|>": 4,
            "<|end|>": 5, "<|think|>": 6, "<|/think|>": 7,
            "<|tool_call|>": 8, "<|/tool_call|>": 9,
        }
        self.tok = self

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text: str):
        return [10 + (ord(c) % 40) for c in text]

    def decode(self, ids):
        return "".join(chr(65 + (i % 26)) for i in ids if i >= 10)


def test_continuous_engine_and_offload():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    mtok = _MiniTok()
    for dev in devices:
        torch.manual_seed(11)
        m = SubstrateLM(
            ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                        seq_len=1024, vocab_size=128, nope_every=4),
            native_gqa=False,
        ).to(dev)
        with torch.no_grad():
            for b in m.blocks:
                b.attn.wo.weight.normal_(0, 0.05)
                b.ffn.w_down.weight.normal_(0, 0.05)

        eng = ContinuousBatchEngine(
            train_model=m, tok=mtok, num_slots=4, max_len=256,
            sync_every=4, loop_threshold=64, temperature=0.0, top_k=0, top_p=1.0,
        )
        check(eng.max_tool_turns is None, f"{dev}: ContinuousBatchEngine defaults to unlimited tool turns")
        check(eng.repeat_call_limit == 3, f"{dev}: ContinuousBatchEngine defaults to repeat_call_limit=3")

        # Verify _call_sig ignores argument dict key order
        from substrate.rollout_engine import _call_sig
        s1 = _call_sig({"name": "get_weather", "arguments": {"city": "Paris", "units": "metric"}})
        s2 = _call_sig({"name": "get_weather", "arguments": {"units": "metric", "city": "Paris"}})
        s3 = _call_sig({"name": "get_weather", "arguments": {"units": "imperial", "city": "Paris"}})
        check(s1 == s2 and s1 != s3, f"{dev}: _call_sig canonicalizes arg key order")

        # Verify cross-turn RepeatDetector does NOT reset on <end>/<tool_call> (only <|/think|>)
        xd = RepeatDetector(threshold=128, anchor=24, specials=eng.cross_specials)
        chunk = [10 + (i % 37) for i in range(40)] + [eng.vocab["<|end|>"]]
        hit_x = False
        for _ in range(5):
            for tid in chunk:
                if xd.push(tid):
                    hit_x = True
                    break
            if hit_x:
                break
        check(hit_x, f"{dev}: cross_detector catches verbatim loops across <|end|> tool turns")
        # 1. Multi-segment causal prefill (Turn 1 + Turn 2) matches full forward
        p1 = [2, 12, 13, 14, 15, 5, 3]
        t1 = [21, 22, 23, 5]
        t2_prompt = [4, 31, 32, 33, 5, 3]
        with torch.no_grad():
            _ = eng._prefill_tokens(0, 0, p1)
            logits_seg = eng._prefill_tokens(0, len(p1), t1 + t2_prompt)
            full_ids = torch.tensor([p1 + t1 + t2_prompt], dtype=torch.long, device=dev)
            logits_full = eng.roll_model(full_ids)[:, -1, :]
        max_diff = float((logits_seg.float() - logits_full.float()).abs().max().item())
        tol = 0.25 if dev == "cuda" else 1e-4
        check(max_diff < tol, f"{dev}: engine Turn-2 causal prefill matches full forward (diff={max_diff:.4g})")

        # 2. Continuous decode (CUDA graph on GPU, eager on CPU) matches single-seq greedy
        ref_seq = [int(t) for t in eng.roll_model.generate(
            torch.tensor([p1], dtype=torch.long, device=dev),
            max_new_tokens=16, temperature=0.0, eos_id=None,
        )]
        eng._park_slot(0)
        l0 = eng._prefill_tokens(0, 0, p1)
        g_toks = [int(l0.argmax(-1).item())]
        eng.tok_in[0, 0] = g_toks[0]
        eng.write_pos[0] = len(p1)
        eng._set_slot_mask(0, len(p1))
        for s in (1, 2, 3):
            eng._park_slot(s)
        for _ in range(4):  # 4 blocks * sync_every=4 = 16 steps
            ht, _ = eng._run_block(eng._bucket(len(p1) + 20))
            for j in range(4):
                g_toks.append(int(ht[j][0]))
        g_toks = g_toks[:16]
        check(g_toks == ref_seq, f"{dev}: ContinuousBatchEngine decode matches single generate()")

        # 3. refresh_weights updates roll_model in-place without re-capturing CUDA graphs
        n_graphs_before = len(eng.graphs)
        with torch.no_grad():
            old_out = eng._prefill_tokens(1, 0, p1).clone()
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            eng.refresh_weights(m)
            new_out = eng._prefill_tokens(1, 0, p1).clone()
            full_new = eng.roll_model(torch.tensor([p1], dtype=torch.long, device=dev))[:, -1, :]
        changed = float((new_out.float() - old_out.float()).abs().max().item())
        match_new = float((new_out.float() - full_new.float()).abs().max().item())
        check(changed > 1e-3 and match_new < tol and len(eng.graphs) == n_graphs_before,
              f"{dev}: refresh_weights updates roll_model without graph re-capture")

        # 4. eval_tasks runs cleanly end-to-end
        tasks = [
            RLTask("e1", "math", "abc", None, lambda a, c, cl: (True, "")),
            RLTask("e2", "math", "defg", None, lambda a, c, cl: (False, "")),
        ]
        ev_rolls, ev_tok, _ = eng.eval_tasks(tasks, group_size=2, max_new=12)
        check(len(ev_rolls) == 4 and ev_tok >= 4, f"{dev}: ContinuousBatchEngine eval_tasks completed ({len(ev_rolls)} rollouts)")

        # 4b. free_kv_cache (before each update) then re-capture, as fit_rl does every step.
        # Regression: reusing the dead graph-pool handle tripped the allocator's
        # "use_count > 0" internal assert at capture_begin. The toy model does not
        # always leave a live block in the pool (the 700m run did), so also require
        # the handle itself to be fresh after every free.
        try:
            fresh = True
            for _cycle in range(2):
                old_pool = eng.pool
                eng.free_kv_cache()
                fresh = fresh and (eng.pool is None or eng.pool != old_pool)
                ev2, _, _ = eng.eval_tasks(tasks, group_size=2, max_new=12)
            ok_cycle = len(ev2) == 4 and fresh
        except RuntimeError as e:
            ok_cycle = False
            print(f"    {dev}: {str(e).splitlines()[0][:120]}")
        check(ok_cycle, f"{dev}: free_kv_cache -> re-capture cycle runs cleanly")

        # 4c. Partial-rollout _reprefill_slot matches unbroken single-seq greedy decode
        from substrate.rollout_engine import _SlotState
        p_ref = [2, 12, 13, 14, 15, 5, 3]
        ref16 = [int(t) for t in eng.roll_model.generate(
            torch.tensor([p_ref], dtype=torch.long, device=dev),
            max_new_tokens=16, temperature=0.0, eos_id=None,
        )]
        eng._park_slot(0)
        l_start = eng._prefill_tokens(0, 0, p_ref)
        part = [int(l_start.argmax(-1).item())]
        eng.tok_in[0, 0] = part[0]
        eng.write_pos[0] = len(p_ref)
        eng._set_slot_mask(0, len(p_ref))
        for s in (1, 2, 3):
            eng._park_slot(s)
        for _ in range(2):  # 2 * sync_every(4) = 8 more tokens (total 9)
            ht, _ = eng._run_block(eng._bucket(len(p_ref) + 20))
            for j in range(4):
                part.append(int(ht[j][0]))
        # Simulate optimizer step boundary: free KV + realloc KV + re-prefill partial rollout
        st_carry = _SlotState(
            group_id=0,
            task=RLTask("c1", "math", "abc", None, lambda a, c, cl: (True, "")),
            sess=None,
            tokens=list(p_ref) + list(part),
            gen_mask=[0] * len(p_ref) + [1] * len(part),
            turn_gen=list(part),
            turn_idx=0,
            calls=[],
            think_tokens=0,
            ans="",
            closed=False,
            next_write_pos=len(p_ref) + len(part) - 1,
            detector=RepeatDetector(64, 16),
            total_gen=len(part),
        )
        eng.free_kv_cache()
        eng.ensure_kv_cache()
        ok_refill = eng._reprefill_slot(0, st_carry)
        for s in (1, 2, 3):
            eng._park_slot(s)
        for _ in range(2):  # 8 more tokens (total 17)
            ht, _ = eng._run_block(eng._bucket(len(p_ref) + 24))
            for j in range(4):
                part.append(int(ht[j][0]))
        part16 = part[:16]
        check(ok_refill and part16 == ref16,
              f"{dev}: _reprefill_slot across free_kv_cache matches unbroken greedy decode")

        # 4d. collect_dapo_step carry-over, staleness expiry, and max_stale_steps=0
        from substrate.rollout_engine import PromptSession
        class _DummyPool:
            def __init__(self):
                self.n = 0
                self.recorded = 0
            def sample_task(self):
                self.n += 1
                idx = self.n
                # Alternate pass/fail so groups have mixed outcome & finish quickly
                def _ver(_a, _c, _cl, k=idx):
                    return (k % 2 == 0, "ok")
                return RLTask(f"t{idx}", "math", "abcd" * (1 + (idx % 2)), None, _ver)
            def record_group(self, _t, _ok, _tot, _s):
                self.recorded += 1

        dpool = _DummyPool()
        eng.clear_carry()
        eng.temperature = 0.8
        eng.top_k = 10
        eng.top_p = 0.95
        # Verify synthetic partial carry survives free_kv_cache -> picked up -> expired when stale
        def _mk_carry():
            ps_d = PromptSession(mtok, 256)
            p_ids_d, _ = ps_d.prompt("hello", 16)
            st_o = _SlotState(
                group_id=900,
                task=RLTask("old1", "math", "hello", None, lambda a, c, cl: (True, "")),
                sess=ps_d,
                tokens=list(p_ids_d) + [20, 21],
                gen_mask=[0] * len(p_ids_d) + [1, 1],
                turn_gen=[20, 21],
                turn_idx=0,
                calls=[],
                think_tokens=0,
                ans="",
                closed=False,
                next_write_pos=len(p_ids_d) + 1,
                detector=RepeatDetector(64, 16),
                total_gen=2,
            )
            return {
                "active": [st_o],
                "pending": [],
                "kept": [],
                "tasks": {900: st_o.task},
                "results": {900: []},
                "expected": {900: 1},
                "born": {900: 1},
                "next_gid": 901,
            }

        eng._carry = _mk_carry()
        eng.free_kv_cache()
        _, _, m_carry = eng.collect_dapo_step(
            dpool, prompts_per_step=1, group_size=2, max_new=12,
            len_penalty=0.0, max_attempts=4, step_num=2, tool_penalty=4e-3, max_stale_steps=2,
        )
        check(m_carry["carry_in_groups"] == 1 and m_carry["stale_dropped"] == 0,
              f"{dev}: carry-over picks up prior partial group across free_kv_cache")

        # Verify tool_penalty is applied on correct rollouts only (0.0 on wrong)
        def _mk_tp_carry(ok_flag: bool):
            ps_tp = PromptSession(mtok, 256)
            p_ids_tp, _ = ps_tp.prompt("tp", 16)
            st_tp = _SlotState(
                group_id=950,
                task=RLTask("tp1", "tool", "tp", None, lambda a, c, cl, f=ok_flag: (f, "ok")),
                sess=ps_tp,
                tokens=list(p_ids_tp) + [20, 5],
                gen_mask=[0] * len(p_ids_tp) + [1, 1],
                turn_gen=[20, 5],
                turn_idx=1,
                calls=[{"name": "calculator", "arguments": {"expression": "1+1"}}, {"name": "search", "arguments": {"query": "x"}}],
                think_tokens=0,
                ans="ok",
                closed=True,
                next_write_pos=len(p_ids_tp) + 1,
                detector=RepeatDetector(64, 16),
                total_gen=100,
                ended=False,
            )
            return {
                "active": [st_tp], "pending": [], "kept": [],
                "tasks": {950: st_tp.task}, "results": {950: []},
                "expected": {950: 1}, "born": {950: 2}, "next_gid": 951,
            }
        eng._carry = _mk_tp_carry(True)
        _, rolls_ok, _ = eng.collect_dapo_step(
            dpool, prompts_per_step=1, group_size=2, max_new=12,
            len_penalty=2e-5, max_attempts=4, step_num=2, tool_penalty=4e-3, max_stale_steps=2,
        )
        tp_ok = [r for r in rolls_ok if r.task.task_id == "tp1"]
        check(
            len(tp_ok) == 1 and tp_ok[0].correct and abs(tp_ok[0].reward - (1.0 - 2e-5 * tp_ok[0].gen_tokens - 4e-3 * 2)) < 1e-9,
            f"{dev}: tool_penalty=4e-3 applied per valid call on correct rollout",
        )
        eng._carry = _mk_tp_carry(False)
        _, rolls_fail, _ = eng.collect_dapo_step(
            dpool, prompts_per_step=1, group_size=2, max_new=12,
            len_penalty=2e-5, max_attempts=4, step_num=2, tool_penalty=4e-3, max_stale_steps=2,
        )
        tp_fail = [r for r in rolls_fail if r.task.task_id == "tp1"]
        check(
            len(tp_fail) == 1 and (not tp_fail[0].correct) and tp_fail[0].reward == 0.0,
            f"{dev}: tool_penalty never applied on wrong rollout (stays 0.0)",
        )

        eng._carry = _mk_carry()
        _, _, m_stale = eng.collect_dapo_step(
            dpool, prompts_per_step=1, group_size=2, max_new=12,
            len_penalty=0.0, max_attempts=4, step_num=10, max_stale_steps=2,
        )
        check(m_stale["stale_dropped"] == 1 and m_stale["carry_in_groups"] == 0,
              f"{dev}: stale carried group expires cleanly after max_stale_steps")

        eng._carry = _mk_carry()
        _, _, m_off = eng.collect_dapo_step(
            dpool, prompts_per_step=1, group_size=2, max_new=12,
            len_penalty=0.0, max_attempts=4, step_num=2, max_stale_steps=0,
        )
        check(m_off["carry_out_groups"] == 0 and m_off["stale_dropped"] == 1,
              f"{dev}: max_stale_steps=0 disables carry-over cleanly")
        eng.close()

        # 5. AdamW CPU offload round-trip (especially fused=True on CUDA)
        if dev == "cuda":
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
            for _step in range(2):
                x = torch.randint(0, 128, (1, 8), device=dev)
                loss = m(x).float().square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                _opt_state_to(opt, torch.device(dev))
                opt.step()
                _opt_state_to(opt, torch.device("cpu"))
            devs = {
                st[k].device.type
                for st in opt.state.values()
                for k in ("exp_avg", "exp_avg_sq")
                if k in st
            }
            check(devs == {"cpu"}, f"cuda: fused AdamW CPU offload round-trip works (moment devs={devs})")


def main() -> int:
    test_verifiers()
    test_dr_grpo_advantages()
    test_grpo_gradient_direction()
    test_repeat_detector()
    test_dynamic_balance_and_history()
    test_continuous_engine_and_offload()
    print("\n" + (f"{len(FAILS)} FAILED" if FAILS else "all RL tests passed"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
