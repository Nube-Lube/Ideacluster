"""Tests for substrate/loopguard.py, CPU, tiny random model.

    python scripts/test_loopguard.py
"""
from __future__ import annotations

import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

torch.cuda.is_available = lambda: False   # CPU only (a run may own the GPU)

import _bootstrap  # noqa: E402,F401
from substrate.config import ModelConfig  # noqa: E402
from substrate.loopguard import LoopGuard, guard_from_args  # noqa: E402
from substrate.model import SubstrateLM  # noqa: E402
from substrate.tokenizer import Tok  # noqa: E402

FAILS = []
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TO, TC, CO, CC, END = 900, 901, 902, 903, 904


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def guard(**kw):
    kw.setdefault("dry", 0.8)
    return LoopGuard(specials={TO, TC, CO, CC, END}, think_open=TO, think_close=TC,
                     call_open=CO, call_close=CC, **kw)


def feed(g, ids):
    for t in ids:
        g.push(t)
    return g


def brute(ids, allowed, dry, base, cap):
    """Reference: longest suffix copy for every earlier position, from scratch."""
    out, n = {}, len(ids)
    for e in range(1, n):
        m = 0
        while m < e and ids[e - 1 - m] == ids[n - 1 - m]:
            m += 1
        if m >= allowed:
            out[ids[e]] = max(out.get(ids[e], 0.0), min(cap, dry * base ** (m - allowed)))
    return out


def main():
    a = list(range(40))
    check(not feed(guard(), a).penalties(), "no penalty without a repeat")
    check(not feed(guard(), a + a[:23]).penalties(), "23 copied tokens are free (allowed 24)")
    check(feed(guard(), a + a[:24]).penalties() == {24: 0.8}, "24 copied tokens start the penalty")
    check(abs(feed(guard(), a + a[:26]).penalties()[26] - 0.8 * 1.75 ** 2) < 1e-9, "it grows per token")
    check(feed(guard(), a + a[:39]).penalties()[39] == 30.0, "and stops at the cap")
    check(not feed(guard(), a + a[:30] + [777]).penalties(), "leaving the copy clears it")

    rng, same = random.Random(0), True
    for _ in range(200):
        g, ids = guard(dry_allowed=3), []
        for _ in range(60):
            t = rng.randrange(2, 4) if rng.random() < .5 else rng.randrange(9)
            ids.append(t)
            g.push(t)
            want = brute(ids, 3, .8, 1.75, 30.0)
            got = g.penalties()
            same &= got.keys() == want.keys() and all(abs(got[k] - want[k]) < 1e-9 for k in want)
    check(same, "matches a brute-force search at every step (12,000 steps)")

    check(not feed(guard(), [TO] + a + [TC] + a[:30]).penalties(),
          "the answer may repeat what the reasoning drafted")
    check(not feed(guard(), [CO] + a + a[:30]).penalties(), "tool-call arguments are left alone")
    check(feed(guard(), [CO, 1, 2, CC] + a + a[:30]).penalties(), "active again after the call")
    g = guard()
    g.start(a)
    check(not feed(g, a[:30]).penalties(), "copying from the prompt is free")
    g = feed(guard(), a + a[:30])
    g.start()
    check(not g.penalties(), "start() forgets the previous reply")
    feed(guard(), [5] * 5000)
    check(feed(guard(), [5] * 5000).penalties() == {5: 30.0}, "long single-token loop stays bounded")

    g = feed(guard(dry=0, max_think=5), [TO, 1, 2, 3, 4])
    check(g.forced() is None, "think limit: not yet")
    g.push(5)
    check(g.forced() == TC, "think limit: forces the close token")
    g.push(TC)
    check(g.forced() is None, "think limit: only once the block is open")
    g.start([1, TO, 2, 3, 4, 5, 6])
    check(g.forced() == TC, "think limit counts a block the prompt left open")

    torch.manual_seed(0)
    m = SubstrateLM(ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                                seq_len=512, vocab_size=1024, nope_every=2)).eval()
    with torch.no_grad():
        for b in m.blocks:
            b.attn.wo.weight.normal_(0, 0.05)
            b.ffn.w_down.weight.normal_(0, 0.05)
    ids = torch.tensor([[3, 4, 5]])

    def run(g, n=200):
        return [int(t) for t in m.generate(ids, n, temperature=0.0, guard=g)]

    base = run(None)
    check(run(guard(dry=0.0)) == base, "a guard with everything off changes nothing")

    def longest(x):
        """Longest run anywhere that copies earlier text."""
        best, prev = 0, [0] * (len(x) + 1)
        for i in range(len(x)):
            cur = [0] * (len(x) + 1)
            for j in range(i):
                if x[i] == x[j]:
                    cur[j + 1] = prev[j] + 1
            best, prev = max(best, max(cur)), cur
        return best
    g = guard(dry_allowed=8)
    out = run(g)
    check(longest(base) > 100 and g.penalized > 0 and longest(out) < 60,
          f"generate(): greedy loop of {longest(base)} tokens cut to {longest(out)}")
    with_think = [int(t) for t in m.generate(torch.tensor([[3, TO]]), 20, temperature=0.0,
                                              guard=guard(dry=0, max_think=6))]
    check(with_think[6] == TC, "generate(): </think> forced after 6 tokens")
    r = torch.zeros(1, 1024)
    g = feed(guard(), a + a[:30])
    r2 = g.adjust(r)
    check(float(r.abs().sum()) == 0 and r2[0, 30] < 0 and int((r2 != 0).sum()) == 1,
          "adjust() changes one logit and not its input")

    tok = Tok(os.path.join(ROOT, "tokenizer-mix32k-ext.json"))
    ns = dict(dry=0.0, dry_base=1.75, dry_allowed=24, max_think=0)
    check(guard_from_args(types.SimpleNamespace(**ns), tok) is None, "flags off: no guard")
    g = guard_from_args(types.SimpleNamespace(**{**ns, "dry": .8}), tok)
    check(g.think_close in g.specials and tok.eos_id in g.specials, "real tokenizer: ids found")

    print("\n" + (f"{len(FAILS)} FAILED" if FAILS else "all loop guard tests passed"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
