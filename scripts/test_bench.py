"""Tests for scripts/bench.py's lm-eval adapter, CPU, tiny random model.

    python scripts/test_bench.py

Checks that the adapter's log-likelihoods equal a direct full-sequence
computation, do not depend on batch size / padding, that rolling
log-likelihood adds up over windows, and that generation stops at `until`.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

torch.cuda.is_available = lambda: False   # CPU only (a run may own the GPU)

import _bootstrap  # noqa: E402,F401
from bench import SubstrateEval  # noqa: E402
from lm_eval.api.instance import Instance  # noqa: E402
from substrate.config import ModelConfig  # noqa: E402
from substrate.model import SubstrateLM  # noqa: E402
from substrate.tokenizer import Tok  # noqa: E402

FAILS = []
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def req(kind, *args):
    return Instance(request_type=kind, doc={}, arguments=args, idx=0)


def main():
    tok = Tok(os.path.join(ROOT, "tokenizer-mix32k.json"))
    torch.manual_seed(0)
    model = SubstrateLM(ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                                    seq_len=64, vocab_size=32768, nope_every=2)).eval()
    with torch.no_grad():
        for b in model.blocks:
            b.attn.wo.weight.normal_(0, 0.05)
            b.ffn.w_down.weight.normal_(0, 0.05)
    lm1 = SubstrateEval(model, tok, seq_len=64, batch_size=1)
    lm4 = SubstrateEval(model, tok, seq_len=64, batch_size=4)

    pairs = [("The capital of France is", " Paris"), ("Question: 2+2=? Answer:", " 4"),
             ("A long context " * 3, "with a longer continuation here"), ("", "hello")]
    r1 = lm1.loglikelihood([req("loglikelihood", *p) for p in pairs])
    r4 = lm4.loglikelihood([req("loglikelihood", *p) for p in pairs])
    check(all(abs(a[0] - b[0]) < 1e-4 and a[1] == b[1] for a, b in zip(r1, r4)),
          "batch size / padding does not change scores")

    ctx, cont = "The capital of France is", " Paris"
    c_ids = [int(x) for x in tok.encode(ctx)]
    whole = [int(x) for x in tok.encode(ctx + cont)]
    with torch.no_grad():
        lp = torch.log_softmax(model(torch.tensor([whole[:-1]])).float(), -1)[0]
    direct = sum(lp[i - 1, whole[i]].item() for i in range(len(c_ids), len(whole)))
    check(abs(r1[0][0] - direct) < 1e-4, f"matches a direct computation ({r1[0][0]:.4f} vs {direct:.4f})")
    check(r1[0][0] < 0 and isinstance(r1[0][1], bool), "returns (negative logprob, bool greedy)")

    s = "short text for rolling likelihood"
    roll = lm1.loglikelihood_rolling([req("loglikelihood_rolling", s)])[0]
    ids = [tok.eos_id] + [int(x) for x in tok.encode(s)]
    with torch.no_grad():
        lp = torch.log_softmax(model(torch.tensor([ids[:-1]])).float(), -1)[0]
    direct = sum(lp[i - 1, ids[i]].item() for i in range(1, len(ids)))
    check(abs(roll - direct) < 1e-3, f"rolling log-likelihood = sum over the text ({roll:.3f} vs {direct:.3f})")
    long_s = " ".join(["word"] * 300)
    check(lm1.loglikelihood_rolling([req("loglikelihood_rolling", long_s)])[0] < roll,
          "a text longer than the context is scored over several windows")

    out = lm1.generate_until([req("generate_until", "Once upon a time",
                                  {"until": ["\n"], "max_gen_toks": 12})])
    check(isinstance(out[0], str) and "\n" not in out[0], "generation returns text cut at `until`")

    print("\n" + (f"{len(FAILS)} FAILED" if FAILS else "all bench tests passed"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
