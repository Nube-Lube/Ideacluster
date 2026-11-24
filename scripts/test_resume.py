"""Tests for run selection and the data-mix resume guard.

Covers the trap this exists for: two runs of the SAME model config but
different data mixes must never be resumed into each other. The model
config hash does not see the data, so the mix is recorded in the checkpoint
and compared on resume.

    python scripts/test_resume.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from substrate.config import SubstrateConfig, ModelConfig, DataConfig, TrainConfig
from substrate.data import mix_sources
from substrate.utils import list_runs, resolve_run
from substrate.trainer import fit
from substrate.tokenizer import Tok

FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def tiny_cfg(name, out_dir, mix, steps, save_every=5, seed=1234):
    return SubstrateConfig(
        name=name,
        tokenizer=os.path.join(ROOT, "tokenizer.json"),
        model=ModelConfig(d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                          seq_len=64, vocab_size=32768),
        data=DataConfig(train_glob=[os.path.join(ROOT, "data", "smoke", "train.jsonl")],
                        heldout_glob=[os.path.join(ROOT, "data", "smoke", "heldout.jsonl")],
                        shuffle_buffer=16, heldout_windows=4, mix=dict(mix)),
        train=TrainConfig(micro_bs=1, grad_accum=1, steps=steps, lr=1e-3,
                          warmup_pct=0.05, eval_every=1000, log_every=100,
                          save_every=save_every, bf16=False, grad_ckpt=False,
                          fused_adam=False, tensorboard=False, seed=seed,
                          out_dir=out_dir, keep_last_k=5),
    )


def main() -> int:
    tok_path = os.path.join(ROOT, "tokenizer.json")
    if not os.path.isfile(tok_path):
        print(f"SKIP no tokenizer at {tok_path}")
        return 0
    tok = Tok(tok_path)
    tmp = tempfile.mkdtemp(prefix="resumetest_")
    out = os.path.join(tmp, "ckpts")
    try:
        print("\n[1] resolve_run picks an explicit index")
        os.makedirs(os.path.join(out, "t"), exist_ok=True)
        os.makedirs(os.path.join(out, "t-0"), exist_ok=True)
        os.makedirs(os.path.join(out, "t-1"), exist_ok=True)
        check([n for _, n, _ in list_runs(out, "t")] == ["t", "t-0", "t-1"],
              "legacy folder sorts first, then numbered")
        check(resolve_run(out, "t", run=-1)[:2] == ("t", os.path.join(out, "t")),
              "--run -1 selects the legacy unnumbered folder")
        check(resolve_run(out, "t", run=0)[0] == "t-0", "--run 0 selects t-0")
        check(resolve_run(out, "t", run=1)[0] == "t-1", "--run 1 selects t-1")
        check(resolve_run(out, "t")[0] == "t-1", "default still resumes the latest")
        check(resolve_run(out, "t", new=True)[0] == "t-2", "--new takes the next number")
        try:
            resolve_run(out, "t", run=7)
            check(False, "bogus --run index raises")
        except SystemExit as e:
            check("available" in str(e), "bogus --run index lists what exists")

        print("\n[2] checkpoint records the data mix")
        cfg = tiny_cfg("m", os.path.join(tmp, "c1"), {"fineweb-edu": 1.0}, steps=6)
        fit(cfg, tok, quiet=True)
        import torch
        ck = os.path.join(cfg.train.out_dir, "m", "m_step00000006.pt")
        payload = torch.load(ck, map_location="cpu", weights_only=False)
        check(isinstance(payload.get("data_mix"), dict), "data_mix stored in checkpoint")
        check(abs(sum(payload["data_mix"].values()) - 1.0) < 1e-6,
              "stored mix weights are normalized")
        check(payload["data_mix"] == {"fineweb-edu": 1.0},
              f"stored mix is what was configured (got {payload['data_mix']})")

        print("\n[3] resuming with a DIFFERENT mix is refused")
        cfg2 = tiny_cfg("m", os.path.join(tmp, "c1"), {"fineweb-edu": 1.0}, steps=6)
        # any second source that has data on disk (reddit was removed)
        cfg2.data.mix = {"fineweb-edu": 0.67, "proof-pile-2-owm": 0.33}
        cfg2.data.sources_file = os.path.join(ROOT, "configs", "sources.yaml")
        cfg2.assume_mix = False
        try:
            fit(cfg2, tok, quiet=True)
            check(False, "mix mismatch must abort the resume")
        except SystemExit as e:
            check(e.code == 1, f"mix mismatch exits 1 (got {e.code})")
        check(os.path.isfile(ck) and
              not os.path.isfile(os.path.join(cfg2.train.out_dir, "m", "m_step00000007.pt")),
              "no checkpoint written by the refused resume")

        print("\n[4] unrecorded checkpoint + no --assume-mix is refused")
        import torch as _t
        bare = os.path.join(tmp, "c2", "b")
        cfg3 = tiny_cfg("b", os.path.join(tmp, "c2"), {"fineweb-edu": 1.0}, steps=6)
        fit(cfg3, tok, quiet=True)
        p3 = os.path.join(bare, "b_step00000006.pt")
        pl = _t.load(p3, map_location="cpu", weights_only=False)
        del pl["data_mix"]                     # pretend it predates mix recording
        _t.save(pl, p3)
        cfg4 = tiny_cfg("b", os.path.join(tmp, "c2"), {"fineweb-edu": 1.0}, steps=8)
        cfg4.assume_mix = False
        try:
            fit(cfg4, tok, quiet=True)
            check(False, "unrecorded checkpoint must abort without --assume-mix")
        except SystemExit as e:
            check(e.code == 1, f"unrecorded exits 1 (got {e.code})")

        print("\n[5] --assume-mix adopts the current mix and records it")
        cfg5 = tiny_cfg("b", os.path.join(tmp, "c2"), {"fineweb-edu": 1.0}, steps=8)
        cfg5.assume_mix = True
        fit(cfg5, tok, quiet=True)
        p5 = os.path.join(bare, "b_step00000008.pt")
        check(os.path.isfile(p5), "resume ran and saved after --assume-mix")
        if os.path.isfile(p5):
            pl5 = _t.load(p5, map_location="cpu", weights_only=False)
            check(pl5.get("data_mix") == {"fineweb-edu": 1.0},
                  "new checkpoint records the adopted mix")

        print("\n[6] a fresh --new-style run is unaffected")
        cfg6 = tiny_cfg("fresh", os.path.join(tmp, "c3"), {"fineweb-edu": 1.0}, steps=6)
        fit(cfg6, tok, quiet=True)
        check(os.path.isfile(os.path.join(bare if False else cfg6.train.out_dir,
                                          "fresh", "fresh_step00000006.pt")),
              "a brand-new run saves normally")

        print("\n[7] Ctrl+C pause: interrupt flag saves mid-run and is resumable")
        from substrate.graceful import InterruptGuard
        guard = InterruptGuard(quiet=True)
        guard.install()
        guard.requested = True          # as if Ctrl+C arrived before step 1
        cfg7 = tiny_cfg("g", os.path.join(tmp, "c4"), {"fineweb-edu": 1.0},
                        steps=8, save_every=1000)
        fit(cfg7, tok, quiet=True, interrupt=guard)
        guard.requested = False         # no new Ctrl+C: the resumed run finishes
        cfg8 = tiny_cfg("g", os.path.join(tmp, "c4"), {"fineweb-edu": 1.0},
                        steps=8, save_every=1000)
        fit(cfg8, tok, quiet=True, interrupt=guard)
        p7 = os.path.join(cfg7.train.out_dir, "g", "g_step00000000.pt")
        p8 = os.path.join(cfg8.train.out_dir, "g", "g_step00000008.pt")
        import torch as t7
        pl7 = (t7.load(p7, map_location="cpu", weights_only=False)
               if os.path.isfile(p7) else {})
        check(os.path.isfile(p7), "pause wrote a checkpoint at the current step")
        check(pl7.get("data_mix") == {"fineweb-edu": 1.0},
              "pause checkpoint records the data mix")
        check(os.path.isfile(p8),
              "re-running after a pause resumes past the guard and completes")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 60)
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for f in FAILS:
            print("  - " + f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())