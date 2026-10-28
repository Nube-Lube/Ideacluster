"""Tests for the SFT stage: builder, masked dataset, collate, trainer path.

End-to-end in tiny scale: chat jsonl -> SFTPackDataset masks -> trainer fit
records the sft mix -> --init-from loads pretrained weights -> a different
chat share on resume is refused.

    venv\\Scripts\\python.exe scripts\\test_sft.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402

from substrate.config import SubstrateConfig, ModelConfig, DataConfig, TrainConfig  # noqa: E402
from substrate.data import SFTPackDataset, sft_collate  # noqa: E402
from substrate.graceful import InterruptGuard  # noqa: E402
from substrate.tokenizer import Tok  # noqa: E402
from substrate.trainer import fit  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def tiny_cfg(name, out_dir, steps, chat_glob, doc_glob, save_every=5, seed=1234,
             chat_share=0.7, init_from=None):
    d = DataConfig(train_glob=list(doc_glob),
                   heldout_glob=[os.path.join(ROOT, "data", "smoke", "heldout.jsonl")],
                   shuffle_buffer=16, heldout_windows=4,
                   sft_chat_glob=list(chat_glob), sft_chat_share=chat_share,
                   sft_chat_len=64)
    t = TrainConfig(micro_bs=2, grad_accum=1, steps=steps, lr=1e-3,
                    warmup_pct=0.05, eval_every=1000, log_every=100,
                    save_every=save_every, bf16=False, grad_ckpt=False,
                    fused_adam=False, tensorboard=False, seed=seed,
                    out_dir=out_dir, keep_last_k=5)
    if init_from:
        t.init_from = init_from
    return SubstrateConfig(
        name=name,
        tokenizer=os.path.join(ROOT, "tokenizer.json"),
        model=ModelConfig(d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                          seq_len=64, vocab_size=32768),
        data=d, train=t)


USER_TURN = "What is 2+2?"
ASSISTANT_TURN = "It is 4. Add both numbers together and you get four."


def write_chunk(path, pairs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in pairs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    tok_path = os.path.join(ROOT, "tokenizer.json")
    if not os.path.isfile(tok_path):
        print(f"SKIP no tokenizer at {tok_path}")
        return 0
    tok = Tok(tok_path)
    tmp = tempfile.mkdtemp(prefix="sfttest_")
    try:
        chat_dir = os.path.join(tmp, "chunks")
        doc_dir = os.path.join(tmp, "docs")

        user_ids = len(tok.encode(f"User: {USER_TURN}\nAssistant:"))
        chat_pair = {"messages": [{"role": "user", "content": USER_TURN},
                                  {"role": "assistant", "content": ASSISTANT_TURN}],
                     "meta": {"id": "r1", "subreddit": "test"}}
        write_chunk(os.path.join(chat_dir, "chat_20260301_20260401.jsonl"),
                    [chat_pair])
        os.makedirs(doc_dir, exist_ok=True)
        with open(os.path.join(doc_dir, "docs.jsonl"), "w", encoding="utf-8") as fh:
            for i in range(3):
                fh.write(json.dumps({"text": f"Doc {i} plain prose. " * 30},
                                    ensure_ascii=False) + "\n")

        print("\n[1] SFTPackDataset masks the prompt, trains on answer+<eos>")
        ds = SFTPackDataset([os.path.join(chat_dir, "*.jsonl")],
                            [os.path.join(doc_dir, "*.jsonl")], tok,
                            seq_len=64, chat_len=64, chat_share=1.0,
                            shuffle_buffer=4, seed=0)
        item = next(iter(ds))
        ids, labels = item["ids"], item["labels"]
        n_prompt = len(tok.encode(f"User: {USER_TURN}\nAssistant:"))
        check(list(labels[:n_prompt]) == [-100] * n_prompt,
              "prompt tokens masked (-100)")
        check(int(labels[n_prompt]) == int(ids[n_prompt]),
              "first unmasked label is the first answer token")
        check(int(labels[-1]) == tok.eos_id, "trailing <eos> is trained on")
        check(all(l != -100 for l in labels[n_prompt:].tolist()),
              "everything after the prompt is unmasked")
        text = tok.decode(ids.tolist())
        check(text.startswith("User: What is 2+2?"), f"rendered row starts right")
        check("Assistant: It is 4" in text, "assistant turn rendered in-line")

        print("\n[2] doc share rows are plain packed windows")
        ds0 = SFTPackDataset([os.path.join(chat_dir, "*.jsonl")],
                             [os.path.join(doc_dir, "*.jsonl")], tok,
                             seq_len=64, chat_len=64, chat_share=0.0,
                             shuffle_buffer=4, seed=0)
        item0 = next(iter(ds0))
        check(item0["ids"].shape == (64,), f"doc window is seq_len (got {item0['ids'].shape})")
        check(bool(torch.equal(torch.as_tensor(item0["ids"]),
                               torch.as_tensor(item0["labels"]))),
              "doc labels equal ids (no mask)")

        print("\n[3] sft_collate pads to the longest row")
        a = {"ids": torch.arange(5, dtype=torch.int64), "labels": torch.full((5,), -100)}
        b = {"ids": torch.arange(3, dtype=torch.int64), "labels": torch.tensor([0, 1, 2])}
        bc = sft_collate([a, b])
        check(bc["ids"].shape == (2, 5) and bc["labels"].shape == (2, 5),
              f"padded to batch max width (got {tuple(bc['ids'].shape)})")
        check(bc["labels"][1, 3:].tolist() == [-100, -100],
              "padding labels are -100")

        print("\n[4] trainer SFT mode records the chat/doc mix")
        cfg = tiny_cfg("g", os.path.join(tmp, "c1"), steps=4,
                       chat_glob=[os.path.join(chat_dir, "*.jsonl")],
                       doc_glob=[os.path.join(doc_dir, "*.jsonl")])
        fit(cfg, tok, quiet=True)
        ck = os.path.join(cfg.train.out_dir, "g", "g_step00000004.pt")
        payload = torch.load(ck, map_location="cpu", weights_only=False)
        check(payload.get("data_mix") == {"sft-chat": 0.7, "sft-doc": 0.3},
              f"checkpoint records the sft mix (got {payload.get('data_mix')})")

        print("\n[5] resume with a different chat share is refused")
        cfg2 = tiny_cfg("g", os.path.join(tmp, "c1"), steps=4,
                        chat_glob=[os.path.join(chat_dir, "*.jsonl")],
                        doc_glob=[os.path.join(doc_dir, "*.jsonl")],
                        chat_share=0.9)
        try:
            fit(cfg2, tok, quiet=True)
            check(False, "share mismatch must abort the resume")
        except SystemExit as e:
            check(e.code == 1, f"sft share mismatch exits 1 (got {e.code})")

        print("\n[6] --init-from loads pretrained weights into the sft run")
        base_dir = os.path.join(tmp, "base")
        pre_cfg = tiny_cfg("pre", base_dir, steps=2,
                           chat_glob=[], doc_glob=[]
                           # plain pretrain-style tiny run to siphon weights from
                           )
        pre_cfg.data.sft_chat_glob = []
        pre_cfg.data.train_glob = [os.path.join(doc_dir, "*.jsonl")]
        fit(pre_cfg, tok, quiet=True)
        pre_ckpt = os.path.join(base_dir, "pre", "pre_step00000002.pt")
        pre_payload = torch.load(pre_ckpt, map_location="cpu", weights_only=False)

        guard = InterruptGuard(quiet=True)
        guard.install()
        guard.requested = True          # pause at the top of step 0: saved
        sft_cfg = tiny_cfg("sft", os.path.join(tmp, "c2"), steps=5,
                           chat_glob=[os.path.join(chat_dir, "*.jsonl")],
                           doc_glob=[os.path.join(doc_dir, "*.jsonl")],
                           init_from=pre_ckpt)
        fit(sft_cfg, tok, quiet=True, interrupt=guard)
        p0 = os.path.join(sft_cfg.train.out_dir, "sft", "sft_step00000000.pt")
        check(os.path.isfile(p0), "init run paused and saved at step 0")
        if os.path.isfile(p0):
            pl = torch.load(p0, map_location="cpu", weights_only=False)
            same = all(
                torch.equal(pre_payload["model"][k], pl["model"][k])
                for k in pre_payload["model"] if k in pl["model"])
            check(same, "init-from copied the pretrained weights exactly")
            check(pl.get("data_mix") == {"sft-chat": 0.7, "sft-doc": 0.3},
                  "init run records the sft mix")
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
