"""End-to-end sanity check with ZERO downloads.
1. generates a synthetic corpus (data/smoke/train.jsonl + heldout.jsonl)
2. trains a small BPE on it (data/smoke/tokenizer.json)
3. builds a tiny model and trains it a few hundred steps
4. saves, re-loads, generates text, verifies the loss actually dropped.

Run:  python scripts/smoke_test.py    (~2-5 min CPU, faster on GPU)
"""
import argparse
import json
import os
import random
import sys

import numpy as np

import _bootstrap  # noqa: F401 - locates the substrate package

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SMOKE_DIR = os.path.join(ROOT, "data", "smoke")


def make_corpus(n_docs=4000, seed=7):
    """Synthetic language with real structure: templated sentences, a small
    vocabulary, consistent grammar - learnable in minutes, verifiable."""
    rng = random.Random(seed)
    subjects = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    verbs = ["pushes", "pulls", "moves", "lifts", "drops", "finds"]
    objects = ["box", "crate", "sphere", "cube", "block", "panel"]
    places = ["tower", "docks", "valley", "station", "market", "ridge"]
    lines = []
    for _ in range(n_docs):
        n_sent = rng.randint(2, 6)
        doc = []
        for _ in range(n_sent):
            kind = rng.random()
            if kind < 0.55:
                doc.append(f"the {rng.choice(subjects)} {rng.choice(verbs)} the {rng.choice(objects)} to the {rng.choice(places)}")
            elif kind < 0.8:
                doc.append(f"{rng.choice(places)} holds {rng.randint(2, 9)} {rng.choice(objects)}s")
            else:
                doc.append(f"all {rng.choice(subjects)}s see the {rng.choice(places)}")
        lines.append(" ".join(doc))
    return lines


def write_jsonl(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    os.makedirs(SMOKE_DIR, exist_ok=True)
    train_path = os.path.join(SMOKE_DIR, "train.jsonl")
    held_path = os.path.join(SMOKE_DIR, "heldout.jsonl")
    tok_path = os.path.join(SMOKE_DIR, "tokenizer.json")

    print("[smoke] 1/5 synthetic corpus ...")
    if not os.path.exists(train_path):
        write_jsonl(train_path, make_corpus(4000))
        write_jsonl(held_path, make_corpus(200, seed=99))

    print("[smoke] 2/5 tiny BPE ...")
    if not os.path.exists(tok_path):
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=1024, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<bos>", "<eos>"])
        with open(train_path, "r", encoding="utf-8") as f:
            texts = [json.loads(l)["text"] for l in f]
        tok.train_from_iterator(texts, trainer=trainer)
        tok.save(tok_path)

    print("[smoke] 3/5 train tiny model ...")
    from substrate.config import SubstrateConfig, ModelConfig, DataConfig, TrainConfig
    from substrate.tokenizer import Tok
    from substrate.trainer import fit
    from substrate.utils import set_seed

    tok = Tok(tok_path)
    cfg = SubstrateConfig(
        name="smoke",
        tokenizer=tok_path,
        model=ModelConfig(d_model=128, n_layers=4, n_heads=4, n_kv_heads=2,
                          seq_len=128, vocab_size=max(1024, tok.vocab_size)),
        data=DataConfig(train_glob=[train_path], heldout_glob=[held_path],
                        shuffle_buffer=1000, heldout_windows=32),
        train=TrainConfig(micro_bs=16, grad_accum=2, steps=args.steps,
                          lr=1e-3, warmup_pct=0.05, eval_every=100, log_every=25,
                          save_every=10**9, bf16=False, grad_ckpt=False,
                          fused_adam=False, seed=7, out_dir=os.path.join(SMOKE_DIR, "ckpts"),
                          tensorboard=False),  # smoke test stays artifact-free
    )
    set_seed(7)
    import shutil
    run_dir = os.path.join(cfg.train.out_dir, "smoke")
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)  # smoke runs are always fresh
    model, log = fit(cfg, tok, quiet=False)
    first, last = log[0]["loss"], log[-1]["loss"]
    print(f"[smoke] loss {first:.2f} -> {last:.2f} over {len(log)} steps")

    print("[smoke] 4/5 reload + generate ...")
    import torch
    from substrate.model import SubstrateLM
    m2 = SubstrateLM(cfg.model)
    payload = torch.load(_latest(os.path.join(cfg.train.out_dir, "smoke")),
                         map_location="cpu", weights_only=False)
    m2.load_state_dict(payload["model"])
    m2.eval()
    prompt = "the alpha"
    ids = torch.from_numpy(np.array([tok.encode(prompt)]))
    out = m2.generate(ids, max_new_tokens=24, temperature=0.7, top_k=20,
                      eos_id=tok.eos_id)
    text = tok.decode(out)
    print(f"[smoke] prompt: {prompt!r} -> {text!r}")

    print("[smoke] 5/5 verdict ...")
    ok_loss = last < 1.2 and last < first * 0.5
    ok_gen = any(w in text for w in ["the", "pushes", "moves", "box", "tower", "holds"])
    print(f"loss-drop: {'PASS' if ok_loss else 'FAIL'}  grammar-in-output: {'PASS' if ok_gen else 'FAIL'}")
    print("[smoke] if both PASS, the full stack works. Next: scripts/download_data.py -> "
          "train_bpe.py -> train.py (see README).")
    sys.exit(0 if (ok_loss and ok_gen) else 1)


def _latest(run_dir):
    import glob
    c = sorted(glob.glob(os.path.join(run_dir, "smoke_step*.pt")))
    return c[-1]


if __name__ == "__main__":
    main()
