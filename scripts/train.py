"""Entry point: python scripts/train.py --config configs/370m.yaml [--name myrun]"""
import argparse
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.config import load_config
from substrate.tokenizer import Tok
from substrate.trainer import fit
from substrate.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None, help="override run name (separate ckpts)")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps")
    ap.add_argument("--data", nargs="*", default=None, help="override train_glob")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.name:
        cfg.name = args.name
    if args.steps:
        cfg.train.steps = args.steps
        cfg.train.tokens = None
    if args.data:
        cfg.data.train_glob = args.data
        cfg.data.heldout_glob = args.data[:1]

    tok = Tok(cfg.tokenizer)
    assert tok.vocab_size <= cfg.model.vocab_size, (
        f"tokenizer vocab {tok.vocab_size} > model vocab {cfg.model.vocab_size}; "
        f"raise model.vocab_size or retrain BPE smaller")
    print(f"[train] tokenizer ok: {tok.vocab_size} ids (model vocab {cfg.model.vocab_size})")
    set_seed(cfg.train.seed)
    fit(cfg, tok)


if __name__ == "__main__":
    main()
