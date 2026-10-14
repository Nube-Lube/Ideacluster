r"""Standalone held-out evaluation of a checkpoint.

Usage (from the repo root, cmd.exe):
  python scripts\eval.py --config configs\debug.yaml
  python scripts\eval.py --config configs\180m.yaml --name sweep1b --data "data\holdout\*.parquet" --windows 128

The eval set is built the same way the trainer builds it during training
(first N packed windows of the matched files, sorted order) - so the numbers
are directly comparable with the "heldout loss" lines in the training log,
and across runs, as long as --data/--windows are identical.

Red flag decoder:
  loss ~1.5-2.0 early in training  -> you are probably evaluating with the
                                      byte-fallback tokenizer (no merges);
                                      check the data preview below.
  preview is mojibake / one char    -> wrong or corrupt tokenizer/data.
"""
import argparse
import os
import sys

import numpy as np
import torch

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.config import load_config
from substrate.tokenizer import Tok
from substrate.model import build_model, count_params
from substrate.data import build_heldout, _iter_files
from substrate.utils import find_run_ckpt


def strip_prefix(sd):
    """torch.compile'd checkpoints carry an _orig_mod. prefix; drop it."""
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k[len("_orig_mod."):]: v for k, v in sd.items()}
    return sd


def main():
    ap = argparse.ArgumentParser(description="evaluate a checkpoint on held-out data")
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None, help="run name (default: config's name)")
    ap.add_argument("--ckpt", default=None, help="explicit .pt path (default: latest)")
    ap.add_argument("--run", type=int, default=None,
                    help="run index under ckpts/ (default: newest run with a checkpoint)")
    ap.add_argument("--data", nargs="*", default=None,
                    help="glob(s) for eval files (default: config's heldout_glob)")
    ap.add_argument("--windows", type=int, default=None,
                    help="number of eval windows (default: config's heldout_windows)")
    ap.add_argument("--bs", type=int, default=8, help="forward batch size")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.name:
        cfg.name = args.name
    tok = Tok(cfg.tokenizer)
    globs = args.data if args.data else list(cfg.data.heldout_glob)
    n_windows = args.windows if args.windows is not None else cfg.data.heldout_windows

    if args.ckpt:
        path = args.ckpt
    else:
        path = find_run_ckpt(cfg.train.out_dir, cfg.name, args.run)
        if path is None:
            where = (os.path.join(cfg.train.out_dir, f"{cfg.name}-{args.run}")
                     if args.run is not None
                     else f"{cfg.train.out_dir} for run {cfg.name}")
            sys.exit(f"[eval] no checkpoint found in {where}. "
                     f"Pass --ckpt <path>, --run <n>, or train first.")

    heldout = build_heldout(globs, tok, cfg.model.seq_len, cfg.data.text_key,
                            n_windows)
    if heldout is None:
        sys.exit(f"[eval] no eval data matched {globs}. "
                 f"Point --data at a file the model has NOT trained on "
                 f"(see README: Testing a trained model).")

    model = build_model(cfg.model)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_prefix(payload["model"]))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    files = _iter_files(globs)
    n_params = count_params(model)["total"]
    print(f"[eval] ckpt {path} (step {payload.get('step')}) "
          f"| {n_params/1e6:.1f}M params | {device}")
    print(f"[eval] data: {len(files)} file(s), {heldout.shape[0]} windows x "
          f"{heldout.shape[1]} tokens = {heldout.numel():,} tokens "
          f"({', '.join(os.path.basename(f) for f in files[:3])})")

    losses = []
    with torch.no_grad():
        for i in range(0, heldout.shape[0], args.bs):
            batch = heldout[i:i + args.bs].to(device)
            logits = model(batch)
            shift_logits = logits[:, :-1].float()
            shift_ids = batch[:, 1:]
            per_tok = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_ids.reshape(-1), reduction="none")
            per_win = per_tok.view(batch.shape[0], -1).mean(-1)
            losses.extend(per_win.tolist())

    arr = np.asarray(losses)
    mean = float(arr.mean())
    ppl = float(np.exp(mean))
    worst_i = int(arr.argmax())
    preview = tok.decode(heldout[worst_i][:24].tolist())
    print(f"[eval] loss {mean:6.3f} | ppl {ppl:7.1f} | std {arr.std():.3f} | "
          f"min {arr.min():.3f} | max {arr.max():.3f}")
    print(f"[eval] hardest window starts: {preview!r}")
    print(f"[eval] data sanity: {'OK - looks like real text' if preview.strip() and len(set(preview)) > 8 else 'SUSPECT - check tokenizer/data'}")


if __name__ == "__main__":
    main()
