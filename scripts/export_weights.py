"""Export a training checkpoint as weights only (bf16) for testing elsewhere.

A training checkpoint carries the Adam state too (~8.5 GB at 700m); the
weights alone in bf16 are ~1.4 GB. The result loads with the normal scripts
(generate.py / eval.py / chat.py --ckpt <file>), on CPU when there is no GPU.

    python scripts/export_weights.py --config configs/700m.yaml            # latest ckpt
    python scripts/export_weights.py --ckpt ckpts/sub700m-0/sub700m-0_step00005000.pt

Safe to run while training: CPU only, reads the checkpoint memory-mapped.
Writes to exports\<ckpt name>-weights.pt unless --out is given.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

import _bootstrap  # noqa: F401 - locates the substrate package
from substrate.config import load_config
from substrate.utils import find_run_ckpt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/700m.yaml")
    ap.add_argument("--ckpt", default=None, help="explicit .pt (default: latest of the config's run)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fp32", action="store_true", help="keep fp32 weights (2x the size)")
    args = ap.parse_args()

    path = args.ckpt
    if path is None:
        cfg = load_config(args.config)
        path = find_run_ckpt(cfg.train.out_dir, cfg.name)
        if path is None:
            print(f"no checkpoint found for run {cfg.name!r}")
            return 1

    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = payload["model"]
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in sd.items()}
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    # tied embeddings share one tensor; clone per unique storage so they stay tied
    seen = {}
    out_sd = {}
    for k, v in sd.items():
        key = v.untyped_storage().data_ptr()
        if key not in seen:
            seen[key] = v.to(dtype).clone()
        out_sd[k] = seen[key]

    out = args.out or os.path.join(
        "exports", os.path.splitext(os.path.basename(path))[0] + "-weights.pt")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"model": out_sd, "step": payload.get("step"),
                "cfg_hash": payload.get("cfg_hash"), "data_mix": payload.get("data_mix"),
                "source": os.path.basename(path)}, out)
    print(f"{path}  (step {payload.get('step')})\n -> {out}  "
          f"({os.path.getsize(out) / 1e9:.2f} GB, {str(dtype).split('.')[-1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
