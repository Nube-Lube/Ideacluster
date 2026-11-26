"""Interactive single-turn chat REPL for an SFT checkpoint.

Uses the same template the SFT run was trained on (scripts/sft_data.py +
substrate/data.py): "User: <text>\nAssistant:" and stops on <eos>.

    python scripts/chat.py --config configs/180m-sft.yaml
    python scripts/chat.py --ckpt ckpts/sub180m-chat-0/..._step00003000.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

import _bootstrap  # noqa: F401 - locates the substrate package

from generate import load_run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/180m-sft.yaml")
    ap.add_argument("--ckpt", default=None, help="checkpoint path (default: latest run)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--run", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="penalize tokens already in prompt/reply (1.0 = off)")
    args = ap.parse_args()

    cfg, tok, model, info = load_run(args)
    device = info["device"]
    print(f"[chat] {info['path']} (step {info['step']}, {device})  "
          f"template: User:/Assistant:, stop <eos>")
    print(f"[chat] /quit to exit | temp {args.temperature} top-k {args.top_k} "
          f"top-p {args.top_p} rep-penalty {args.repetition_penalty}")

    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"/quit", "/exit", "/q"}:
            break
        ids = tok.encode(f"User: {q}\nAssistant:")
        if len(ids) == 0:
            continue
        ids = ids[-cfg.model.seq_len:]
        t = torch.from_numpy(np.asarray(ids, dtype=np.int64)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model.generate(t, max_new_tokens=args.max_new,
                                 temperature=args.temperature,
                                 top_k=args.top_k, top_p=args.top_p,
                                 eos_id=tok.eos_id,
                                 repetition_penalty=args.repetition_penalty)
        gen_ids = torch.cat(out).view(-1).tolist() if out else []
        text = tok.decode(gen_ids) if gen_ids else ""
        print(f"Bot> {text if text.strip() else '(predicted <eos> immediately)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
