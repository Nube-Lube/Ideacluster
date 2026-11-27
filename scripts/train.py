"""Entry point: python scripts/train.py --config configs/370m.yaml [--name myrun]"""
import argparse
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.config import load_config
from substrate.tokenizer import Tok
from substrate.trainer import fit
from substrate.utils import list_runs, resolve_run, set_seed


def list_runs_cmd(cfg_path):
    """Show every run folder for the config's name: index, step, data mix."""
    import torch
    from substrate.utils import list_runs, latest_ckpt
    cfg = load_config(cfg_path)
    base = cfg.name
    rows = list_runs(cfg.train.out_dir, base)
    if not rows:
        print(f"no runs yet for {base!r} under {cfg.train.out_dir}")
        return 0
    print(f"runs for {base!r} under {cfg.train.out_dir}  "
          f"(--run <index> resumes one; --new starts the next number)\n")
    for i, name, path in rows:
        ck = latest_ckpt(path, name)
        step = mix = "no checkpoint"
        if ck:
            try:
                p = torch.load(ck, map_location="cpu", weights_only=False)
                step = f"step {p.get('step', '?'):,}"
                m = p.get("data_mix")
                mix = ("(unrecorded - pre-mix-era)" if m is None
                       else " / ".join(f"{k} {100*v/sum(m.values()):.0f}%"
                                       for k, v in sorted(m.items(), key=lambda kv: -kv[1])))
            except Exception as e:
                step = f"unreadable ({type(e).__name__})"
        latest = f"{i:>3}" if i >= 0 else " -1"
        print(f"  --run {latest}  {name:<14} {step:<14} {mix}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None, help="override run name (separate ckpts)")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps")
    ap.add_argument("--data", nargs="*", default=None, help="override train_glob")
    ap.add_argument("--new", action="store_true",
                    help="start a fresh run folder <name>-<n> instead of "
                         "auto-resuming the latest existing one")
    ap.add_argument("--run", type=int, default=None,
                    help="resume this run index (-1 = legacy unnumbered folder). "
                         "Use --list-runs to see the mapping.")
    ap.add_argument("--list-runs", action="store_true",
                    help="list run folders with their step and data mix, then exit")
    ap.add_argument("--mix", default=None,
                    help="override data.mix for this run only, e.g. "
                         "'fineweb-edu=1.0' or 'fineweb-edu=0.67,reddit-curated=0.33'. "
                         "Names come from configs/sources.yaml.")
    ap.add_argument("--assume-mix", action="store_true",
                    help="resume a checkpoint that predates mix recording, "
                         "adopting the current mix (recorded from here on). "
                         "Only if you know the run used this corpus.")
    ap.add_argument("--change-mix", action="store_true",
                    help="resume a run with a DIFFERENT data mix on purpose (the "
                         "config's mix takes over from the checkpoint's step). "
                         "Sources kept from the old mix continue from their "
                         "recorded read positions; new sources start at the top.")
    ap.add_argument("--init-from", default=None,
                    help="start a fresh run from an existing checkpoint's "
                         "model weights (SFT: init from the pretrained run). "
                         "Ignored if the run dir already has checkpoints.")
    ap.add_argument("--continue-from", default=None,
                    help="start this config as the NEXT STAGE of a checkpoint's "
                         "run: weights, Adam state, global step and data read "
                         "positions carry over (the vocab may grow; seq_len and "
                         "rope_theta may change). Needs the mixed stream "
                         "(data.doc_mask / data.sft_mix). Ignored if the run dir "
                         "already has checkpoints.")
    args = ap.parse_args()
    if args.init_from and args.continue_from:
        raise SystemExit("--init-from and --continue-from are exclusive")

    if args.list_runs:
        raise SystemExit(list_runs_cmd(args.config))

    if args.new and args.run is not None:
        raise SystemExit("--new and --run are mutually exclusive "
                         "(--new starts a fresh run, --run resumes one)")

    cfg = load_config(args.config)
    cfg.assume_mix = args.assume_mix
    cfg.change_mix = args.change_mix
    if args.init_from:
        cfg.train.init_from = args.init_from
    if args.continue_from:
        cfg.train.continue_from = args.continue_from
    if args.name:
        cfg.name = args.name
    if args.steps:
        cfg.train.steps = args.steps
        cfg.train.tokens = None
    if args.data:
        cfg.data.train_glob = args.data
        cfg.data.heldout_glob = args.data[:1]
        cfg.data.mix = {}          # an explicit --data override replaces the mix
    if args.mix:
        cfg.data.mix = {}
        for part in args.mix.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise SystemExit(f"bad --mix entry {part!r}; expected NAME=W")
            k, v = part.split("=", 1)
            try:
                cfg.data.mix[k.strip()] = float(v)
            except ValueError:
                raise SystemExit(f"bad weight in --mix entry {part!r}")
        if not cfg.data.mix:
            raise SystemExit("--mix was empty")

    tok = Tok(cfg.tokenizer)
    assert tok.vocab_size <= cfg.model.vocab_size, (
        f"tokenizer vocab {tok.vocab_size} > model vocab {cfg.model.vocab_size}; "
        f"raise model.vocab_size or retrain BPE smaller")
    print(f"[train] tokenizer ok: {tok.vocab_size} ids (model vocab "
          f"{cfg.model.vocab_size}) | document terminator {tok.eos_token!r} "
          f"(id {tok.eos_id})")
    set_seed(cfg.train.seed)

    # per-run folder: <name>-<n>; re-run auto-resumes the latest, --new starts
    # the next number, --run picks one explicitly. Everything downstream
    # (ckpt files, runs/ TB dir) uses it.
    base = cfg.name
    run_name, run_dir, resuming = resolve_run(cfg.train.out_dir, base,
                                              new=args.new, run=args.run)
    cfg.name = run_name
    print(f"[train] run {run_name} -> {run_dir} "
          f"({'resuming latest' if resuming else 'new'})")
    if not resuming:
        existing = [n for _, n, _ in list_runs(cfg.train.out_dir, base)]
        if existing:
            print(f"[train] other runs exist: {', '.join(existing)} - "
                  f"re-run without --new to resume the latest")
    try:
        fit(cfg, tok)
    except KeyboardInterrupt:
        print("[train] force-quit (two Ctrl+C) - last saved checkpoint kept",
              flush=True)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
