"""Hold out a slice of the curated corpus so reddit progress is measurable.

Today every config's `heldout_glob` points at FineWeb, so the training-time
eval only ever measures the web half. With a third of the tokens coming from
reddit, that is a real blind spot: if the reddit half starts being memorised
rather than learned, nothing in the logs would show it.

This moves a small, DETERMINISTIC slice of the curated corpus out of
`data/raw/reddit/` and into `data/heldout/reddit/`:

    python scripts/split_heldout.py            # 2% by default
    python scripts/split_heldout.py --fraction 0.05
    python scripts/split_heldout.py --dry-run

Why the docs are REMOVED from the source files rather than just copied aside:
other configs use the catch-all `data/raw/**/*.jsonl` glob, so a heldout file
parked inside data/raw would still leak into their training. Deleting them from
the source is the only version that cannot leak.

Deterministic: selection is a hash of the post id, so re-running picks the same
documents, and re-running after collecting a new month just adds that month's
2% to the heldout set. Idempotent - the existing heldout ids are always
excluded from train, whether or not this script has run before.

Then measure it:
    python scripts/eval.py --config configs/370m.yaml --data "data/heldout/reddit/*.jsonl" --windows 128
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.data import _iter_files


def doc_key(rec) -> str:
    """Stable identity for a record: the reddit post id when we have one."""
    meta = rec.get("meta") or {}
    return str(meta.get("id") or hashlib.sha1(
        (rec.get("text") or "").encode("utf-8", "replace")).hexdigest())


def is_heldout(key: str, fraction: float) -> bool:
    """Hash-based selection: no ordering bias, no RNG, stable across runs."""
    bucket = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < fraction


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Hold out a deterministic slice of the curated reddit corpus.")
    ap.add_argument("--source-glob", default="data/raw/reddit/reddit-curated_*.jsonl",
                    help="corpus to split (default: the built reddit corpora)")
    ap.add_argument("--out", default="data/heldout/reddit/reddit-heldout.jsonl")
    ap.add_argument("--fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=17, help="shuffle seed for the output")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not 0 < args.fraction < 0.5:
        raise SystemExit("--fraction must be between 0 and 0.5")

    files = _iter_files([args.source_glob])
    if not files:
        raise SystemExit(f"no corpus matched {args.source_glob}\n"
                         f"  Build it first: pipeline\\reddit_bulk.py --months ...")
    if os.path.abspath(args.out).startswith(os.path.abspath("data/raw")):
        raise SystemExit("the heldout file must NOT live under data/raw - "
                         "catch-all train globs would pick it back up.")

    # already-heldout ids from previous runs, so re-running is idempotent
    prior = set()
    if os.path.isfile(args.out):
        for line in open(args.out, encoding="utf-8"):
            line = line.strip()
            if line:
                prior.add(doc_key(json.loads(line)))
        print(f"[split] {len(prior):,} docs already held out in {args.out}")

    heldout = []
    kept_total = 0
    for path in files:
        keep_rows, drop_rows = [], []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = doc_key(rec)
                if key in prior or is_heldout(key, args.fraction):
                    drop_rows.append(rec)
                else:
                    keep_rows.append(rec)
        kept_total += len(keep_rows)
        heldout.extend(drop_rows)
        print(f"[split] {os.path.basename(path)}: "
              f"{len(keep_rows):,} train / {len(drop_rows):,} held out")
        if not args.dry_run and drop_rows:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                for rec in keep_rows:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, path)      # atomic: never a half-written corpus

    # deterministic shuffle so build_heldout's "first N windows" is representative
    heldout.sort(key=lambda r: doc_key(r))
    random.Random(args.seed).shuffle(heldout)

    print(f"\n[split] total: {kept_total:,} train / {len(heldout):,} held out "
          f"({100*len(heldout)/max(1, kept_total+len(heldout)):.1f}%)")
    if args.dry_run:
        print("[split] dry run - nothing written")
        return 0
    if not heldout:
        print("[split] nothing new to hold out (already split?)")
        return 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in heldout:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    print(f"[split] wrote {args.out}")

    print(f"\n[split] measure the reddit half with:")
    print(f"  python scripts/eval.py --config configs/370m.yaml "
          f"--data \"{os.path.join(os.path.dirname(args.out), '*.jsonl')}\" "
          f"--windows 128")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())