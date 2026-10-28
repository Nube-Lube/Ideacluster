"""Aggregate the dump-emitted SFT chunks into one train-ready chat file.

Pipeline: reddit_bulk.py --emit-sft writes per-month chunks like
    data/sft/chat_20260301_20260401.jsonl
(one {messages:[user,assistant], meta:{id, ...}} per line). This script
concatenates them, drops duplicate post ids, drops anything whose post id is
in the reddit heldout split (eval contamination), shuffles and writes the
final file consumed by configs/180m-sft.yaml (data.sft_chat_glob).

    venv\\Scripts\\python.exe scripts\\sft_data.py
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CHARS_PER_TOKEN = 3.9


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-glob", default="data/sft/chat_*.jsonl",
                    help="chunks to aggregate (default data/sft/chat_*.jsonl)")
    ap.add_argument("--out", default="data/sft/sft-chat.jsonl",
                    help="final chat file; must NOT match --in-glob")
    ap.add_argument("--exclude-heldout",
                    default="data/heldout/reddit/reddit-heldout.jsonl",
                    help="drop pairs whose post id is in this heldout jsonl")
    ap.add_argument("--limit", type=int, default=None, help="keep this many pairs")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    if fnmatch.fnmatch(os.path.basename(args.out), os.path.basename(args.in_glob)):
        raise SystemExit(f"refusing: --out {args.out!r} matches --in-glob "
                         f"{args.in_glob!r} (the loader glob would re-read it)")

    chunks = list(_glob(args.in_glob))
    if not chunks:
        raise SystemExit(f"no SFT chunks matched {args.in_glob}; run "
                         f"reddit_bulk.py --emit-sft first (see README)")
    held = set()
    if args.exclude_heldout and os.path.isfile(args.exclude_heldout):
        with open(args.exclude_heldout, encoding="utf-8") as fh:
            for line in fh:
                try:
                    mid = (json.loads(line).get("meta") or {}).get("id")
                except json.JSONDecodeError:
                    continue
                if mid:
                    held.add(mid)
    print(f"[sft-data] chunks: {len(chunks)}, heldout ids: {len(held)}")

    rows, seen, dup, bad = {}, set(), 0, 0
    for path in chunks:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                msgs = row.get("messages") or []
                mid = (row.get("meta") or {}).get("id")
                ok = (len(msgs) == 2 and
                      all(m.get("role") == "user" or m.get("role") == "assistant"
                          for m in msgs) and
                      all((m.get("content") or "").strip() for m in msgs))
                if not ok or mid is None:
                    bad += 1
                    continue
                if mid in held:
                    bad += 1
                    continue
                if mid in seen:
                    dup += 1
                    continue
                seen.add(mid)
                rows[mid] = row
    rows = list(rows.values())
    print(f"[sft-data] {len(rows)} unique pairs "
          f"({dup} dups, {bad} bad/held-out rows dropped)")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.limit is not None:
        rows = rows[: args.limit]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    chars = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            u = row["messages"][0]["content"]
            a = row["messages"][1]["content"]
            chars += len(f"User: {u}\nAssistant: {a}")
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    mb = os.path.getsize(args.out) / 1e6
    print(f"[sft-data] {len(rows)} pairs -> {args.out} "
          f"({mb:.1f} MB, ~{chars / CHARS_PER_TOKEN / 1e6:.1f}M rendered tokens "
          f"per epoch)")
    subs = {}
    for row in rows:
        sub = (row.get("meta") or {}).get("subreddit", "?")
        subs[sub] = subs.get(sub, 0) + 1
    top = ", ".join(f"{k}({v})" for k, v in
                    sorted(subs.items(), key=lambda kv: -kv[1])[:8])
    print(f"[sft-data] top subreddits: {top}")
    return 0


def _glob(pattern: str):
    if os.path.isabs(pattern) or os.sep in pattern or "/" in pattern:
        base = os.path.dirname(pattern) or "."
        name = os.path.basename(pattern)
    else:
        base, name = ".", pattern
    return [os.path.join(base, x) for x in sorted(os.listdir(base))
            if fnmatch.fnmatch(x, name)]


if __name__ == "__main__":
    raise SystemExit(main())
