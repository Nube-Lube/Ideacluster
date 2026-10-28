"""Download the reasoning-mix shards into data/downloads/.

The full 14B experimental pool needs only ~24 GB, not the whole of
Proof-Pile-2 (55B tokens / 51 GB train).  This script pulls a measured
number of shards per subset:

  pool14 (default)  arxiv 8 + owm 9 + algstack 9 + all 99 procedural
  run72             arxiv 5 + owm 5 + algstack 5 + 27 procedural
  pp2               only the Proof-Pile-2 shards
  mini              1/1/1 + 2 procedural (smoke test)

Examples:
  python scripts\\download_mix.py --profile pool14
  python scripts\\download_mix.py --profile run72
  python scripts\\download_mix.py --only pp2 --arxiv 4 --owm 5 --algstack 5
  python scripts\\download_mix.py --dry-run

Everything lands under data/downloads/<source>/ and is safe to re-run:
huggingface_hub resumes partial files.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PP2_REPO = "EleutherAI/proof-pile-2"
PROC_REPO = "reasoning-core/procedural-pile"
SC_REPO = "nvidia/Nemotron-Pretraining-Specialized-v1"
NR_REPO = "facebook/natural_reasoning"

# Card totals divided by shard count.  Planning estimates only: the local
# 32k tokenizer will disagree by roughly +/-10%.
ARXIV_TOK = 29e9 / 100
OWM_TOK = 15e9 / 63
ALG_TOK = 6.0988e9 / 42
PROC_TOK = 5.8e9 / 99
SC_TOK = 1.2e9
NR_TOK = 1.06e9

ARXIV_MB = 256.0
OWM_MB = 276.0
ALG_MB = 116.0
PROC_MB = 139.0
SC_MB = 548.0
NR_MB = 4197.0

PROFILES = {
    "pool14": dict(arxiv=8, owm=9, algstack=9, procedural=99),
    "run72": dict(arxiv=5, owm=5, algstack=5, procedural=27),
    "pp2": dict(arxiv=8, owm=9, algstack=9, procedural=0),
    "mini": dict(arxiv=1, owm=1, algstack=1, procedural=2),
}


def pp2_patterns(n_arxiv: int, n_owm: int, n_alg: int) -> list[str]:
    return (
        [f"arxiv/train/arXiv_{i:03d}.jsonl.zst" for i in range(n_arxiv)]
        + [f"open-web-math/train/shard-{i:04d}.jsonl.zst" for i in range(n_owm)]
        + [f"algebraic-stack/train/python{i:04d}.jsonl.zst" for i in range(n_alg)]
    )


def proc_patterns(n: int) -> list[str]:
    return [f"data/train-{i:05d}.parquet" for i in range(n)]


def report(label: str, n_files: int, mb_each: float, tok_each: float) -> None:
    print(f"  {label:<18} {n_files:>3} file(s)  ~{n_files * mb_each / 1000:6.2f} GB"
          f"  ~{n_files * tok_each / 1e9:5.2f}B tokens")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="pool14")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["pp2", "procedural", "scicoding", "nr"],
                    help="restrict to these sources (default: all)")
    ap.add_argument("--arxiv", type=int, default=None, help="number of arXiv train shards")
    ap.add_argument("--owm", type=int, default=None, help="number of OpenWebMath train shards")
    ap.add_argument("--algstack", type=int, default=None,
                    help="number of Algebraic Stack Python train shards")
    ap.add_argument("--procedural", type=int, default=None,
                    help="number of Procedural Pile train shards (max 99)")
    ap.add_argument("--out", default="data/downloads")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    n_arxiv = args.arxiv if args.arxiv is not None else prof["arxiv"]
    n_owm = args.owm if args.owm is not None else prof["owm"]
    n_alg = args.algstack if args.algstack is not None else prof["algstack"]
    n_proc = args.procedural if args.procedural is not None else prof["procedural"]
    n_proc = max(0, min(99, n_proc))

    only = set(args.only or ["pp2", "procedural", "scicoding", "nr"])
    print(f"[download_mix] profile={args.profile} out={args.out}")
    print("  estimates use the dataset-card token counts, not the local tokenizer:")
    if "pp2" in only:
        report("pp2-arxiv", n_arxiv, ARXIV_MB, ARXIV_TOK)
        report("pp2-owm", n_owm, OWM_MB, OWM_TOK)
        report("pp2-algstack", n_alg, ALG_MB, ALG_TOK)
    if "procedural" in only:
        report("procedural", n_proc, PROC_MB, PROC_TOK)
    if "scicoding" in only:
        report("scicoding", 1, SC_MB, SC_TOK)
    if "nr" in only:
        report("natural-reasoning", 1, NR_MB, NR_TOK)

    if args.dry_run:
        print("\n[dry-run] would download:")
        if "pp2" in only:
            for p in pp2_patterns(n_arxiv, n_owm, n_alg):
                print(f"  {PP2_REPO}: {p}")
        if "procedural" in only:
            for p in proc_patterns(n_proc):
                print(f"  {PROC_REPO}: {p}")
        if "scicoding" in only:
            print(f"  {SC_REPO}: Nemotron-Pretraining-Scientific-Coding/part_000000.parquet")
        if "nr" in only:
            print(f"  {NR_REPO}: full.jsonl")
        return

    from huggingface_hub import snapshot_download

    jobs = []
    if "pp2" in only:
        jobs.append((PP2_REPO, pp2_patterns(n_arxiv, n_owm, n_alg),
                     os.path.join(args.out, "proof-pile-2")))
    if "procedural" in only:
        jobs.append((PROC_REPO, proc_patterns(n_proc),
                     os.path.join(args.out, "procedural-pile")))
    if "scicoding" in only:
        jobs.append((SC_REPO,
                     ["Nemotron-Pretraining-Scientific-Coding/part_000000.parquet"],
                     os.path.join(args.out, "nemotron-scientific-coding")))
    if "nr" in only:
        jobs.append((NR_REPO, ["full.jsonl"],
                     os.path.join(args.out, "natural-reasoning")))

    for repo, patterns, target in jobs:
        if not patterns:
            continue
        print(f"\n[download_mix] {repo} -> {target} ({len(patterns)} file(s))")
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=target,
            max_workers=args.max_workers,
        )

    print("\n[download_mix] done. Next:")
    print("  python scripts\\prepare_mix.py --dry-run")
    print("  python scripts\\prepare_mix.py")


if __name__ == "__main__":
    main()
