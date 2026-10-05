"""Download a measured number of FineWeb-Edu parquet files into data/raw/.

The 100BT sample is 286 GB total (140 files, ~2.15 GB / ~0.75B tokens each).
This script downloads exactly --files of them (default 2 = 4.3 GB / ~1.5B tokens).

python scripts/download_data.py                    # 2 files  (~4.3 GB)
python scripts/download_data.py --files 6          # 13 GB / ~4.5B tokens (for 2-4B-token runs)
python scripts/download_data.py --files 140        # everything (286 GB) - only with a big disk
"""
import argparse
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--split", default="sample/100BT")
    ap.add_argument("--files", type=int, default=2,
                    help="how many parquet files to pull (1 file = ~2.15GB = ~0.75B tokens)")
    ap.add_argument("--out", default="data/raw/fineweb-edu")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    names = sorted(
        f for f in api.list_repo_files(args.dataset, repo_type="dataset")
        if f.startswith(f"{args.split}/") and f.endswith(".parquet")
    )
    if not names:
        sys.exit(f"[download_data] no parquet found under {args.split} in {args.dataset}")
    picked = names[: args.files]
    gb = len(picked) * 2.15
    tok = len(picked) * 0.75
    print(f"[download_data] pulling {len(picked)}/{len(names)} files "
          f"(~{gb:.1f} GB, ~{tok:.2f}B tokens)")

    os.makedirs(args.out, exist_ok=True)
    snapshot_download(
        repo_id=args.dataset, repo_type="dataset",
        allow_patterns=picked, local_dir=args.out,
    )
    total = 0
    for root, _, files in os.walk(args.out):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    print(f"[download_data] done: {total / 1e9:.2f} GB under {args.out}")
    print(f"[download_data] at ~3 bytes/token that's ~{total / 3e9:.2f}B tokens available.")

    # verify complete files actually materialized (interrupted ones stay .incomplete)
    from substrate.data import survey_data
    c = survey_data([f"{args.out}/**/*.parquet", f"{args.out}/**/*.jsonl"])
    if c["parquet"] + c["jsonl"] == 0:
        print(f"[download_data] ERROR: 0 complete files under {args.out} "
              f"({c['incomplete']} interrupted .incomplete). "
              "Re-run this script - it resumes where it left off.")
        raise SystemExit(2)
    print(f"[download_data] verified: {c['parquet']} parquet, {c['jsonl']} jsonl ready. "
          "Next: python scripts\\train.py --config configs\\debug.yaml")


if __name__ == "__main__":
    main()
