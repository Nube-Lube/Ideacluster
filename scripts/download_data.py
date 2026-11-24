"""Download a measured number of parquet files from a HF dataset into data/raw/.

Defaults to FineWeb-Edu's 100BT sample (140 files, ~2.15 GB / ~0.75B tokens each).

python scripts/download_data.py                    # 2 FineWeb-Edu files (~4.3 GB)
python scripts/download_data.py --files 5 --out data/raw/fineweb-edu-2
python scripts/download_data.py --dataset HuggingFaceTB/smollm-corpus --split cosmopedia-v2 \
        --files 4 --out data/raw/cosmopedia-v2
python scripts/download_data.py --dataset wikimedia/wikipedia --split 20231101.en \
        --files 5 --out data/raw/wikipedia-en

Files already present anywhere under data/raw/ or data/heldout/ (same file name,
for the same dataset) are skipped, so asking for N more files never re-downloads
one you have - and never copies the held-out file back into training data.
Safe to re-run: huggingface_hub resumes partial files.
"""
import argparse
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def _have(dirs, dataset):
    """Basenames of parquet files already on disk under `dirs` - only counting
    folders whose name hints at the same dataset, so 'train-00000-of-00041'
    from one dataset doesn't block another dataset's file of the same name."""
    key = dataset.split("/")[-1].lower().split("-")[0]       # fineweb, smollm, wikipedia
    hint = {"smollm": "cosmopedia"}.get(key, key)
    out = set()
    for d in dirs:
        for root, _, files in os.walk(d):
            if hint not in root.replace("\\", "/").lower():
                continue
            out.update(f for f in files if f.endswith(".parquet"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--split", default="sample/100BT",
                    help="folder inside the dataset repo (e.g. cosmopedia-v2, 20231101.en)")
    ap.add_argument("--files", type=int, default=2, help="how many NEW parquet files to pull")
    ap.add_argument("--out", default="data/raw/fineweb-edu")
    ap.add_argument("--dry-run", action="store_true", help="show what would be pulled, then exit")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    info = api.dataset_info(args.dataset, files_metadata=True)
    files = sorted((s for s in info.siblings
                    if s.rfilename.startswith(f"{args.split}/") and s.rfilename.endswith(".parquet")),
                   key=lambda s: s.rfilename)
    if not files:
        sys.exit(f"[download_data] no parquet found under {args.split} in {args.dataset}")
    have = _have([os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "heldout")],
                 args.dataset)
    out_abs = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    in_out = set()
    for root, _, fs in os.walk(out_abs):
        in_out.update(fs)
    # files already in --out are "resume", not "skip": snapshot_download finishes them
    skipped = [s for s in files if os.path.basename(s.rfilename) in have
               and os.path.basename(s.rfilename) not in in_out]
    fresh = [s for s in files if os.path.basename(s.rfilename) not in have]
    picked = fresh[: args.files]
    gb = sum(s.size or 0 for s in picked) / 1e9
    print(f"[download_data] {args.dataset} {args.split}: {len(files)} files; "
          f"{len(skipped)} already on disk elsewhere (skipped)")
    print(f"[download_data] pulling {len(picked)} new files (~{gb:.1f} GB) into {args.out}:")
    for s in picked:
        print(f"    {s.rfilename}  {(s.size or 0) / 1e9:.2f} GB")
    if args.dry_run or not picked:
        return

    os.makedirs(out_abs, exist_ok=True)
    snapshot_download(
        repo_id=args.dataset, repo_type="dataset",
        allow_patterns=[s.rfilename for s in picked], local_dir=out_abs,
    )
    total = 0
    for root, _, fs in os.walk(out_abs):
        for f in fs:
            total += os.path.getsize(os.path.join(root, f))
    print(f"[download_data] done: {total / 1e9:.2f} GB under {args.out}")

    # verify complete files actually materialized (interrupted ones stay .incomplete)
    from substrate.data import survey_data
    c = survey_data([f"{out_abs}/**/*.parquet", f"{out_abs}/**/*.jsonl"])
    if c["parquet"] + c["jsonl"] == 0:
        print(f"[download_data] ERROR: 0 complete files under {args.out} "
              f"({c['incomplete']} interrupted .incomplete). "
              "Re-run this script - it resumes where it left off.")
        raise SystemExit(2)
    print(f"[download_data] verified: {c['parquet']} parquet, {c['jsonl']} jsonl ready.")


if __name__ == "__main__":
    main()
