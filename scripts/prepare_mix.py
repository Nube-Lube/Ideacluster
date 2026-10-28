"""Convert downloaded shards into the formats substrate/data.py reads.

  PP2 .jsonl.zst          -> data/raw/proof-pile-2/<subset>/*.parquet  (text)
  Procedural Pile parquet -> data/raw/procedural-pile/*.parquet       (text)
  Scientific Coding       -> data/raw/nemotron-scientific-coding/*.parquet (already text)
  Natural Reasoning jsonl -> data/sft/natural_reasoning.jsonl         (messages)

The pretraining loader reads only a `text` column from parquet, and it cannot
read .jsonl.zst at all.  Natural Reasoning is written as chat rows instead of
`text` because it is consumed by the masked SFT/anneal path, where
SFTPackDataset masks everything before the assistant turn.

Examples:
  python scripts\\prepare_mix.py --dry-run
  python scripts\\prepare_mix.py
  python scripts\\prepare_mix.py --only pp2 --limit 2000   # smoke test
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd
from tqdm import tqdm

CHARS_PER_TOKEN = 3.9  # same planning estimate used elsewhere in the repo
SCHEMA = pa.schema([("text", pa.string())])
PP2_SUBSETS = ("arxiv", "open-web-math", "algebraic-stack")


def iter_zst_jsonl(path: str):
    """Yield decoded JSON objects from a .jsonl.zst file, one line at a time."""
    with open(path, "rb") as raw:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(raw) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
            for line in text:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def write_text_parquet(out_path: str, texts: list[str], writer: pq.ParquetWriter | None):
    """Append one batch; returns the (possibly new) writer."""
    if not texts:
        return writer
    if writer is None:
        writer = pq.ParquetWriter(out_path, SCHEMA, compression="zstd")
    writer.write_table(pa.Table.from_pydict({"text": texts}, schema=SCHEMA))
    return writer


def convert_pp2(src: str, out: str, overwrite: bool, limit: int | None) -> tuple[int, int]:
    rows = chars = 0
    for subset in PP2_SUBSETS:
        in_dir = os.path.join(src, subset, "train")
        files = sorted(glob.glob(os.path.join(in_dir, "*.jsonl.zst")))
        out_dir = os.path.join(out, subset)
        os.makedirs(out_dir, exist_ok=True)
        if not files:
            print(f"  [pp2/{subset}] no files under {in_dir}")
            continue
        for path in tqdm(files, desc=f"pp2/{subset}", unit="shard"):
            name = os.path.basename(path).replace(".jsonl.zst", ".parquet")
            out_path = os.path.join(out_dir, name)
            if os.path.exists(out_path) and not overwrite:
                print(f"  [skip] {out_path} exists (use --overwrite)")
                continue
            tmp = out_path + ".tmp"
            writer = None
            batch: list[str] = []
            n = 0
            c = 0
            try:
                for row in iter_zst_jsonl(path):
                    t = row.get("text")
                    if not isinstance(t, str) or not t:
                        continue
                    batch.append(t)
                    n += 1
                    c += len(t)
                    if len(batch) >= 10000:
                        writer = write_text_parquet(tmp, batch, writer)
                        batch = []
                    if limit and n >= limit:
                        break
                if batch:
                    writer = write_text_parquet(tmp, batch, writer)
                if writer is not None:
                    writer.close()
                    writer = None
                os.replace(tmp, out_path)
                rows += n
                chars += c
                print(f"  [ok] {out_path}: {n:,} rows, ~{c / CHARS_PER_TOKEN / 1e6:.1f}M tokens")
            finally:
                if writer is not None:
                    writer.close()
                if os.path.exists(tmp):
                    os.remove(tmp)
    return rows, chars


def convert_procedural(src: str, out: str, overwrite: bool,
                       limit: int | None) -> tuple[int, int]:
    files = sorted(glob.glob(os.path.join(src, "data", "train-*.parquet")))
    os.makedirs(out, exist_ok=True)
    if not files:
        print(f"  [procedural] no files under {src}/data")
        return 0, 0
    rows = chars = 0
    for path in tqdm(files, desc="procedural", unit="shard"):
        out_path = os.path.join(out, os.path.basename(path))
        if os.path.exists(out_path) and not overwrite:
            print(f"  [skip] {out_path} exists (use --overwrite)")
            continue
        tmp = out_path + ".tmp"
        writer = None
        n = 0
        c = 0
        try:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=8192, columns=["prompt", "answer"]):
                d = batch.to_pydict()
                texts = []
                for prompt, answer in zip(d["prompt"], d["answer"]):
                    if prompt is None:
                        continue
                    prompt = str(prompt).strip()
                    answer = "" if answer is None else str(answer).strip()
                    if not prompt or not answer:
                        continue
                    t = f"{prompt}\n\nAnswer: {answer}"
                    texts.append(t)
                    n += 1
                    c += len(t)
                    if limit and n >= limit:
                        break
                writer = write_text_parquet(tmp, texts, writer)
                if limit and n >= limit:
                    break
            if writer is not None:
                writer.close()
                writer = None
            os.replace(tmp, out_path)
            rows += n
            chars += c
            print(f"  [ok] {out_path}: {n:,} rows, ~{c / CHARS_PER_TOKEN / 1e6:.1f}M tokens")
        finally:
            if writer is not None:
                writer.close()
            if os.path.exists(tmp):
                os.remove(tmp)
    return rows, chars


def copy_scicoding(src: str, out: str, overwrite: bool) -> tuple[int, int]:
    src_path = os.path.join(src, "Nemotron-Pretraining-Scientific-Coding",
                            "part_000000.parquet")
    out_path = os.path.join(out, "part_000000.parquet")
    os.makedirs(out, exist_ok=True)
    if not os.path.isfile(src_path):
        print(f"  [scicoding] missing {src_path}")
        return 0, 0
    if os.path.exists(out_path) and not overwrite:
        print(f"  [skip] {out_path} exists (use --overwrite)")
        return 0, 0
    tmp = out_path + ".tmp"
    shutil.copy2(src_path, tmp)
    os.replace(tmp, out_path)
    pf = pq.ParquetFile(out_path)
    if "text" not in pf.schema_arrow.names:
        print(f"  [scicoding] WARNING: {out_path} has no `text` column "
              f"({pf.schema_arrow.names})")
    print(f"  [ok] {out_path}: {pf.metadata.num_rows:,} rows")
    return pf.metadata.num_rows, 0


def convert_nr(src: str, out: str, overwrite: bool, limit: int | None) -> tuple[int, int]:
    src_path = os.path.join(src, "full.jsonl")
    out_path = os.path.join(out, "natural_reasoning.jsonl")
    os.makedirs(out, exist_ok=True)
    if not os.path.isfile(src_path):
        print(f"  [nr] missing {src_path}")
        return 0, 0
    if os.path.exists(out_path) and not overwrite:
        print(f"  [skip] {out_path} exists (use --overwrite)")
        return 0, 0
    tmp = out_path + ".tmp"
    rows = chars = 0
    total = os.path.getsize(src_path)
    with open(src_path, "r", encoding="utf-8", errors="ignore") as f, \
            open(tmp, "w", encoding="utf-8") as w, \
            tqdm(total=total, unit="B", unit_scale=True, desc="natural-reasoning") as bar:
        for line in f:
            bar.update(len(line))
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = (row.get("question") or "").strip()
            responses = row.get("responses") or []
            if isinstance(responses, dict):
                responses = [responses]
            a = ""
            for response in responses:
                if isinstance(response, dict):
                    a = (response.get("response") or "").strip()
                if a:
                    break
            if not a:
                a = (row.get("reference_answer") or "").strip()
            if not q or not a:
                continue
            rec = {"messages": [{"role": "user", "content": q},
                                {"role": "assistant", "content": a}]}
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows += 1
            chars += len(q) + len(a)
            if limit and rows >= limit:
                break
    os.replace(tmp, out_path)
    print(f"  [ok] {out_path}: {rows:,} rows, ~{chars / CHARS_PER_TOKEN / 1e6:.1f}M tokens")
    return rows, chars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloads", default="data/downloads")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--sft-out", default="data/sft")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["pp2", "procedural", "scicoding", "nr"])
    ap.add_argument("--limit", type=int, default=None,
                    help="max rows per input shard, for a smoke test")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    only = set(args.only or ["pp2", "procedural", "scicoding", "nr"])
    jobs = []
    if "pp2" in only:
        n = sum(len(glob.glob(os.path.join(args.downloads, "proof-pile-2", s,
                                           "train", "*.jsonl.zst")))
                for s in PP2_SUBSETS)
        jobs.append(("pp2", n, os.path.join(args.out, "proof-pile-2")))
    if "procedural" in only:
        n = len(glob.glob(os.path.join(args.downloads, "procedural-pile",
                                       "data", "train-*.parquet")))
        jobs.append(("procedural", n, os.path.join(args.out, "procedural-pile")))
    if "scicoding" in only:
        n = int(os.path.isfile(os.path.join(
            args.downloads, "nemotron-scientific-coding",
            "Nemotron-Pretraining-Scientific-Coding", "part_000000.parquet")))
        jobs.append(("scicoding", n, os.path.join(args.out, "nemotron-scientific-coding")))
    if "nr" in only:
        n = int(os.path.isfile(os.path.join(args.downloads, "natural-reasoning",
                                            "full.jsonl")))
        jobs.append(("nr", n, os.path.join(args.sft_out, "natural_reasoning.jsonl")))

    print("[prepare_mix] inputs under", args.downloads)
    for name, n, target in jobs:
        mark = "ok" if n else "MISSING"
        print(f"  {name:<12} {n:>3} input file(s)  {mark:<7} -> {target}")
    if args.dry_run:
        return

    rows = chars = 0
    if "pp2" in only:
        r, c = convert_pp2(os.path.join(args.downloads, "proof-pile-2"),
                           os.path.join(args.out, "proof-pile-2"),
                           args.overwrite, args.limit)
        rows += r
        chars += c
    if "procedural" in only:
        r, c = convert_procedural(os.path.join(args.downloads, "procedural-pile"),
                                  os.path.join(args.out, "procedural-pile"),
                                  args.overwrite, args.limit)
        rows += r
        chars += c
    if "scicoding" in only:
        r, _ = copy_scicoding(os.path.join(args.downloads,
                                           "nemotron-scientific-coding"),
                              os.path.join(args.out, "nemotron-scientific-coding"),
                              args.overwrite)
        rows += r
    if "nr" in only:
        r, c = convert_nr(os.path.join(args.downloads, "natural-reasoning"),
                          args.sft_out, args.overwrite, args.limit)
        rows += r
        chars += c

    print(f"\n[prepare_mix] done: {rows:,} rows, "
          f"~{chars / CHARS_PER_TOKEN / 1e9:.2f}B text tokens (estimate).")
    print("  Next: add the sources to configs/sources.yaml and set data.mix.")


if __name__ == "__main__":
    main()
