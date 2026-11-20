"""Train a byte-level BPE tokenizer on the local corpus.

Legacy (first N docs of whatever the globs match - FineWeb-only in practice):
    python scripts/train_bpe.py --vocab 32768 [--glob "data/raw/fineweb-edu/**/*.parquet"]

Mix-weighted (recommended): sample each source of a config's data.mix in
proportion to its weight, spread across several files per source, so code,
LaTeX and procedural text get merges of their own:
    python scripts/train_bpe.py --config configs/700m.yaml --split-digits ^
        --out tokenizer-mix32k.json

--split-digits pre-splits every digit (12345 -> 1 2 3 4 5), so numbers always
tokenize the same way - better for arithmetic, ~5% worse compression.

A tokenizer is part of the model: never point an existing run at a different
tokenizer file. The config hash does not cover it, so a resume would silently
reinterpret every token id - start a fresh run with --new instead.
"""
import argparse
import glob
import json
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package


def iter_file_texts(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if t:
                    yield t
    elif path.endswith((".jsonl", ".jsonl.zst")):
        import io
        if path.endswith(".zst"):
            import zstandard as zstd
            raw = io.TextIOWrapper(zstd.open(path, "rb"), encoding="utf-8", errors="ignore")
        else:
            raw = open(path, "r", encoding="utf-8", errors="ignore")
        with raw:
            for line in raw:
                line = line.strip()
                if not line:
                    continue
                try:
                    t = json.loads(line).get("text")
                except json.JSONDecodeError:
                    continue
                if t:
                    yield t


def iter_texts(globs, limit_docs=200_000):
    """Legacy: the first `limit_docs` documents in sorted-glob order."""
    n = 0
    for g in globs:
        for path in sorted(glob.glob(os.path.expanduser(g), recursive=True)):
            for t in iter_file_texts(path):
                yield t
                n += 1
                if n >= limit_docs:
                    return


def iter_mix_texts(sources, total_chars, files_per_source, skip_docs, doc_cap):
    """Each source contributes weight * total_chars of text, drawn evenly from
    up to `files_per_source` files spread across its file list."""
    for s in sources:
        files = []
        for g in s.globs:
            files.extend(sorted(glob.glob(os.path.expanduser(g), recursive=True)))
        files = [f for f in dict.fromkeys(files) if f.endswith((".parquet", ".jsonl", ".jsonl.zst"))]
        if not files:
            print(f"[train_bpe] WARNING: source {s.name!r} has no files - skipped", flush=True)
            continue
        k = min(files_per_source, len(files))
        picks = [files[round(i * (len(files) - 1) / max(1, k - 1))] for i in range(k)]
        picks = list(dict.fromkeys(picks))
        per_file = int(total_chars * s.weight / len(picks))
        got_total = 0
        for path in picks:
            got = 0
            for i, t in enumerate(iter_file_texts(path)):
                if i < skip_docs:
                    continue
                t = t[:doc_cap]
                got += len(t)
                yield t
                if got >= per_file:
                    break
            got_total += got
        print(f"[train_bpe] {s.name:28s} {s.weight:6.1%}  {got_total / 1e6:7.1f}M chars "
              f"from {len(picks)} file(s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--glob", nargs="*", default=["data/raw/**/*.parquet", "data/raw/**/*.jsonl"])
    ap.add_argument("--out", default="tokenizer.json")
    ap.add_argument("--docs", type=int, default=200_000, help="legacy mode: number of docs")
    ap.add_argument("--config", default=None,
                    help="sample by this config's data.mix weights instead of --glob")
    ap.add_argument("--chars", type=float, default=400e6, help="mix mode: total chars to sample")
    ap.add_argument("--files-per-source", type=int, default=8)
    ap.add_argument("--skip-docs", type=int, default=0,
                    help="mix mode: skip the first N docs of each file (keeps an eval slice unseen)")
    ap.add_argument("--doc-cap", type=int, default=20000,
                    help="mix mode: truncate docs to N chars so a few huge ones can't dominate")
    ap.add_argument("--split-digits", action="store_true",
                    help="tokenize every digit separately (consistent numbers)")
    args = ap.parse_args()

    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    tok = Tokenizer(models.BPE(unk_token=None))
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    if args.split_digits:
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), byte_level])
    else:
        tok.pre_tokenizer = byte_level
    tok.decoder = decoders.ByteLevel()

    if args.config:
        from substrate.config import load_config
        from substrate.data import mix_sources
        cfg = load_config(args.config)
        if not cfg.data.mix:
            raise SystemExit(f"{args.config} has no data.mix - use --glob mode instead")
        texts = iter_mix_texts(mix_sources(cfg.data), int(args.chars), args.files_per_source,
                               args.skip_docs, args.doc_cap)
    else:
        texts = iter_texts(args.glob, args.docs)

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab, show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<bos>", "<eos>"])
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(args.out)
    size = tok.get_vocab_size()
    print(f"[train_bpe] saved {args.out} with {size} ids "
          f"(model config vocab must be >= {size})")


if __name__ == "__main__":
    main()
