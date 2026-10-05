"""Train a BPE tokenizer on the local corpus.
python scripts/train_bpe.py --vocab 32768 [--glob "data/raw/fineweb-edu/**/*.parquet"]
"""
import argparse
import glob
import json
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package


def iter_texts(globs, limit_docs=200_000):
    n = 0
    for g in globs:
        for path in sorted(glob.glob(os.path.expanduser(g), recursive=True)):
            if path.endswith(".parquet"):
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(path)
                for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                    for t in batch.to_pydict()["text"]:
                        if t:
                            yield t
                            n += 1
                            if n >= limit_docs:
                                return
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
                            n += 1
                            if n >= limit_docs:
                                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--glob", nargs="*", default=["data/raw/**/*.parquet", "data/raw/**/*.jsonl"])
    ap.add_argument("--out", default="tokenizer.json")
    ap.add_argument("--docs", type=int, default=200_000)
    args = ap.parse_args()

    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab, show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<bos>", "<eos>"])
    tok.train_from_iterator(iter_texts(args.glob, args.docs), trainer=trainer)
    tok.save(args.out)
    size = tok.get_vocab_size()
    print(f"[train_bpe] saved {args.out} with {size} ids "
          f"(model config vocab must be >= {size})")


if __name__ == "__main__":
    main()
