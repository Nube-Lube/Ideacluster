"""Streaming data pipeline: glob jsonl/parquet -> tokenize -> shuffle -> pack.

Reads are sequential over shards (HDD-friendly); the shuffle buffer decouples
file order from sample order. Documents are concatenated with EOS and sliced
into fixed windows (GPT-2 style packing).
"""
from __future__ import annotations

import glob
import json
import os
import random
from typing import Iterator, List

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


# ---------------------------------------------------------------- file readers
def _iter_files(globs: List[str]):
    """Expand globs to a file list. recursive=True is REQUIRED: without it
    Python treats ** like * (one level only) and files under
    data/raw/fineweb-edu/sample/100BT/ silently vanish."""
    files = []
    for g in globs:
        files.extend(sorted(glob.glob(os.path.expanduser(g), recursive=True)))
    seen, out = set(), []
    for f in files:  # de-dup, preserve order
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _read_jsonl(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _read_parquet(path: str):
    import pyarrow.parquet as pq  # optional dependency
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2048):
        cols = batch.to_pydict()
        if "text" in cols:
            for t in cols["text"]:
                yield {"text": t}


def _read_any(path: str):
    if path.endswith(".parquet"):
        return _read_parquet(path)
    return _read_jsonl(path)


# ---------------------------------------------------------------- file survey
def survey_data(globs):
    """Walk the roots of the globs and count what's actually on disk.
    Returns dict(parquet, jsonl, incomplete, roots)."""
    import glob as _glob
    roots = set()
    for g in globs:
        roots.add(os.path.expanduser(g).split("*")[0] or ".")
    counts = {"parquet": 0, "jsonl": 0, "incomplete": 0, "roots": sorted(roots)}
    for root in counts["roots"]:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(".parquet"):
                    counts["parquet"] += 1
                elif f.endswith(".jsonl"):
                    counts["jsonl"] += 1
                elif f.endswith(".incomplete"):
                    counts["incomplete"] += 1
    return counts


def data_report(globs, train_globs=None):
    """Human-readable explanation for 'no data files matched'."""
    c = survey_data(globs)
    lines = [
        "DATA ERROR: the configured train globs matched no complete files.",
        f"Globs searched (relative to {os.getcwd()}): {globs}",
        f"On disk: {c['parquet']} parquet, {c['jsonl']} jsonl, "
        f"{c['incomplete']} interrupted (*.incomplete)",
    ]
    if c["incomplete"]:
        lines.append(
            "  -> a previous download was cancelled mid-file. Re-running "
            "scripts/download_data.py RESUMES those files (does not restart).")
    if c["parquet"] == 0 and c["jsonl"] == 0 and not c["incomplete"]:
        lines.append("  -> no data at all. Run: python scripts/download_data.py --files 2")
    if (c["parquet"] or c["jsonl"]) and train_globs:
        lines.append(
            "  -> complete files EXIST on disk but the globs did not reach them. "
            "Globs are recursive in this version (** crosses all levels); if you "
            "still see this, the files sit outside the glob roots - move them "
            "under data/raw/ or point train_glob at their actual folder.")
    return "\n".join(lines)


def require_train_data(data_cfg):
    """Preflight: call before model build. Exits fast with a readable report."""
    files = _iter_files(list(data_cfg.train_glob))
    if files:
        return files
    import sys
    c = survey_data(data_cfg.train_glob)
    hint = bool(c["parquet"] or c["jsonl"])
    sys.stderr.write(data_report(data_cfg.train_glob, train_globs=hint) + "\n")
    raise SystemExit(2)


# ---------------------------------------------------------------- dataset
class PackedPretrainDataset(IterableDataset):
    """Yields [seq_len] long tensors of packed tokens. Infinite (re-epochs)."""

    def __init__(self, globs: List[str], tokenizer, seq_len: int, text_key: str,
                 shuffle_buffer: int = 50000, seed: int = 0):
        super().__init__()
        self.globs = globs
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self._files = None

    def _worker_shards(self):
        info = get_worker_info()
        if info is None or info.num_workers <= 1:
            return self.files()
        return self.files()[info.id::info.num_workers]

    def files(self):
        if self._files is None:
            self._files = _iter_files(self.globs)
        return self._files

    def _docs(self):
        while True:  # re-epoch forever
            files = list(self._worker_shards())
            if not files:
                raise FileNotFoundError(
                    f"no data files matched {self.globs}. Run scripts/download_data.py "
                    f"and scripts/train_bpe.py first (see README)."
                )
            random.shuffle(files)
            for path in files:
                for row in _read_any(path):
                    t = row.get(self.text_key)
                    if t:
                        yield t
            yield None  # epoch boundary marker (consumed by _shuffled)

    def _shuffled(self):
        buf: list = []
        target = max(1, self.shuffle_buffer)
        rng = random.Random(self.seed)
        for doc in self._docs():
            if doc is None:
                # epoch boundary: if the whole corpus couldn't fill the buffer,
                # shrink the target so we can never starve (infinite-hang guard)
                if len(buf) < target:
                    target = max(1, len(buf))
                continue
            buf.append(doc)
            if len(buf) >= target:
                i = rng.randrange(len(buf))
                buf[i], buf[-1] = buf[-1], buf[i]
                yield buf.pop()
        yield from buf

    def _token_stream(self):
        eos = self.tokenizer.eos_id
        leftover = np.empty(0, dtype=np.int64)
        for doc in self._shuffled():
            ids = self.tokenizer.encode(doc)
            if len(ids) == 0:
                continue
            leftover = np.concatenate([leftover, ids, [eos]])
            while len(leftover) >= self.seq_len:
                yield leftover[: self.seq_len]
                leftover = leftover[self.seq_len:]

    def __iter__(self):
        # re-derive per worker/process so state isn't shared
        for window in self._token_stream():
            yield torch.from_numpy(window.astype(np.int64))


def build_heldout(globs: List[str], tokenizer, seq_len: int, text_key: str,
                  max_windows: int = 256) -> torch.Tensor:
    """Fixed, in-memory eval set (same windows every eval -> comparable numbers)."""
    files = _iter_files(globs)
    if not files:
        return None
    eos = tokenizer.eos_id
    buf = np.empty(0, dtype=np.int64)
    windows = []
    for path in files:
        for row in _read_any(path):
            t = row.get(text_key)
            if not t:
                continue
            buf = np.concatenate([buf, tokenizer.encode(t), [eos]])
            while len(buf) >= seq_len:
                windows.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(windows) >= max_windows:
                    return torch.from_numpy(np.stack(windows).astype(np.int64))
        if len(windows) >= max_windows:
            break
    if not windows:
        return None
    return torch.from_numpy(np.stack(windows[:max_windows]).astype(np.int64))
