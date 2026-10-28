"""Streaming data pipeline: glob jsonl/parquet -> tokenize -> shuffle -> pack.

Reads are sequential over shards (HDD-friendly); the shuffle buffer decouples
file order from sample order. Documents are concatenated with EOS and sliced
into fixed windows (GPT-2 style packing).

Weighted mixing: a config may declare `data.mix: {source_name: weight}`
against the registry in configs/sources.yaml. Each source then gets its OWN
packer, and the scheduler interleaves finished windows by weight - so the
ratio is a ratio of TOKENS, not of documents. That distinction matters:
fineweb docs average ~5k chars, reddit posts ~500, so mixing by document would
give reddit roughly a tenth of the token share it was assigned.
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterator, List

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


# ------------------------------------------------------------- named sources
@dataclass
class Source:
    """One named corpus: a glob set plus its share of the training tokens."""
    name: str
    globs: List[str] = field(default_factory=list)
    weight: float = 1.0
    description: str = ""


def load_sources(path: str) -> Dict[str, Source]:
    """Parse configs/sources.yaml -> {name: Source}. Empty dict if absent."""
    import yaml
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    out: Dict[str, Source] = {}
    for name, spec in (raw.get("sources") or {}).items():
        if isinstance(spec, str):                 # allow `name: "glob"`
            spec = {"globs": [spec]}
        globs = spec.get("globs") or []
        if isinstance(globs, str):
            globs = [globs]
        out[name] = Source(name=name, globs=list(globs),
                           description=(spec.get("description") or "").strip())
    return out


def resolve_mix(mix: Dict[str, float], sources_file: str) -> List[Source]:
    """Validate a {name: weight} map against the registry.

    Weights are normalized, so `0.5/0.5` and `5/1` mean the same thing and a
    user never has to make them add to 1.0 by hand.
    """
    reg = load_sources(sources_file)
    unknown = [n for n in mix if n not in reg]
    if unknown:
        known = ", ".join(sorted(reg)) or "(none - no sources_file found)"
        raise SystemExit(
            f"unknown data source(s): {', '.join(unknown)}\n"
            f"  known sources in {sources_file}: {known}")
    total = float(sum(mix.values()))
    if total <= 0:
        raise SystemExit("data.mix weights sum to 0 - give at least one source a positive weight")
    return [Source(name=n, globs=list(reg[n].globs), weight=float(mix[n]) / total,
                   description=reg[n].description)
            for n in mix]


def mix_sources(data_cfg) -> List[Source]:
    """Sources for a DataConfig: the declared mix, or one unweighted source
    over train_glob (the legacy single-corpus behaviour)."""
    if data_cfg.mix:
        return resolve_mix(data_cfg.mix, data_cfg.sources_file)
    return [Source(name="train", globs=list(data_cfg.train_glob))]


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


def mix_report(sources: List[Source], empty: List[str]) -> str:
    """Explain a failed preflight for a multi-source mix: name the source that
    came up dry, show its globs, what IS on disk, and the registry it came from."""
    lines = ["DATA ERROR: a weighted mix references sources with no data files.", ""]
    for s in sources:
        files = _iter_files(s.globs)
        mark = "ok  " if files else "EMPTY"
        lines.append(f"  {mark} {s.name}  (weight {s.weight:.3f})")
        for g in s.globs:
            lines.append(f"        glob {g} -> {len(_iter_files([g]))} file(s)")
    if empty:
        lines += ["", f"  no files for: {', '.join(empty)}"]
        root = os.path.commonpath([os.path.dirname(os.path.expanduser(g))
                                   for s in sources for g in s.globs]) \
            if any(s.globs for s in sources) else "."
        lines.append(f"  searched under: {root}")
        if os.path.isdir(root):
            for entry in sorted(os.listdir(root))[:20]:
                lines.append(f"    {entry}")
    lines += ["", "  Check the names against configs/sources.yaml, or rebuild the "
              "corpus (see its description there)."]
    return "\n".join(lines)


def require_train_data(data_cfg):
    """Preflight: call before model build. Exits fast with a readable report."""
    sources = mix_sources(data_cfg)
    empty = []
    for s in sources:
        if not _iter_files(s.globs):
            empty.append(s.name)
    if not empty:
        return sources
    import sys
    if len(sources) == 1 and sources[0].name == "train":
        c = survey_data(sources[0].globs)
        hint = bool(c['parquet'] or c['jsonl'])
        sys.stderr.write(data_report(sources[0].globs, train_globs=hint) + "\n")
    else:
        sys.stderr.write(mix_report(sources, empty) + "\n")
    raise SystemExit(2)


# ---------------------------------------------------------------- dataset
class _SourceStream:
    """One source -> an infinite stream of packed seq_len token windows.

    Each source owns its shuffle buffer and its packing leftover, so documents
    are packed together within a source but never across sources. That is what
    makes the caller's weight a share of tokens: every window is seq_len
    tokens drawn entirely from one source.
    """

    def __init__(self, source: Source, tokenizer, seq_len: int, text_key: str,
                 shuffle_buffer: int = 50000, seed: int = 0):
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self._files = None

    def files(self) -> List[str]:
        if self._files is None:
            files = _iter_files(self.source.globs)
            info = get_worker_info()
            if info is not None and info.num_workers > 1:
                if len(files) >= info.num_workers:
                    files = files[info.id::info.num_workers]   # shard per worker
                elif files:
                    # Fewer files than workers: a shard would leave some worker
                    # with nothing, so every worker takes the whole source
                    # instead. The TOKEN ratio still holds (each worker emits
                    # its full weighted share) but the source gets re-read once
                    # per worker, so its documents repeat a little more often.
                    print(f"[data] source {self.source.name!r} has {len(files)} "
                          f"file(s) for {info.num_workers} workers; every worker "
                          f"reads it whole (token ratio unaffected, documents "
                          f"repeat more). Add files or lower data.num_workers.",
                          file=sys.stderr, flush=True)
            self._files = files
        return self._files

    def _docs(self):
        rng = random.Random(self.seed)
        while True:  # re-epoch forever
            files = list(self.files())
            if not files:
                raise FileNotFoundError(
                    f"no data files matched {self.source.globs} "
                    f"(source {self.source.name!r}). Run scripts/download_data.py "
                    f"and scripts/train_bpe.py first (see README)."
                )
            rng.shuffle(files)
            for path in files:
                for row in _read_any(path):
                    t = row.get(self.text_key)
                    if t:
                        yield t
            yield None  # epoch boundary marker (consumed by _shuffled)

    def _shuffled(self):
        buf: list = []
        target = max(1, self.shuffle_buffer)
        rng = random.Random(self.seed + 7)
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
        return self._token_stream()


def _round_robin(weights: List[float]) -> Iterator[int]:
    """Interleave source indices so the share of windows matches the weights.

    Deficit scheduling: every step each source accrues its weight, the largest
    deficit wins and pays 1 back. After n windows source i has fired exactly
    floor(n*w_i) times, so a 0.5/0.5 mix is 50/50 at EVERY prefix, not merely
    on average - and with no RNG, so the source sequence is identical on every
    run and a resumed run continues on the same interleaving.

    Weights are normalized here rather than assumed. The identity above only
    holds when they sum to 1: with sum(w) < 1 the credits accrue slower than
    the scheduler spends them and the higher weight takes everything, which is
    a silent, very confusing failure mode.
    """
    total = float(sum(weights))
    if total <= 0:
        raise ValueError(f"_round_robin needs positive weights, got {weights}")
    w = [float(x) / total for x in weights]
    n = len(w)
    credit = [0.0] * n
    while True:
        for i in range(n):
            credit[i] += w[i]
        best = 0
        for i in range(1, n):
            if credit[i] > credit[best]:
                best = i
        credit[best] -= 1.0
        yield best


class PackedPretrainDataset(IterableDataset):
    """Yields [seq_len] long tensors of packed tokens. Infinite (re-epochs)."""

    def __init__(self, globs: List[str], tokenizer, seq_len: int, text_key: str,
                 shuffle_buffer: int = 50000, seed: int = 0, sources=None):
        super().__init__()
        # No mix -> one unnamed source over globs: byte-for-byte the old path.
        self.sources = list(sources) if sources else [
            Source(name="train", globs=list(globs))]
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed

    def _stream(self, source: Source, salt: int) -> _SourceStream:
        info = get_worker_info()
        wid = info.id if info is not None else 0
        # per (worker, source) seed, so two workers never replay one stream
        # and the same source in two runs is not correlated with another
        seed = (self.seed * 1_000_003 + wid * 9_176 + salt * 7919) % (2 ** 31 - 1)
        return _SourceStream(source, self.tokenizer, self.seq_len, self.text_key,
                             self.shuffle_buffer, seed)

    def __iter__(self):
        its = [iter(self._stream(s, salt)) for salt, s in enumerate(self.sources)]
        if len(its) == 1:
            for window in its[0]:
                yield torch.from_numpy(window.astype(np.int64))
            return
        for idx in _round_robin([s.weight for s in self.sources]):
            yield torch.from_numpy(next(its[idx]).astype(np.int64))


class SFTPackDataset(IterableDataset):
    """SFT stream: loss-masked chat rows + unmasked document rows.

    Chat rows come from a jsonl of {messages: [{role, content}, ...]} pairs
    (see scripts/sft_data.py). Each is rendered as  'User: <post>\nAssistant:
    <comment>' + <eos>, padded by the collate fn rather than pre-packed, so the
    turn structure survives. Labels are -100 over the prompt; the answer tokens
    and the trailing <eos> are the only learning signal. Document rows reuse the
    pretraining-style packing (docs joined by <eos>, cut into seq_len windows,
    labels = ids) so plain prose keeps its gradient.

    Yielded elements are dicts {ids, labels} of variable length; sft_collate
    pads each batch to its max length. Infinite (re-epochs both sides).
    """

    def __init__(self, chat_globs: List[str], doc_globs: List[str], tokenizer,
                 seq_len: int = 1024, chat_len: int = 512, chat_share: float = 0.7,
                 shuffle_buffer: int = 50000, seed: int = 0):
        super().__init__()
        self.chat_globs = list(chat_globs)
        self.doc_globs = list(doc_globs)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.chat_len = chat_len
        self.chat_share = max(0.0, min(1.0, float(chat_share)))
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed

    def _shard(self, files: List[str]) -> List[str]:
        info = get_worker_info()
        if info is not None and info.num_workers > 1 and len(files) >= info.num_workers:
            return files[info.id::info.num_workers]
        return files

    def _chat_iter(self):
        rng = random.Random(self.seed + 11)
        buf: list = []
        target = max(1, self.shuffle_buffer)
        prompt_marker = "Assistant:"
        eos = self.tokenizer.eos_id
        while True:
            files = self._shard(list(_iter_files(self.chat_globs)))
            if not files:
                raise FileNotFoundError(
                    f"no SFT chat files matched {self.chat_globs}. "
                    f"Build them first: scripts/sft_data.py")
            rng.shuffle(files)
            for path in files:
                for row in _read_any(path):
                    msgs = row.get("messages") or []
                    if len(msgs) < 2:
                        continue
                    u = (msgs[0].get("content") or "").strip()
                    a = (msgs[-1].get("content") or "").strip()
                    if not u or not a:
                        continue
                    ids = self.tokenizer.encode(f"User: {u}\nAssistant: {a}")
                    n_prompt = len(self.tokenizer.encode(f"User: {u}\nAssistant:"))
                    if len(ids) + 1 > self.chat_len:
                        continue
                    labels = [-100] * n_prompt + list(ids[n_prompt:]) + [eos]
                    item = {"ids": list(ids) + [eos], "labels": labels}
                    buf.append(item)
                    if len(buf) >= target:
                        i = rng.randrange(len(buf))
                        buf[i], buf[-1] = buf[-1], buf[i]
                        yield buf.pop()
            yield from buf
            buf = []

    def _doc_iter(self):
        eos = self.tokenizer.eos_id
        leftover = np.empty(0, dtype=np.int64)
        rng = random.Random(self.seed + 5)
        while True:
            files = self._shard(list(_iter_files(self.doc_globs)))
            if not files:
                raise FileNotFoundError(
                    f"no SFT document files matched {self.doc_globs}")
            rng.shuffle(files)
            for path in files:
                for row in _read_any(path):
                    t = row.get("text")
                    if not t:
                        continue
                    ids = self.tokenizer.encode(t)
                    if len(ids) == 0:
                        continue
                    leftover = np.concatenate([leftover, ids, [eos]])
                    while len(leftover) >= self.seq_len:
                        w = leftover[: self.seq_len]
                        yield {"ids": w, "labels": w.copy()}
                        leftover = leftover[self.seq_len:]
            leftover = np.empty(0, dtype=np.int64)

    def __iter__(self):
        chat_it = iter(self._chat_iter())
        doc_it = iter(self._doc_iter())
        for idx in _round_robin([self.chat_share, 1.0 - self.chat_share]):
            item = next(chat_it) if idx == 0 else next(doc_it)
            yield {"ids": np.asarray(item["ids"], dtype=np.int64),
                   "labels": np.asarray(item["labels"], dtype=np.int64)}


def sft_collate(batch):
    """Pad a batch of SFT rows to the longest row; pads carry -100 labels."""
    width = max(len(b["ids"]) for b in batch)
    eos = 0
    ids = np.full((len(batch), width), eos, dtype=np.int64)
    labels = np.full((len(batch), width), -100, dtype=np.int64)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = b["ids"]
        labels[i, :n] = b["labels"]
    return {"ids": torch.from_numpy(ids),
            "labels": torch.from_numpy(labels)}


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
