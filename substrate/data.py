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
import zlib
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


def _read_parquet(path: str, skip: int = 0):
    """One {"text": ...} per row (None texts included, so row counts match the
    footer metadata). `skip` jumps past the first rows; whole row groups are
    skipped from metadata without being read."""
    import pyarrow.parquet as pq  # optional dependency
    pf = pq.ParquetFile(path)
    if "text" not in pf.schema_arrow.names:
        return
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if skip >= n:
            skip -= n
            continue
        for batch in pf.iter_batches(batch_size=2048, row_groups=[rg], columns=["text"]):
            texts = batch.column("text").to_pylist()
            if skip:
                drop = min(skip, len(texts))
                texts = texts[drop:]
                skip -= drop
            for t in texts:
                yield {"text": t}


def _parquet_rows(path: str) -> int:
    """Rows _read_parquet would yield, from the footer alone."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    return pf.metadata.num_rows if "text" in pf.schema_arrow.names else 0


def _read_any(path: str):
    if path.endswith(".parquet"):
        return _read_parquet(path)
    return _read_jsonl(path)


class _RowCursor:
    """Rows of a file set in a seeded, per-epoch shuffled file order, with a
    resumable read position.

    `pos` counts every row handed out since the very start (all epochs), so it
    can be stored in a checkpoint. A cursor built with start=N reproduces the
    same file order and skips straight past the first N rows - whole parquet
    files and row groups from footer metadata, without reading them - so a
    resumed run continues where it stopped instead of replaying the data from
    the top. Yields None at each epoch boundary.

    `replay` (row ordinals <= start, 1-based like `pos`) are rows that were
    read before the checkpoint but never trained on (they sat in a shuffle or
    packing buffer). The cursor then starts just before the oldest of them
    and, up to `start`, hands out only those rows, so a resume neither skips
    nor repeats a document. `epochs` counts completed passes (including any
    the start-skip crossed).
    """

    def __init__(self, files_fn, seed: int, start: int = 0, replay=None):
        self.files_fn = files_fn
        self.seed = seed
        self.until = int(start)
        self.only = {int(x) for x in (replay or ()) if 0 < int(x) <= int(start)}
        self.start = (min(self.only) - 1) if self.only else int(start)
        self.pos = self.start
        self.epochs = 0
        self.epoch_rows = 0      # rows per epoch, once a boundary has been seen

    def unread_replay(self):
        """Replay rows not read yet (a checkpoint taken mid-replay keeps them)."""
        return [o for o in self.only if o > self.pos]

    @property
    def epoch_frac(self) -> float:
        """Passes over the source so far (fractional once one epoch's length
        is known)."""
        if not self.epoch_rows:
            return float(self.epochs)
        return max(self.pos, self.until) / self.epoch_rows

    def __iter__(self):
        rng = random.Random(self.seed)
        skip = self.start
        seen = 0                 # rows in this epoch, skipped ones included
        while True:
            files = list(self.files_fn())
            rng.shuffle(files)
            for path in files:
                if path.endswith(".parquet"):
                    if skip:
                        n = _parquet_rows(path)
                        if skip >= n:
                            skip -= n
                            seen += n
                            continue
                    seen += skip
                    rows, skip = _read_parquet(path, skip=skip), 0
                else:
                    rows = _read_jsonl(path)   # no footer: skip by reading
                for row in rows:
                    seen += 1
                    if skip:
                        skip -= 1
                        continue
                    self.pos += 1
                    if self.pos <= self.until and self.pos not in self.only:
                        continue             # trained on before the checkpoint
                    yield row
            self.epochs += 1
            self.epoch_rows = seen
            seen = 0
            yield None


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
                 shuffle_buffer: int = 50000, seed: int = 0, start_rows: int = 0,
                 replay=None, buffer_tokens: int = 0):
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        # buffer_tokens > 0 also caps the buffer by estimated tokens (chars/4),
        # so a long-document source (arXiv) holds a few thousand docs, not 20k
        self.buffer_tokens = int(buffer_tokens)
        self._files = None
        self._buf: list = []      # (ordinal, doc) waiting in the shuffle buffer
        # Read position plus the rows read but not yet trained on (pending()),
        # which a resume replays: nothing is skipped and nothing repeated.
        self.cursor = _RowCursor(self._files_or_raise, seed, start_rows, replay)

    @property
    def rows_read(self) -> int:
        return max(self.cursor.pos, self.cursor.until)

    def pending(self) -> List[int]:
        """Ordinals of rows read but not yet emitted in a window. Subclasses
        that hold rows after the shuffle buffer add theirs."""
        return sorted({o for o, _ in self._buf} | set(self.cursor.unread_replay()))

    def _files_or_raise(self) -> List[str]:
        files = self.files()
        if not files:
            raise FileNotFoundError(
                f"no data files matched {self.source.globs} "
                f"(source {self.source.name!r}). Run scripts/download_data.py "
                f"and scripts/train_bpe.py first (see README)."
            )
        return files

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
        """(ordinal, doc) pairs; None at each epoch boundary."""
        for row in self.cursor:  # re-epochs forever; None = epoch boundary
            if row is None:
                yield None       # (consumed by _shuffled)
                continue
            t = row.get(self.text_key)
            if t:
                yield self.cursor.pos, t

    @staticmethod
    def _est_tokens(doc) -> int:
        return len(doc) // 4 if isinstance(doc, str) else 0

    def _shuffled(self):
        """(ordinal, doc) in shuffled order."""
        buf = self._buf
        target = max(1, self.shuffle_buffer)
        cap = self.buffer_tokens
        est = 0
        rng = random.Random(self.seed + 7)
        for item in self._docs():
            if item is None:
                # epoch boundary: if the whole corpus couldn't fill the buffer,
                # shrink the target so we can never starve (infinite-hang guard)
                if len(buf) < target:
                    target = max(1, len(buf))
                continue
            buf.append(item)
            if cap:
                est += self._est_tokens(item[1])
            while buf and (len(buf) >= target or (cap and est >= cap)):
                i = rng.randrange(len(buf))
                buf[i], buf[-1] = buf[-1], buf[i]
                out = buf.pop()
                if cap:
                    est -= self._est_tokens(out[1])
                yield out
        while buf:
            yield buf.pop()

    def _token_stream(self):
        eos = self.tokenizer.eos_id
        leftover = np.empty(0, dtype=np.int64)
        for _, doc in self._shuffled():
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
        # {source name: rows read} from a checkpoint; set before iterating.
        # Only honoured in the main process (num_workers=0) - worker processes
        # hold their own streams, whose positions the trainer cannot record.
        self.resume_state = None
        # {source name: seed salt}. None = salt by position in the mix (how
        # every run before mix changes started). A resume that changes the mix
        # pins each kept source to the salt it was using, so adding or
        # reordering sources can't change their shuffle order (which would
        # make the recorded read positions point at different rows).
        self.salts = None
        self._streams: List[_SourceStream] = []

    def _salt(self, idx: int, source: Source) -> int:
        if self.salts is None:
            return idx
        if source.name in self.salts:
            return int(self.salts[source.name])
        # a source new to this run: stable per name, clear of the small
        # positional salts older sources hold
        return 1000 + zlib.crc32(source.name.encode("utf-8")) % 1_000_000

    def data_salts(self):
        return {s.name: self._salt(i, s) for i, s in enumerate(self.sources)}

    def _stream(self, source: Source, salt: int) -> _SourceStream:
        info = get_worker_info()
        wid = info.id if info is not None else 0
        # per (worker, source) seed, so two workers never replay one stream
        # and the same source in two runs is not correlated with another
        seed = (self.seed * 1_000_003 + wid * 9_176 + salt * 7919) % (2 ** 31 - 1)
        start = 0
        if info is None and self.resume_state:
            start = int(self.resume_state.get(source.name, 0))
        return _SourceStream(source, self.tokenizer, self.seq_len, self.text_key,
                             self.shuffle_buffer, seed, start_rows=start)

    def data_state(self):
        """{source name: rows read} for the checkpoint, or None if this
        process has not iterated (e.g. the streams live in workers)."""
        if not self._streams:
            return None
        return {s.source.name: s.rows_read for s in self._streams}

    def __iter__(self):
        self._streams = [self._stream(s, self._salt(i, s)) for i, s in enumerate(self.sources)]
        its = [iter(s) for s in self._streams]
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
        # {"chat": rows read, "doc": rows read} from a checkpoint; main
        # process only (see PackedPretrainDataset.resume_state).
        self.resume_state = None
        self._cursors = None

    def _shard(self, files: List[str]) -> List[str]:
        info = get_worker_info()
        if info is not None and info.num_workers > 1 and len(files) >= info.num_workers:
            return files[info.id::info.num_workers]
        return files

    def _chat_files(self) -> List[str]:
        files = self._shard(list(_iter_files(self.chat_globs)))
        if not files:
            raise FileNotFoundError(
                f"no SFT chat files matched {self.chat_globs}. "
                f"Build them first: scripts/sft_data.py")
        return files

    def _doc_files(self) -> List[str]:
        files = self._shard(list(_iter_files(self.doc_globs)))
        if not files:
            raise FileNotFoundError(
                f"no SFT document files matched {self.doc_globs}")
        return files

    def data_state(self):
        if not self._cursors:
            return None
        return {k: c.pos for k, c in self._cursors.items()}

    def _chat_iter(self, cursor: _RowCursor):
        rng = random.Random(self.seed + 11)
        buf: list = []
        target = max(1, self.shuffle_buffer)
        eos = self.tokenizer.eos_id
        for row in cursor:
            if row is None:          # epoch boundary: drain the buffer
                yield from buf
                buf = []
                continue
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

    def _doc_iter(self, cursor: _RowCursor):
        eos = self.tokenizer.eos_id
        leftover = np.empty(0, dtype=np.int64)
        for row in cursor:
            if row is None:          # epoch boundary
                leftover = np.empty(0, dtype=np.int64)
                continue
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

    def __iter__(self):
        state = (self.resume_state or {}) if get_worker_info() is None else {}
        self._cursors = {
            # same seeds as before: chat file order seed+11, doc seed+5
            "chat": _RowCursor(self._chat_files, self.seed + 11, state.get("chat", 0)),
            "doc": _RowCursor(self._doc_files, self.seed + 5, state.get("doc", 0)),
        }
        chat_it = iter(self._chat_iter(self._cursors["chat"]))
        doc_it = iter(self._doc_iter(self._cursors["doc"]))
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
    dropped_eos = 0
    for path in files:
        for row in _read_any(path):
            t = row.get(text_key)
            if not t:
                continue
            buf = np.concatenate([buf, tokenizer.encode(t), [eos]])
            while len(buf) >= seq_len:
                w = buf[:seq_len]
                buf = buf[seq_len:]
                # A document longer than seq_len gets split, and the EOS that
                # should have ended it falls inside a window and disappears.
                # Harmless for a FIXED comparison set (every run loses the same
                # ones, so numbers stay comparable) - but this is not a clean
                # document-level PPL. Counted and reported so nobody mistakes
                # it for one, whatever tokenizer's terminator is in use.
                dropped_eos += int((w == eos).sum())
                windows.append(w)
                if len(windows) >= max_windows:
                    return _heldout_tensor(windows, seq_len, dropped_eos)
        if len(windows) >= max_windows:
            break
    if not windows:
        return None
    return _heldout_tensor(windows, seq_len, dropped_eos)


def _heldout_tensor(windows, seq_len, dropped_eos):
    if dropped_eos:
        print(f"[data] heldout: {len(windows)}x{seq_len} windows "
              f"({dropped_eos} document terminators fell at window cuts: "
              f"docs longer than seq_len are split mid-document)", flush=True)
    return torch.from_numpy(np.stack(windows).astype(np.int64))
