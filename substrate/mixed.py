"""Mixed stream for midtraining and post-training (docs/pipeline.md).

Two kinds of source share one stream:

- document sources (the pretraining kind, parquet/jsonl with a text column):
  documents packed into seq_len windows exactly as in pretraining - same
  per-source seeds and read cursors, so a source continued from the pretraining
  checkpoint keeps its read position and never replays a document - but every
  window also carries segment ids and per-document positions for document
  masking;
- SFT sources (jsonl conversations, rendered by substrate/chat_format.py):
  whole conversations packed first-fit into windows (never split), the
  leftover padded with label -100. A conversation longer than seq_len is
  dropped and counted.

Each window comes from ONE source. A deficit scheduler picks the next source
so that each source's share of REAL (non-pad) tokens follows its weight at
the current global step; weights and the SFT share may be schedules
[[step, value], ...] (substrate.utils.sched_value). The trainer sets
`dataset.step` before every optimizer step, which is why this stream needs
num_workers: 0 (it also needs it for exact resume).

Window dict: ids, labels (-100 = no loss), seg (segment id per token), pos
(position inside its document), all [seq_len] int64.
"""
from __future__ import annotations

import sys
import zlib
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset

from .chat_format import ChatFormat
from .data import Source, _SourceStream
from .utils import sched_value


def _window(ids: np.ndarray, starts: np.ndarray, labels: Optional[np.ndarray] = None,
            n_real: Optional[int] = None) -> Dict:
    """Segment ids, positions and labels for one window. starts[i] marks the
    first token of a document; a window that opens mid-document (the tail of
    a document split at the previous window's edge) starts at position 0."""
    L = len(ids)
    idx = np.arange(L, dtype=np.int64)
    seg = np.cumsum(starts.astype(np.int64))
    last_start = np.maximum.accumulate(np.where(starts, idx, 0))
    pos = idx - last_start
    if labels is None:
        labels = ids.copy()
    labels = labels.copy()
    # a document's first token cannot be predicted from the document before
    # it (it is masked out of view), so it is not a target
    labels[starts] = -100
    return {"ids": ids.astype(np.int64), "labels": labels.astype(np.int64),
            "seg": seg, "pos": pos, "n": int(L if n_real is None else n_real)}


class _DocWindows(_SourceStream):
    """_SourceStream (same cursor, shuffle and seed) that also records where
    each document starts."""

    def _token_stream(self):
        eos = self.tokenizer.eos_id
        L = self.seq_len
        ids_buf = np.empty(0, dtype=np.int64)
        st_buf = np.empty(0, dtype=bool)
        for _, doc in self._shuffled():
            ids = self.tokenizer.encode(doc)
            if len(ids) == 0:
                continue
            st = np.zeros(len(ids) + 1, dtype=bool)
            st[0] = True
            ids_buf = np.concatenate([ids_buf, ids, [eos]])
            st_buf = np.concatenate([st_buf, st])
            while len(ids_buf) >= L:
                yield _window(ids_buf[:L], st_buf[:L])
                ids_buf, st_buf = ids_buf[L:], st_buf[L:]


class _SFTWindows(_SourceStream):
    """Conversations from jsonl rows, packed whole into windows."""

    PACK_BUFFER = 64        # pending conversations to choose a fit from
    MAX_DROP_STREAK = 100_000

    def __init__(self, *a, fmt: ChatFormat = None, **kw):
        super().__init__(*a, **kw)
        self.fmt = fmt
        self.dropped_long = 0
        self.dropped_empty = 0
        self.packed = 0
        self._pend_ords: List[int] = []   # rendered, waiting to be packed
        self._win_ords: List[int] = []    # packed into the window being built

    def _docs(self):
        for row in self.cursor:
            if row is None:
                yield None
            elif isinstance(row, dict) and row.get("messages"):
                yield self.cursor.pos, row

    def pending(self) -> List[int]:
        return sorted(set(super().pending()) | set(self._pend_ords) | set(self._win_ords))

    def _emit(self, ids: List[int], labels: List[int], starts: List[bool]) -> Dict:
        L, n = self.seq_len, len(ids)
        pad = L - n
        ids_a = np.full(L, self.tokenizer.eos_id, dtype=np.int64)
        lab_a = np.full(L, -100, dtype=np.int64)
        st_a = np.zeros(L, dtype=bool)
        ids_a[:n], lab_a[:n], st_a[:n] = ids, labels, starts
        if pad:
            st_a[n] = True          # the padding is its own segment
        return _window(ids_a, st_a, lab_a, n_real=n)

    def _token_stream(self):
        L = self.seq_len
        rows = self._shuffled()
        pend: list = []
        ords = self._pend_ords             # parallel to pend
        win = self._win_ords
        ids: List[int] = []
        labels: List[int] = []
        starts: List[bool] = []
        streak = 0
        while True:
            while len(pend) < self.PACK_BUFFER:
                o, row = next(rows)
                r = self.fmt.render(row)
                if r is None:
                    self.dropped_empty += 1
                elif len(r[0]) > L:
                    self.dropped_long += 1
                else:
                    pend.append(r)
                    ords.append(o)
                    streak = 0
                    continue
                streak += 1
                if streak > self.MAX_DROP_STREAK:
                    raise RuntimeError(
                        f"SFT source {self.source.name!r}: {streak} rows in a row "
                        f"were empty or longer than seq_len {L} - wrong files, or "
                        f"this stage's context is too short for them")
            room = L - len(ids)
            j = next((i for i, (a, _) in enumerate(pend) if len(a) <= room), None)
            if j is None:
                w = self._emit(ids, labels, starts)
                ids, labels, starts = [], [], []
                win.clear()
                yield w
                continue
            a, b = pend.pop(j)
            win.append(ords.pop(j))
            ids += a
            labels += b
            starts += [True] + [False] * (len(a) - 1)
            self.packed += 1
            if len(ids) == L:
                w = self._emit(ids, labels, starts)
                ids, labels, starts = [], [], []
                win.clear()
                yield w


class MixedStreamDataset(IterableDataset):
    def __init__(self, doc_sources: List[Source], sft_sources: List[Source],
                 sft_share, tokenizer, seq_len: int, text_key: str = "text",
                 shuffle_buffer: int = 20000, sft_shuffle_buffer: int = 2000,
                 seed: int = 0, buffer_tokens: int = 0):
        super().__init__()
        self.doc_sources = list(doc_sources)
        self.sft_sources = list(sft_sources)
        names = [s.name for s in self.doc_sources + self.sft_sources]
        if len(set(names)) != len(names):
            raise ValueError(f"a source appears twice in the mix: {names}")
        self.sft_share = sft_share
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.shuffle_buffer = shuffle_buffer
        self.sft_shuffle_buffer = sft_shuffle_buffer
        self.buffer_tokens = buffer_tokens   # document sources only
        self.seed = seed
        self.fmt = ChatFormat(tokenizer) if self.sft_sources else None
        self.step = 0                  # global step; the trainer keeps it current
        self.resume_state = None       # {source: rows read}
        self.resume_pending = None     # {source: [row ordinals to replay]}
        self.salts = None              # {source: seed salt}
        self.credits: Dict[str, float] = {}
        self.last_n = float(seq_len)
        self.emitted: Dict[str, int] = {}
        self._streams: Dict[str, _SourceStream] = {}

    # ---- weights
    def weights(self, step: int) -> Dict[str, float]:
        """Each source's share of real tokens at `step` (sums to 1)."""
        share = sched_value(self.sft_share, step) if self.sft_sources else 0.0
        out: Dict[str, float] = {}
        for side, srcs in ((1.0 - share, self.doc_sources), (share, self.sft_sources)):
            raw = {s.name: max(0.0, sched_value(s.weight, step)) for s in srcs}
            tot = sum(raw.values())
            if side > 0 and tot <= 0:
                raise ValueError(f"step {step}: every source on one side of the mix "
                                 f"has weight 0 but that side's share is {side:.3f}")
            for k, v in raw.items():
                out[k] = side * v / tot if tot > 0 else 0.0
        return out

    def _pick(self, w: Dict[str, float]) -> str:
        """Deficit round robin over real tokens: every source accrues its
        weight times the last window's tokens, the largest credit wins and
        pays back what its window actually holds. No RNG: the same credits
        and token counts give the same sequence on every run."""
        for k, v in w.items():
            self.credits[k] = self.credits.get(k, 0.0) + v * self.last_n
        best = None
        for k in w:                     # dict order = config order: stable ties
            if w[k] > 0 and (best is None or self.credits[k] > self.credits[best]):
                best = k
        return best

    # ---- seeds / state
    def _salt(self, name: str) -> int:
        if self.salts and name in self.salts:
            return int(self.salts[name])
        return 1000 + zlib.crc32(name.encode("utf-8")) % 1_000_000

    def data_salts(self) -> Dict[str, int]:
        return {s.name: self._salt(s.name) for s in self.doc_sources + self.sft_sources}

    def data_state(self):
        if not self._streams:
            return None
        return {k: s.rows_read for k, s in self._streams.items()}

    def data_pending(self):
        """{source: ordinals of rows read but not yet trained on}; a resume
        replays them (see _RowCursor)."""
        if not self._streams:
            return None
        return {k: s.pending() for k, s in self._streams.items()}

    def epochs(self) -> Dict[str, float]:
        return {k: s.cursor.epoch_frac for k, s in self._streams.items()}

    def sched_state(self) -> Dict:
        return {"credits": dict(self.credits), "last_n": self.last_n}

    def load_sched_state(self, st: Optional[Dict]) -> None:
        if st:
            self.credits = {k: float(v) for k, v in st.get("credits", {}).items()}
            self.last_n = float(st.get("last_n", self.seq_len))

    def sft_stats(self) -> Dict[str, Dict[str, int]]:
        return {k: {"packed": s.packed, "dropped_long": s.dropped_long,
                    "dropped_empty": s.dropped_empty}
                for k, s in self._streams.items() if isinstance(s, _SFTWindows)}

    def _seed(self, name: str) -> int:
        # identical to PackedPretrainDataset._stream (main process, wid 0), so
        # a source continued from pretraining reproduces its file order
        return (self.seed * 1_000_003 + self._salt(name) * 7919) % (2 ** 31 - 1)

    def __iter__(self):
        state = self.resume_state or {}
        pend = self.resume_pending or {}
        self._streams = {}
        for s in self.doc_sources:
            self._streams[s.name] = _DocWindows(
                s, self.tokenizer, self.seq_len, self.text_key, self.shuffle_buffer,
                self._seed(s.name), start_rows=int(state.get(s.name, 0)),
                replay=pend.get(s.name), buffer_tokens=self.buffer_tokens)
        for s in self.sft_sources:
            self._streams[s.name] = _SFTWindows(
                s, self.tokenizer, self.seq_len, "messages", self.sft_shuffle_buffer,
                self._seed(s.name), start_rows=int(state.get(s.name, 0)),
                replay=pend.get(s.name), fmt=self.fmt)
        its = {k: iter(v) for k, v in self._streams.items()}
        while True:
            name = self._pick(self.weights(self.step))
            win = next(its[name])
            n = win.pop("n")
            self.credits[name] -= n
            self.last_n = float(n)
            self.emitted[name] = self.emitted.get(name, 0) + n
            yield {k: torch.from_numpy(v) for k, v in win.items()}


def resolve_mixed_sources(data_cfg):
    """(doc_sources, sft_sources) for a mixed-stream config. Weights stay as
    given (number or schedule); MixedStreamDataset normalizes per step."""
    from .data import _iter_files, load_sources
    reg = load_sources(data_cfg.sources_file)
    out = []
    for mix in (data_cfg.mix or {}, data_cfg.sft_mix or {}):
        unknown = [n for n in mix if n not in reg]
        if unknown:
            raise SystemExit(f"unknown data source(s): {', '.join(unknown)} "
                             f"(not in {data_cfg.sources_file})")
        out.append([Source(name=n, globs=list(reg[n].globs), weight=mix[n],
                           description=reg[n].description) for n in mix])
    doc, sft = out
    if not doc and not sft:
        raise SystemExit("mixed stream: data.mix and data.sft_mix are both empty")
    empty = [s.name for s in doc + sft if not _iter_files(s.globs)]
    if empty:
        for s in doc + sft:
            mark = "EMPTY" if s.name in empty else "ok   "
            print(f"  {mark} {s.name}: {s.globs}", file=sys.stderr)
        raise SystemExit(f"DATA ERROR: no files for {', '.join(empty)} - build or "
                         f"download them first (see configs/sources.yaml)")
    return doc, sft
