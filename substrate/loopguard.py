"""Stops a model from looping while it generates text (sampling time only).

Two independent parts, both off by default:

  DRY (dry > 0): when the next token would extend a verbatim copy of at least
  `dry_allowed` tokens, its logit is lowered by

      min(dry_cap, dry * dry_base ** (copied - dry_allowed))

  so short repeats are free and long ones quickly become impossible. Only text
  the model wrote in this reply counts: copying from the user's message or a
  tool result is never penalized. Every special token (<|/think|>, ...) starts
  a new section, so an answer may repeat what the reasoning drafted. Special
  tokens are never penalized and tool-call arguments are left alone. There are
  no "sequence breaker" characters: they cap the penalty for loops that
  contain them.

  Think limit (max_think > 0): after that many reasoning tokens, <|/think|>
  is forced and the model goes on to its answer.

The bookkeeping is plain Python on the token ids generate() already reads
back. With DRY on, one dict lookup per token while nothing repeats; the logits
are touched only while a copy of dry_allowed tokens is in progress.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

from .chat_format import CALL_CLOSE, CALL_OPEN, SPECIALS, THINK_CLOSE, THINK_OPEN

MAX_MATCHES = 64          # live copies tracked at once (newest kept)


class LoopGuard:
    def __init__(self, dry: float = 0.0, dry_base: float = 1.75,
                 dry_allowed: int = 24, dry_cap: float = 30.0,
                 max_think: int = 0, specials: Iterable[int] = (),
                 think_open: Optional[int] = None, think_close: Optional[int] = None,
                 call_open: Optional[int] = None, call_close: Optional[int] = None):
        if dry_allowed < 1:
            raise ValueError("dry_allowed must be at least 1")
        if dry > 0 and dry_base < 1.0:
            raise ValueError("dry_base must be at least 1.0")
        self.dry, self.dry_base = float(dry), float(dry_base)
        self.allowed, self.cap = int(dry_allowed), float(dry_cap)
        self.max_think = int(max_think)
        self.specials = frozenset(specials)
        self.think_open, self.think_close = think_open, think_close
        self.call_open, self.call_close = call_open, call_close
        self.start()

    def start(self, prompt_ids=()):
        """Forget everything; called by generate() before each reply."""
        self.penalized = 0                 # steps where a penalty was applied
        self.forced_close = False
        self._think = None                 # tokens inside the open think block
        self._in_call = False
        for t in prompt_ids:               # a prompt may end inside a think block
            if t == self.think_open:
                self._think = 0
            elif t in self.specials:
                self._think = None
            elif self._think is not None:
                self._think += 1
        self._new_section()

    def _new_section(self):
        self._seq = []
        self._next: Dict[tuple, list] = {}  # last `allowed` ids -> following positions
        self._live: Dict[int, int] = {}     # position of the next copied id -> copied so far

    def forced(self) -> Optional[int]:
        """Token id that must come next, or None."""
        if (self.max_think > 0 and self._think is not None
                and self._think >= self.max_think and self.think_close is not None):
            self.forced_close = True
            return self.think_close
        return None

    def penalties(self) -> Dict[int, float]:
        """{token id: amount to subtract from its logit} for the next token."""
        out: Dict[int, float] = {}
        for pos, copied in self._live.items():
            tid = self._seq[pos]
            # exponent bounded so a very long copy cannot overflow a float
            p = min(self.cap, self.dry * self.dry_base ** min(copied - self.allowed, 256))
            if p > out.get(tid, 0.0):
                out[tid] = p
        return out

    def adjust(self, row):
        """row: [1, V] logits -> the same with the DRY penalty applied."""
        if not self._live:
            return row
        pen = self.penalties()
        row = row.clone()
        for tid, p in pen.items():         # nearly always a single token
            row[0, tid] -= p
        self.penalized += 1
        return row

    def push(self, tid: int):
        """Record the token that was just chosen."""
        if tid in self.specials:
            if tid == self.think_open:
                self._think = 0
            else:
                self._think = None
            if tid == self.call_open:
                self._in_call = True
            elif tid == self.call_close:
                self._in_call = False
            self._new_section()
            return
        if self._think is not None:
            self._think += 1
        if self.dry <= 0 or self._in_call:
            return
        seq = self._seq
        live = {p + 1: n + 1 for p, n in self._live.items() if seq[p] == tid}
        seq.append(tid)
        if len(seq) >= self.allowed:
            key = tuple(seq[-self.allowed:])
            here = self._next.setdefault(key, [])
            for p in here:                 # copies that just reached `allowed`
                live.setdefault(p, self.allowed)
            here.append(len(seq))
            if len(here) > MAX_MATCHES:
                del here[0]
        if len(live) > MAX_MATCHES:
            # Keep the longest copies: they decide the penalty.
            live = dict(sorted(live.items(), key=lambda kv: -kv[1])[:MAX_MATCHES])
        self._live = live


def add_guard_args(ap):
    g = ap.add_argument_group("loop guard (see docs/pipeline.md, Sampling)")
    g.add_argument("--dry", type=float, default=0.0,
                   help="DRY penalty strength against verbatim loops (0 = off; try 0.8)")
    g.add_argument("--dry-base", type=float, default=1.75,
                   help="growth of the DRY penalty per extra copied token")
    g.add_argument("--dry-allowed", type=int, default=24,
                   help="copied tokens allowed before DRY applies")
    g.add_argument("--max-think", type=int, default=0,
                   help="force <|/think|> after this many reasoning tokens (0 = off)")


_QWEN_SPECIALS = ("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
                  "<tool_response>", "</tool_response>", "<think>", "</think>")


def guard_from_args(args, tok) -> Optional[LoopGuard]:
    """LoopGuard for the parsed flags, or None when everything is off."""
    if args.dry <= 0 and args.max_think <= 0:
        return None
    vocab = tok.tok.get_vocab()
    if THINK_CLOSE in vocab or any(s in vocab for s in SPECIALS):
        names = SPECIALS
        t_open, t_close, c_open, c_close = THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE
    elif "</think>" in vocab and "<|im_end|>" in vocab:
        names = _QWEN_SPECIALS
        t_open, t_close, c_open, c_close = "<think>", "</think>", "<tool_call>", "</tool_call>"
    else:
        names = ()
        t_open, t_close, c_open, c_close = THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE
    specials = {vocab[s] for s in names if s in vocab}
    if tok.eos_id is not None:
        specials.add(tok.eos_id)
    if args.max_think > 0 and t_close not in vocab:
        print("[guard] --max-think ignored: this tokenizer has no <|/think|> token")
    return LoopGuard(args.dry, args.dry_base, args.dry_allowed,
                     max_think=args.max_think, specials=specials,
                     think_open=vocab.get(t_open), think_close=vocab.get(t_close),
                     call_open=vocab.get(c_open), call_close=vocab.get(c_close))


def guard_note(guard: Optional[LoopGuard]) -> str:
    """One line on what the guard did in the last reply ('' if nothing)."""
    if guard is None:
        return ""
    notes = []
    if guard.penalized:
        notes.append(f"DRY applied at {guard.penalized} tokens")
    if guard.forced_close:
        notes.append(f"reasoning cut at {guard.max_think} tokens")
    return "; ".join(notes)


class RepeatDetector:
    """Detects verbatim loops of >= `threshold` tokens without touching logits.

    Reuses LoopGuard's exact anchor-table matching within a section (resets at
    special tokens like <|/think|> so echoing a draft in the final answer is
    allowed). Safe for on-policy RL rollouts: never modifies sampling logits.
    """

    def __init__(self, threshold: int = 128, anchor: int = 24,
                 specials: Iterable[int] = ()):
        if threshold < 1:
            raise ValueError("threshold must be at least 1")
        self.threshold = int(threshold)
        self.anchor = min(int(anchor), self.threshold)
        self.specials = frozenset(specials)
        self.reset()

    def reset(self):
        self._seq: list = []
        self._next: Dict[tuple, list] = {}
        self._live: Dict[int, int] = {}
        self.triggered = False

    def push(self, tid: int) -> bool:
        """Record a generated token; return True once a verbatim repeat hits threshold."""
        if tid in self.specials:
            self._seq.clear()
            self._next.clear()
            self._live.clear()
            return False
        seq = self._seq
        live = {p + 1: n + 1 for p, n in self._live.items() if p < len(seq) and seq[p] == tid}
        seq.append(tid)
        if len(seq) >= self.anchor:
            key = tuple(seq[-self.anchor:])
            here = self._next.setdefault(key, [])
            for p in here:
                live.setdefault(p, self.anchor)
            here.append(len(seq))
            if len(here) > MAX_MATCHES:
                del here[0]
        if len(live) > MAX_MATCHES:
            live = dict(sorted(live.items(), key=lambda kv: -kv[1])[:MAX_MATCHES])
        self._live = live
        if live and max(live.values()) >= self.threshold:
            self.triggered = True
            return True
        return False
