"""Split long agent traces into pieces of whole steps (docs/sft-prep.md, stage 3).

A trace that does not fit a stage's context is cut only BETWEEN steps, never
inside a message, and nothing is summarized:

    piece = header + [context step] + steps i..j

  header        every message before the first assistant turn (system prompt
                with the tool list, the task), repeated verbatim in each piece
  step          one unit of the trajectory: [a user message] + the assistant
                turn(s) + the tool results they got back
  context step  the step just before i, kept so step i sees the tool result it
                is answering; its assistant turn is context only (train: false)
                - it was trained in the previous piece. Omitted when it does
                not fit.

Pieces are filled greedily with whole steps up to the context. A single step
bigger than the context on its own is dropped (the next piece starts after it).

Visibility check: a step that USES something it can no longer see (a path,
URL, id, file name or long number that appeared earlier in the full trace but
in none of the messages this piece shows) is kept as context with train:
false, so the model is never taught to produce facts it was not shown. The
step itself is not altered. The first piece shows the full prefix, so it never
masks anything.

Tool lists: kept verbatim. A header longer than HEADER_MAX of the context
gets no pieces at that context (OpenClaw's 17.7k header: none at 16k, whole
at 32k). Only a header too long for EVERY context (exgentic traces list ~470
tools, ~98k tokens, and call ~6) is cut to the tools the trace calls plus
random others up to PRUNED_HEADER of the context; such pieces are marked
"tools_pruned".
"""
from __future__ import annotations

import json
import random
import re
from typing import Dict, List, Optional, Tuple

from substrate.chat_format import END, ROLE_TOKENS, ChatFormat, call_text, tools_text

HEADER_MAX = 0.6          # header may use at most this share of the context
LARGEST_CTX = 32768       # tools are pruned only if the header fits no context
PRUNED_HEADER = 0.25      # a pruned header is filled up to this share
OVERLAP = 1               # context steps carried into the next piece

_LIT = re.compile("|".join([
    r"https?://[^\s\"'<>)\]}]+",                                   # URLs
    r"(?:~|\.{1,2})?(?:/[\w.\-@]+){2,}",                           # unix paths
    r"[A-Za-z]:\\[\w\\.\-]+",                                      # windows paths
    r"\b[\w\-]{2,}\.(?:py|js|ts|tsx|jsx|json|csv|tsv|md|txt|html|css|xlsx|xls|"
    r"docx|pdf|yaml|yml|toml|sh|sql|log|xml|java|go|rs|cpp|rb|php|ipynb|png|jpg|svg)\b",
    r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",                                # emails
    r"\b(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9][\w-]{7,}\b",      # ids (letters + digits)
    r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d{2,}\b|\b\d{5,}\b",  # long numbers
]))


def literals(text: str) -> set:
    return {m.group(0).rstrip(".,;:") for m in _LIT.finditer(text)} if text else set()


def _text(m: Dict) -> str:
    c = m.get("content") or ""
    if isinstance(c, list):
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    parts = [c, m.get("thinking") or m.get("reasoning_content") or m.get("reasoning") or ""]
    parts += [call_text(x) for x in m.get("tool_calls") or []]
    return "\n".join(p for p in parts if p)


def _called(msgs) -> set:
    out = set()
    for m in msgs:
        for c in m.get("tool_calls") or []:
            fn = c.get("function", c) if isinstance(c, dict) else {}
            out.add(fn.get("name"))
    return out


def _tool_name(t) -> str:
    if isinstance(t, dict):
        return (t.get("function") or t).get("name", "")
    return str(t)


class Splitter:
    def __init__(self, tokenizer):
        self.fmt = ChatFormat(tokenizer)
        self.tok = tokenizer
        self.role_ids = {self.fmt.id[t] for t in ROLE_TOKENS.values()}

    # ------------------------------------------------------------ layout
    def normalize(self, row: Dict) -> Tuple[List[Dict], list]:
        msgs = [m for m in (row.get("messages") or []) if m.get("role") in ROLE_TOKENS]
        tools = row.get("tools") or []
        if tools and not (msgs and msgs[0]["role"] == "system"):
            msgs = [{"role": "system", "content": ""}] + msgs
        return msgs, tools

    def lengths(self, msgs, tools, mask_think=False) -> Optional[List[int]]:
        """Rendered tokens per message (the system turn includes the tool list).
        Rendering is per segment, so a piece's length is the sum over its
        messages."""
        segs = self.fmt.segments({"messages": msgs, "tools": tools, "mask_think": mask_think})
        if segs is None:
            return None
        texts = [p for p, _ in segs if not isinstance(p, int)]
        enc = self.tok.tok.encode_batch(texts, add_special_tokens=False) if texts else []
        out, it = [], iter(enc)
        for p, _ in segs:
            if isinstance(p, int):
                if p in self.role_ids:
                    out.append(0)
                out[-1] += 1
            else:
                out[-1] += len(next(it).ids)
        assert len(out) == len(msgs), (len(out), len(msgs))
        return out

    @staticmethod
    def units(msgs) -> Tuple[int, List[Tuple[int, int]]]:
        """(header end, [(start, end) message ranges of the steps])."""
        roles = [m["role"] for m in msgs]
        h = roles.index("assistant") if "assistant" in roles else len(roles)
        starts = []
        for i in range(h, len(roles)):
            r, prev = roles[i], roles[i - 1] if i else None
            if i == h or (r == "user" and prev != "user") or (r == "assistant" and prev == "tool"):
                starts.append(i)
        return h, [(s, e) for s, e in zip(starts, starts[1:] + [len(roles)])]

    # ------------------------------------------------------------ pieces
    def _prune(self, msgs, tools, ctx, seed):
        """Tools the trace calls + random others, header <= PRUNED_HEADER*ctx."""
        called = _called(msgs)
        keep = [t for t in tools if _tool_name(t) in called]
        rest = [t for t in tools if _tool_name(t) not in called]
        random.Random(seed).shuffle(rest)
        h = self.units(msgs)[0]

        def hlen(ts):
            L = self.lengths(msgs[:h] + [{"role": "assistant", "content": "x"}], ts)
            return sum(L[:h]) if L else 10 ** 9
        H = hlen(keep)
        if H > HEADER_MAX * ctx:
            return None, None
        per = (hlen(keep + rest[:8]) - H) / 8 if len(rest) >= 8 else 0
        if per > 0:
            n = max(0, int((PRUNED_HEADER * ctx - H) / per))
            keep = keep + rest[:n]
            while rest and hlen(keep) > PRUNED_HEADER * ctx and len(keep) > len(called):
                keep = keep[:-1]
        order = {id(t): i for i, t in enumerate(tools)}
        keep.sort(key=lambda t: order[id(t)])       # original order
        return keep, hlen(keep)

    def prepare(self, row: Dict) -> Optional[Dict]:
        """Everything plan() needs that does not depend on the context, so a
        trace is tokenized once for all its forms."""
        msgs, tools = self.normalize(row)
        L = self.lengths(msgs, tools, bool(row.get("mask_think")))
        if L is None:
            return None
        h, units = self.units(msgs)
        lits = [literals(_text(m)) for m in msgs]
        first: Dict[str, int] = {}
        for i, ls in enumerate(lits):
            for x in ls:
                first.setdefault(x, i)
        return {"msgs": msgs, "tools": tools, "L": L, "h": h, "units": units,
                "lits": lits, "first": first}

    def plan(self, row: Dict, ctx: int, seed=0, prep: Optional[Dict] = None):
        """Pieces of `row` for context `ctx`: (pieces, meta). Each piece is
        (context_step | None, i, j, tokens, trained_steps, masked_steps,
        masked_message_indices) over the step list; pieces with nothing left
        to train are omitted."""
        prep = prep or self.prepare(row)
        if prep is None:
            return [], {"reason": "no trainable turn"}
        msgs, tools, L, h, units = (prep[k] for k in ("msgs", "tools", "L", "h", "units"))
        lits, first = prep["lits"], prep["first"]
        pruned = False
        H = sum(L[:h])
        if H > HEADER_MAX * ctx:
            if H <= HEADER_MAX * LARGEST_CTX or len(tools) < 2:
                return [], {"reason": "header too long for this context"}
            tools, H = self._prune(msgs, tools, ctx, seed)
            if tools is None:
                return [], {"reason": "header too long even pruned"}
            pruned = True
        u = [sum(L[s:e]) for s, e in units]
        head_vis = set().union(*lits[:h]) if h else set()

        pieces, i, n = [], 0, len(units)
        while i < n:
            c = i - 1 if (OVERLAP and i > 0 and H + u[i - 1] + u[i] <= ctx) else None
            if H + u[i] > ctx:                  # one step bigger than the context
                i += 1
                continue
            budget = ctx - H - (u[c] if c is not None else 0)
            j, tot = i, 0
            while j < n and tot + u[j] <= budget:
                tot += u[j]
                j += 1
            # train flags with the visibility check
            vis = set(head_vis)
            if c is not None:
                for k in range(*units[c]):
                    vis |= lits[k]
            trained = masked = 0
            masks = []
            for s in range(i, j):
                for k in range(*units[s]):
                    if msgs[k]["role"] == "assistant" and msgs[k].get("train", True) is not False:
                        need = {x for x in lits[k] if first[x] < k}
                        if i > 0 and need - vis:
                            masked += 1
                            masks.append(k)
                        else:
                            trained += 1
                    vis |= lits[k]
            if trained:
                pieces.append((c, i, j, H + (u[c] if c is not None else 0) + tot,
                               trained, masked, tuple(masks)))
            i = j
        return pieces, {"pruned": pruned, "tools": tools, "header_end": h, "units": units,
                        "msgs": msgs}

    def build(self, row: Dict, piece, meta, k: int, ctx_label: str) -> Dict:
        c, i, j, ntok, _, _, masks = piece
        msgs, units, h = meta["msgs"], meta["units"], meta["header_end"]
        out = [dict(m) for m in msgs[:h]]
        if c is not None:
            for x in range(*units[c]):
                m = dict(msgs[x])
                if m["role"] == "assistant":
                    m["train"] = False
                out.append(m)
        mask = set(masks)
        for x in range(units[i][0], units[j - 1][1]):
            m = dict(msgs[x])
            if x in mask:
                m["train"] = False
            out.append(m)
        rec = {"id": f"{row.get('id')}#{ctx_label}-p{k}", "messages": out}
        if meta["tools"]:
            rec["tools"] = meta["tools"]
        if row.get("mask_think"):
            rec["mask_think"] = True
        rec["split"] = {"piece": k, "steps": [i, j], "context_step": c,
                        "tokens": ntok, "tools_pruned": meta["pruned"]}
        return rec
