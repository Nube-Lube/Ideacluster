"""Conversation rendering for midtraining / post-training.

One format, with special tokens inserted BY ID (Tok sets
encode_special_tokens=True, so the literal text "<|think|>" in a document or a
user message stays plain text and can never forge a delimiter):

    <|system|> text [# Tools + one JSON spec per line] <|end|>
    <|user|> text <|end|>
    <|assistant|> <|think|> reasoning <|/think|> answer
        [<|tool_call|> {"name": ..., "arguments": ...} <|/tool_call|>]... <|end|>
    <|tool|> result <|end|>

Loss: every token of an assistant turn AFTER its <|assistant|> role token,
through its <|end|> (the model must learn to open the think block, close it,
call tools and end the turn). Role tokens, system / user / tool turns are
context only. A row with "mask_think": true also masks the reasoning span
(think content and both delimiters), leaving loss on the answer only. A turn
with no reasoning (closed teachers hide theirs) gets its empty think block
masked automatically: the model is never taught to skip thinking. An
assistant message with "train": false is context only (no loss at all):
for turns repeated from an earlier window of a chopped trace, or turns a
source marks untrainable.

Input rows (jsonl): {"messages": [{"role", "content", "thinking"?,
"tool_calls"?, "train"?}, ...], "tools"?: [spec, ...], "mask_think"?: bool}.
"reasoning_content" and "reasoning" are accepted as aliases of "thinking".
"tools" (OpenAI {"type": "function", "function": {...}} or flat {"name",
"description", "parameters"}) are listed in the system turn, which is created
if the row has none. Every assistant turn gets a think block (an empty one
when the row has no reasoning) - the model always thinks. The special tokens
come from scripts/extend_vocab.py.

segments() is the single source of truth for the layout: render() encodes
it, and the data-prep scripts count tokens from it (scripts/sftprep).
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple, Union

ROLE_TOKENS = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "tool": "<|tool|>",
}
END = "<|end|>"
THINK_OPEN, THINK_CLOSE = "<|think|>", "<|/think|>"
CALL_OPEN, CALL_CLOSE = "<|tool_call|>", "<|/tool_call|>"
SPECIALS = list(ROLE_TOKENS.values()) + [END, THINK_OPEN, THINK_CLOSE,
                                         CALL_OPEN, CALL_CLOSE]
TOOLS_HEADER = "# Tools"

Piece = Union[str, int]          # text, or a special-token id


def tool_spec(t) -> Dict:
    """{"name", "description", "parameters"} from an OpenAI-style or flat spec."""
    if isinstance(t, str):
        try:
            t = json.loads(t)
        except json.JSONDecodeError:
            return {"name": t}
    fn = t.get("function", t) if isinstance(t, dict) else {}
    params = fn.get("parameters")
    if params is None and isinstance(fn.get("parameters_json"), str):
        try:
            params = json.loads(fn["parameters_json"])
        except json.JSONDecodeError:
            params = None
    out = {"name": fn.get("name", "")}
    if fn.get("description"):
        out["description"] = fn["description"]
    if params:
        out["parameters"] = params
    return out


def tools_text(tools) -> str:
    return TOOLS_HEADER + "\n" + "\n".join(
        json.dumps(tool_spec(t), ensure_ascii=False, separators=(",", ":"))
        for t in tools)


def call_text(call) -> str:
    if isinstance(call, str):
        return call
    fn = call.get("function", call)      # OpenAI style nests under "function"
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return json.dumps({"name": fn.get("name", ""), "arguments": args},
                      ensure_ascii=False)


def _content(m) -> str:
    c = m.get("content") or ""
    if isinstance(c, list):              # [{"type": "text", "text": ...}]
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c


class ChatFormat:
    """Renders conversations to (ids, labels) with label -100 = no loss."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        vocab = tokenizer.tok.get_vocab()
        missing = [s for s in SPECIALS if s not in vocab]
        if missing:
            raise ValueError(
                f"tokenizer lacks the chat special tokens {missing}; build the "
                f"extended tokenizer with scripts/extend_vocab.py and point the "
                f"config's tokenizer at it")
        self.id = {s: vocab[s] for s in SPECIALS}

    def segments(self, row: Dict) -> Optional[List[Tuple[Piece, bool]]]:
        """[(piece, learn)] in order, or None if no assistant turn trains."""
        msgs = [m for m in (row.get("messages") or []) if m.get("role") in ROLE_TOKENS]
        tools = row.get("tools") or []
        if tools and not (msgs and msgs[0].get("role") == "system"):
            msgs = [{"role": "system", "content": ""}] + msgs
        mask_think = bool(row.get("mask_think", False))
        I = self.id
        out: List[Tuple[Piece, bool]] = []
        trained = False
        for i, m in enumerate(msgs):
            role = m["role"]
            content = _content(m).strip()
            out.append((I[ROLE_TOKENS[role]], False))
            if role != "assistant":
                if i == 0 and role == "system" and tools:
                    content = (content + "\n\n" if content else "") + tools_text(tools)
                if content:
                    out.append((content, False))
                out.append((I[END], False))
                continue
            learn = m.get("train", True) is not False
            think = (m.get("thinking") or m.get("reasoning_content")
                     or m.get("reasoning") or "").strip()
            learn_think = learn and bool(think) and not mask_think
            out.append((I[THINK_OPEN], learn_think))
            if think:
                out.append((think, learn_think))
            out.append((I[THINK_CLOSE], learn_think))
            if content:
                out.append((content, learn))
            for call in m.get("tool_calls") or []:
                out.append((I[CALL_OPEN], learn))
                out.append((call_text(call), learn))
                out.append((I[CALL_CLOSE], learn))
            out.append((I[END], learn))
            trained = trained or learn
        return out if trained else None

    def render(self, row: Dict) -> Optional[Tuple[List[int], List[int]]]:
        """(ids, labels), or None if the row has no trainable assistant turn."""
        segs = self.segments(row)
        if segs is None:
            return None
        ids: List[int] = []
        labels: List[int] = []
        for piece, learn in segs:
            toks = [piece] if isinstance(piece, int) else \
                [int(x) for x in self.tok.encode(piece)]
            ids.extend(toks)
            labels.extend(toks if learn else [-100] * len(toks))
        return ids, labels
