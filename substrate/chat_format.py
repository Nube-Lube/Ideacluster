"""Conversation rendering for midtraining / post-training.

One format, with special tokens inserted BY ID (Tok sets
encode_special_tokens=True, so the literal text "<|think|>" in a document or a
user message stays plain text and can never forge a delimiter):

    <|system|> text <|end|>
    <|user|> text <|end|>
    <|assistant|> <|think|> reasoning <|/think|> answer
        [<|tool_call|> {"name": ..., "arguments": ...} <|/tool_call|>]... <|end|>
    <|tool|> result <|end|>

Loss: every token of an assistant turn AFTER its <|assistant|> role token,
through its <|end|> (the model must learn to open the think block, close it,
call tools and end the turn). Role tokens, system / user / tool turns are
context only. A row with "mask_think": true also masks the reasoning span
(think content and both delimiters), leaving loss on the answer only.

Input rows (jsonl): {"messages": [{"role", "content", "thinking"?,
"tool_calls"?}, ...], "mask_think"?: bool}. "reasoning_content" and
"reasoning" are accepted as aliases of "thinking". Every assistant turn gets a
think block (an empty one when the row has no reasoning) - the model always
thinks. The special tokens come from scripts/extend_vocab.py.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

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

    def _text(self, s: str) -> List[int]:
        return [int(x) for x in self.tok.encode(s)] if s else []

    def _call_text(self, call) -> str:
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

    def render(self, row: Dict) -> Optional[Tuple[List[int], List[int]]]:
        """(ids, labels), or None if the row has no assistant turn."""
        msgs = row.get("messages") or []
        mask_think = bool(row.get("mask_think", False))
        ids: List[int] = []
        labels: List[int] = []
        trained = False

        def add(toks, learn):
            ids.extend(toks)
            labels.extend(toks if learn else [-100] * len(toks))

        for m in msgs:
            role = m.get("role")
            if role not in ROLE_TOKENS:
                continue
            content = m.get("content") or ""
            if isinstance(content, list):     # [{"type": "text", "text": ...}]
                content = "".join(p.get("text", "") for p in content
                                  if isinstance(p, dict))
            add([self.id[ROLE_TOKENS[role]]], False)
            if role != "assistant":
                add(self._text(content.strip()) + [self.id[END]], False)
                continue
            think = (m.get("thinking") or m.get("reasoning_content")
                     or m.get("reasoning") or "").strip()
            learn_think = not mask_think
            add([self.id[THINK_OPEN]], learn_think)
            add(self._text(think), learn_think)
            add([self.id[THINK_CLOSE]], learn_think)
            add(self._text(content.strip()), True)
            for call in m.get("tool_calls") or []:
                add([self.id[CALL_OPEN]] + self._text(self._call_text(call))
                    + [self.id[CALL_CLOSE]], True)
            add([self.id[END]], True)
            trained = True
        if not trained:
            return None
        return ids, labels
