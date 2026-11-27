"""Shared pieces of the SFT data preparation (docs/sft-prep.md).

Every source adapter turns its raw rows into one normalized record:

  {"id", "source", "category", "teacher", "outcome", "meta",
   "tools": [spec, ...] | None,
   "messages": [{"role": system|user|assistant|tool, "content",
                 "thinking"?, "tool_calls"?: [{"name", "arguments"}],
                 "train"?: false}, ...]}

which is exactly what substrate/chat_format.py renders, plus metadata.
Stage 1 (stage1.py) then counts tokens with the real renderer, applies the
deterministic filters below, and writes data/sft/stage1/.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Dict, Iterable, List, Optional, Tuple

ROLES = {"system": "system", "developer": "system", "user": "user", "human": "user",
         "assistant": "assistant", "gpt": "assistant", "model": "assistant",
         "tool": "tool", "toolResult": "tool", "function": "tool", "ipython": "tool",
         "observation": "tool"}

THINK_RE = re.compile(r"^\s*<think>(.*?)(?:</think>|$)", re.S)
XML_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
XML_FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
TOOL_RESP_RE = re.compile(r"^\s*<tool_response>\s*(.*?)\s*(?:</tool_response>\s*)?$", re.S)


# ----------------------------------------------------------- normalization
def text_of(c) -> str:
    """Message content as one string (handles [{"type": "text", ...}] lists)."""
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for p in c:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and p.get("type") in (None, "text", "output_text", "input_text"):
                out.append(text_of(p.get("text") or p.get("content") or ""))
        return "".join(out)
    if isinstance(c, dict):
        v = c.get("text") or c.get("content")
        return text_of(v) if v is not None else json.dumps(c, ensure_ascii=False)
    return str(c)


def parse_args(a):
    """Tool-call arguments as a dict when possible: JSON, then Python literal
    (pi-harness logs store repr()s), else the raw string."""
    if isinstance(a, (dict, list)) or a is None:
        return a if a is not None else {}
    if isinstance(a, str):
        s = a.strip()
        if not s:
            return {}
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (dict, list)):
                return v
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass
        return s
    return a


def norm_call(c) -> Optional[Dict]:
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except json.JSONDecodeError:
            return None
    if not isinstance(c, dict):
        return None
    fn = c.get("function") if isinstance(c.get("function"), dict) else c
    name = fn.get("name") or c.get("name")
    if not name:
        return None
    args = fn.get("arguments", fn.get("parameters", fn.get("input", c.get("arguments", {}))))
    return {"name": name, "arguments": parse_args(args)}


def split_think(text: str) -> Tuple[str, str]:
    """('reasoning', 'rest') from a leading <think>...</think> block."""
    m = THINK_RE.match(text or "")
    if not m:
        return "", text or ""
    return m.group(1).strip(), text[m.end():]


def parse_xml_calls(text: str) -> Tuple[str, List[Dict]]:
    """Qwen-style calls inside content: <tool_call><function=f><parameter=k>v
    </parameter></function></tool_call>, or <tool_call>{json}</tool_call>."""
    if "<tool_call>" not in text:
        return text, []
    calls = []
    for body in XML_CALL_RE.findall(text):
        fm = XML_FN_RE.search(body)
        if fm:
            args = {k: parse_args(v) if v.strip()[:1] in "[{" else v
                    for k, v in XML_PARAM_RE.findall(fm.group(2))}
            calls.append({"name": fm.group(1), "arguments": args})
        else:
            c = norm_call(body.strip())
            if c:
                calls.append(c)
    return XML_CALL_RE.sub("", text).strip(), calls


def message(role, content="", thinking="", tool_calls=None, train=True) -> Dict:
    m = {"role": role, "content": content or ""}
    if thinking:
        m["thinking"] = thinking
    if tool_calls:
        m["tool_calls"] = tool_calls
    if train is False:
        m["train"] = False
    return m


def from_openai(msgs, train_key: Optional[str] = None) -> Optional[List[Dict]]:
    """_from_openai, or None if the row cannot be converted (counted by stage 1
    as convert_error instead of ending the source)."""
    try:
        return _from_openai(msgs, train_key)
    except Exception:
        return None


def _from_openai(msgs: Iterable[Dict], train_key: Optional[str] = None) -> List[Dict]:
    """Normalize OpenAI-style message lists, including the common variants:
    reasoning_content / reasoning / thinking, <think> blocks inside content,
    XML tool calls inside content, tool results sent as user turns wrapped in
    <tool_response>, developer -> system, per-message trainable flags."""
    if isinstance(msgs, str):
        msgs = parse_args(msgs)
        msgs = msgs if isinstance(msgs, list) else []
    out = []
    for m in msgs or []:
        if not isinstance(m, dict):
            continue
        role = ROLES.get(m.get("role") or m.get("from"))
        if role is None:
            continue
        content = text_of(m.get("content", m.get("value")))
        if role == "user":
            tm = TOOL_RESP_RE.match(content)
            if tm:
                role, content = "tool", tm.group(1)
        if role == "assistant":
            think = (m.get("reasoning_content") or m.get("reasoning") or m.get("thinking") or "")
            think = think if isinstance(think, str) else text_of(think)
            t2, content = split_think(content)
            think = (think or t2).strip()
            content, xml_calls = parse_xml_calls(content)
            calls = [c for c in (norm_call(c) for c in (m.get("tool_calls") or [])) if c]
            calls += xml_calls
            train = True
            for k in ([train_key] if train_key else []) + ["trainable", "train"]:
                if k in m and m[k] is not None:
                    train = bool(m[k])
                    break
            out.append(message("assistant", content.strip(), think, calls, train))
        else:
            out.append(message(role, content.strip()))
    return out


# ----------------------------------------------------------- checks / stats
_NON_LATIN = re.compile(
    "[Ѐ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿"
    "぀-ヿ㐀-䶿一-鿿가-힯]")
_LETTER = re.compile(r"[^\W\d_]")


def dialogue_text(rec) -> str:
    """User + assistant text (not tool output, which may quote anything)."""
    return "\n".join((m.get("content") or "") + "\n" + (m.get("thinking") or "")
                     for m in rec["messages"] if m["role"] in ("user", "assistant"))


def non_english(text: str, limit: float = 0.05) -> bool:
    sample = text[:20000] + text[-20000:] if len(text) > 40000 else text
    letters = len(_LETTER.findall(sample))
    return letters > 0 and len(_NON_LATIN.findall(sample)) / letters > limit


def conv_hash(rec) -> str:
    key = [(m["role"], m.get("content", ""), json.dumps(m.get("tool_calls") or [], sort_keys=True,
                                                       ensure_ascii=False))
           for m in rec["messages"]]
    return hashlib.sha1(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:20]


def prompt_hash(rec) -> str:
    first_user = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
    return hashlib.sha1(" ".join(first_user.lower().split()).encode()).hexdigest()[:20]


def bucket(n: int) -> str:
    return "8k" if n <= 8192 else "16k" if n <= 16384 else "32k" if n <= 32768 else "over"


class Counter:
    """Exact rendered token counts via ChatFormat.segments + batched encoding."""

    def __init__(self, fmt):
        self.fmt = fmt
        self.enc = fmt.tok.tok

    def count(self, recs: List[Dict]) -> List[Optional[Tuple[int, int]]]:
        segs = [self.fmt.segments(r) for r in recs]
        texts, owners = [], []
        res = []
        for i, s in enumerate(segs):
            if s is None:
                res.append(None)
                continue
            n = t = 0
            for piece, learn in s:
                if isinstance(piece, int):
                    n += 1
                    t += learn
                else:
                    texts.append(piece)
                    owners.append((i, learn))
            res.append([n, t])
        if texts:
            for (i, learn), e in zip(owners, self.enc.encode_batch(texts, add_special_tokens=False)):
                res[i][0] += len(e.ids)
                if learn:
                    res[i][1] += len(e.ids)
        return [tuple(r) if r else None for r in res]


def stats(rec, n_tok: int, n_train: int) -> Dict:
    asst = [m for m in rec["messages"] if m["role"] == "assistant"]
    last = asst[-1] if asst else {}
    return {
        "tokens": n_tok, "train_tokens": n_train, "bucket": bucket(n_tok),
        "n_assistant": len(asst),
        "n_calls": sum(len(m.get("tool_calls") or []) for m in asst),
        "think_frac": round(sum(bool(m.get("thinking")) for m in asst) / max(1, len(asst)), 3),
        "complete": bool(last.get("content")) and not last.get("tool_calls"),
        "n_tool_errors": sum(1 for m in rec["messages"] if m["role"] == "tool"
                             and re.search(r"\b(error|exception|traceback|failed)\b",
                                           (m.get("content") or "")[:400], re.I) is not None),
    }
