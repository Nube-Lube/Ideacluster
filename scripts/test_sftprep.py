"""Checks for scripts/sftprep: message normalization and token counting.

  python scripts/test_sftprep.py

CPU only, no data needed beyond the extended tokenizer.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "sftprep"))

from common import Counter, from_openai, non_english, parse_args, stats  # noqa: E402
from classical import html_text  # noqa: E402
from substrate.chat_format import ChatFormat  # noqa: E402
from substrate.tokenizer import Tok  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


print("[1] normalization")
m = from_openai([
    {"role": "developer", "content": [{"type": "text", "text": "sys"}]},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "<think>\nplan it\n</think>\nok\n<tool_call>\n<function=get_x>\n"
                                     "<parameter=id>\n42\n</parameter>\n<parameter=opts>\n{\"a\": 1}\n"
                                     "</parameter>\n</function>\n</tool_call>"},
    {"role": "user", "content": "<tool_response>\n{\"v\": 1}\n</tool_response>"},
    {"role": "assistant", "reasoning_content": "done", "content": "final",
     "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{\"k\": \"v\"}"}}]},
    {"role": "assistant", "content": "x", "trainable": False},
])
check([x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant", "assistant"],
      "roles: developer -> system, <tool_response> user turn -> tool")
check(m[2]["thinking"] == "plan it" and m[2]["content"] == "ok",
      "<think> block moved to thinking, tags gone from content")
check(m[2]["tool_calls"] == [{"name": "get_x", "arguments": {"id": "42", "opts": {"a": 1}}}],
      "XML tool call parsed (JSON parameter values decoded)")
check(m[3]["content"] == '{"v": 1}', "tool_response wrapper stripped")
check(m[4]["tool_calls"] == [{"name": "f", "arguments": {"k": "v"}}] and m[4]["thinking"] == "done",
      "OpenAI tool_calls with string arguments -> dict; reasoning_content -> thinking")
check(m[5].get("train") is False, "trainable: false -> train: false")
check(parse_args("{'command': 'ls -la', 'n': 3}") == {"command": "ls -la", "n": 3},
      "Python-repr arguments (pi logs) parsed")
check(from_openai([{"role": "user", "content": {"weird": object()}}]) is None,
      "an unconvertible row returns None (counted as convert_error), never raises")
check(non_english("这是一个中文句子，用来测试语言检测。" * 5) and not non_english("Plain English text. " * 20),
      "non-English detection")
check(html_text("<p>Use <code>ls</code>:</p><pre><code>ls -la\n</code></pre><ul><li>one</li></ul>")
      == "Use `ls`:\n\n```\nls -la\n```\n\n- one", "Stack Exchange HTML -> text")

print("[2] token counts match the renderer")
fmt = ChatFormat(Tok(os.path.join(ROOT, "tokenizer-mix32k-ext.json")))
rec = {"messages": m, "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}
ids, labels = fmt.render(rec)
(n, t), = Counter(fmt).count([rec])
check(n == len(ids) and t == sum(l != -100 for l in labels),
      f"Counter == render: {n} tokens, {t} trained")
s = stats(rec, n, t)
check(s["n_assistant"] == 3 and s["n_calls"] == 2 and s["bucket"] == "8k", "stats fields")

print("\nall sftprep checks passed" if not FAILS else f"\n{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
