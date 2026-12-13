"""Interactive chat REPL for a checkpoint.

Midtraining / post-training checkpoints (tokenizer with the chat special
tokens) use the exact layout of substrate/chat_format.py:

    [<|system|> text <|end|>] <|user|> text <|end|> <|assistant|>

then sample until <|end|>. The model opens its own think block; the reasoning
is shown dimmed (--hide-think to drop it). Multi-turn: each exchange stays in
the context, oldest turns dropped when it exceeds the stage's seq_len.

    python scripts/chat.py --config configs/700m-mid-a.yaml --ckpt ckpts/sub700m-mid-a-0/sub700m-mid-a-0_step00071500.pt
    python scripts/chat.py --config configs/700m-mid-a.yaml --system "You are concise."

Older SFT checkpoints (plain tokenizer, e.g. configs/180m-sft.yaml) fall back
to their single-turn "User: <text>\\nAssistant:" template, stopping on <eos>.

Tool use (chat-format checkpoints): --tools FILE lists tools in the system
turn exactly as training did ("# Tools" + one JSON spec per line, see
chat_format.tools_text). FILE is a JSON list of OpenAI-style or flat
{"name", "description", "parameters"} specs (example:
scripts/chat_tools_example.json). When the model emits a tool call, you play
the tool: answer with

    /tool {"temperature_c": 4, "conditions": "rain"}

which is sent as a <|tool|> turn, and the model continues its answer. For
several calls in one turn, separate the results with ||| in call order.

Loops: --dry 0.8 penalizes long verbatim repeats, --max-think N forces the
answer after N reasoning tokens (substrate/loopguard.py; docs/pipeline.md,
Sampling). Both are off by default.

Commands: /reset clears the conversation, /tool <result> answers a tool call,
/quit exits.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import _bootstrap  # noqa: F401 - locates the substrate package
from _lastargs import parse_with_resume

from generate import generate_safe, load_run
from substrate.chat_format import (CALL_CLOSE, CALL_OPEN, END, ROLE_TOKENS,
                                   SPECIALS, THINK_CLOSE, THINK_OPEN,
                                   tool_spec, tools_text)
from substrate.loopguard import add_guard_args, guard_from_args, guard_note

DIM, RESET = "\033[2m", "\033[0m"
QWEN_TOKENS = (
    "<|im_start|>", "<|im_end|>",
    "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
    "<think>", "</think>",
)


def detect_chat_format(tok) -> str | None:
    """Return 'chat_format', 'qwen', or None for legacy single-turn SFT."""
    vocab = tok.tok.get_vocab()
    if all(s in vocab for s in SPECIALS):
        return "chat_format"
    if all(s in vocab for s in QWEN_TOKENS):
        return "qwen"
    return None


def qwen_tools_text(tools) -> str:
    """Tools block matching Qwen3's tokenizer_config.json chat_template."""
    specs = "\n".join(
        json.dumps({"type": "function", "function": tool_spec(t)}, ensure_ascii=False)
        for t in tools
    )
    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        f"{specs}\n"
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>"
    )


def _sample(model, ids, args, info, stop_id, guard=None):
    t = torch.from_numpy(np.asarray(ids, dtype=np.int64)).unsqueeze(0)
    with torch.no_grad():
        out = generate_safe(model, info, t, max_new_tokens=args.max_new,
                             temperature=args.temperature, top_k=args.top_k,
                             top_p=args.top_p, eos_id=stop_id,
                             repetition_penalty=args.repetition_penalty,
                             guard=guard)
    return torch.cat(out).view(-1).tolist() if out else []


class ChatSession:
    """Token-level history for Substrate chat_format or Qwen3 ChatML."""

    def __init__(self, tok, seq_len, system=None, tools=None, fmt=None):
        self.tok = tok
        self.seq_len = seq_len
        self.fmt = fmt or detect_chat_format(tok)
        if self.fmt is None:
            raise ValueError("tokenizer has neither chat_format nor Qwen ChatML tokens")
        vocab = tok.tok.get_vocab()
        if self.fmt == "chat_format":
            self.role_tokens = {r: vocab[t] for r, t in ROLE_TOKENS.items()}
            self.end_id = vocab[END]
            self.end_name = END
            self.think_open_id = vocab[THINK_OPEN]
            self.think_close_id = vocab[THINK_CLOSE]
            self.call_open_id = vocab[CALL_OPEN]
            self.call_close_id = vocab[CALL_CLOSE]
            self.extra_specials = {
                vocab[s]: s for s in SPECIALS
                if s not in {END, THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE}
            }
            self._turn_tail = []
            tools_str = tools_text(tools) if tools else ""
        else:
            self.im_start_id = vocab["<|im_start|>"]
            self.end_id = vocab["<|im_end|>"]
            self.end_name = "<|im_end|>"
            self.think_open_id = vocab["<think>"]
            self.think_close_id = vocab["</think>"]
            self.call_open_id = vocab["<tool_call>"]
            self.call_close_id = vocab["</tool_call>"]
            self.extra_specials = {
                vocab[s]: s for s in ("<|im_start|>", "<tool_response>", "</tool_response>")
            }
            self._turn_tail = self._enc("\n")
            tools_str = qwen_tools_text(tools) if tools else ""
        # Same composition as chat_format.segments() / Qwen3 chat_template:
        # system text, a blank line, then the tool list (or just the list).
        system = (system or "").strip()
        if tools_str:
            system = (system + "\n\n" if system else "") + tools_str
        self.system = system or None
        self.reset()

    def _enc(self, text):
        return [int(x) for x in self.tok.encode(text)]

    def reset(self):
        self.prefix = []                      # system turn, never dropped
        if self.system:
            self.prefix = self._turn("system", self.system)
        self.turns = []                       # [user ids + assistant ids] per exchange

    def _turn(self, role, text):
        text = text.strip()
        if self.fmt == "chat_format":
            return [self.role_tokens[role]] + self._enc(text) + [self.end_id]
        return [self.im_start_id] + self._enc(f"{role}\n{text}") + [self.end_id] + self._turn_tail

    def _assistant_prefix(self):
        if self.fmt == "chat_format":
            return [self.role_tokens["assistant"]]
        return [self.im_start_id] + self._enc("assistant\n")

    def prompt(self, user_text, max_new):
        return self._prompt(self._turn("user", user_text), max_new)

    def tool_prompt(self, results, max_new):
        """Tool results (in call order) after the assistant's tool-call turn;
        the model then continues as assistant."""
        if self.fmt == "chat_format":
            cur = []
            for r in results:
                cur += self._turn("tool", r)
        else:
            body = "user" + "".join(
                f"\n<tool_response>\n{r.strip()}\n</tool_response>" for r in results
            )
            cur = [self.im_start_id] + self._enc(body) + [self.end_id] + self._turn_tail
        return self._prompt(cur, max_new)

    def _prompt(self, cur, max_new):
        cur = cur + self._assistant_prefix()
        budget = self.seq_len - max_new - len(self.prefix) - len(cur)
        hist = []
        for t in reversed(self.turns):        # newest exchanges first
            if len(t) > budget:
                break
            hist = t + hist
            budget -= len(t)
        self._cur = cur
        return self.prefix + hist + cur, budget < 0

    def commit(self, gen):
        if not gen or gen[-1] != self.end_id:
            gen = gen + [self.end_id]        # cut off by max_new: close the turn
        self.turns.append(self._cur + gen + self._turn_tail)

    def show(self, gen, hide_think):
        """Readable reply: think block dimmed, tool calls marked."""
        parts, buf, in_think = [], [], False
        markers = {
            self.think_open_id, self.think_close_id,
            self.call_open_id, self.call_close_id,
            self.end_id, *self.extra_specials,
        }

        def flush():
            if buf:
                txt = self.tok.decode(buf)
                if not in_think:
                    parts.append(txt)
                elif not hide_think:
                    parts.append(f"{DIM}{txt}{RESET}")
                buf.clear()

        for i in gen:
            if i not in markers:
                buf.append(i)
                continue
            flush()
            if i == self.think_open_id:
                in_think = True
                if not hide_think:
                    parts.append(f"{DIM}[think] {RESET}")
            elif i == self.think_close_id:
                in_think = False
                if not hide_think:
                    parts.append(f"{DIM} [/think]{RESET}\n")
            elif i == self.call_open_id:
                parts.append("\n[tool_call] ")
            elif i == self.call_close_id:
                parts.append(" [/tool_call]")
            elif i != self.end_id:
                parts.append(f"<{self.extra_specials[i]}>")  # a role token mid-turn: worth seeing
        flush()
        if in_think and hide_think:
            return "(still thinking when max-new ran out)"
        return "".join(parts).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="chat with a checkpoint")
    ap.add_argument("--config", default="configs/700m-mid-a.yaml")
    ap.add_argument("--ckpt", default=None, help="checkpoint path (default: latest run)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--run", type=int, default=None)
    ap.add_argument("--system", default=None, help="system prompt (chat-format models)")
    ap.add_argument("--tools", default=None, metavar="JSON",
                    help="JSON file with a list of tool specs to offer the model "
                         "(e.g. scripts/chat_tools_example.json)")
    ap.add_argument("--hide-think", action="store_true", help="show only the answer")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--seq-len", type=int, default=0,
                    help="context window length (0 = config model.seq_len)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="penalize tokens already in prompt/reply (1.0 = off)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="auto = GPU if the model fits in free VRAM, else CPU + RAM")
    ap.add_argument("--fp32", action="store_true",
                    help="keep weights in fp32 on CUDA instead of bf16")
    add_guard_args(ap)
    args = parse_with_resume(ap, "chat")
    if os.name == "nt":
        os.system("")          # turns on ANSI colours in a classic cmd.exe console

    cfg, tok, model, info = load_run(args)
    device = info["device"]
    seq_len = args.seq_len or cfg.model.seq_len
    guard = guard_from_args(args, tok)
    chat_fmt = detect_chat_format(tok)
    tools = None
    if args.tools:
        with open(args.tools, encoding="utf-8") as f:
            tools = json.load(f)
        if isinstance(tools, dict):
            tools = tools.get("tools", [tools])
        if not chat_fmt:
            raise SystemExit("[chat] --tools needs a chat-format checkpoint "
                             "(midtraining / post-training / Qwen tokenizer)")
    sess = ChatSession(tok, seq_len, args.system, tools, fmt=chat_fmt) if chat_fmt else None
    tmpls = {
        "chat_format": "chat_format (<|user|> ... <|assistant|>), stop <|end|>",
        "qwen": "qwen (<|im_start|>user ... <|im_start|>assistant), stop <|im_end|>",
        None: "User:/Assistant:, stop <eos>, single turn",
    }
    print(f"[chat] {info['path']} (step {info['step']}, {device}/{info['dtype']}, "
          f"context {seq_len})  template: {tmpls[chat_fmt]}")
    if sess and args.max_new >= seq_len:
        print(f"[chat] warning: --max-new {args.max_new} >= context {seq_len}; "
              f"pass --seq-len or lower --max-new")
    if tools:
        print(f"[chat] tools offered: "
              f"{', '.join((t.get('function', t)).get('name', '?') for t in tools)}"
              f" - answer a call with /tool <result>")
    print(f"[chat] /reset /tool /quit | temp {args.temperature} top-k {args.top_k} "
          f"top-p {args.top_p} rep-penalty {args.repetition_penalty} max-new {args.max_new}")
    if guard is not None:
        print(f"[chat] loop guard: dry {args.dry} base {args.dry_base} "
              f"allowed {args.dry_allowed} max-think {args.max_think or 'off'}")

    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"/quit", "/exit", "/q"}:
            break
        if q.lower() == "/reset":
            if sess:
                sess.reset()
            print("[chat] conversation cleared")
            continue

        is_tool = q.lower().startswith("/tool")
        if is_tool and sess is None:
            print("[chat] /tool needs a chat-format checkpoint")
            continue
        if is_tool and not sess.turns:
            print("[chat] nothing to answer yet: /tool follows a reply with a tool call")
            continue

        if sess is None:                       # legacy SFT template
            ids = list(tok.encode(f"User: {q}\nAssistant:"))[-seq_len:]
            if not ids:
                continue
            gen = _sample(model, ids, args, info, tok.eos_id, guard)
            text = tok.decode(gen) if gen else ""
            print(f"Bot> {text if text.strip() else '(predicted <eos> immediately)'}")
            continue

        if is_tool:
            results = [r.strip() for r in q[len("/tool"):].split("|||")]
            ids, overflow = sess.tool_prompt(results, args.max_new)
        else:
            ids, overflow = sess.prompt(q, args.max_new)
        if overflow:
            print(f"[chat] message too long for the {seq_len}-token context "
                  f"with max-new {args.max_new}; shorten it, lower --max-new, or raise --seq-len")
            continue
        t0 = time.perf_counter()
        gen = _sample(model, ids, args, info, sess.end_id, guard)
        if info["device"] == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sess.commit(gen)
        reply = sess.show(gen, args.hide_think)
        print(f"Bot> {reply if reply else '(empty turn)'}")
        if gen and dt > 0:
            print(f"{DIM}[chat] {len(gen)} tok in {dt:.2f}s ({len(gen)/dt:.0f} tok/s){RESET}")
        if not gen or gen[-1] != sess.end_id:
            print(f"{DIM}[chat] hit --max-new {args.max_new} before {sess.end_name}{RESET}")
        if guard_note(guard):
            print(f"{DIM}[chat] {guard_note(guard)}{RESET}")
        n_calls = gen.count(sess.call_open_id)
        if n_calls:
            print(f"{DIM}[chat] {n_calls} tool call(s): answer with /tool <result>"
                  f"{' (separate results with |||)' if n_calls > 1 else ''}{RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
