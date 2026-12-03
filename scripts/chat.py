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

Commands: /reset clears the conversation, /tool <result> answers a tool call,
/quit exits.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import _bootstrap  # noqa: F401 - locates the substrate package

from generate import generate_safe, load_run
from substrate.chat_format import (CALL_CLOSE, CALL_OPEN, END, ROLE_TOKENS,
                                   SPECIALS, THINK_CLOSE, THINK_OPEN, tools_text)

DIM, RESET = "\033[2m", "\033[0m"


def _sample(model, ids, args, info, stop_id):
    t = torch.from_numpy(np.asarray(ids, dtype=np.int64)).unsqueeze(0)
    with torch.no_grad():
        out = generate_safe(model, info, t, max_new_tokens=args.max_new,
                             temperature=args.temperature, top_k=args.top_k,
                             top_p=args.top_p, eos_id=stop_id,
                             repetition_penalty=args.repetition_penalty)
    return torch.cat(out).view(-1).tolist() if out else []


class ChatSession:
    """Token-level history in the chat_format layout."""

    def __init__(self, tok, seq_len, system=None, tools=None):
        self.tok = tok
        self.seq_len = seq_len
        vocab = tok.tok.get_vocab()
        self.id = {s: vocab[s] for s in SPECIALS}
        self.name = {v: k for k, v in self.id.items()}
        # Same composition as chat_format.segments(): system text, a blank
        # line, then the tool list; a tools-only system turn is just the list.
        system = (system or "").strip()
        if tools:
            system = (system + "\n\n" if system else "") + tools_text(tools)
        self.system = system or None
        self.reset()

    def reset(self):
        self.prefix = []                      # system turn, never dropped
        if self.system:
            self.prefix = self._turn("system", self.system)
        self.turns = []                       # [user ids + assistant ids] per exchange

    def _turn(self, role, text):
        return ([self.id[ROLE_TOKENS[role]]] + [int(x) for x in self.tok.encode(text.strip())]
                + [self.id[END]])

    def prompt(self, user_text, max_new):
        return self._prompt(self._turn("user", user_text), max_new)

    def tool_prompt(self, results, max_new):
        """Tool results (one <|tool|> turn each, in call order) after the
        assistant's tool-call turn; the model then continues as assistant."""
        cur = []
        for r in results:
            cur += self._turn("tool", r)
        return self._prompt(cur, max_new)

    def _prompt(self, cur, max_new):
        cur = cur + [self.id[ROLE_TOKENS["assistant"]]]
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
        if not gen or gen[-1] != self.id[END]:
            gen = gen + [self.id[END]]        # cut off by max_new: close the turn
        self.turns.append(self._cur + gen)

    def show(self, gen, hide_think):
        """Readable reply: think block dimmed, tool calls marked."""
        parts, buf, in_think = [], [], False

        def flush():
            if buf:
                txt = self.tok.decode(buf)
                if not in_think:
                    parts.append(txt)
                elif not hide_think:
                    parts.append(f"{DIM}{txt}{RESET}")
                buf.clear()

        for i in gen:
            s = self.name.get(i)
            if s is None:
                buf.append(i)
                continue
            flush()
            if s == THINK_OPEN:
                in_think = True
                if not hide_think:
                    parts.append(f"{DIM}[think] {RESET}")
            elif s == THINK_CLOSE:
                in_think = False
                if not hide_think:
                    parts.append(f"{DIM} [/think]{RESET}\n")
            elif s == CALL_OPEN:
                parts.append("\n[tool_call] ")
            elif s == CALL_CLOSE:
                parts.append(" [/tool_call]")
            elif s != END:
                parts.append(f"<{s}>")        # a role token mid-turn: worth seeing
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
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="penalize tokens already in prompt/reply (1.0 = off)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="auto = GPU if the model fits in free VRAM, else CPU + RAM")
    args = ap.parse_args()
    if os.name == "nt":
        os.system("")          # turns on ANSI colours in a classic cmd.exe console

    cfg, tok, model, info = load_run(args)
    device = info["device"]
    chat_fmt = all(s in tok.tok.get_vocab() for s in SPECIALS)
    tools = None
    if args.tools:
        with open(args.tools, encoding="utf-8") as f:
            tools = json.load(f)
        if isinstance(tools, dict):
            tools = tools.get("tools", [tools])
        if not chat_fmt:
            raise SystemExit("[chat] --tools needs a chat-format checkpoint "
                             "(midtraining / post-training tokenizer)")
    sess = ChatSession(tok, cfg.model.seq_len, args.system, tools) if chat_fmt else None
    tmpl = "chat_format (<|user|> ... <|assistant|>), stop <|end|>" if chat_fmt \
        else "User:/Assistant:, stop <eos>, single turn"
    print(f"[chat] {info['path']} (step {info['step']}, {device}, "
          f"context {cfg.model.seq_len})  template: {tmpl}")
    if tools:
        print(f"[chat] tools offered: "
              f"{', '.join((t.get('function', t)).get('name', '?') for t in tools)}"
              f" - answer a call with /tool <result>")
    print(f"[chat] /reset /tool /quit | temp {args.temperature} top-k {args.top_k} "
          f"top-p {args.top_p} rep-penalty {args.repetition_penalty} max-new {args.max_new}")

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
            ids = list(tok.encode(f"User: {q}\nAssistant:"))[-cfg.model.seq_len:]
            if not ids:
                continue
            gen = _sample(model, ids, args, info, tok.eos_id)
            text = tok.decode(gen) if gen else ""
            print(f"Bot> {text if text.strip() else '(predicted <eos> immediately)'}")
            continue

        if is_tool:
            results = [r.strip() for r in q[len("/tool"):].split("|||")]
            ids, overflow = sess.tool_prompt(results, args.max_new)
        else:
            ids, overflow = sess.prompt(q, args.max_new)
        if overflow:
            print(f"[chat] message too long for the {cfg.model.seq_len}-token context "
                  f"with max-new {args.max_new}; shorten it or lower --max-new")
            continue
        gen = _sample(model, ids, args, info, sess.id[END])
        sess.commit(gen)
        reply = sess.show(gen, args.hide_think)
        print(f"Bot> {reply if reply else '(empty turn)'}")
        if not gen or gen[-1] != sess.id[END]:
            print(f"{DIM}[chat] hit --max-new {args.max_new} before <|end|>{RESET}")
        n_calls = gen.count(sess.id[CALL_OPEN])
        if n_calls:
            print(f"{DIM}[chat] {n_calls} tool call(s): answer with /tool <result>"
                  f"{' (separate results with |||)' if n_calls > 1 else ''}{RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
