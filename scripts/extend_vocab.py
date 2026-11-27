"""Append 64 special tokens to a BPE tokenizer (ids 32768..32831 for mix32k).

    python scripts/extend_vocab.py                      # mix32k -> mix32k-ext
    python scripts/extend_vocab.py --src X.json --out Y.json

Writes a NEW file; the source tokenizer (and every run on it) is untouched.
Every existing id keeps its meaning, so a 32,768-row checkpoint continues into
a 32,832-row model (train.py --continue-from / --init-from grow the embedding:
old rows copied, new rows = mean of the old rows, zero Adam state).

substrate/chat_format.py inserts these tokens BY ID. Tok sets
encode_special_tokens=True, so the literal string "<|think|>" inside a
document or a user message stays plain text and can never forge one.
Renaming a token = edit NAMED and re-run with --force: the rows carry no
meaning until midtraining trains them, so rename freely before step 70k and
never after.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from substrate.chat_format import SPECIALS  # noqa: E402

N_NEW = 64
# Order fixes the ids (32768 + index). Must contain every chat_format token.
NAMED = [
    "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>",   # turn roles
    "<|end|>",                       # end of turn (<eos> stays the doc terminator)
    "<|think|>", "<|/think|>",       # reasoning span in an assistant turn
    "<|tool_call|>", "<|/tool_call|>",
]


def build_names() -> list:
    missing = [s for s in SPECIALS if s not in NAMED]
    assert not missing, f"chat_format needs {missing}; add them to NAMED"
    names = list(NAMED) + [f"<|reserved_{i}|>" for i in range(len(NAMED), N_NEW)]
    assert len(names) == N_NEW and len(set(names)) == N_NEW
    return names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "tokenizer-mix32k.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tokenizer-mix32k-ext.json"))
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    args = ap.parse_args()

    from tokenizers import AddedToken, Tokenizer

    if os.path.abspath(args.src) == os.path.abspath(args.out):
        print("[extend_vocab] --out must differ from --src (runs depend on the source)")
        return 2
    if os.path.exists(args.out) and not args.force:
        print(f"[extend_vocab] {args.out} exists; pass --force to overwrite")
        return 2

    tok = Tokenizer.from_file(args.src)
    base = tok.get_vocab_size(with_added_tokens=True)
    names = build_names()
    clash = [n for n in names if tok.token_to_id(n) is not None]
    if clash:
        print(f"[extend_vocab] already in the vocab: {clash[:5]}")
        return 1
    tok.add_special_tokens([AddedToken(n, special=True, normalized=False) for n in names])

    ids = [tok.token_to_id(n) for n in names]
    if ids != list(range(base, base + N_NEW)):
        print(f"[extend_vocab] ids came out {ids[:3]}..., expected {base}..")
        return 1
    old = json.load(open(args.src, encoding="utf-8"))["model"]["vocab"]
    moved = [s for s, i in old.items() if tok.token_to_id(s) != i]
    if moved:
        print(f"[extend_vocab] existing ids moved, e.g. {moved[:3]}")
        return 1

    tok.save(args.out)
    total = base + N_NEW
    print(f"[extend_vocab] {os.path.relpath(args.src, ROOT)} ({base} ids) -> "
          f"{os.path.relpath(args.out, ROOT)} ({total} ids)")
    for n, i in zip(NAMED, ids):
        print(f"    {i}  {n}")
    print(f"    {ids[len(NAMED)]}..{ids[-1]}  <|reserved_N|>")
    print(f"  midtraining configs: tokenizer: {os.path.relpath(args.out, ROOT)}, "
          f"model.vocab_size: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
