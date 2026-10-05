"""Convert your own raw sources into training-ready jsonl.

The loader in substrate/data.py only cares about ONE thing: rows with a
`text` field, as .jsonl (or .parquet) anywhere under data/raw/. So this
script funnels all four of your source types into that single shape:

  inbox/                      <- you drop raw files here (any nesting)
    chatgpt/conversations.json  <- ChatGPT "Export data" download
    academic/*.txt, *.md        <- papers, thesis, notes
    sms/*.csv, *.json           <- text message exports
    reddit/*.json, *.csv        <- saved posts / comments
  data/raw/custom/
    train.jsonl               <- {"text": ...} one doc per line
    heldout.jsonl             <- small eval split (same format)

Usage (from the repo root):
  python scripts\\make_custom_data.py --inbox inbox --out data\\raw\\custom
  python scripts\\make_custom_data.py --inbox inbox --dry-run
  python scripts\\make_custom_data.py --inbox inbox --redact --min-chars 64

Notes:
- Stdlib only (no pandas), mirrors the style of the other scripts/* tools.
- train_glob in configs/*.yaml already includes data/raw/**/*.jsonl, so the
  new files are picked up automatically. Retrain the BPE afterwards if your
  data has a very different vocabulary (chat slang, non-English).
- Your custom files are git-ignored (data/*) so private texts never commit.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys

import _bootstrap  # noqa: F401 - locates the substrate package


# ------------------------------------------------------------------ cleaning
_WS = re.compile(r"[ \t]+")
_MULTI_NL = re.compile(r"\n{3,}")
PHONE = re.compile(r"(\+?1[-.\s]?)?(\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")



def clean(text: str, redact: bool = False) -> str:
    """Normalize whitespace; optionally scrub PII (for SMS/ChatGPT exports)."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = _WS.sub(" ", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _MULTI_NL.sub("\n\n", text).strip()
    if redact:
        text = PHONE.sub("[PHONE]", text)
        text = EMAIL.sub("[EMAIL]", text)
    return text


def chunk(text: str, max_chars: int) -> list[str]:
    """Split long docs on paragraph boundaries so shuffle has granularity.

    The loader concatenates docs with EOS and repacks into fixed windows
    anyway, so this only affects shuffle mixing -- not correctness.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    paras, cur, out = text.split("\n\n"), "", []
    for p in paras:
        if cur and len(cur) + 2 + len(p) > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    final = []  # one pathological paragraph (pasted log) -- hard cut it
    for c in out:
        while len(c) > max_chars * 2:
            final.append(c[:max_chars])
            c = c[max_chars:]
        final.append(c)
    return final

# ------------------------------------------------------------- source readers

def read_txt_md(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [f.read()]


def extract_text_fields(obj) -> str:
    """Best-effort: title+body for reddit-style dicts, else first text field."""
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return ""
    title = obj.get("title", "")
    body = obj.get("selftext", obj.get("body", ""))
    if title or body:
        if body in ("[deleted]", "[removed]", ""):
            return str(title or "").strip()
        joined = f"{title}\n\n{body}" if title and body else str(title or body)
        return joined.strip()
    for key in ("text", "content", "message", "document", "article", "post"):
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def read_jsonl_generic(path: str) -> list[str]:
    docs = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                docs.append(line)
                continue
            t = extract_text_fields(obj)
            if t:
                docs.append(t)
    return docs


def read_json_generic(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        try:
            obj = json.load(f)
        except json.JSONDecodeError:
            return []
    if isinstance(obj, list):
        return [d for d in (extract_text_fields(o) for o in obj) if d]
    if isinstance(obj, dict):
        t = extract_text_fields(obj)
        return [t] if t else []
    return []


def read_csv_generic(path: str) -> list[str]:
    docs = []
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        try:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return []
            cols = [c for c in reader.fieldnames
                    if c and c.lower() not in ("id", "timestamp", "date", "author")]
            for row in reader:
                for pref in ("text", "content", "body", "message", "selftext"):
                    if row.get(pref):
                        docs.append(row[pref])
                        break
                else:
                    docs.append(" ".join(str(row[c] or "") for c in cols))
        except csv.Error:
            pass
    return docs

# -- ChatGPT export: conversations.json -> "User: ... Assistant: ..." docs --

def read_chatgpt(obj: dict) -> list[str]:
    """Parse one ChatGPT conversation dict (mapping of message nodes)."""
    mapping = obj.get("mapping", {})
    turns: list[tuple[float, str, str]] = []
    for node in mapping.values():
        msg = node.get("message") if isinstance(node, dict) else None
        if not msg:
            continue
        author = (msg.get("author") or {}).get("role", "")
        if author == "tool":
            continue  # tool outputs are code dumps, not your voice
        if author not in ("user", "assistant", "system"):
            continue
        content = msg.get("content") or {}
        parts = content.get("parts", [])
        text = " ".join(p for p in parts if isinstance(p, str)).strip()
        if not text:
            continue
        ts = msg.get("create_time") or 0
        label = {"user": "User", "assistant": "Assistant",
                 "system": "System"}.get(author, author)
        turns.append((ts, label, text))
    turns.sort(key=lambda t: t[0])
    if not turns:
        return []
    title = obj.get("title", "untitled")
    transcript = "\n\n".join(f"{label}: {text}" for _, label, text in turns)
    return [f"Conversation: {title}\n\n{transcript}"]


def read_chatgpt_file(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        try:
            obj = json.load(f)
        except json.JSONDecodeError:
            return []
    if isinstance(obj, list):
        docs = []
        for convo in obj:
            if isinstance(convo, dict) and "mapping" in convo:
                docs.extend(read_chatgpt(convo))
            else:
                t = extract_text_fields(convo)
                if t:
                    docs.append(t)
        return docs
    if isinstance(obj, dict) and "mapping" in obj:
        return read_chatgpt(obj)
    return []


# -- SMS / text messages: many tiny rows -> pack into chunk-sized docs --

def read_sms_rows(path: str) -> list[tuple[str, str, str]]:
    """Return (sender, timestamp, body) rows from csv/json/jsonl/txt exports."""
    rows: list[tuple[str, str, str]] = []
    low = path.lower()
    if low.endswith(".csv"):
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                name = {c.lower(): c for c in reader.fieldnames}
                c_body = name.get("body") or name.get("message") or name.get("text")
                c_who = name.get("sender") or name.get("address") or name.get("contact")
                c_when = name.get("timestamp") or name.get("date") or name.get("time")
                if c_body:
                    for r in reader:
                        if r.get(c_body):
                            rows.append ((r.get(c_who, "") or "",
                                          r.get(c_when, "") or "",
                                          r[c_body]))
    elif low.endswith((".json", ".jsonl")):
        objs: list = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            if low.endswith(".jsonl"):
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            objs.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            else:
                try:
                    loaded = json.load(f)
                    objs = loaded if isinstance(loaded, list) else [loaded]
                except json.JSONDecodeError:
                    pass
        for o in objs:
            if not isinstance(o, dict):
                continue
            body = o.get("body") or o.get("message") or o.get("text") or ""
            if body:
                rows.append((str(o.get("sender", o.get("address", ""))),
                             str(o.get("timestamp", o.get("date", ""))), str(body)))
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    rows.append(("", "", line.strip()))
    return rows


def pack_sms(rows, max_chars: int) -> list[str]:
    """Bundle short messages into ~max_chars docs for healthy shuffling.

    A lone 12-word text is a valid doc (the loader packs with EOS), but
    thousands of tiny docs shuffle poorly -- grouping restores
    paragraph-scale documents while keeping speaker labels.
    """
    docs, cur = [], ""
    for sender, _when, body in rows:
        line = f"{sender}: {body}" if sender else body
        if cur and len(cur) + 1 + len(line) > max_chars:
            docs.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        docs.append(cur)
    return docs


# ------------------------------------------------------------------ pipeline
TEXT_EXTS = (".txt", ".md", ".markdown", ".tex", ".rst")


def collect(inbox: str):
    """Walk the inbox; yield (kind, path). Kind: chat/sms/reddit/plain."""
    files = sorted(glob.glob(os.path.join(os.path.expanduser(inbox), "**", "*"),
                             recursive=True))
    for path in files:
        if not os.path.isfile(path):
            continue
        norm = path.lower().replace("\\", "/")
        if os.path.basename(norm) == "conversations.json" or "/chatgpt/" in norm:
            yield ("chat", path)
            continue
        parts = norm.split("/")
        if "sms" in parts or "messages" in parts or "texts" in parts:
            yield ("sms", path)
            continue
        if "reddit" in parts:
            yield ("reddit", path)
            continue
        yield ("plain", path)


def parse_file(kind: str, path: str, sms_chars: int) -> list[str]:
    low = path.lower()
    try:
        if kind == "chat" and low.endswith(".json"):
            return read_chatgpt_file(path)
        if kind == "sms":
            return pack_sms(read_sms_rows(path), sms_chars)
        if low.endswith(TEXT_EXTS):
            return read_txt_md(path)
        if low.endswith(".jsonl"):
            return read_jsonl_generic(path)
        if low.endswith(".json"):
            return read_chatgpt_file(path) or read_json_generic(path)
        if low.endswith(".csv"):
            return read_csv_generic(path)
        if low.endswith(".parquet"):
            return []
    except (OSError, UnicodeError) as e:
        print(f"  [skip] {path}: {e}", file=sys.stderr)
    return []


def main():
    ap = argparse.ArgumentParser(description="convert personal sources to training jsonl")
    ap.add_argument("--inbox", default="inbox", help="folder holding raw files")
    ap.add_argument("--out", default="data/raw/custom", help="output dir")
    ap.add_argument("--dry-run", action="store_true", help="parse + stats, write nothing")
    ap.add_argument("--min-chars", type=int, default=32, help="drop shorter docs")
    ap.add_argument("--max-chars", type=int, default=8000, help="split longer docs (0=off)")
    ap.add_argument("--sms-chars", type=int, default=4000, help="sms pack size")
    ap.add_argument("--heldout-frac", type=float, default=0.02, help="heldout fraction")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--redact", action="store_true", help="mask phones + emails")
    args = ap.parse_args()

    staged: list[tuple[str, str]] = []
    per_kind = {"chat": 0, "sms": 0, "reddit": 0, "plain": 0}
    n_files = 0
    for kind, path in collect(args.inbox):
        if path.lower().endswith(".parquet"):
            print(f"  [note] {path} is already training-ready -- "
                  "leave it under data/raw/, no conversion needed.")
            continue
        docs = parse_file(kind, path, args.sms_chars)
        if docs:
            n_files += 1
            per_kind[kind] += len(docs)
            staged.extend((path, d) for d in docs)

    if not staged:
        sys.exit(f"[make_custom_data] nothing parseable under {args.inbox}/ --\n"
                 "  expected: conversations.json, .txt/.md, .csv/.json/.jsonl.")
    seen: set[str] = set()
    docs: list[str] = []
    n_dup = n_short = 0
    for _src, raw in staged:
        text = clean(raw, redact=args.redact)
        if len(text) < args.min_chars:
            n_short += 1
            continue
        for piece in chunk(text, args.max_chars):
            h = hashlib.sha256(piece.encode("utf-8")).hexdigest()
            if h in seen:
                n_dup += 1
                continue
            seen.add(h)
            docs.append(piece)

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n_held = max(1, int(len(docs) * args.heldout_frac)) if len(docs) > 1 else 0
    held, train = docs[:n_held], docs[n_held:]

    chars = sum(len(d) for d in docs)
    print(f"[make_custom_data] {n_files} files -> {len(docs)} docs "
          f"({chars/1e6:.2f}M chars, ~{chars/4/1e6:.2f}M tokens at ~4 chars/tok)")
    for kind, n in per_kind.items():
        if n:
            print(f"  {kind:6} {n} raw docs")
    print(f"  dropped: {n_short} too short, {n_dup} duplicates")
    print(f"  split: {len(train)} train / {len(held)} heldout")

    if args.dry_run:
        print("  dry run -- nothing written. Longest doc preview:")
        longest = max(docs, key=len)
        print("  " + longest[:400].replace("\n", " ")[:400])
        return

    os.makedirs(args.out, exist_ok=True)
    for name, split in (("train.jsonl", train), ("heldout.jsonl", held)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            for d in split:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
    print(f"[make_custom_data] wrote {args.out}/train.jsonl + heldout.jsonl")
    print("  next: inspect with python scripts\\inspect_parquet.py "
          f"--glob {args.out}/*.jsonl --rows 3")


if __name__ == "__main__":
    main()

