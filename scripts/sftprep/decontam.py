"""Benchmark decontamination for the SFT pool (docs/sft-prep.md, stage 3).

  python scripts/sftprep/decontam.py --build          # benchmark n-grams (downloads via lm-eval)
  python scripts/sftprep/decontam.py --scan --workers 4

--build loads every benchmark scripts/bench.py can score (the same lm-eval
task definitions, so the same items), and stores the 13-gram hashes of each
item's question and gold answer in data/sft/decontam/ngrams.pkl.

--scan reads every stage 1 record and checks the text of its system, user
and assistant turns (not reasoning, not tool output: questions arrive in user
turns, answers in assistant ones) against that set. A record with any hit is
listed in data/sft/stage1/_reports/contamination.jsonl, which stage 3 drops.
Exact n-gram overlap after normalization (lowercase, words only) catches
copies and light edits; paraphrases need the stage 2 judge.

The scan also writes _reports/lengths.json: tokens and rows per category in
finer length buckets (2k, 4k, 8k, ...), which stage A (2k context) needs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STAGE1 = os.path.join(ROOT, "data", "sft", "stage1")
NGRAMS = os.path.join(ROOT, "data", "sft", "decontam", "ngrams.pkl")
N = 13
MIN_WORDS = 8            # items shorter than N words: the whole item is one gram
MAX_ITEMS = 4            # a gram shared by more items is benchmark template
                         # text (MMLU moral_scenarios' "does the main character
                         # do something clearly morally wrong ..."), not an item
TASKS = ["arc_easy", "arc_challenge", "piqa", "sciq", "hellaswag", "openbookqa",
         "gsm8k", "mmlu"]
LEN_EDGES = [2048, 4096, 8192, 16384, 32768]
WORD = re.compile(r"[a-z0-9]+")


def words(t: str):
    """Normalized words as stable ints (crc32), so gram hashes - hashes of
    int tuples, which Python does not randomize - match across processes."""
    return [zlib.crc32(w.encode()) for w in WORD.findall(t.lower())]


def grams(ws):
    return [hash(tuple(ws[i:i + N])) for i in range(len(ws) - N + 1)]


# ------------------------------------------------------------ build
def _leaves(d, prefix=""):
    for k, v in d.items():
        name = getattr(k, "group_name", None) or (k if isinstance(k, str) else str(k))
        if isinstance(v, dict):
            yield from _leaves(v, name)
        else:
            yield name, v


def build():
    from lm_eval.tasks import TaskManager, get_task_dict
    td = get_task_dict(TASKS, TaskManager())
    table, short = {}, defaultdict(set)
    seen = defaultdict(int)          # gram -> number of items containing it
    counts = {}
    for name, task in _leaves(td):
        docs = []
        for split in ("test", "validation"):
            has = getattr(task, f"has_{split}_docs", lambda: False)()
            if has:
                docs += list(getattr(task, f"{split}_docs")())
        n = 0
        for doc in docs:
            q = task.doc_to_text(doc)
            parts = [q if isinstance(q, str) else str(q)]
            try:
                tgt = task.doc_to_target(doc)
                ch = task.doc_to_choice(doc) if task.config.doc_to_choice else None
                if ch is not None and isinstance(tgt, int) and 0 <= tgt < len(ch):
                    tgt = ch[tgt]
                parts.append(str(tgt))
            except Exception:
                pass
            mine = set()
            for p in parts:
                ws = words(p)
                if len(ws) < N:
                    if len(ws) >= MIN_WORDS:
                        h = hash(tuple(ws))
                        short[len(ws)].add(h)
                        table.setdefault(h, name)
                        mine.add(h)
                    continue
                for g in grams(ws):
                    table.setdefault(g, name)
                    mine.add(g)
            for g in mine:
                seen[g] += 1
            n += 1
        counts[name] = n
        print(f"  {name:40s} {n:6d} items", flush=True)
    common = {g for g, c in seen.items() if c > MAX_ITEMS}
    for g in common:
        table.pop(g, None)
    short = {L: hs - common for L, hs in short.items()}
    print(f"[decontam] dropped {len(common):,} template grams shared by > {MAX_ITEMS} items")
    os.makedirs(os.path.dirname(NGRAMS), exist_ok=True)
    with open(NGRAMS, "wb") as f:
        pickle.dump({"n": N, "table": table, "short": {k: v for k, v in short.items()},
                     "counts": counts}, f)
    print(f"[decontam] {len(table):,} grams from {sum(counts.values()):,} items -> {NGRAMS}")


# ------------------------------------------------------------- scan
_T = None


def _init():
    global _T
    with open(NGRAMS, "rb") as f:
        _T = pickle.load(f)


def _hits(text):
    tab, short = _T["table"], _T["short"]
    ws = words(text)
    out = set()
    for g in grams(ws):
        t = tab.get(g)
        if t:
            out.add(t)
    if short:                       # short items: match any span of that exact length
        for L, hs in short.items():
            for i in range(0, max(0, len(ws) - L + 1)):
                h = hash(tuple(ws[i:i + L]))
                if h in hs:
                    out.add(tab.get(h, "?"))
    return out


def _bucket(n):
    for e in LEN_EDGES:
        if n <= e:
            return str(e)
    return "over"


def scan_file(path):
    flagged = []
    lens = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            st = r.get("stats") or {}
            b = lens[r.get("category", "?")][_bucket(int(st.get("tokens", 0)))]
            b[0] += 1
            b[1] += int(st.get("tokens", 0))
            text = "\n".join(m.get("content") or "" for m in r.get("messages") or []
                             if m.get("role") in ("system", "user", "assistant")
                             and isinstance(m.get("content"), str))
            h = _hits(text)
            if h:
                flagged.append({"id": r.get("id"), "source": r.get("source"),
                                "category": r.get("category"), "tasks": sorted(h)})
    return path, flagged, {c: {k: v for k, v in d.items()} for c, d in lens.items()}


def scan(workers):
    files = sorted(p for p in glob.glob(os.path.join(STAGE1, "*", "*", "*.jsonl"))
                   if os.sep + "_" not in p.replace(STAGE1, ""))
    rep = os.path.join(STAGE1, "_reports")
    out_c = os.path.join(rep, "contamination.jsonl")
    lens = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    by = defaultdict(lambda: defaultdict(int))
    n_flag = 0
    with Pool(workers, initializer=_init) as pool, open(out_c, "w", encoding="utf-8") as fo:
        for path, flagged, ln in pool.imap_unordered(scan_file, files):
            for x in flagged:
                fo.write(json.dumps(x) + "\n")
                for t in x["tasks"]:
                    by[x["source"]][t] += 1
            n_flag += len(flagged)
            for c, d in ln.items():
                for k, (r, t) in d.items():
                    lens[c][k][0] += r
                    lens[c][k][1] += t
            print(f"  {os.path.relpath(path, STAGE1):60s} flagged {len(flagged)}", flush=True)
    with open(os.path.join(rep, "lengths.json"), "w", encoding="utf-8") as f:
        json.dump({c: {k: {"rows": v[0], "tokens": v[1]} for k, v in sorted(d.items())}
                   for c, d in sorted(lens.items())}, f, indent=1)
    with open(os.path.join(rep, "contamination_summary.json"), "w", encoding="utf-8") as f:
        json.dump({s: dict(v) for s, v in by.items()}, f, indent=1)
    print(f"[decontam] {n_flag:,} records flagged -> {out_c}")
    for s, v in sorted(by.items()):
        print(f"  {s:28s} " + ", ".join(f"{t} {n}" for t, n in sorted(v.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.build:
        build()
    if a.scan:
        scan(a.workers)
