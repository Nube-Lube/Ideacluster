"""Build the small text sources that aren't plain HF parquet downloads.

    python scripts/prepare_sources.py natural-reasoning   # split NR: pretrain half + anneal half
    python scripts/prepare_sources.py proofwriter         # download (~205 MB zip) + render to text
    python scripts/prepare_sources.py qasc                # download (~480 MB tar) + group sentences
    python scripts/prepare_sources.py all

Outputs (each one is a source in configs/sources.yaml):
  natural-reasoning  data/raw/natural-reasoning-pt/nr_pt.jsonl      {"text"} - pretraining half
                     data/sft/natural_reasoning_anneal.jsonl         {"messages"} - anneal half
                     The split is by a hash of the question, so the halves are
                     disjoint and re-running gives the same split.
  proofwriter        data/raw/proofwriter/proofwriter-{CWA,OWA}.jsonl
                     One document per theory: the facts and rules, then every
                     question with its answer and, where there is one, the proof
                     written out step by step. Train split only (dev/test stay
                     clean for evaluation); the stage/abduct variants are skipped.
  qasc               data/raw/qasc-corpus/qasc_XX.jsonl
                     The 17M-sentence corpus, hash-shuffled and grouped 32
                     sentences per document (the sentences are independent, so
                     one-per-document would spend a token on <eos> every ~20).

Re-running a step overwrites its outputs. Downloads land in data/downloads/
and are reused if already there.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tarfile
import urllib.request
import zipfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

PW_URL = "https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip"
# data.allenai.org no longer resolves (Nov 2026); the Internet Archive copy is
# the same 480,479,654-byte file, tried second.
QASC_URLS = ["http://data.allenai.org/downloads/qasc/qasc_corpus.tar.gz",
             "https://web.archive.org/web/20230110030346id_/"
             "http://data.allenai.org/downloads/qasc/qasc_corpus.tar.gz"]


def _p(*parts):
    return os.path.join(ROOT, *parts)


def download(url: str, dest: str) -> str:
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        print(f"[prep] reusing {dest}")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    print(f"[prep] downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if total:
                    print(f"\r[prep]   {got / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
    except Exception as e:  # noqa: BLE001 - report any network failure the same way
        raise SystemExit(f"[prep] download failed ({e}).\n"
                         f"  Download it in a browser from {url}\n"
                         f"  and save it as {dest}, then re-run this step.")
    os.replace(tmp, dest)
    return dest


# ------------------------------------------------------------ natural reasoning
def natural_reasoning(args):
    src = _p("data", "sft", "natural_reasoning.jsonl")
    if not os.path.isfile(src):
        raise SystemExit(f"[prep] missing {src}")
    pt_path = _p("data", "raw", "natural-reasoning-pt", "nr_pt.jsonl")
    an_path = _p("data", "sft", "natural_reasoning_anneal.jsonl")
    os.makedirs(os.path.dirname(pt_path), exist_ok=True)
    n_pt = n_an = bad = 0
    with open(src, encoding="utf-8") as fin, \
            open(pt_path + ".tmp", "w", encoding="utf-8") as fpt, \
            open(an_path + ".tmp", "w", encoding="utf-8") as fan:
        for line in fin:
            try:
                row = json.loads(line)
                msgs = row["messages"]
                q = next(m["content"] for m in msgs if m["role"] == "user")
                a = next(m["content"] for m in msgs if m["role"] == "assistant")
            except (json.JSONDecodeError, KeyError, StopIteration, TypeError):
                bad += 1
                continue
            if zlib.crc32(q.strip().encode("utf-8")) % 2 == 0:
                fpt.write(json.dumps({"text": f"{q.strip()}\n\n{a.strip()}"}, ensure_ascii=False) + "\n")
                n_pt += 1
            else:
                fan.write(line if line.endswith("\n") else line + "\n")
                n_an += 1
            if (n_pt + n_an) % 200_000 == 0:
                print(f"\r[prep] natural-reasoning: {n_pt + n_an:,} rows", end="", flush=True)
    os.replace(pt_path + ".tmp", pt_path)
    os.replace(an_path + ".tmp", an_path)
    print(f"\n[prep] natural-reasoning: {n_pt:,} -> {pt_path}\n"
          f"                         {n_an:,} -> {an_path}  ({bad} unreadable rows skipped)")


# ------------------------------------------------------------------ proofwriter
_TOK = re.compile(r"\(|\)|->|%|[A-Za-z]+\d*")


def _parse_proof(rep: str):
    """ProofWriter's proof notation -> nested tuples.
    ((triple1 triple2) -> (rule3 % int1))  is rule3 applied to triple1, triple2,
    concluding int1. nafK is a closed-world 'not stated, so false' premise."""
    toks = _TOK.findall(rep)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take(expect=None):
        nonlocal pos
        t = peek()
        if t is None or (expect and t != expect):
            raise ValueError(f"bad proof {rep!r}")
        pos += 1
        return t

    def expr():
        if peek() == "(":
            take("(")
            items = []
            while peek() not in (")", "->", None):
                items.append(expr())
            if peek() == "->":
                take("->")
                if peek() == "(":
                    take("(")
                    rule = take()
                    take("%")
                    concl = take()
                    take(")")
                else:
                    rule, concl = take(), None
                take(")")
                return ("app", items, rule, concl)
            take(")")
            return ("and", items)
        return take()

    out = expr()
    if pos != len(toks):
        raise ValueError(f"trailing tokens in {rep!r}")
    return out


def _lower_the(s: str) -> str:
    return "the" + s[3:] if s.startswith("The ") else s


def _render_proof(p, theory, inter, question):
    """-> (step sentences, final statements). No steps = stated directly."""
    steps = []

    def facts(node):
        if isinstance(node, str):
            if node.startswith("triple"):
                return [theory["triples"][node]["text"]]
            if node.startswith("naf"):
                return [f"{inter[node]['text']} (nothing says otherwise)"]
            if node.startswith("int"):
                return [inter[node]["text"]]
            raise ValueError(node)
        if node[0] == "and":
            return [t for c in node[1] for t in facts(c)]
        _, items, rule, concl = node
        given = [t for c in items for t in facts(c)]
        concl_text = inter[concl]["text"] if concl else question
        rule_text = theory["rules"][rule]["text"]
        steps.append(f"{' '.join(given)} {rule_text} So {_lower_the(concl_text)}")
        return [concl_text]

    final = facts(p)
    return steps, final


def _render_theory(r, world: str) -> str:
    head = ("Closed world: anything that cannot be derived is false."
            if world == "CWA" else
            "Open world: anything that cannot be derived or refuted is unknown.")
    lines = [head, "", r["theory"].strip(), ""]
    for q in r["questions"].values():
        ans = q["answer"]
        ans_s = ans if isinstance(ans, str) else ("True" if ans else "False")
        strat = q.get("strategy", "")
        lines.append(f"Q: {q['question']}")
        why = ""
        pwi = q.get("proofsWithIntermediates") or []
        if strat in ("proof", "inv-proof") and pwi:
            try:
                p0 = pwi[0]
                inter = p0.get("intermediates") or {}
                if isinstance(inter, list):
                    inter = {}
                tree = _parse_proof(p0["representation"])
                target = q["question"]
                if strat == "inv-proof":
                    # the proof derives the opposite statement
                    target = inter.get("int1", {}).get("text") or target
                steps, final = _render_proof(tree, r, inter, target)
                if not steps:
                    why = (" It is stated directly." if strat == "proof" else
                           f" The opposite is stated: {' '.join(final)}")
                else:
                    body = " ".join(f"({i}) {s}" for i, s in enumerate(steps, 1))
                    why = (f" Proof: {body}" if strat == "proof" else
                           f" The opposite follows: {body}")
            except (ValueError, KeyError, TypeError):
                why = ""
        elif ans_s == "Unknown":
            why = " Neither it nor its opposite follows."
        elif world == "CWA" and ans_s == "False":
            why = " It cannot be derived."
        elif world == "CWA" and ans_s == "True":
            why = " Its opposite cannot be derived."
        lines.append(f"A: {ans_s}.{why}")
    return "\n".join(lines)


def proofwriter(args):
    zpath = download(PW_URL, _p("data", "downloads", "proofwriter", "proofwriter-V2020.12.3.zip"))
    out_dir = _p("data", "raw", "proofwriter")
    os.makedirs(out_dir, exist_ok=True)
    z = zipfile.ZipFile(zpath)
    names = sorted(n for n in z.namelist()
                   if n.endswith("/meta-train.jsonl") and "/birds-electricity/" not in n)
    total_chars = 0
    for world in ("CWA", "OWA"):
        path = os.path.join(out_dir, f"proofwriter-{world}.jsonl")
        n_docs = 0
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for name in names:
                if f"/{world}/" not in name:
                    continue
                with z.open(name) as fh:
                    for line in fh:
                        text = _render_theory(json.loads(line), world)
                        total_chars += len(text)
                        f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                        n_docs += 1
        os.replace(path + ".tmp", path)
        print(f"[prep] proofwriter {world}: {n_docs:,} theories -> {path}")
    print(f"[prep] proofwriter: {total_chars / 1e6:.0f}M chars "
          f"(~{total_chars / 4.0 / 1e6:.0f}M tokens; mix_data.py measures it exactly)")


# ------------------------------------------------------------------------- qasc
def qasc(args):
    dest = _p("data", "downloads", "qasc", "qasc_corpus.tar.gz")
    for i, url in enumerate(QASC_URLS):
        try:
            tpath = download(url, dest)
            break
        except SystemExit:
            if i == len(QASC_URLS) - 1:
                raise
            print(f"[prep] {url} failed; trying the next mirror")
    out_dir = _p("data", "raw", "qasc-corpus")
    os.makedirs(out_dir, exist_ok=True)
    n_buckets, per_doc = 16, 32
    tmp = [open(os.path.join(out_dir, f"bucket{b:02d}.tmp"), "w", encoding="utf-8")
           for b in range(n_buckets)]
    n = 0
    try:
        with tarfile.open(tpath, "r:gz") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".txt"):
                    continue
                fh = tar.extractfile(m)
                for raw in fh:
                    s = raw.decode("utf-8", errors="ignore").strip()
                    if not s:
                        continue
                    tmp[zlib.crc32(s.encode("utf-8")) % n_buckets].write(s + "\n")
                    n += 1
                    if n % 1_000_000 == 0:
                        print(f"\r[prep] qasc: {n / 1e6:.0f}M sentences", end="", flush=True)
    finally:
        for f in tmp:
            f.close()
    if n == 0:
        raise SystemExit(f"[prep] no .txt found inside {tpath}")
    print(f"\n[prep] qasc: {n:,} sentences; shuffling into documents of {per_doc}")
    docs = 0
    for b in range(n_buckets):
        bp = os.path.join(out_dir, f"bucket{b:02d}.tmp")
        with open(bp, encoding="utf-8") as f:
            sents = f.read().splitlines()
        random.Random(b).shuffle(sents)
        with open(os.path.join(out_dir, f"qasc_{b:02d}.jsonl"), "w", encoding="utf-8") as f:
            for i in range(0, len(sents), per_doc):
                f.write(json.dumps({"text": " ".join(sents[i:i + per_doc])}, ensure_ascii=False) + "\n")
                docs += 1
        os.remove(bp)
    print(f"[prep] qasc: {docs:,} documents -> {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["natural-reasoning", "proofwriter", "qasc", "all"])
    args = ap.parse_args()
    steps = (["natural-reasoning", "proofwriter", "qasc"] if args.what == "all" else [args.what])
    for s in steps:
        {"natural-reasoning": natural_reasoning, "proofwriter": proofwriter, "qasc": qasc}[s](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
