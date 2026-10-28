"""Convert downloaded HuggingFace chat datasets into the canonical SFT JSONL.

Tier B sources (see credits.md). The source is detected from the COLUMNS, not
from the folder name, so a renamed download still works:

  data/sft/src/eli5/      sentence-transformers/eli5 -> pair/train-*.parquet
                                             (question, answer)
  data/sft/src/shp/       stanfordnlp/SHP        -> <subreddit>/<split>.json
                                             (history, human_ref_A/B, labels)
  data/sft/src/smoltalk2/ HuggingFaceTB/smoltalk2 -> SFT/<split>/*.parquet
                                             (messages, source)

Output: data/sft/sft-<name>.jsonl, one record per line:

  {"messages": [{"role": "user", "content": ...},
                {"role": "assistant", "content": ...}],
   "meta": {"id": "<sha1[:8]>", "source": ..., ...}}

`meta.id` is the sha1 of the canonical record body - the id scheme the
lubriscraper canonical format uses - so dedup works across every source.
Source post ids stay in `meta.post_id` where the source has one; that is what
the reddit heldout exclusion matches on.

Every row is a single exchange: the first user turn and the first assistant
turn that follows it. Multi-turn conversations are reduced to their first
exchange, because substrate/data.py:SFTPackDataset pairs msgs[0] with
msgs[-1] and would otherwise join a question to a reply three turns later.
The original turn count is kept in meta.turns.

    venv\\Scripts\\python.exe scripts\\sft_convert.py
    venv\\Scripts\\python.exe scripts\\sft_convert.py --dry-run
    venv\\Scripts\\python.exe scripts\\sft_convert.py --name shp --emit-pref
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CHARS_PER_TOKEN = 3.9  # same estimate the rest of the project uses

EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U00002190-\U000021FF"
    "\U0000FE0F"
    "\U0001F1E6-\U0001F1FF"
    "]+"
)


# ------------------------------------------------------------------ reading
def iter_rows(path):
    """Yield dict rows from a .parquet file or a JSONL file (.json/.jsonl)."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                yield row
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def source_files(root):
    """Every data file under root, sorted. Splits are all used."""
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f.endswith(".parquet") or f.endswith(".json") or f.endswith(".jsonl"):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def detect(row):
    if "messages" in row:
        return "smoltalk2"
    if "history" in row and "human_ref_A" in row:
        return "shp"
    if "question" in row and "answer" in row:
        return "eli5"
    return None


# ------------------------------------------------------------- extraction
def strip_emoji(text):
    return EMOJI_RE.sub("", text).replace("\u200d", "").strip()


def canon_id(messages):
    body = json.dumps({"messages": messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]


def pair_eli5(row, opts):
    q = (row.get("question") or "").strip()
    a = (row.get("answer") or "").strip()
    if not q or not a:
        return None
    return q, a, {"source": "eli5", "subreddit": "explainlikeimlike5",
                  "orig_source": "sentence-transformers/eli5"}, None


def pair_shp(row, opts):
    hist = (row.get("history") or "").strip()
    a_txt = (row.get("human_ref_A") or "").strip()
    b_txt = (row.get("human_ref_B") or "").strip()
    if not hist or not a_txt or not b_txt:
        return None
    if row.get("labels") == 1:
        chosen, rejected = a_txt, b_txt
        score_c, score_r = row.get("score_A"), row.get("score_B")
    else:
        chosen, rejected = b_txt, a_txt
        score_c, score_r = row.get("score_B"), row.get("score_A")
    meta = {"source": "shp", "orig_source": "stanfordnlp/SHP",
            "domain": row.get("domain"), "post_id": row.get("post_id"),
            "score_chosen": score_c, "score_rejected": score_r}
    pref = {"prompt": hist, "chosen": chosen, "rejected": rejected, "meta": meta}
    return hist, chosen, meta, pref


def pair_smoltalk(row, opts):
    msgs = row.get("messages") or []
    system = None
    user = None
    asst = None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or "").lower()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            if system is None:
                system = content
            continue
        if role == "user":
            if user is None:
                user = content
            continue
        if role == "assistant" and user is not None and asst is None:
            asst = content
    if not user or not asst:
        return None
    if system:
        if opts.system == "skip":
            return None
        user = f"{system}\n\n{user}"
    meta = {"source": "smoltalk2", "orig_source": "smoltalk2",
            "upstream": row.get("source"), "turns": len(msgs)}
    return user, asst, meta, None


EXTRACTORS = {"eli5": pair_eli5, "shp": pair_shp, "smoltalk2": pair_smoltalk}


# ----------------------------------------------------------------- helpers
def load_heldout(path):
    """Ids in a heldout jsonl: meta.id plus meta.post_id."""
    ids = set()
    if not path or not os.path.isfile(path):
        return ids
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            meta = row.get("meta") or {}
            for k in ("id", "post_id"):
                if meta.get(k):
                    ids.add(meta[k])
    return ids


def token_stats(rows, tokenizer_path, sample, chat_len):
    """Token counts for a sample of rows, extrapolated to the whole set."""
    if not tokenizer_path or not os.path.isfile(tokenizer_path):
        return None
    from substrate.tokenizer import Tok

    tok = Tok(tokenizer_path)
    n = min(sample, len(rows))
    step = max(1, len(rows) // n)
    sub = rows[::step][:n]
    tot = 0
    prompt = 0
    answer = 0
    over = 0
    for r in sub:
        msgs = r["messages"]
        p = len(tok.encode(msgs[0]["content"]))
        a = len(tok.encode(msgs[1]["content"]))
        total = p + a + 7  # "User: " / "\nAssistant:" + <eos>
        tot += total
        prompt += p
        answer += a
        if total > chat_len:
            over += 1
    scale = len(rows) / max(1, len(sub))
    return {
        "sampled": len(sub),
        "tokens": int(tot * scale),
        "prompt_tokens": int(prompt * scale),
        "answer_tokens": int(answer * scale),
        "over_cap_frac": over / max(1, len(sub)),
    }


# -------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join("data", "sft", "src"),
                    help="root of the HF downloads (default data/sft/src)")
    ap.add_argument("--out", default=os.path.join("data", "sft"),
                    help="where the canonical files are written (default data/sft)")
    ap.add_argument("--name", default=None,
                    help="convert only this source (eli5 | shp | smoltalk2)")
    ap.add_argument("--limit", type=int, default=None,
                    help="max rows per source")
    ap.add_argument("--strip-emoji", action="store_true",
                    help="remove emoji (SmolLM3 strips them from its SFT mix)")
    ap.add_argument("--system", choices=("merge", "skip"), default="merge",
                    help="rows with a system message: merge it into the user "
                         "turn (default) or drop the row")
    ap.add_argument("--emit-pref", action="store_true",
                    help="also write data/sft/pref/<name>-pref.jsonl "
                         "(prompt/chosen/rejected) for a later DPO stage")
    ap.add_argument("--heldout", default=os.path.join("data", "heldout", "reddit",
                                                      "reddit-heldout.jsonl"),
                    help="ids in this file are excluded from the output")
    ap.add_argument("--tokenizer", default="tokenizer.json",
                    help="tokenizer used for the token report (empty to skip)")
    ap.add_argument("--token-sample", type=int, default=20000)
    ap.add_argument("--chat-len", type=int, default=512,
                    help="the SFT row cap; rows longer than this are dropped "
                         "by the dataset, so the report says how many survive")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be written, write nothing")
    opts = ap.parse_args(argv)

    src = opts.src if os.path.isabs(opts.src) else os.path.join(ROOT, opts.src)
    out = opts.out if os.path.isabs(opts.out) else os.path.join(ROOT, opts.out)
    if not os.path.isdir(src):
        print(f"[sft-convert] no download directory at {src}")
        print("  download the sources first (see credits.md section 5)")
        return 2

    heldout = load_heldout(opts.heldout)
    print(f"[sft-convert] src={src}  heldout ids={len(heldout)}"
          + (f"  emoji={'stripped' if opts.strip_emoji else 'kept'}"
             f"  system={opts.system}"))

    os.makedirs(out, exist_ok=True)
    if opts.emit_pref:
        os.makedirs(os.path.join(out, "pref"), exist_ok=True)

    grand = 0
    for src_name in sorted(os.listdir(src)):
        sdir = os.path.join(src, src_name)
        if not os.path.isdir(sdir):
            continue
        if opts.name and src_name != opts.name:
            continue
        files = source_files(sdir)
        if not files:
            continue

        rows = []
        seen = set()
        dup = 0
        bad = 0
        unknown = 0
        dropped_heldout = 0
        pref_rows = []
        n = 0
        for path in files:
            for row in iter_rows(path):
                kind = detect(row)
                if kind is None:
                    unknown += 1
                    continue
                got = EXTRACTORS[kind](row, opts)
                if got is None:
                    bad += 1
                    continue
                user, asst, meta, pref = got
                if opts.strip_emoji:
                    user = strip_emoji(user)
                    asst = strip_emoji(asst)
                if not user or not asst:
                    bad += 1
                    continue
                messages = [{"role": "user", "content": user},
                            {"role": "assistant", "content": asst}]
                rid = canon_id(messages)
                if rid in seen:
                    dup += 1
                    continue
                if rid in heldout or (meta.get("post_id") in heldout):
                    dropped_heldout += 1
                    continue
                seen.add(rid)
                meta["id"] = rid
                rec = {"messages": messages, "meta": meta}
                rows.append(rec)
                if pref is not None:
                    pref_rows.append(pref)
                n += 1
                if opts.limit and n >= opts.limit:
                    break
            if opts.limit and n >= opts.limit:
                break

        if not rows:
            print(f"[sft-convert] {src_name}: nothing usable "
                  f"(unknown-schema rows: {unknown})")
            continue

        name = f"sft-{src_name}"
        out_path = os.path.join(out, f"{name}.jsonl")
        if not opts.dry_run:
            tmp = out_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                for rec in rows:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, out_path)
        if opts.emit_pref and pref_rows and not opts.dry_run:
            pref_path = os.path.join(out, "pref", f"{name}-pref.jsonl")
            tmp = pref_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                for rec in pref_rows:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, pref_path)

        chars = sum(len(r["messages"][0]["content"]) +
                    len(r["messages"][1]["content"]) for r in rows)
        print(f"[sft-convert] {src_name}: {len(rows)} rows -> "
              f"{name}.jsonl ({chars / 1e6:.1f}M chars, "
              f"~{chars / CHARS_PER_TOKEN / 1e6:.1f}M tokens)"
              f"  [dup {dup}, bad {bad}, unknown {unknown}, "
              f"heldout {dropped_heldout}]")
        st = token_stats(rows, opts.tokenizer, opts.token_sample, opts.chat_len)
        if st:
            print(f"    tokens(sample {st['sampled']}): "
                  f"{st['tokens'] / 1e6:.1f}M total, "
                  f"{st['prompt_tokens'] / 1e6:.1f}M prompt, "
                  f"{st['answer_tokens'] / 1e6:.1f}M answer, "
                  f"{st['over_cap_frac']:.1%} over the {opts.chat_len}-token cap")
        grand += len(rows)

    print(f"[sft-convert] total {grand} rows"
          + ("  (dry run: nothing written)" if opts.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
