"""Stage 1 of SFT data prep: normalize, count, filter deterministically.

  python scripts/sftprep/stage1.py --list
  python scripts/sftprep/stage1.py --category agentic --workers 4
  python scripts/sftprep/stage1.py --only writ-2k --limit 200     # quick look
  python scripts/sftprep/stage1.py --summarize                     # cross-source report

Reads data/sft/raw/ (never writes there). Writes data/sft/stage1/:
  <category>/<source>.jsonl     kept records (normalized + stats + hashes)
  _failed/<source>.jsonl        trajectories the source labels as failed
                                (kept for RL / recovery mining, not SFT)
  _reports/<source>.json        counts, drop reasons, tokens per bucket, samples
  _reports/SUMMARY.md           --summarize: all sources + cross-source duplicates

Filters here are mechanical only (docs/sft-prep.md, "Stage 1"): parse errors,
no trainable assistant turn, labelled failures, non-English dialogue,
mojibake, exact duplicates. Quality, truncation and category judgments are
stage 2 (local-model judge passes). Length is recorded, not filtered: the
"bucket" says which stage can use a record (8k / 16k / 32k / over).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
import traceback
from collections import Counter as C, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from common import Counter, conv_hash, dialogue_text, non_english, prompt_hash, stats  # noqa: E402

OUT = os.path.join(ROOT, "data", "sft", "stage1")
TOKENIZER = os.path.join(ROOT, "tokenizer-mix32k-ext.json")
N_SAMPLES = 6


def registry():
    import agentic
    reg = {k: v for k, v in agentic.SOURCES.items()}
    skipped = dict(agentic.SKIPPED)
    try:
        import classical                        # added when the classical adapters exist
        reg.update(classical.SOURCES)
        skipped.update(classical.SKIPPED)
    except ImportError:
        pass
    return reg, skipped


def run_source(name, limit=0, out=OUT):
    from substrate.tokenizer import Tok
    from substrate.chat_format import ChatFormat
    reg, _ = registry()
    default_cat, adapter, note = reg[name]
    counter = Counter(ChatFormat(Tok(TOKENIZER)))
    rng = random.Random(hash(name) & 0xffff)
    drops, cats, outcomes, teachers = C(), C(), C(), C()
    tok_by = defaultdict(lambda: C())            # category -> bucket -> tokens
    rows_by = defaultdict(lambda: C())
    think, complete, kept, seen = 0.0, 0, 0, set()
    samples = []
    writers = {}

    def writer(cat):
        if cat not in writers:
            d = os.path.join(out, *cat.split("/"))
            os.makedirs(d, exist_ok=True)
            writers[cat] = open(os.path.join(d, f"{name}.jsonl.part"), "w", encoding="utf-8")
        return writers[cat]

    t0 = time.time()
    n_in = 0
    error = None
    batch = []

    drop_ids = defaultdict(list)

    def drop(reason, r):
        drops[reason] += 1
        if len(drop_ids[reason]) < 8:
            drop_ids[reason].append(str(r.get("id")))

    def flush(batch):
        nonlocal kept, think, complete
        live = []
        for r in batch:
            if r.get("__parse_error__"):
                drop("parse_error", r)
                continue
            if r.get("messages") is None:
                drop("convert_error", r)
                continue
            if not r.get("messages"):
                drop("empty", r)
                continue
            r["source"] = name
            r["category"] = r.get("category") or default_cat
            live.append(r)
        counts = counter.count(live)
        for r, c in zip(live, counts):
            if c is None:
                drop("no_trainable_assistant", r)
                continue
            outcome = r.get("outcome")
            outcomes[str(outcome)] += 1
            dt = dialogue_text(r)
            if non_english(dt):
                drop("non_english", r)
                continue
            if dt.count("�") >= 5:
                drop("mojibake", r)
                continue
            h = conv_hash(r)
            if h in seen:
                drop("duplicate", r)
                continue
            seen.add(h)
            r["stats"] = stats(r, *c)
            r["h_conv"], r["h_prompt"] = h, prompt_hash(r)
            line = json.dumps(r, ensure_ascii=False) + "\n"
            if outcome == "failure":
                drop("failed_outcome", r)
                writer("_failed").write(line)
                continue
            writer(r["category"]).write(line)
            kept += 1
            cats[r["category"]] += 1
            teachers[str(r.get("teacher"))] += 1
            tok_by[r["category"]][r["stats"]["bucket"]] += c[0]
            rows_by[r["category"]][r["stats"]["bucket"]] += 1
            think += r["stats"]["think_frac"]
            complete += r["stats"]["complete"]
            if len(samples) < N_SAMPLES:          # reservoir sample of kept records
                samples.append(r)
            elif rng.random() < N_SAMPLES / kept:
                samples[rng.randrange(N_SAMPLES)] = r

    try:
        for r in adapter():   # adapters convert via from_openai, which never raises
            n_in += 1
            batch.append(r)
            if len(batch) >= 128:
                flush(batch)
                batch = []
            if limit and n_in >= limit:
                break
        flush(batch)
    except Exception as ex:                        # adapter bug: report, keep what we have
        error = f"{type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}"
    for cat, w in writers.items():
        w.close()
        os.replace(w.name, w.name[:-5])

    def short(r):                                  # samples trimmed for reading
        msgs = []
        for m in r["messages"][:12]:
            mm = dict(m)
            for k in ("content", "thinking"):
                if isinstance(mm.get(k), str) and len(mm[k]) > 1500:
                    mm[k] = mm[k][:1500] + f" ...[{len(m[k])} chars]"
            if mm.get("tool_calls"):
                mm["tool_calls"] = json.dumps(mm["tool_calls"], ensure_ascii=False)[:600]
            msgs.append(mm)
        return {"id": r["id"], "category": r["category"], "teacher": r.get("teacher"),
                "stats": r["stats"], "n_messages": len(r["messages"]),
                "tools": [t.get("function", t).get("name") if isinstance(t, dict) else str(t)[:40]
                          for t in (r.get("tools") or [])][:30],
                "messages_first_12": msgs}

    rep = {
        "source": name, "default_category": default_cat, "note": note,
        "rows_in": n_in, "kept": kept, "drops": dict(drops), "drop_examples": dict(drop_ids), "outcomes": dict(outcomes),
        "categories": dict(cats), "teachers": dict(teachers.most_common(15)),
        "tokens_by_category_bucket": {k: dict(v) for k, v in tok_by.items()},
        "rows_by_category_bucket": {k: dict(v) for k, v in rows_by.items()},
        "mean_think_frac": round(think / max(1, kept), 3),
        "complete_frac": round(complete / max(1, kept), 3),
        "limit": limit, "seconds": round(time.time() - t0, 1), "error": error,
        "samples": [short(s) for s in samples],
    }
    os.makedirs(os.path.join(out, "_reports"), exist_ok=True)
    with open(os.path.join(out, "_reports", f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    toks = sum(sum(v.values()) for v in tok_by.values())
    return f"{name:26s} in {n_in:8d} kept {kept:8d} ({toks / 1e6:8.1f}M tok) " \
           f"{rep['seconds']:6.0f}s{'  ERROR: ' + error.splitlines()[0] if error else ''}"


def _job(args):
    try:
        return run_source(*args)
    except Exception as ex:
        return f"{args[0]}: FAILED {type(ex).__name__}: {ex}"


def summarize(out=OUT):
    reps = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(out, "_reports", "*.json")))]
    # cross-source exact duplicates and shared prompts (hash fields only)
    conv_src, prompt_src = defaultdict(set), defaultdict(set)
    for p in glob.glob(os.path.join(out, "**", "*.jsonl"), recursive=True):
        if os.sep + "_failed" + os.sep in p:
            continue
        src = os.path.basename(p)[:-6]
        with open(p, encoding="utf-8") as f:
            for line in f:
                i = line.rfind('"h_conv": "')
                if i < 0:
                    continue
                h = line[i + 11:i + 31]
                j = line.rfind('"h_prompt": "')
                conv_src[h].add(src)
                prompt_src[line[j + 13:j + 33]].add(src)
    dup_conv = C()
    for h, s in conv_src.items():
        if len(s) > 1:
            for x in s:
                dup_conv[x] += 1
    shared_prompt = C()
    for h, s in prompt_src.items():
        if len(s) > 1:
            for x in s:
                shared_prompt[x] += 1
    lines = ["# Stage 1 summary", "",
             "Tokens are rendered tokens (substrate/chat_format.py), kept records only.", "",
             "| source | rows in | kept | failed | non-EN | dup | M tokens ≤8k | ≤16k | ≤32k | over | think | complete | cross-src dup convs | shared prompts | error |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = C()
    cat_tot = defaultdict(C)
    for r in reps:
        b = C()
        for cat, v in r["tokens_by_category_bucket"].items():
            for k, n in v.items():
                b[k] += n
                cat_tot[cat][k] += n
        tot.update(b)
        d = r["drops"]
        lines.append(f"| {r['source']} | {r['rows_in']} | {r['kept']} | {d.get('failed_outcome', 0)} | "
                     f"{d.get('non_english', 0)} | {d.get('duplicate', 0)} | {b['8k'] / 1e6:.1f} | {b['16k'] / 1e6:.1f} | "
                     f"{b['32k'] / 1e6:.1f} | {b['over'] / 1e6:.1f} | {r['mean_think_frac']} | {r['complete_frac']} | "
                     f"{dup_conv[r['source']]} | {shared_prompt[r['source']]} | {'yes' if r['error'] else ''} |")
    lines += ["", "## Tokens by category (M)", "", "| category | ≤8k | ≤16k | ≤32k | over |", "|---|---|---|---|---|"]
    for cat in sorted(cat_tot):
        v = cat_tot[cat]
        lines.append(f"| {cat} | {v['8k'] / 1e6:.1f} | {v['16k'] / 1e6:.1f} | {v['32k'] / 1e6:.1f} | {v['over'] / 1e6:.1f} |")
    _, skipped = registry()
    lines += ["", "## Skipped sources", ""] + [f"- **{k}**: {v}" for k, v in skipped.items()]
    errs = [r for r in reps if r["error"]]
    if errs:
        lines += ["", "## Adapter errors", ""] + [f"- **{r['source']}**: `{r['error'].splitlines()[0]}`" for r in errs]
    path = os.path.join(out, "_reports", "SUMMARY.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--category", default="", help="default-category prefix, e.g. agentic")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="rows per source (0 = all)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.out)
    reg, skipped = registry()
    only = set(filter(None, a.only.split(",")))
    names = [n for n, (cat, _, _) in reg.items()
             if (not only or n in only) and cat.startswith(a.category)]
    if a.list:
        for n in names:
            print(f"{reg[n][0]:20s} {n:26s} {reg[n][2]}")
        for n, why in skipped.items():
            print(f"{'(skipped)':20s} {n:26s} {why}")
        return
    from multiprocessing import Pool
    jobs = [(n, a.limit, a.out) for n in names]
    with Pool(min(a.workers, len(jobs))) as pool:
        for msg in pool.imap_unordered(_job, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
