"""Inspect the parquet/jsonl training data: schema, sample rows, stats, tokens.

The loader in substrate/data.py only pulls the `text` column and discards the
rest - this script shows you everything else (scores, language, url, ...).

Uses pyarrow only (no pandas), and streams in batches so pointing it at all
6 files (12.9 GB) will not blow up your RAM.

Usage (from the repo root):
  python scripts\inspect_parquet.py                          # survey all files
  python scripts\inspect_parquet.py --schema                 # columns + types
  python scripts\inspect_parquet.py --rows 5                 # sample rows
  python scripts\inspect_parquet.py --cols text,score
  python scripts\inspect_parquet.py --filter "score>0.8"     # only good rows
  python scripts\inspect_parquet.py --longest 3              # biggest documents
  python scripts\inspect_parquet.py --tokens                 # tokenizer's view
  python scripts\inspect_parquet.py --stats                  # score/lang stats
  python scripts\inspect_parquet.py --search "einstein" --rows 3
  python scripts\inspect_parquet.py --dump sample.jsonl --dump-rows 1000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

import pyarrow.parquet as pq


DEFAULT_GLOBS = ["data/raw/**/*.parquet", "data/raw/**/*.jsonl"]


def resolve_files(patterns):
    """Expand globs, recursive (same reason the loader needs recursive=True)."""
    out = []
    for p in patterns:
        root = os.path.expanduser(p)
        if os.path.isfile(root):
            out.append(root)
        else:
            out.extend(sorted(glob.glob(root, recursive=True)))
    seen, files = set(), []  # de-dup, keep order
    for f in out:
        if f not in seen and os.path.isfile(f):
            seen.add(f)
            files.append(f)
    return files


def is_interrupted(path):
    """HF leaves <name>.parquet.incomplete on cancelled downloads - never usable."""
    return ".incomplete" in path


def truncate(s, n=300):
    s = " ".join(str(s).split())  # collapse newlines so output stays readable
    return s[:n] + ("..." if len(s) > n else "")


def iter_rows(path, columns, batch_size, limit):
    """Stream rows as dicts. limit=None reads the whole file."""
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=batch_size, columns=columns):
        for row in batch.to_pylist():
            yield row
            seen += 1
            if limit is not None and seen >= limit:
                return


def iter_jsonl(path, limit):
    """jsonl path too - the loader accepts both, so this tool should as well."""
    seen = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield row if isinstance(row, dict) else {"text": str(row)}
            seen += 1
            if limit is not None and seen >= limit:
                return


def iter_any(path, columns, batch_size, limit):
    """Dispatch on extension, mirroring substrate.data._read_any."""
    if path.endswith(".parquet"):
        yield from iter_rows(path, columns, batch_size, limit)
    else:
        yield from iter_jsonl(path, limit)


def show_survey(files):
    total_mb = 0
    for f in files:
        mb = os.path.getsize(f) / 1e6
        total_mb += mb
        if f.endswith(".parquet"):
            try:
                md = pq.ParquetFile(f).metadata
            except Exception as e:  # corrupt / truncated file
                print(f"  {f}\n      UNREADABLE: {e}")
                continue
            print(f"  {f}\n      {mb:,.0f} MB | {md.num_rows:,} rows | "
                  f"{md.num_row_groups} row groups")
        else:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                rows = sum(1 for line in fh if line.strip())
            print(f"  {f}\n      {mb:,.1f} MB | {rows:,} jsonl lines")
    print(f"\n  {len(files)} files | {total_mb:,.0f} MB total")


def show_schema(files):
    for f in files[:3]:
        pf = pq.ParquetFile(f)
        sch, md = pf.schema_arrow, pf.metadata
        print(f"\nschema of {f}")
        print(f"  rows={md.num_rows:,}  row_groups={md.num_row_groups}  "
              f"compression={md.row_group(0).column(0).compression}")
        print(f"  {'column':16} {'type':12} {'nulls':>7}  example")
        for i, name in enumerate(sch.names):
            stats = md.row_group(0).column(i).statistics
            nulls = stats.null_count if stats else "?"
            ex = ""
            try:  # pull one value so the column type is concrete
                vals = pf.read_row_group(0, columns=[name]).column(0).to_pylist()[:1]
                if vals and vals[0] is not None:
                    ex = truncate(vals[0], 55)
            except Exception:
                pass
            print(f"  {name:16} {str(sch.field(i).type):12} {str(nulls):>7}  {ex}")


def parse_filter(expr):
    """Tiny 'col>value' helper -> a python callable."""
    if not expr:
        return None
    for op in (">=", "<=", "==", "!=", ">", "<"):
        if op in expr:
            col, _, val = expr.partition(op)
            col, val = col.strip(), val.strip()
            try:
                val = float(val) if "." in val else int(val)
            except ValueError:
                pass
            if op == ">":
                return lambda r, c=col, v=val: r.get(c) is not None and r.get(c) > v
            if op == "<":
                return lambda r, c=col, v=val: r.get(c) is not None and r.get(c) < v
            if op == ">=":
                return lambda r, c=col, v=val: r.get(c) is not None and r.get(c) >= v
            if op == "<=":
                return lambda r, c=col, v=val: r.get(c) is not None and r.get(c) <= v
            if op == "==":
                return lambda r, c=col, v=val: r.get(c) == v
            return lambda r, c=col, v=val: r.get(c) != v
    raise SystemExit(f"[inspect] cannot parse --filter {expr!r}; "
                     "use e.g. 'score>0.8' or 'language==eng'")


def show_rows(path, columns, n_rows, batch_size, max_chars, filter_expr):
    keep = parse_filter(filter_expr)
    print(f"\nfirst {n_rows} matching rows of {path}")
    shown = 0
    for row in iter_any(path, columns, batch_size, n_rows * 4):
        if keep and not keep(row):
            continue
        shown += 1
        print(f"\n--- row {shown} " + "-" * 58)
        for k, v in row.items():
            if k == "text":
                print(f"  text[{len(v or ''):,} chars]: {truncate(v, max_chars)}")
            else:
                print(f"  {k}: {truncate(v, 160) if v is not None else '<null>'}")
        if shown >= n_rows:
            break
    if shown == 0:
        print("  (no rows matched)")


def show_longest(path, n):
    """Biggest documents, by the parquet token_count column."""
    if path.endswith(".parquet"):
        keep = [c for c in ("text", "token_count")
                if c in pq.ParquetFile(path).schema_arrow.names]
    else:
        keep = ["text"]
    best = []
    for row in iter_any(path, keep, 4096, None):
        best.append((row.get("token_count") or 0, row.get("text") or ""))
        if len(best) > 64:  # keep this small on 726k rows
            best.sort(key=lambda x: -x[0])
            del best[n:]
    best.sort(key=lambda x: -x[0])
    print(f"\nlongest documents in {path}")
    for i, (ntok, text) in enumerate(best[:n], 1):
        print(f"\n--- #{i}  {ntok:,} tokens  {len(text):,} chars")
        print(f"  {truncate(text, 600)}")


def show_search(path, needle, context, n):
    needle = needle.lower()
    print(f"\nsearching {path} for {needle!r} (case-insensitive, first {n})")
    hits = 0
    for row in iter_any(path, ["text"], 2048, None):
        text = row.get("text") or ""
        pos = text.lower().find(needle)
        if pos < 0:
            continue
        hits += 1
        snippet = text[max(0, pos - context):pos + len(needle) + context]
        print(f"\n--- hit {hits} at char {pos:,}")
        print(f"  ...{snippet}...".replace("\n", " "))
        if hits >= n:
            break
    if hits == 0:
        print("  no matches")
def show_tokens(path, tokenizer_path, n_docs, max_chars):
    """Show what the trainer's tokenizer actually does to a document."""
    from substrate.tokenizer import Tok
    tok = Tok(tokenizer_path)
    print(f"\ntokenized preview of {path}")
    print(f"  eos_id={tok.eos_id}, vocab={tok.vocab_size:,}")
    print("  trainer packs docs as encode(text) + <eos>, then slices into windows\n")
    for i, row in enumerate(iter_any(path, ["text"], 128, n_docs), 1):
        text = row.get("text") or ""
        enc = tok.tok.encode(text, add_special_tokens=False)
        ids = enc.ids
        print(f"--- doc {i}: {len(text):,} chars -> {len(ids):,} tokens (+1 eos)"
              f"  {len(ids)/max(1,len(text)):.3f} tok/char")
        print("  first tokens: " + " | ".join(repr(t) for t in enc.tokens[:60]))
        print("  ids[:40]:     " + " ".join(str(int(t)) for t in ids[:40]))
        print("  round-trip:   " + truncate(tok.decode(ids), max_chars))
        print()


def show_stats(files, batch_size, rows_limit):
    """Histograms of the numeric / categorical metadata columns."""
    scope = f"{rows_limit:,} rows sampled per file" if rows_limit else "full scan (slow)"
    print(f"\nstats ({scope})")
    for f in files:
        if not f.endswith(".parquet"):
            continue
        names = pq.ParquetFile(f).schema_arrow.names
        cat_cols = [c for c in ("language", "dump") if c in names]
        num_cols = [c for c in ("token_count", "score", "int_score",
                                "language_score") if c in names]
        cols = num_cols + cat_cols
        num_acc = {c: {"n": 0, "sum": 0.0, "min": None, "max": None}
                   for c in num_cols}
        cat_acc = {c: {} for c in cat_cols}
        seen = 0
        for batch in pq.ParquetFile(f).iter_batches(
                batch_size=batch_size, columns=cols):
            data = batch.to_pydict()
            for c in num_cols:  # numeric: mean/min/max
                for v in data[c]:
                    if v is None:
                        continue
                    a = num_acc[c]
                    a["n"] += 1
                    a["sum"] += float(v)
                    a["min"] = v if a["min"] is None else min(a["min"], v)
                    a["max"] = v if a["max"] is None else max(a["max"], v)
            for c in cat_cols:  # categorical: value counts only
                for v in data[c]:
                    if v is not None:
                        cat_acc[c][v] = cat_acc[c].get(v, 0) + 1
            seen += batch.num_rows
            if rows_limit and seen >= rows_limit:
                break
        print(f"\n{os.path.basename(f)}  ({seen:,} rows scanned)")
        for c in num_cols:
            a = num_acc[c]
            if not a["n"]:
                continue
            print(f"  {c:16} n={a['n']:,} mean={a['sum']/a['n']:.4g} "
                  f"min={a['min']} max={a['max']}")
        for c in cat_cols:
            h = cat_acc[c]
            if not h:
                continue
            top = sorted(h.items(), key=lambda kv: -kv[1])[:5]
            print(f"  {c:16} n={sum(h.values()):,} distinct={len(h)}  top: "
                  + ", ".join(f"{k}={v:,}" for k, v in top))
        a = num_acc.get("token_count")
        if a and a["n"]:
            print(f"  -> token estimate: {a['sum']/1e9:.2f}B over the "
                  f"{a['n']:,} rows scanned")


def do_dump(files, out_path, n_rows, columns):
    """Export raw text to jsonl - the format the loader reads directly."""
    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for f in files:
            for row in iter_any(f, columns, 2048, None):
                out.write(json.dumps({"text": row.get("text") or ""}) + "\n")
                written += 1
                if written >= n_rows:
                    break
            if written >= n_rows:
                break
    print(f"[inspect] wrote {written:,} rows to {out_path}")


def main():
    # The data is full of characters a cp1252 Windows console cannot encode
    # (BPE shows 'Ġ', documents contain '…', 'â€™', etc). Force UTF-8 output
    # or --tokens/--search crash with UnicodeEncodeError on Windows.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(
        description="Read/inspect the training parquet data.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=None,
                    help="files or globs (default: data/raw/**/*.parquet)")
    ap.add_argument("--file", default=None, help="single file to operate on")
    ap.add_argument("--schema", action="store_true", help="columns + types")
    ap.add_argument("--rows", type=int, default=3, help="rows to print (default 3)")
    ap.add_argument("--cols", default=None,
                    help="comma-separated columns (default: all)")
    ap.add_argument("--max-chars", type=int, default=400,
                    help="how much text to show per field")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--filter", dest="filter_expr", default=None,
                    help="row predicate, e.g. 'score>0.8'")
    ap.add_argument("--stats", action="store_true", help="metadata histograms")
    ap.add_argument("--stats-rows", type=int, default=200000,
                    help="rows to sample for --stats (0 = whole file)")
    ap.add_argument("--longest", type=int, default=None, metavar="N",
                    help="show the N longest documents")
    ap.add_argument("--search", default=None, metavar="NEEDLE",
                    help="find a substring in the text")
    ap.add_argument("--context", type=int, default=250, help="chars of context")
    ap.add_argument("--tokens", action="store_true",
                    help="show the tokenizer's view of the first documents")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--dump", default=None, metavar="OUT.jsonl",
                    help="write rows to jsonl (usable by the loader)")
    ap.add_argument("--dump-rows", type=int, default=1000)
    args = ap.parse_args()

    patterns = args.files or ([args.file] if args.file else DEFAULT_GLOBS)
    files = resolve_files(patterns)
    if not files:
        print(f"[inspect] no files matched {patterns}")
        print("  run: python scripts\\download_data.py   (see README)")
        return 1

    # Interrupted HF downloads are not data - the loader skips them too.
    bad = [f for f in files if is_interrupted(f)]
    if bad:
        print(f"[inspect] skipping {len(bad)} interrupted file(s) "
              "(*.incomplete - re-run download_data.py to resume)")
        files = [f for f in files if not is_interrupted(f)]
        if not files:
            return 1

    columns = None
    if args.cols:
        columns = [c.strip() for c in args.cols.split(",")]
        # Only parquet has a schema to validate against; jsonl is schema-less.
        if files[0].endswith(".parquet"):
            available = set(pq.ParquetFile(files[0]).schema_arrow.names)
            unknown = [c for c in columns if c not in available]
            if unknown:
                raise SystemExit(f"[inspect] unknown column(s) {unknown}; "
                                 f"available: {sorted(available)}")

    show_survey(files)

    # No mode flag -> show a few rows (the "just show me the data" default).
    if not any([args.schema, args.stats, args.longest, args.search,
                args.tokens, args.dump]):
        show_rows(files[0], columns, args.rows, args.batch_size,
                  args.max_chars, args.filter_expr)
    if args.schema:
        show_schema(files)
    if args.stats:
        show_stats(files, args.batch_size, args.stats_rows or None)
    if args.longest:
        show_longest(files[0], args.longest)
    if args.search:
        show_search(files[0], args.search, args.context, args.rows)
    if args.tokens:
        show_tokens(files[0], args.tokenizer, args.rows, args.max_chars)
    if args.dump:
        do_dump(files, args.dump, args.dump_rows, columns or ["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())