"""Mix named data sources by weight and report whether the weights are honest.

    # what sources exist, and how much data is actually behind each one
    python scripts/mix_data.py

    # 50/50 over a 800M-token run: prints the mix and what it costs
    python scripts/mix_data.py --mix fineweb-edu=0.5,reddit-any=0.5 \
                               --config configs/370m.yaml

    # write it into the config's data.mix (prints a diff; --write applies)
    python scripts/mix_data.py --mix fineweb-edu=0.5,reddit-any=0.5 \
                               --config configs/370m.yaml --write

Weights are normalized, so `0.5/0.5` and `5/1` are the same mix. The ratio is a
share of TOKENS: every seq_len window is drawn from exactly one source, so
0.5/0.5 really is half the tokens, not half the documents.

The reason this script exists: a weight is a CLAIM about data you may not have.
A source smaller than its share of the token budget silently re-epochs - the
run does not crash, it just trains the same 670 documents hundreds of times.
So every source gets an EPOCH COUNT here, and anything past --max-epochs is
flagged loudly.

Usage:
    --mix NAME=W[,NAME=W...]   sources and weights (names from sources.yaml)
    --config PATH              read steps/tokens/seq_len/batch from a config to
                               turn "the 370m run" into a token budget
    --budget-tokens N          token budget directly (overrides --config)
    --apply PATH               config to write data.mix into (implies --config)
    --write                    actually rewrite the file (default: diff only)
    --max-epochs F             flag a source needing more than F passes (def 1.0)
"""
import argparse
import difflib
import json
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

from lubriscraper.pipeline.reddit_bulk import magnet, print_magnets
from substrate.data import Source, _iter_files, load_sources, resolve_mix

CHARS_PER_TOKEN = 3.9   # ByteLevel BPE; matches CHARS_PER_TOKEN in
                        # lubriscraper/pipeline/reddit_bulk.py
SAMPLE_DOCS = 2000      # enough for a stable mean, cheap on 13 GB of parquet


# ------------------------------------------------------------------ survey
def survey_source(src: Source, tok=None):
    """(files, n_docs, est_tokens, chars_per_token) for one source.

    Doc counts are exact (parquet footer metadata, or every jsonl line). The
    MEAN DOC LENGTH is sampled - over 13 GB of parquet, reading it all just to
    divide would cost more than the answer is worth. With `tok` (a substrate
    Tok), chars/token is MEASURED on the sampled docs; without it the
    CHARS_PER_TOKEN constant is assumed - and tokenizers differ a lot by
    source (code is ~2x worse than prose on a prose-trained BPE).
    """
    files = _iter_files(src.globs)
    if not files:
        return 0, 0, 0, CHARS_PER_TOKEN
    docs = 0
    chars, n_sampled = 0, 0
    sampled = []

    def take(text, sample=True):
        """jsonl is scanned line by line anyway, so its mean is exact; parquet
        is only sampled (reading 13 GB to divide it would cost more than the
        answer is worth)."""
        nonlocal chars, n_sampled
        if not text:
            return
        if sample and n_sampled >= SAMPLE_DOCS:
            return
        chars += len(text)
        n_sampled += 1
        if tok is not None and len(sampled) < SAMPLE_DOCS:
            sampled.append(text)

    for path in files:
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            docs += pf.metadata.num_rows
            if n_sampled < SAMPLE_DOCS:
                for batch in pf.iter_batches(batch_size=SAMPLE_DOCS, columns=["text"]):
                    for t in batch.to_pydict()["text"]:
                        take(t)
                        if n_sampled >= SAMPLE_DOCS:
                            break
                    if n_sampled >= SAMPLE_DOCS:
                        break
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        t = json.loads(line).get("text")
                    except json.JSONDecodeError:
                        continue
                    if t:
                        docs += 1
                        take(t, sample=False)

    if not docs or not n_sampled:
        return len(files), docs, 0, CHARS_PER_TOKEN
    avg = chars / n_sampled
    cpt = CHARS_PER_TOKEN
    if sampled:
        n_tok = sum(len(e.ids) for e in tok.tok.encode_batch(sampled, add_special_tokens=False))
        if n_tok:
            cpt = sum(len(t) for t in sampled) / n_tok
    return len(files), docs, int(docs * avg / cpt), cpt


def budget_tokens(cfg_path: str, override=None):
    """Token budget of a config's run: steps x (micro_bs x grad_accum x seq_len)."""
    if override:
        return int(override), "budget-tokens"
    from substrate.config import load_config
    cfg = load_config(cfg_path)
    per_step = cfg.train.micro_bs * cfg.train.grad_accum * cfg.model.seq_len
    steps = cfg.train.steps
    if steps is None and cfg.train.tokens:
        return int(cfg.train.tokens), f"{cfg_path} (train.tokens)"
    if steps is None:
        return None, f"{cfg_path} (no steps/tokens)"
    return int(steps * per_step), f"{cfg_path} ({steps:,} steps x {per_step:,} tok/step)"


# ------------------------------------------------------- yaml mix editing
def set_mix(text: str, mix: dict) -> str:
    """Insert/replace the `mix:` block inside the config's `data:` section.

    Line-based on purpose: yaml.safe_dump would strip every comment in the
    config files, and those comments are the tuning notes.
    """
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.rstrip() == "data:" or ln.startswith("data:") and ln[5:].strip() == "":
            start = i
            break
    if start is None:
        raise SystemExit("no top-level `data:` section in this config")

    # end of the data: block = next non-blank line at indent 0
    end = len(lines)
    for j in range(start + 1, len(lines)):
        ln = lines[j]
        if ln.strip() and not ln.lstrip().startswith("#") and not ln.startswith((" ", "\t")):
            end = j
            break

    # an existing mix: key, plus everything more-indented under it
    old_start = old_end = None
    for j in range(start + 1, end):
        ln = lines[j]
        if ln.startswith("  mix:") or ln.startswith("mix:"):
            old_start = j
            old_end = j + 1
            for k in range(j + 1, end):
                nxt = lines[k]
                if not nxt.strip():
                    continue
                if nxt.startswith("    ") or nxt.startswith("\t"):
                    old_end = k + 1
                else:
                    break
            break

    block = ["  mix:"]
    for name, w in mix.items():
        block.append(f"    {name}: {w}")

    if old_start is not None:
        out = lines[:old_start] + block + lines[old_end:]
    else:
        out = lines[:end] + block + lines[end:]
    return "\n".join(out) + "\n"


# -------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Mix named data sources by weight; report the epoch cost.")
    ap.add_argument("--mix", default=None,
                    help="NAME=W[,NAME=W...] (weights need not sum to 1)")
    ap.add_argument("--print-magnet", metavar="MONTHS",
                    help="print torrent magnet links for the given months and exit")
    ap.add_argument("--config", default=None,
                    help="config to read the token budget from")
    ap.add_argument("--budget-tokens", type=int, default=None)
    ap.add_argument("--apply", default=None,
                    help="config file to write data.mix into")
    ap.add_argument("--write", action="store_true",
                    help="apply --apply (default: print the diff only)")
    ap.add_argument("--max-epochs", type=float, default=1.0,
                    help="flag any source needing more than this many passes (def 1.0)")
    ap.add_argument("--sources-file", default="configs/sources.yaml")
    args = ap.parse_args()

    if args.print_magnet:
        return print_magnets([m.strip() for m in args.print_magnet.split(",")
                              if m.strip()])

    reg = load_sources(args.sources_file)

    # ---- no --mix: discovery mode. list sources and their real sizes.
    if not args.mix:
        if not reg:
            raise SystemExit(f"no sources registry at {args.sources_file}")
        print(f"[sources] {args.sources_file}\n")
        for name, s in reg.items():
            nfiles, docs, toks, _ = survey_source(s)
            head = s.description.splitlines()[0] if s.description else ""
            print(f"  {name}")
            print(f"      {nfiles} file(s), ~{docs:,} docs, ~{toks/1e6:.1f}M tokens")
            if head:
                print(f"      {head}")
            print(f"      globs: {', '.join(s.globs)}")
            print()
        print("mix them with e.g.:")
        names = list(reg)
        if len(names) >= 2:
            # equal weights -> the script normalizes to 50/50
            print(f"    python scripts/mix_data.py --mix {names[0]}=1,{names[1]}=1 "
                  f"--config configs/370m.yaml")
            if len(names) > 2:
                print(f"  (more sources: add them with your own weights - "
                      f"{', '.join(names[2:])} are also registered)")
        return 0

    # ---- parse --mix into {name: weight}
    mix = {}
    for part in args.mix.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"bad --mix entry {part!r}; expected NAME=W")
        name, w = part.split("=", 1)
        try:
            mix[name.strip()] = float(w)
        except ValueError:
            raise SystemExit(f"bad weight in --mix entry {part!r}")
    if not mix:
        raise SystemExit("--mix was empty")

    # Resolve through the registry (raises a readable SystemExit on bad names).
    sources = resolve_mix(mix, args.sources_file)

    budget, budget_src = budget_tokens(args.config, args.budget_tokens)

    # Count tokens with the run's own tokenizer when a config names one.
    tok = None
    if args.config:
        from substrate.config import load_config
        from substrate.tokenizer import Tok
        tok_path = load_config(args.config).tokenizer
        try:
            tok = Tok(tok_path)
            print(f"[tokens] measured with {tok_path} on {SAMPLE_DOCS} sampled docs per source")
        except FileNotFoundError:
            print(f"[tokens] {tok_path} not found - assuming {CHARS_PER_TOKEN} chars/token")
    else:
        print(f"[tokens] no --config: assuming {CHARS_PER_TOKEN} chars/token")

    print(f"[mix] {'  '.join(f'{s.name}={s.weight:.4g}' for s in sources)}")
    for s in sources:
        if s.description:
            print(f"       {s.name}: {s.description.splitlines()[0]}")
    if budget:
        print(f"[budget] {budget:,} tokens  ({budget_src})")
    else:
        print("[budget] unknown - pass --budget-tokens or --config to get epochs")

    # ---- survey + epoch math
    print(f"\n  {'source':<28}{'weight':>8}{'files':>7}{'docs':>12}{'c/tok':>7}{'have':>11}"
          f"{'need':>11}{'epochs':>9}")
    over = []
    for s in sorted(sources, key=lambda s: -s.weight):
        nfiles, docs, have, cpt = survey_source(s, tok)
        need = int(budget * s.weight) if budget else 0
        ep = (need / have) if (budget and have) else 0.0
        print(f"  {s.name:<28}{s.weight:>8.1%}{nfiles:>7}{docs:>12,}{cpt:>7.2f}"
              f"{have/1e6:>10.1f}M{(need/1e6 if need else 0):>10.1f}M"
              f"{ep:>8.2f}x")
        if budget and have and ep > args.max_epochs:
            over.append((s, ep, need, have))

    if over:
        print("\n[warn] the following sources cannot supply their weight without "
              "repeating:")
        for s, ep, need, have in over:
            print(f"       {s.name}: needs {need/1e6:.1f}M tokens, has "
                  f"{have/1e6:.1f}M -> {ep:.1f} epochs")
        print("       The loader re-epochs silently, so the run WILL start; the "
              "model\n       just sees the same documents over and over while "
              "the other sources\n       stay under one pass. Lower the weight, or "
              "add data (see the\n       per-source description in "
              f"{args.sources_file}).")

    # ---- apply to a config
    if args.apply:
        with open(args.apply, "r", encoding="utf-8") as f:
            before = f.read()
        after = set_mix(before, mix)
        if after == before:
            print(f"\n[apply] {args.apply}: data.mix already up to date")
            return 0
        diff = difflib.unified_diff(before.splitlines(), after.splitlines(),
                                    fromfile=args.apply, tofile=args.apply)
        # difflib adds lineterm to the ---/+++/@@ headers only; content lines
        # come back bare, so the newline has to be added here or the whole
        # hunk prints on one line.
        sys.stdout.writelines(l + "\n" for l in diff)
        if args.write:
            with open(args.apply, "w", encoding="utf-8") as f:
                f.write(after)
            print(f"\n[apply] wrote {args.apply}")
        else:
            print(f"\n[apply] dry run - re-run with --write to apply to {args.apply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())