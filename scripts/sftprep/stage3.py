"""Stage 3: stage 1 records -> training folders (docs/sft-prep.md).

  python scripts/sftprep/stage3.py --side classical            # select + write
  python scripts/sftprep/stage3.py --side agentic --plan       # numbers only, no writing

Per side (classical or agentic):

1. Pass 1 reads only the tail of each stage 1 record (source, category,
   stats, hashes) and its id, so memory is ~30 bytes per record.
2. Drops: categories not used in midtraining (classical/arc), records listed
   in _reports/contamination.jsonl (scripts/sftprep/decontam.py; required
   unless --no-decontam), duplicate conversations across sources (the first
   source in PRIORITY wins), and prompts beyond the MAX_PER_PROMPT-th copy.
   RELABEL moves a source to another category (UltraData General_Agent runs
   in the OpenClaw personal-assistant harness: assistant, not general).
3. Agentic only - traces longer than 16k are split into pieces of whole steps
   (scripts/sftprep/split.py: header + steps, never a cut message, never a
   summary). Each such trace takes ONE form, so no step is stored twice:
     16k pieces (mid/16k: stage C and post), chosen at random until the
       category's 16k-usable data (native + pieces) is about twice what
       stage C needs, or
     whole (16k-32k traces) / 32k pieces (longer ones) in post.
   Pieces never go to mid/2k or mid/8k: stage B sees only whole traces. The
   piece index (tokens per piece, visibility masks) is computed once and
   cached in _reports/split-index.pkl.
4. Selection: each category keeps a random sample of about
   consumed / --epochs tokens, where `consumed` is what the stage configs
   (configs/700m-mid-{a,b,c}.yaml, 700m-post.yaml) will draw from that
   category over the whole plan, first making sure every stage has
   (its draw / epochs) tokens it can use. A category with less than that
   keeps everything and shows its higher epoch count in the manifest.
5. Pass 2 writes each kept record (id, source, messages, tools only) to the
   smallest bucket it fits: data/sft/mid/2k|8k|16k/<category>/<source>.jsonl
   or data/sft/post/<category>/<source>.jsonl. Classical records over 32k are
   dropped.
6. data/sft/MANIFEST-<side>.json: per category the pool, kept tokens by
   bucket, consumption per stage, epochs per stage and overall, and the split
   statistics.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import zlib
from array import array
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
STAGE1 = os.path.join(ROOT, "data", "sft", "stage1")
OUT = os.path.join(ROOT, "data", "sft")
EDGES = [(2048, "mid/2k"), (8192, "mid/8k"), (16384, "mid/16k"), (32768, "post")]
LABEL_OF = {e: lab for e, lab in EDGES}
CTX_OF = {"2k": 2048, "8k": 8192, "16k": 16384, "post": 32768}
STAGES = [("A", "700m-mid-a.yaml", 70000, 71500), ("B", "700m-mid-b.yaml", 71500, 85000),
          ("C", "700m-mid-c.yaml", 85000, 100000), ("post", "700m-post.yaml", 100000, 108000)]
SKIP_CATEGORIES = {"classical/arc"}           # 2026-11-28: no ARC-AGI in midtraining
RELABEL = {"ultradata-agent-general": "assistant"}   # 2026-11-28: OpenClaw harness
MAX_PER_PROMPT = 2
SPLIT_FROM = 16384                            # agentic traces above this are split
FORMS = {1: (16384, "16k"), 2: (32768, "32k")}   # form code -> (piece context, label)
C_MARGIN = 2.0                                # 16k pieces + native <= 16k: this x stage C's need
INDEX = os.path.join(STAGE1, "_reports", "split-index.pkl")
# Dedup priority: the first source holding a conversation keeps it. Newer,
# more concise teachers first; aggregators and older traces last.
PRIORITY = ["opus46-47-reasoning", "teichai-opus46-887x", "teichai-sonnet46-1100x",
            "kimi-k3-cyber", "cascade2-chat-1", "cascade2-chat-2", "cascade2-chat-3",
            "cascade2-chat-4", "cascade2-science", "cascade2-math", "cascade2-if",
            "cascade2-safety", "openmathreasoning-cot", "coedit", "stackexchange",
            "openthoughts-114k", "supralabs-reasoning"]
DEC = json.JSONDecoder()


def tail(line: str):
    """(id, tail dict) from a stage 1 line without parsing its messages."""
    # the tail keys are written last; classical writes source before
    # category, agentic category before source
    i = min(x for x in (line.rfind('"source": "'), line.rfind('"category": "')) if x >= 0)
    t = json.loads("{" + line[i:])
    j = line.find('"id": ')
    rid = DEC.raw_decode(line, j + 6)[0] if j >= 0 else None
    return rid, t


def h64(h: str) -> int:
    return int(h[:16], 16)


def files_for(side):
    fs = []
    for p in sorted(glob.glob(os.path.join(STAGE1, side, "*", "*.jsonl"))):
        cat = side + "/" + os.path.basename(os.path.dirname(p))
        if cat in SKIP_CATEGORIES:
            continue
        fs.append(p)
    prio = {s: i for i, s in enumerate(PRIORITY)}
    return sorted(fs, key=lambda p: (prio.get(os.path.basename(p)[:-6], len(PRIORITY)), p))


def edge_of(n: int) -> int:
    return next((e for e, _ in EDGES if n <= e), 0)


# ------------------------------------------------------------ plan numbers
def consumption(side):
    """{category: {stage: tokens}} the stage configs will draw (real tokens)."""
    from substrate.config import load_config
    from substrate.utils import sched_value
    out = defaultdict(lambda: defaultdict(float))
    ctx_of_stage = {}
    for name, f, s0, s1 in STAGES:
        cfg = load_config(os.path.join(ROOT, "configs", f))
        per_step = cfg.train.micro_bs * cfg.train.grad_accum * cfg.model.seq_len
        mix = cfg.data.sft_mix
        ctx_of_stage[name] = cfg.model.seq_len
        for step in range(s0, s1, 50):
            share = sched_value(cfg.data.sft_share, step)
            w = {k: max(0.0, sched_value(v, step)) for k, v in mix.items()}
            tot = sum(w.values()) or 1.0
            for k, v in w.items():
                cat = k.split("-", 2)[2]
                out[cat][name] += 50 * per_step * share * v / tot
    side_cats = {os.path.basename(d) for d in glob.glob(os.path.join(STAGE1, side, "*"))}
    side_cats |= set(RELABEL.values())
    return {c: dict(v) for c, v in out.items() if c in side_cats}, ctx_of_stage


# ------------------------------------------------------------ split workers
_S = None


def _winit():
    global _S
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from substrate.config import load_config
    from substrate.tokenizer import Tok
    from split import Splitter
    _S = Splitter(Tok(load_config(os.path.join(ROOT, "configs", "700m-mid-b.yaml")).tokenizer))


def _seed(rid) -> int:
    return zlib.crc32(str(rid).encode())


def _index_one(job):
    """(key, {form: [(k, tokens, trained, masked)]}, info) for one long trace."""
    key, line, ntok = job
    r = json.loads(line)
    forms, info = {}, {}
    prep = _S.prepare(r)
    for code, (ctx, _) in FORMS.items():
        if ntok <= ctx and code == 2:
            continue                                # fits post whole
        pieces, meta = _S.plan(r, ctx, _seed(r.get("id")), prep)
        forms[code] = [(k, p[3], p[4], p[5]) for k, p in enumerate(pieces)]
        info[code] = {"pruned": bool(meta.get("pruned")), "reason": meta.get("reason"),
                      "steps": len(meta.get("units") or []),
                      "steps_used": sum(p[2] - p[1] for p in pieces)}
    return key, forms, info


def _build_one(job):
    """(tag, JSON lines of the wanted pieces of one trace)."""
    tag, line, src, code, ks = job
    _, label = FORMS[code]
    r = json.loads(line)
    pieces, meta = _S.plan(r, FORMS[code][0], _seed(r.get("id")))
    out = []
    for k in ks:
        rec = _S.build(r, pieces[k], meta, k, label)
        rec = {"id": rec["id"], "source": src, **{x: rec[x] for x in rec if x not in ("id",)}}
        out.append(json.dumps(rec, ensure_ascii=False))
    return tag, out


def _read_lines(files, items):
    """Yield (item, line) for (fi, off, ...) items, file by file in offset order."""
    by = defaultdict(list)
    for it in items:
        by[it[0]].append(it)
    for fi in sorted(by):
        with open(files[fi], "rb") as f:
            for it in sorted(by[fi], key=lambda x: x[1]):
                f.seek(it[1])
                yield it, f.readline().decode("utf-8")


def _rel(p):
    """Key of a stage 1 file: its path under stage1/ (several sources have a
    file of the same name in more than one category folder)."""
    return os.path.relpath(p, STAGE1).replace(os.sep, "/")


def split_index(files, recs, workers):
    """{(src, off): (forms, info)} for every long trace, cached."""
    sig = {"files": {_rel(p): os.path.getsize(p) for p in files},
           "split_py": os.path.getmtime(os.path.join(os.path.dirname(__file__), "split.py"))}
    idx = {}
    if os.path.isfile(INDEX):
        with open(INDEX, "rb") as f:
            cached = pickle.load(f)
        if cached.get("sig") == sig:
            idx = cached["index"]
    todo = [(fi, off, n) for fi, off, n in recs
            if (_rel(files[fi]), off) not in idx]
    if todo:
        print(f"[stage3] splitting {len(todo):,} long traces ({len(idx):,} cached), "
              f"{workers} workers", flush=True)
        jobs = (((_rel(files[it[0]]), it[1]), line, it[2])
                for it, line in _read_lines(files, todo))
        with Pool(workers, initializer=_winit) as pool:
            for i, (key, forms, info) in enumerate(pool.imap_unordered(_index_one, jobs, chunksize=8)):
                idx[key] = (forms, info)
                if (i + 1) % 5000 == 0:
                    print(f"  split {i + 1:,}/{len(todo):,}", flush=True)
        with open(INDEX, "wb") as f:
            pickle.dump({"sig": sig, "index": idx}, f)
    return idx


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["classical", "agentic"], required=True)
    ap.add_argument("--epochs", type=float, default=2.0,
                    help="target passes over each category's kept data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan", action="store_true", help="print numbers, write nothing")
    ap.add_argument("--no-decontam", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    agentic = a.side == "agentic"

    cont_path = os.path.join(STAGE1, "_reports", "contamination.jsonl")
    contaminated = set()
    if not a.no_decontam:
        if not os.path.isfile(cont_path) or not os.path.isfile(
                os.path.join(STAGE1, "_reports", "lengths.json")):
            raise SystemExit("no complete decontamination scan: run "
                             "scripts/sftprep/decontam.py --build and --scan first "
                             "(or pass --no-decontam)")
        for l in open(cont_path, encoding="utf-8"):
            x = json.loads(l)
            contaminated.add((x["source"], str(x["id"])))

    files = files_for(a.side)
    # pass 1 ------------------------------------------------------------
    off, tok, hc, hp = array("q"), array("q"), array("Q"), array("Q")
    fidx, cid = array("i"), array("h")   # ~36 bytes per record in all
    cats: list = []
    drops = defaultdict(int)
    for fi, p in enumerate(files):
        src = os.path.basename(p)[:-6]
        n = 0
        with open(p, "rb") as f:
            pos = 0
            for raw in f:
                line = raw.decode("utf-8")
                rid, t = tail(line)
                if (src, str(rid)) in contaminated:
                    drops["contaminated"] += 1
                else:
                    c = RELABEL.get(src) or t["category"].split("/", 1)[1]
                    if c not in cats:
                        cats.append(c)
                    off.append(pos)
                    tok.append(t["stats"]["tokens"])
                    hc.append(h64(t["h_conv"]))
                    hp.append(h64(t["h_prompt"]))
                    fidx.append(fi)
                    cid.append(cats.index(c))
                    n += 1
                pos += len(raw)
        print(f"  pass 1 {src:26s} {n:9,d}", flush=True)
    off = np.array(off, np.int64)
    tok = np.array(tok, np.int64)
    hc = np.array(hc, np.uint64)
    hp = np.array(hp, np.uint64)
    fidx = np.array(fidx, np.int32)
    cid = np.array(cid, np.int16)
    keep = np.ones(len(off), bool)
    # cross-source conversation dedup: first occurrence (priority order) wins
    _, first = np.unique(hc, return_index=True)
    dup = np.ones(len(off), bool)
    dup[first] = False
    drops["duplicate_conversation"] += int(dup.sum())
    keep &= ~dup
    # prompt cap, over what is left, in file (priority) order
    idx = np.nonzero(keep)[0]
    order = np.argsort(hp[idx], kind="stable")
    sp = hp[idx][order]
    starts = np.r_[0, np.nonzero(sp[1:] != sp[:-1])[0] + 1]
    rank = np.arange(len(sp)) - np.repeat(starts, np.diff(np.r_[starts, len(sp)]))
    over = idx[order[rank >= MAX_PER_PROMPT]]
    keep[over] = False
    drops["prompt_over_cap"] += len(over)
    if not agentic:
        big = keep & (tok > 32768)
        drops["over_32k"] += int(big.sum())
        keep &= ~big

    cons, ctx_of_stage = consumption(a.side)
    rng = np.random.default_rng(a.seed)

    # units: whole records, or pieces of long agentic traces -----------
    # u_rec: record index; u_tok: tokens; u_ctx: smallest context it serves;
    # u_form: 0 whole, else FORMS code; u_k: piece number
    long_ix = np.nonzero(keep & (tok > SPLIT_FROM))[0] if agentic else np.array([], np.int64)
    short_ix = np.nonzero(keep & ~np.isin(np.arange(len(off)), long_ix))[0]
    u_rec, u_tok, u_ctx, u_form, u_k = (list(short_ix), list(tok[short_ix]),
                                        [edge_of(int(n)) for n in tok[short_ix]],
                                        [0] * len(short_ix), [0] * len(short_ix))
    split_stats = {}
    if len(long_ix):
        sidx = split_index(files, [(int(fidx[i]), int(off[i]), int(tok[i])) for i in long_ix],
                           a.workers)
        for ci, c in enumerate(cats):
            mine = long_ix[cid[long_ix] == ci]
            if not len(mine):
                continue
            native16 = int(tok[short_ix][(cid[short_ix] == ci) & (tok[short_ix] <= 16384)].sum())
            need_c = cons.get(c, {}).get("C", 0) / a.epochs
            target16 = max(0.0, need_c * C_MARGIN - native16)
            acc16 = 0
            st = defaultdict(int)
            for i in rng.permutation(mine):
                forms, info = sidx[(_rel(files[fidx[i]]), int(off[i]))]
                p16 = forms.get(1) or []
                if acc16 < target16 and p16:
                    code, plist = 1, p16
                    acc16 += sum(p[1] for p in p16)
                elif int(tok[i]) <= 32768:
                    code, plist = 0, None
                else:
                    code, plist = 2, forms.get(2) or []
                if code == 0:
                    u_rec.append(i); u_tok.append(int(tok[i])); u_ctx.append(32768)
                    u_form.append(0); u_k.append(0)
                    st["whole_in_post"] += 1
                    continue
                inf = info[code]
                st[f"traces_{FORMS[code][1]}"] += 1
                st[f"pieces_{FORMS[code][1]}"] += len(plist)
                st["steps"] += inf["steps"]
                st["steps_used"] += inf["steps_used"]
                st["steps_trained"] += sum(p[2] for p in plist)
                st["steps_masked_visibility"] += sum(p[3] for p in plist)
                st["traces_tools_pruned"] += int(inf["pruned"])
                if not plist:
                    st["traces_no_pieces"] += 1
                for k, ntok, _, _ in plist:
                    u_rec.append(i); u_tok.append(int(ntok)); u_ctx.append(FORMS[code][0])
                    u_form.append(code); u_k.append(k)
            split_stats[c] = dict(st)
    u_rec = np.array(u_rec, np.int64)
    u_tok = np.array(u_tok, np.int64)
    u_ctx = np.array(u_ctx, np.int64)
    u_form = np.array(u_form, np.int8)
    u_k = np.array(u_k, np.int32)
    u_cid = cid[u_rec]

    # selection --------------------------------------------------------
    selected = np.zeros(len(u_rec), bool)
    manifest = {"side": a.side, "epochs_target": a.epochs, "drops": dict(drops),
                "relabel": RELABEL, "categories": {}}
    print(f"\n{'category':10s} {'pool M':>8s} {'target M':>9s} {'kept M':>7s}   "
          f"{'<=2k':>6s} {'<=8k':>6s} {'<=16k':>6s} {'<=32k':>6s}   epochs per stage")
    for ci, c in enumerate(cats):
        pool = np.nonzero(u_cid == ci)[0]
        need = sum(cons.get(c, {}).values())
        target = need / a.epochs if need else 0
        # Stage by stage, shortest context first: each stage sees only units
        # that fit its context, so make sure the kept set holds at least
        # (that stage's draw / epochs) tokens it can use, adding random
        # unpicked units that fit; then top up to the overall target.
        perm = rng.permutation(pool)
        picked = np.zeros(len(perm), bool)
        if need:
            for st, used in sorted(cons.get(c, {}).items(), key=lambda kv: ctx_of_stage[kv[0]]):
                ctx = min(32768, ctx_of_stage[st])
                fits = u_ctx[perm] <= ctx
                have = int(u_tok[perm][picked & fits].sum())
                short = used / a.epochs - have
                if short > 0:
                    cand = np.nonzero(fits & ~picked)[0]
                    cum = np.cumsum(u_tok[perm][cand])
                    picked[cand[: int(np.searchsorted(cum, short)) + 1]] = True
            short = target - int(u_tok[perm][picked].sum())
            if short > 0:
                cand = np.nonzero(~picked)[0]
                cum = np.cumsum(u_tok[perm][cand])
                picked[cand[: int(np.searchsorted(cum, short)) + 1]] = True
        take = perm[picked]
        selected[take] = True
        bt = {lab: int(u_tok[take][u_ctx[take] == e].sum()) for e, lab in EDGES}
        upto, acc = {}, 0
        for e, lab in EDGES:
            acc += bt[lab]
            upto[e] = acc
        ep = {}
        for st, used in cons.get(c, {}).items():
            avail = upto[min(32768, ctx_of_stage[st])]
            ep[st] = round(used / avail, 2) if avail else None
        total_ep = round(need / max(1, int(u_tok[take].sum())), 2) if need else 0
        pieces_kept = int((u_form[take] > 0).sum())
        manifest["categories"][c] = {
            "pool_tokens": int(u_tok[pool].sum()), "pool_units": int(len(pool)),
            "target_tokens": int(target), "kept_tokens": int(u_tok[take].sum()),
            "kept_units": int(len(take)), "kept_pieces": pieces_kept,
            "kept_tokens_by_bucket": bt,
            "consumed_by_stage": {k: int(v) for k, v in cons.get(c, {}).items()},
            "epochs_by_stage": ep, "epochs_overall": total_ep,
            "split": split_stats.get(c, {})}
        flag = "  <-- over 4" if any((v or 0) > 4 for v in ep.values()) or total_ep > 4 else ""
        print(f"{c:10s} {u_tok[pool].sum()/1e6:8.1f} {target/1e6:9.1f} {u_tok[take].sum()/1e6:7.1f}   "
              + " ".join(f"{bt[lab]/1e6:6.1f}" for _, lab in EDGES)
              + "   " + " ".join(f"{k}:{v}" for k, v in ep.items()) + f"  all:{total_ep}{flag}")
    print("drops:", dict(drops))
    for c, s in split_stats.items():
        print(f"  split {c:10s} {s}")
    print("pool tokens by smallest usable context (M):")
    for ci, c in enumerate(cats):
        m = u_cid == ci
        print(f"  {c:10s} " + " ".join(f"{lab}:{u_tok[m & (u_ctx == e)].sum()/1e6:7.1f}"
                                      for e, lab in EDGES))
    if a.plan:
        return

    # pass 2 ------------------------------------------------------------
    names = {os.path.basename(p)[:-6] for p in files}
    for _, lab in EDGES:
        for c in cats:
            d = os.path.join(OUT, lab, c)
            if os.path.isdir(d):
                for old in glob.glob(os.path.join(d, "*.jsonl")):
                    if os.path.basename(old)[:-6] in names:
                        os.remove(old)
    writers = {}

    def writer(lab, c, src):
        key = (lab, c, src)
        if key not in writers:
            d = os.path.join(OUT, lab, c)
            os.makedirs(d, exist_ok=True)
            writers[key] = open(os.path.join(d, src + ".jsonl"), "w", encoding="utf-8")
        return writers[key]

    sel = np.nonzero(selected)[0]
    whole = [(int(fidx[u_rec[u]]), int(off[u_rec[u]]), int(u)) for u in sel if u_form[u] == 0]
    n_whole = 0
    for (fi, _, u), line in _read_lines(files, whole):
        r = json.loads(line)
        src = os.path.basename(files[fi])[:-6]
        o = {"id": r.get("id"), "source": src, "messages": r["messages"]}
        if r.get("tools"):
            o["tools"] = r["tools"]
        writer(LABEL_OF[int(u_ctx[u])], cats[int(u_cid[u])], src).write(
            json.dumps(o, ensure_ascii=False) + "\n")
        n_whole += 1
    print(f"  pass 2: {n_whole:,} whole records written", flush=True)
    want = defaultdict(list)                      # (record, form) -> piece numbers
    for u in sel:
        if u_form[u] > 0:
            want[(int(u_rec[u]), int(u_form[u]))].append(int(u_k[u]))
    items = [(int(fidx[i]), int(off[i]), i, code, sorted(ks)) for (i, code), ks in want.items()]
    jobs = (((fi, i, code), line, os.path.basename(files[fi])[:-6], code, ks)
            for (fi, _, i, code, ks), line in _read_lines(files, items))
    n_pieces = 0
    if items:
        with Pool(a.workers, initializer=_winit) as pool:
            for (fi, i, code), lines in pool.imap_unordered(_build_one, jobs, chunksize=4):
                src = os.path.basename(files[fi])[:-6]
                w = writer(LABEL_OF[FORMS[code][0]], cats[int(cid[i])], src)
                for l in lines:
                    w.write(l + "\n")
                n_pieces += len(lines)
    print(f"  pass 2: {n_pieces:,} pieces from {len(items):,} traces written", flush=True)
    for w in writers.values():
        w.close()
    mp = os.path.join(OUT, f"MANIFEST-{a.side}.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"[stage3] wrote {len(writers)} files; manifest {mp}")


if __name__ == "__main__":
    main()
