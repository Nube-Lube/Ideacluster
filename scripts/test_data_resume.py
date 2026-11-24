"""Tests for data-position resume: a paused run must continue the data stream
where it stopped, not replay it from the top.

    python scripts/test_data_resume.py
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from substrate.data import (Source, PackedPretrainDataset, SFTPackDataset,
                            _RowCursor, _SourceStream, _iter_files)
from substrate.tokenizer import Tok

FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def make_fixture(tmp):
    """3 parquet files (1000 rows, 128-row groups, some None texts) + 1 jsonl
    (500 rows plus a blank and a broken line) + a chat jsonl."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = os.path.join(tmp, "raw")
    os.makedirs(d)
    for f in range(3):
        rows = [None if i % 97 == 5 else f"doc-p{f}-{i} " + "alpha beta " * (i % 7)
                for i in range(1000)]
        pq.write_table(pa.table({"text": rows}), os.path.join(d, f"p{f}.parquet"),
                       row_group_size=128)
    with open(os.path.join(d, "j0.jsonl"), "w", encoding="utf-8") as fh:
        for i in range(500):
            fh.write(json.dumps({"text": f"doc-j0-{i} gamma " * (1 + i % 3)}) + "\n")
            if i == 250:
                fh.write("\n{broken json\n")
    chat = os.path.join(tmp, "chat.jsonl")
    with open(chat, "w", encoding="utf-8") as fh:
        for i in range(400):
            fh.write(json.dumps({"messages": [{"role": "user", "content": f"q{i} what is {i}?"},
                                              {"role": "assistant", "content": f"a{i} it is {i}"}]}) + "\n")
    return d, chat


def texts(rows):
    return [r.get("text") for r in rows if r is not None]


def main() -> int:
    tok_path = os.path.join(ROOT, "tokenizer-mix32k.json")
    if not os.path.isfile(tok_path):
        tok_path = os.path.join(ROOT, "tokenizer.json")
    tok = Tok(tok_path)
    tmp = tempfile.mkdtemp(prefix="dataresume_")
    try:
        raw, chat = make_fixture(tmp)
        files = lambda: _iter_files([os.path.join(raw, "*.parquet"), os.path.join(raw, "*.jsonl")])
        total = 3 * 1000 + 500

        print("\n[1] _RowCursor(start=k) continues exactly where a full pass was at row k")
        full = texts(itertools.islice(iter(_RowCursor(files, seed=3)), 3 * total + 10))
        check(len(full) >= 2 * total + 900, f"reference pass crosses 2 epoch boundaries ({len(full)} rows)")
        for k in [0, 1, 127, 128, 129, 999, 1000, 1001, 3499, 3500, 3501, total + 640, 2 * total - 1]:
            c = _RowCursor(files, seed=3, start=k)
            got = texts(itertools.islice(iter(c), 450))[:400]
            check(got == full[k:k + 400], f"resume at row {k:5d} matches the uninterrupted stream")
        c = _RowCursor(files, seed=3, start=1234)
        list(itertools.islice((r for r in c if r is not None), 100))
        check(c.pos == 1334, f"pos counts start + rows handed out (got {c.pos})")

        print("\n[2] stream resume never replays documents already read")
        src = Source(name="fix", globs=[os.path.join(raw, "*.parquet"), os.path.join(raw, "*.jsonl")])
        a = _SourceStream(src, tok, 64, "text", shuffle_buffer=1, seed=11)
        ga = a._shuffled()
        first = list(itertools.islice(ga, 1200))
        pos = a.rows_read
        nxt = list(itertools.islice(ga, 300))
        b = _SourceStream(src, tok, 64, "text", shuffle_buffer=1, seed=11, start_rows=pos)
        check(list(itertools.islice(b._shuffled(), 300)) == nxt,
              "buffer=1: resumed stream == the uninterrupted continuation")
        a = _SourceStream(src, tok, 64, "text", shuffle_buffer=64, seed=11)
        seen = set(itertools.islice(a._shuffled(), 1200))
        b = _SourceStream(src, tok, 64, "text", shuffle_buffer=64, seed=11, start_rows=a.rows_read)
        after = list(itertools.islice(b._shuffled(), 1000))
        check(not (seen & set(after)), "buffer=64: no document from before the pause comes back")
        c = _SourceStream(src, tok, 64, "text", shuffle_buffer=64, seed=11)
        check(set(itertools.islice(c._shuffled(), 1200)) == seen,
              "control: without a position the same documents DO replay")

        print("\n[3] PackedPretrainDataset records and restores per-source positions")
        srcs = [Source(name="pq", globs=[os.path.join(raw, "*.parquet")], weight=0.5),
                Source(name="js", globs=[os.path.join(raw, "*.jsonl")], weight=0.5)]
        ds = PackedPretrainDataset([], tok, 64, "text", shuffle_buffer=32, seed=5, sources=srcs)
        check(ds.data_state() is None, "no state before iterating")
        list(itertools.islice(iter(ds), 200))
        st = ds.data_state()
        check(set(st) == {"pq", "js"} and all(v > 0 for v in st.values()), f"state per source: {st}")
        ds2 = PackedPretrainDataset([], tok, 64, "text", shuffle_buffer=32, seed=5, sources=srcs)
        ds2.resume_state = st
        list(itertools.islice(iter(ds2), 50))
        st2 = ds2.data_state()
        check(all(st2[k] > st[k] for k in st), f"resumed positions advance from the saved ones: {st2}")

        print("\n[4] SFTPackDataset records and restores chat/doc positions")
        sd = SFTPackDataset([chat], [os.path.join(raw, "*.parquet")], tok, seq_len=64,
                            chat_len=64, chat_share=0.5, shuffle_buffer=8, seed=2)
        a_items = list(itertools.islice(iter(sd), 120))
        st = sd.data_state()
        check(set(st) == {"chat", "doc"} and all(v > 0 for v in st.values()), f"state: {st}")
        sd2 = SFTPackDataset([chat], [os.path.join(raw, "*.parquet")], tok, seq_len=64,
                             chat_len=64, chat_share=0.5, shuffle_buffer=8, seed=2)
        sd2.resume_state = st
        b_items = list(itertools.islice(iter(sd2), 60))
        key = lambda it: tuple(it["ids"].tolist())
        a_chat = {key(i) for i in a_items if (i["labels"] == -100).any()}
        b_chat = {key(i) for i in b_items if (i["labels"] == -100).any()}
        check(b_chat and not (a_chat & b_chat), "no chat row from before the pause comes back")

        print("\n[5] trainer: checkpoint carries data_state and a resume continues from it")
        import torch
        from test_resume import tiny_cfg
        from substrate.trainer import fit
        old_tok = Tok(os.path.join(ROOT, "tokenizer.json"))
        cfg = tiny_cfg("d", os.path.join(tmp, "ck"), {"fineweb-edu": 1.0}, steps=4, save_every=2)
        fit(cfg, old_tok, quiet=True)
        p4 = torch.load(os.path.join(cfg.train.out_dir, "d", "d_step00000004.pt"),
                        map_location="cpu", weights_only=False)
        s4 = p4.get("data_state")
        check(isinstance(s4, dict) and s4.get("fineweb-edu", 0) > 0, f"step-4 checkpoint data_state = {s4}")
        cfg8 = tiny_cfg("d", os.path.join(tmp, "ck"), {"fineweb-edu": 1.0}, steps=8, save_every=2)
        fit(cfg8, old_tok, quiet=True)
        p8 = torch.load(os.path.join(cfg.train.out_dir, "d", "d_step00000008.pt"),
                        map_location="cpu", weights_only=False)
        s8 = p8.get("data_state") or {}
        check(s8.get("fineweb-edu", 0) > s4["fineweb-edu"],
              f"resumed run read on from {s4['fineweb-edu']} (now {s8.get('fineweb-edu')})")
        print("\n[6] mix change: kept sources continue exactly, even when reordered")
        A = Source(name="pq", globs=[os.path.join(raw, "*.parquet")], weight=0.5)
        B = Source(name="js", globs=[os.path.join(raw, "*.jsonl")], weight=0.5)
        old = PackedPretrainDataset([], tok, 64, "text", shuffle_buffer=1, seed=5, sources=[A, B])
        list(itertools.islice(iter(old), 150))
        st, salts = old.data_state(), old.data_salts()
        check(salts == {"pq": 0, "js": 1}, f"fresh run salts by position: {salts}")
        ref = {}
        for s0 in old._streams:     # an uninterrupted stream, read up to the pause point
            x = _SourceStream(s0.source, tok, 64, "text", 1, s0.seed)
            g = x._shuffled()
            while x.rows_read < st[s0.source.name]:
                next(g)
            ref[s0.source.name] = list(itertools.islice(g, 40))
        C = Source(name="pq-new", globs=[os.path.join(raw, "p0.parquet")], weight=0.2)
        new = PackedPretrainDataset([], tok, 64, "text", shuffle_buffer=1, seed=5,
                                    sources=[C, B, A])          # added + reordered
        new.salts, new.resume_state = salts, st
        list(itertools.islice(iter(new), 1))                     # builds the streams
        ns = {s.source.name: s for s in new._streams}
        fresh = {s.source.name: _SourceStream(s.source, tok, 64, "text", 1, s.seed,
                                              start_rows=st.get(s.source.name, 0))
                 for s in new._streams}
        for n in ("pq", "js"):
            check(list(itertools.islice(fresh[n]._shuffled(), 40)) == ref[n],
                  f"{n}: same seed + position after the change = the uninterrupted stream")
        check(ns["pq"].seed == old._streams[0].seed and ns["js"].seed == old._streams[1].seed,
              "kept sources keep their exact seeds")
        check(new.data_salts()["pq-new"] >= 1000, "a new source gets its own non-positional salt")
        check(fresh["pq-new"].rows_read == 0 and "pq-new" not in st,
              "a new source starts from the top")

        print("\n[7] trainer: --change-mix is required, then kept sources carry on")
        cfgA = tiny_cfg("cm", os.path.join(tmp, "cm"), {"fineweb-edu": 1.0}, steps=4, save_every=4)
        fit(cfgA, old_tok, quiet=True)
        pA = torch.load(os.path.join(cfgA.train.out_dir, "cm", "cm_step00000004.pt"),
                        map_location="cpu", weights_only=False)
        check(pA.get("data_salts") == {"fineweb-edu": 0} and pA.get("data_files", {}).get("fineweb-edu"),
              f"checkpoint records salts and file counts ({pA.get('data_salts')}, {pA.get('data_files')})")
        mixB = {"proof-pile-2-owm": 0.5, "fineweb-edu": 0.5}
        cfgB = tiny_cfg("cm", os.path.join(tmp, "cm"), mixB, steps=8, save_every=4)
        try:
            fit(cfgB, old_tok, quiet=True)
            check(False, "a changed mix without --change-mix must be refused")
        except SystemExit as e:
            check(e.code == 1, f"changed mix without the flag exits 1 (got {e.code})")
        cfgB.change_mix = True
        fit(cfgB, old_tok, quiet=True)
        pB = torch.load(os.path.join(cfgA.train.out_dir, "cm", "cm_step00000008.pt"),
                        map_location="cpu", weights_only=False)
        sB, saltB = pB.get("data_state") or {}, pB.get("data_salts") or {}
        check(pB.get("data_mix") == {"proof-pile-2-owm": 0.5, "fineweb-edu": 0.5},
              f"new mix recorded ({pB.get('data_mix')})")
        check(saltB.get("fineweb-edu") == 0 and saltB.get("proof-pile-2-owm", 0) >= 1000,
              f"fineweb-edu keeps salt 0 though now listed 2nd; owm gets a new one ({saltB})")
        check(sB.get("fineweb-edu", 0) > pA["data_state"]["fineweb-edu"] and sB.get("proof-pile-2-owm", 0) > 0,
              f"fineweb-edu read on from {pA['data_state']['fineweb-edu']} -> {sB.get('fineweb-edu')}; "
              f"owm from 0 -> {sB.get('proof-pile-2-owm')}")
        cfgC = tiny_cfg("cm", os.path.join(tmp, "cm"), {"fineweb-edu": 1.0}, steps=12, save_every=4)
        cfgC.change_mix = True
        fit(cfgC, old_tok, quiet=True)
        pC = torch.load(os.path.join(cfgA.train.out_dir, "cm", "cm_step00000012.pt"),
                        map_location="cpu", weights_only=False)
        check(pC.get("data_state", {}).get("proof-pile-2-owm") == sB.get("proof-pile-2-owm"),
              "a dropped source's position is carried in the checkpoint for later")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for f in FAILS:
            print("  - " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
