"""Tests for scripts/sft_convert.py: the three source schemas, dedup, heldout
exclusion, system handling and emoji stripping.

Runs entirely on synthetic fixtures - no download needed.

    venv\\Scripts\\python.exe scripts\\test_sft_convert.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sft_convert  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_fixtures(root):
    src = os.path.join(root, "src")
    write_parquet(os.path.join(src, "eli5", "pair", "train-00000-of-00001.parquet"),
                  [{"question": "Why is the sky blue?",
                    "answer": "Rayleigh scattering, mostly."},
                   {"question": "Why is the sky blue?",
                    "answer": "Rayleigh scattering, mostly."},   # duplicate
                   {"question": "", "answer": "orphan answer"}])  # bad

    write_jsonl(os.path.join(src, "shp", "askculinary", "train.json"),
                [{"history": "How do I sharpen a knife?",
                  "human_ref_A": "Hone at 15 degrees.",
                  "human_ref_B": "Use a steel rod.",
                  "labels": 1, "post_id": "abc123", "domain": "askculinary_train",
                  "score_A": 340, "score_B": 12},
                 {"history": "How do I sharpen a knife?",
                  "human_ref_A": "Hone at 15 degrees.",
                  "human_ref_B": "Use a steel rod.",
                  "labels": 1, "post_id": "abc123", "domain": "askculinary_train",
                  "score_A": 340, "score_B": 12},          # duplicate
                 {"history": "Held out question",
                  "human_ref_A": "Good answer", "human_ref_B": "Bad answer",
                  "labels": 0, "post_id": "held123", "domain": "askculinary_train",
                  "score_A": 5, "score_B": 90}])

    write_parquet(
        os.path.join(src, "smoltalk2", "SFT",
                     "OpenHermes_2.5_no_think-00000-of-00001.parquet"),
        [{"messages": [{"role": "system", "content": "You are terse."},
                       {"role": "user", "content": "Hi there"},
                       {"role": "assistant", "content": "Hello."},
                       {"role": "user", "content": "Second turn"},
                       {"role": "assistant", "content": "Second answer."}],
          "source": "OpenHermes-2.5"},
         {"messages": [{"role": "user", "content": "Emoji test \U0001F600"},
                       {"role": "assistant", "content": "Nice \U0001F600"}],
          "source": "OpenHermes-2.5"}])

    heldout = os.path.join(root, "heldout.jsonl")
    write_jsonl(heldout, [{"meta": {"id": "held123"}}])
    return src, heldout


def main():
    root = tempfile.mkdtemp(prefix="sft_convert_test_")
    try:
        src, heldout = build_fixtures(root)
        out = os.path.join(root, "out")

        rc = sft_convert.main(["--src", src, "--out", out,
                                "--heldout", heldout, "--emit-pref",
                                "--tokenizer", os.path.join(ROOT, "tokenizer.json"),
                                "--token-sample", "100"])
        check(rc == 0, "converter exits 0")
        check(not os.path.exists(os.path.join(src, "eli5", "pair",
                                              "train-00000-of-00001.parquet.tmp")),
              "no .tmp files left behind")

        eli5 = read_jsonl(os.path.join(out, "sft-eli5.jsonl"))
        check(len(eli5) == 1, f"eli5: duplicate + bad row collapsed (got {len(eli5)})")
        if eli5:
            m = eli5[0]["messages"]
            check(len(m) == 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant",
                  "eli5: two messages, user then assistant")
            check(m[0]["content"] == "Why is the sky blue?",
                  "eli5: question is the user turn")
            check(m[1]["content"] == "Rayleigh scattering, mostly.",
                  "eli5: answer is the assistant turn")

        shp = read_jsonl(os.path.join(out, "sft-shp.jsonl"))
        check(len(shp) == 1, f"shp: duplicate + heldout row dropped (got {len(shp)})")
        if shp:
            m = shp[0]["messages"]
            check(m[0]["content"] == "How do I sharpen a knife?",
                  "shp: history is the user turn")
            check(m[1]["content"] == "Hone at 15 degrees.",
                  "shp: labels==1 -> human_ref_A is the assistant turn")
            check(shp[0]["meta"].get("post_id") == "abc123",
                  "shp: post_id kept in meta")
        pref = read_jsonl(os.path.join(out, "pref", "sft-shp-pref.jsonl"))
        check(len(pref) == 1 and pref[0]["chosen"] == "Hone at 15 degrees."
              and pref[0]["rejected"] == "Use a steel rod.",
              "shp: preference file has chosen/rejected")

        smol = read_jsonl(os.path.join(out, "sft-smoltalk2.jsonl"))
        check(len(smol) == 2, f"smoltalk2: both rows kept (got {len(smol)})")
        if smol:
            m = smol[0]["messages"]
            check(m[0]["content"].startswith("You are terse."),
                  "smoltalk2: system message merged into the user turn")
            check("Second turn" not in m[0]["content"],
                  "smoltalk2: later turns are not spliced into the pair")
            check(m[1]["content"] == "Hello.",
                  "smoltalk2: first assistant after the first user turn")
            check(smol[0]["meta"].get("turns") == 5,
                  "smoltalk2: original turn count kept in meta")
            check(smol[1]["messages"][0]["content"] == "Emoji test \U0001F600",
                  "smoltalk2: emoji kept by default")

        for rec in eli5 + shp + smol:
            rid = rec["meta"]["id"]
            if not (isinstance(rid, str) and len(rid) == 8):
                check(False, f"meta.id is not an 8-char hash: {rid!r}")
                break
        else:
            check(True, "meta.id is an 8-char hash on every record")

        shutil.rmtree(out, ignore_errors=True)
        sft_convert.main(["--src", src, "--out", out, "--heldout", heldout,
                           "--dry-run", "--tokenizer", ""])
        check(not os.path.exists(os.path.join(out, "sft-eli5.jsonl")),
              "dry run writes nothing")

        out2 = os.path.join(root, "out2")
        sft_convert.main(["--src", src, "--out", out2, "--heldout", heldout,
                           "--strip-emoji", "--tokenizer", ""])
        smol2 = read_jsonl(os.path.join(out2, "sft-smoltalk2.jsonl"))
        check(smol2 and smol2[1]["messages"][0]["content"] == "Emoji test",
              "--strip-emoji removes emoji from the user turn")
        check(smol2 and smol2[1]["messages"][1]["content"] == "Nice",
              "--strip-emoji removes emoji from the assistant turn")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
