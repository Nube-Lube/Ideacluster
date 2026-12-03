"""GUI task seeds from Stack Exchange "how do I do X in app Y" questions
(docs/sft-generation-spec.md, T7). CPU only.

  python scripts/sftgen/seeds_gui.py            # -> data/sft/seeds/gui.jsonl

Reads the stage 1 Stack Exchange records (already HTML-free text), keeps
questions from desktop and web-app sites that mention an app the T7
environment has, are mostly prose (not shell sessions) and are short enough
to become a task. The accepted / top answer is kept as a reference for the
task writer, never shown to the acting agent.
"""
from __future__ import annotations

import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "data", "sft", "stage1", "classical", "human", "stackexchange.jsonl")
OUT = os.path.join(ROOT, "data", "sft", "seeds", "gui.jsonl")

SITES = {"superuser.com", "askubuntu.com", "webapps.stackexchange.com",
         "graphicdesign.stackexchange.com", "photo.stackexchange.com",
         "gaming.stackexchange.com", "ux.stackexchange.com"}
# app tag -> words that signal it (Office names map to their LibreOffice equivalents)
APPS = {
    "calc": r"libreoffice calc|\bcalc\b|spreadsheet|excel|pivot table|conditional formatting|vlookup",
    "writer": r"libreoffice writer|\bwriter\b|word document|ms word|microsoft word|table of contents|mail merge|track changes",
    "impress": r"impress|powerpoint|slide ?show|presentation slides?",
    "thunderbird": r"thunderbird|e-?mail client|mail filter|outlook",
    "firefox": r"firefox|browser tab|bookmarks?|web browser|extensions? in (the )?browser",
    "files": r"nautilus|file manager|file explorer|folder view|rename (multiple|many) files",
    "settings": r"gnome settings|display settings|keyboard shortcut|default application|wi-?fi settings|power settings",
    "calendar": r"calendar|recurring (event|meeting)|time ?zone of (an|the) event",
    "pdf": r"\bpdf\b|document viewer|evince|annotat",
    "gimp": r"\bgimp\b|layer mask|crop (an|the) image|resize (an|the) image|photoshop",
    "inkscape": r"inkscape|\bsvg\b|vector (image|graphic)|illustrator",
    "media": r"\bvlc\b|subtitles?|playlist|video player",
    "games": r"minesweeper|sudoku|solitaire|chess|minetest|luanti|supertuxkart",
}
APP_RE = {k: re.compile(v, re.I) for k, v in APPS.items()}
SHELL = re.compile(r"(^|\n)\s*(\$|sudo |#!|apt(-get)? |dnf |cd |ls |grep |chmod )", re.I)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    n_in = n_out = 0
    per_app = {}
    with open(SRC, encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as fo:
        for line in f:
            n_in += 1
            rid = line[8:line.find('"', 8)]          # {"id": "<site>:<qid>", ...
            site = rid.rsplit(":", 1)[0]
            if site not in SITES:
                continue
            r = json.loads(line)
            msgs = r["messages"]
            q = msgs[0]["content"]
            a = msgs[1]["content"] if len(msgs) > 1 else ""
            if not (80 <= len(q) <= 3000):
                continue
            code = sum(len(b) for b in re.findall(r"```.*?```", q, re.S))
            if code > 0.3 * len(q) or len(SHELL.findall(q)) >= 2 or "[image:" in q:
                continue
            apps = [k for k, rx in APP_RE.items() if rx.search(q)]
            if not apps:
                continue
            meta = r.get("meta") or {}
            fo.write(json.dumps({"seed_id": rid, "task": "T7", "text": q,
                                 "meta": {"site": site, "apps": apps,
                                          "reference": a[:2000],
                                          "answer_score": meta.get("answer_score")}},
                                ensure_ascii=False) + "\n")
            n_out += 1
            for k in apps:
                per_app[k] = per_app.get(k, 0) + 1
    print(f"[seeds_gui] {n_out:,} seeds from {n_in:,} Stack Exchange records -> {OUT}")
    for k, v in sorted(per_app.items(), key=lambda kv: -kv[1]):
        print(f"  {k:12s} {v:7,d}")


if __name__ == "__main__":
    main()
