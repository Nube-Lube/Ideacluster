"""Adapters: raw classical sources (data/sft/raw/classical/...) -> normalized records.

Same contract as agentic.py: convert, never judge. Notes per source are in
docs/sft-data.md.
"""
from __future__ import annotations

import glob
import html
import os
import re
from html.parser import HTMLParser

from agentic import P, jsonl, parquet, rec
from common import from_openai, message

THOUGHT_RE = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*"
                        r"(?:<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>)?", re.S)


# ------------------------------------------------------------ html -> text
class _Text(HTMLParser):
    """Stack Exchange post HTML -> Markdown-ish text (paragraphs, lists,
    code blocks, inline code, links as 'text (url)')."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.pre, self.href, self.list_depth = [], 0, None, 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "pre":
            self.pre += 1
            self.out.append("\n\n\x01")             # fence markers, fixed up in html_text
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("p", "div", "blockquote", "h1", "h2", "h3", "h4", "table", "tr"):
            self.out.append("\n\n" + ("> " if tag == "blockquote" else "")
                            + ("#" * int(tag[1]) + " " if tag in ("h1", "h2", "h3", "h4") else ""))
        elif tag in ("ul", "ol"):
            self.list_depth += 1
        elif tag == "li":
            self.out.append("\n" + "  " * (self.list_depth - 1) + "- ")
        elif tag == "br":
            self.out.append("\n")
        elif tag == "a":
            self.href = a.get("href")
        elif tag == "img":
            self.out.append(f"[image: {a.get('alt') or 'no description'}]")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
            self.out.append("\x02")
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("ul", "ol"):
            self.list_depth = max(0, self.list_depth - 1)
            self.out.append("\n")
        elif tag == "a":
            if self.href and self.href.startswith("http"):
                self.out.append(f" ({self.href})")
            self.href = None
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")

    def handle_data(self, data):
        self.out.append(data)


def html_text(s: str) -> str:
    p = _Text()
    try:
        p.feed(s or "")
        p.close()
        t = "".join(p.out)
    except Exception:
        t = html.unescape(re.sub(r"<[^>]+>", " ", s or ""))
    t = re.sub(r"\x01\n*", "```\n", t)               # no blank lines just inside fences
    t = re.sub(r"\s*\x02", "\n```\n\n", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


# ------------------------------------------------------------- sources
def stackexchange():
    root = P("classical", "human", "stackexchange", "data")
    for site_dir in sorted(glob.glob(os.path.join(root, "*"))):
        site = os.path.basename(site_dir)
        for f in sorted(glob.glob(os.path.join(site_dir, "*.parquet"))):
            for r in parquet(f):
                answers = r.get("answers") or []
                if not answers:
                    yield rec(f"{site}:{r.get('qid')}", [], teacher="human")
                    continue
                best = next((a for a in answers if a.get("selected")), None) or \
                    max(answers, key=lambda a: a.get("pm_score") or 0)
                q, a = html_text(r.get("question")), html_text(best.get("text"))
                yield rec(f"{site}:{r.get('qid')}",
                          [message("user", q), message("assistant", a)] if q and a else [],
                          teacher="human", site=site, qid=r.get("qid"), date=r.get("date"),
                          answer_score=best.get("pm_score"), selected=bool(best.get("selected")),
                          n_answers=len(answers))


def openai_file(path_parts, teacher_key=None, teacher=None, glob_pat=None, category=None):
    def gen():
        files = sorted(glob.glob(P(*path_parts, glob_pat))) if glob_pat else [P(*path_parts)]
        for f in files:
            for i, r in enumerate(jsonl(f)):
                if r.get("__parse_error__"):
                    yield r
                    continue
                t = teacher or (r.get(teacher_key) if teacher_key else None)
                yield rec(r.get("uuid") or r.get("id") or f"{os.path.basename(f)}:{i}",
                          from_openai(r.get("messages") or r.get("conversations")), None,
                          None if t in (None, "-") else t, category=category,
                          sub_source=r.get("source"), domain=r.get("domain") or r.get("category"))
    return gen


def openmath():
    for f in sorted(glob.glob(P("classical", "math", "openmathreasoning-cot", "data", "*.parquet"))):
        for r in parquet(f):
            sol = r.get("generated_solution") or ""
            m = from_openai([{"role": "user", "content": r.get("problem") or ""},
                             {"role": "assistant", "content": sol}])
            yield rec(f"omr:{hash(r.get('problem')) & 0xffffffffffff:x}:{hash(sol) & 0xffffff:x}", m,
                      teacher=r.get("generation_model"), expected_answer=r.get("expected_answer"),
                      problem_source=r.get("problem_source"), pass_rate=r.get("pass_rate_72b_tir"),
                      problem_type=r.get("problem_type"))


def openthoughts():
    for f in sorted(glob.glob(P("classical", "reasoning", "openthoughts-114k", "data", "*.parquet"))):
        for i, r in enumerate(parquet(f)):
            msgs = []
            for m in r.get("conversations") or []:     # the system prompt is a format instruction: dropped
                v = m.get("value") or ""
                if m.get("from") == "assistant":
                    t = THOUGHT_RE.search(v)
                    if t:
                        msgs.append(message("assistant", (t.group(2) or "").strip(), t.group(1).strip()))
                        continue
                msgs += from_openai([m]) or []
            yield rec(f"{os.path.basename(f)}:{i}", msgs, teacher="DeepSeek-R1")


def supralabs():
    for i, r in enumerate(jsonl(P("classical", "reasoning", "supralabs-reasoning", "dataset.sample.jsonl"))):
        if r.get("__parse_error__"):
            yield r
            continue
        yield rec(f"supra:{i}", [message("user", (r.get("user") or "").strip()),
                                 message("assistant", (r.get("assistant") or "").strip(),
                                         (r.get("thought_trace") or "").strip())],
                  sub_source=r.get("repo_id"), tok_len=r.get("tok_len"))


def teichai(sub):
    def gen():
        for f in sorted(glob.glob(P("classical", "reasoning", sub, "**", "*.parquet"), recursive=True)):
            for i, r in enumerate(parquet(f)):
                yield rec(f"{sub}:{i}", from_openai(r.get("messages")),
                          teacher="Claude Opus 4.6" if "opus" in sub else "Claude Sonnet 4.6")
    return gen


def stindard():
    for r in jsonl(P("classical", "instruct", "stindardlogic-if-sft", "instruction-following-hard-sft-100k.jsonl")):
        if r.get("__parse_error__"):
            yield r
            continue
        md = r.get("metadata") or {}
        yield rec(r.get("id"), from_openai(r.get("conversations")),
                  constraint_types=md.get("constraint_types"), constraint_count=md.get("constraint_count"))


def coedit():
    for split in ("train", "validation"):
        for r in jsonl(P("classical", "writing", "coedit", f"{split}.jsonl")):
            if r.get("__parse_error__"):
                yield r
                continue
            yield rec(f"coedit:{split}:{r.get('_id')}",
                      [message("user", (r.get("src") or "").strip()),
                       message("assistant", (r.get("tgt") or "").strip())],
                      task=r.get("task"), split=split)


CASCADE = [("cascade2-chat-1", "chat", "chat_part_1"), ("cascade2-chat-2", "chat", "chat_part_2"),
           ("cascade2-chat-3", "chat", "chat_part_3"), ("cascade2-chat-4", "chat", "chat_part_4"),
           ("cascade2-science", "reasoning", "science"), ("cascade2-math", "math", "math_notool")]

SOURCES = {
    "stackexchange": ("classical/human", stackexchange, "accepted answer, else top pm_score"),
    **{name: (f"classical/{cat}",
              openai_file(("classical", cat, name), "generator", glob_pat=f"{fn}.sample.jsonl"), "")
       for name, cat, fn in CASCADE},
    "cascade2-if": ("classical/instruct", openai_file(("classical", "instruct", "cascade2-if"), "generator",
                                                      glob_pat="instruction_following/*.jsonl"), ""),
    "cascade2-safety": ("classical/instruct", openai_file(("classical", "instruct", "cascade2-safety"), "generator",
                                                          glob_pat="safety/*.jsonl"), ""),
    "openmathreasoning-cot": ("classical/math", openmath, "several solutions per problem: stage 3 keeps the shortest correct"),
    "openthoughts-114k": ("classical/reasoning", openthoughts, "R1 traces; long system prompt dropped"),
    "supralabs-reasoning": ("classical/reasoning", supralabs, "check for traces cut at the 5K cap"),
    "opus46-47-reasoning": ("classical/reasoning", openai_file(("classical", "reasoning", "opus46-47-reasoning",
                                                                "full_train.jsonl"), "model"),
                            "full_train.jsonl only (the other files are subsets / no-reasoning copies)"),
    "teichai-opus46-887x": ("classical/reasoning", teichai("teichai-opus46-887x"), ""),
    "teichai-sonnet46-1100x": ("classical/reasoning", teichai("teichai-sonnet46-1100x"), ""),
    "kimi-k3-cyber": ("classical/reasoning", openai_file(("classical", "reasoning", "kimi-k3-cyber", "train.jsonl"),
                                                         teacher="Kimi K3"), ""),
    "coedit": ("classical/writing", coedit, "single-turn edits"),
    "nemotron-sft-arc": ("classical/arc", openai_file(("classical", "arc", "nemotron-sft-arc"),
                                                      glob_pat="data.sample.jsonl"), "check against ARC evaluation tasks"),
}
SKIPPED = {
    "stindardlogic-if-sft": "22 distinct conversations repeated to 100,000 rows (checked 2026-11-27); "
                            "the DPO set from the same uploader needs the same check before RL use",
    "wildchat-1m": "not SFT data: responses are GPT-3.5/4. Seed source for generation (first user turns)",
    "polymath-reasoning": "monologue documents, not conversations",
    "wcy-reasoning": "non-standard trace format and tiny (~0.4M tokens); review before use",
}
