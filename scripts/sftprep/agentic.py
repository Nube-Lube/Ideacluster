"""Adapters: raw agentic sources (data/sft/raw/agentic/...) -> normalized records.

Each adapter yields records (see common.py) and never filters on quality:
filtering is stage1.py's job, so every drop is counted in one place. An
adapter may set "outcome" ("success" / "failure" / None when the source has
no label) and "category" when the source mixes categories; otherwise the
folder's category is used. Notes on each source are in docs/sft-data.md.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, Iterator

from common import from_openai, message, norm_call, parse_args, text_of

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sft", "raw")


def P(*parts):
    return os.path.normpath(os.path.join(RAW, *parts))


def jsonl(path) -> Iterator[Dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield {"__parse_error__": True}


def parquet(path, columns=None) -> Iterator[Dict]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    try:
        for b in pf.iter_batches(batch_size=256, columns=columns):
            yield from b.to_pylist()
    except NotImplementedError:          # pyarrow: deeply nested columns (OTel spans)
        for i in range(pf.num_row_groups):
            yield from pf.read_row_group(i, columns=columns).to_pylist()


def rec(id_, messages, tools=None, teacher=None, outcome=None, category=None, **meta):
    r = {"id": str(id_), "messages": messages, "tools": tools or None,
         "teacher": teacher, "outcome": outcome, "meta": meta}
    if category:
        r["category"] = category
    return r


def _tools(t):
    if isinstance(t, str):
        t = parse_args(t)
    if isinstance(t, list):
        return [parse_args(x) if isinstance(x, str) else x for x in t]
    return None


# ---------------------------------------------------------------- general
def openai_jsonl(files, msg_key="messages", id_key="uuid", category_fn=None, teacher=None):
    def gen():
        for f in files:
            for i, r in enumerate(jsonl(f)):
                if r.get("__parse_error__"):
                    yield {"__parse_error__": True}
                    continue
                yield rec(r.get(id_key) or f"{os.path.basename(f)}:{i}",
                          from_openai(r.get(msg_key)), _tools(r.get("tools")), teacher,
                          category=category_fn(f, r) if category_fn else None,
                          file=os.path.basename(f), domain=r.get("domain"))
    return gen


def ultradata(sub):
    return openai_jsonl(sorted(glob.glob(P("agentic", *sub, "data", "*", "*.jsonl"))))


def nemotron_agentic():
    for f in sorted(glob.glob(P("agentic", "general", "nemotron-agentic-v1", "data", "*.jsonl"))):
        cat = "agentic/support" if "interactive" in f else None
        for i, r in enumerate(jsonl(f)):
            if r.get("__parse_error__"):
                yield r
                continue
            yield rec(r.get("uuid") or i, from_openai(r.get("messages")), _tools(r.get("tools")),
                      category=cat, file=os.path.basename(f), reasoning=r.get("reasoning"))


def toolmind():
    for f in sorted(glob.glob(P("agentic", "general", "toolmind", "*", "*.jsonl"))):
        base = os.path.basename(f)
        cat = "agentic/support" if base.startswith("APIGen-MT") else None
        for i, r in enumerate(jsonl(f)):
            if r.get("__parse_error__"):
                yield r
                continue
            yield rec(f"{base}:{i}", from_openai(r.get("conversations") or r.get("messages")),
                      _tools(r.get("tools")), category=cat, file=base)


R0B0T_CONFIGS = ("sft_agent", "sft_tools", "sft_glm_agent")


def r0b0tlab():
    seen = set()                                 # configs overlap by id
    for c in R0B0T_CONFIGS:
        for f in sorted(glob.glob(P("agentic", "general", "r0b0tlab-distill", "data", c, "*.parquet"))):
            for r in parquet(f):
                if r.get("id") in seen:
                    continue
                seen.add(r.get("id"))
                yield rec(r.get("id"), from_openai(r.get("messages")), _tools(r.get("tools")),
                          config=c, sub_source=r.get("source"), domain=r.get("domain"))


Q4_CONFIGS = {  # the *-flatten configs repeat these rows: skipped
    "prime-general-agent": None, "toolathlon": None, "cua-office": "agentic/computer",
    "envscaler": None, "envfactory": None, "deep-research": "agentic/search",
    "decline-irrelevance": None, "nemotron-knowledge-agent": None,
    "nemotron-tool-calling": None, "awm": None, "nemo-gym": None}


def qwen4max():
    for c, cat in Q4_CONFIGS.items():
        for f in sorted(glob.glob(P("agentic", "general", "qwen4max-agentic", "data", c, "*.parquet"))):
            for r in parquet(f):
                rs = r.get("reward_score")
                out = None if rs is None else ("success" if rs >= 0.5 else "failure")
                yield rec(r.get("id"), from_openai(r.get("messages")), _tools(r.get("tools")),
                          r.get("teacher_model"), out, cat, config=c, reward=rs,
                          verification=r.get("verification"))


# ------------------------------------------------------------- pi sessions
def pi_session(lines) -> tuple:
    """pi / OpenClaw session logs -> (messages, teacher, header)."""
    msgs, teacher, header = [], None, {}
    for o in lines:
        t = o.get("type")
        if t == "session":
            header = o
        elif t == "model_change":
            teacher = teacher or o.get("modelId")
        elif t == "message":
            m = o.get("message") or {}
            role = m.get("role")
            if m.get("provider") == "wildclawbench":         # synthetic status marker
                continue
            parts = m.get("content") if isinstance(m.get("content"), list) else [
                {"type": "text", "text": text_of(m.get("content"))}]
            if role in ("developer", "system", "user"):
                msgs.append(message("system" if role != "user" else "user", text_of(parts)))
            elif role == "toolResult":
                msgs.append(message("tool", text_of(parts)))
            elif role == "assistant":
                teacher = teacher or m.get("model")
                think = "".join(p.get("thinking", "") for p in parts if p.get("type") == "thinking")
                text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
                calls = [norm_call({"name": p.get("name"), "arguments": p.get("arguments")})
                         for p in parts if p.get("type") == "toolCall"]
                if m.get("stopReason") == "error" and not text and not any(calls):
                    continue                                 # failed API call, not a turn
                msgs.append(message("assistant", text.strip(), think.strip(), [c for c in calls if c]))
    return msgs, teacher, header


def teichai():
    for f in sorted(glob.glob(P("agentic", "general", "teichai-dsv4pro-agent", "*.jsonl"))):
        msgs, teacher, h = pi_session(jsonl(f))
        yield rec(h.get("id") or os.path.basename(f), msgs, None, teacher, category="agentic/coding")


def wildclaw():
    root = P("agentic", "assistant", "wildclaw-trajectories")
    for f in sorted(glob.glob(os.path.join(root, "data", "*.jsonl"))):
        for r in jsonl(f):
            tp = os.path.join(root, r.get("trace") or "")
            if not r.get("trace") or not os.path.isfile(tp):
                continue
            msgs, teacher, _ = pi_session(jsonl(tp))
            score = r.get("score")
            ok = r.get("status") not in ("error", "timeout") and (score or 0) >= 0.5
            yield rec(f"{r.get('run')}:{r.get('task_id')}", msgs, None, r.get("model") or teacher,
                      "success" if ok else "failure", score=score, status=r.get("status"),
                      task_category=r.get("category"), harness=r.get("harness"))


# ------------------------------------------------------------- support etc.
def cascade_convagent():
    f = P("agentic", "support", "cascade2-convagent", "conversational_agent.sample.jsonl")
    for i, r in enumerate(jsonl(f)):
        if r.get("__parse_error__"):
            yield r
            continue
        yield rec(f"cascade-conv:{i}", from_openai(r.get("messages")), None,
                  r.get("generator") if r.get("generator") not in (None, "-") else None,
                  sub_source=r.get("source"))


EXG_CAT = {"appworld": "agentic/assistant", "browsecompplus": "agentic/search",
           "swebench": "agentic/coding", "tau2_airline": "agentic/support",
           "tau2_retail": "agentic/support", "tau2_telecom": "agentic/support"}


def _otel_messages(items):
    out = []
    for m in items or []:
        role = m.get("role")
        texts, calls, think = [], [], []
        for p in m.get("parts") or []:
            t = p.get("type")
            if t == "text":
                texts.append(p.get("content") or "")
            elif t in ("reasoning", "thinking"):
                think.append(p.get("content") or "")
            elif t == "tool_call":
                c = norm_call({"name": p.get("name"), "arguments": p.get("arguments")})
                if c:
                    calls.append(c)
            elif t == "tool_call_response":
                res = p.get("result", p.get("response"))
                out.append(message("tool", text_of(parse_args(res)) if isinstance(res, str)
                                   and res.strip()[:1] == "[" else text_of(res)))
        if role == "assistant":
            out.append(message("assistant", "".join(texts).strip(), "".join(think).strip(), calls))
        elif texts:
            out.append(message("system" if role == "system" else "user", "".join(texts).strip()))
    return out


def exgentic():
    for f in sorted(glob.glob(P("agentic", "support", "exgentic-traces-v2", "data", "train", "*.parquet"))):
        for r in parquet(f):
            spans = [s for s in (r.get("spans") or [])
                     if (s.get("attributes") or {}).get("gen_ai.input.messages")]
            if not spans:
                continue
            s = max(spans, key=lambda s: len(s["attributes"]["gen_ai.input.messages"] or ""))
            a = s["attributes"]
            im = parse_args(a["gen_ai.input.messages"])
            om = parse_args(a.get("gen_ai.output.messages") or "[]")
            msgs = _otel_messages((im if isinstance(im, list) else []) + (om if isinstance(om, list) else []))
            sysi = a.get("gen_ai.system_instructions")
            if sysi:
                msgs = [message("system", text_of(parse_args(sysi)) if isinstance(sysi, str) else text_of(sysi))] + msgs
            tools = _tools(a.get("gen_ai.tool.definitions"))
            models = r.get("models") or [None]
            yield rec(r.get("session_id"), msgs, tools, models[0],
                      "success" if r.get("success") else "failure",
                      EXG_CAT.get(r.get("benchmark")), benchmark=r.get("benchmark"),
                      harness=r.get("harness"), score=r.get("score"), status=r.get("status"))


def writ2k():
    data = json.load(open(P("agentic", "support", "writ-2k", "WRIT-2K.json"), encoding="utf-8"))
    for i, r in enumerate(data):
        yield rec(f"writ:{i}", from_openai(r.get("messages")), _tools(r.get("tools")),
                  domain=r.get("domain"), trajectory_type=r.get("trajectory_type"))


# ----------------------------------------------------------------- coding
def openswe(sub):
    def gen():
        for f in sorted(glob.glob(P("agentic", "coding", sub, "**", "*.parquet"), recursive=True)):
            teacher = f.replace("\\", "/").rsplit("/data/", 1)[1].split("/")[1]
            for r in parquet(f):
                res = r.get("resolved")
                yield rec(r.get("trajectory_id") or r.get("instance_id"), from_openai(r.get("messages")),
                          _tools(r.get("tools")), teacher,
                          None if res is None else ("success" if res else "failure"),
                          instance=r.get("instance_id"), repo=r.get("repo"), language=r.get("language"))
    return gen


def glm53():
    for f in sorted(glob.glob(P("agentic", "coding", "glm53-swesmith", "data", "**", "*.parquet"), recursive=True)):
        for r in parquet(f):
            ok = r.get("passed")
            yield rec(r.get("trial_id"), from_openai(r.get("messages")), _tools(r.get("tools")),
                      "GLM-5.3", None if ok is None else ("success" if ok else "failure"),
                      task=r.get("task_id"), reward=r.get("reward"), heldout=r.get("heldout"))


def dsv4_swe_cot():
    for r in jsonl(P("agentic", "coding", "dsv4flash-swe-cot", "sft_resolved_clean.jsonl")):
        if r.get("__parse_error__"):
            yield r
            continue
        yield rec(r.get("instance_id"), from_openai(r.get("messages")), _tools(r.get("tools")),
                  r.get("teacher_model"), "success" if r.get("resolved") else "failure",
                  repo=r.get("repo"), bug_type=r.get("bug_type"))


def origent():
    for f in sorted(glob.glob(P("agentic", "coding", "origent-sft", "data", "*.jsonl"))):
        for i, r in enumerate(jsonl(f)):
            if r.get("__parse_error__"):
                yield r
                continue
            md = r.get("metadata") or {}
            yield rec(md.get("segment_id") or f"{os.path.basename(f)}:{i}",
                      from_openai(r.get("messages"), train_key="step_loss_mask"),
                      _tools(r.get("tools")), md.get("teacher_model") or md.get("model"),
                      instance=md.get("instance_id"), segment=md.get("segment_index"),
                      segments=md.get("segment_count"))


# name -> (default category, adapter, note)
SOURCES = {
    "ultradata-agent-general": ("agentic/general", ultradata(("general", "ultradata-agent-general")), ""),
    "ultradata-agent-tooluse": ("agentic/general", ultradata(("general", "ultradata-agent-tooluse")), ""),
    "ultradata-agent-search": ("agentic/search", ultradata(("search", "ultradata-agent-search")), ""),
    "nemotron-agentic-v1": ("agentic/general", nemotron_agentic, "interactive_agent -> support"),
    "toolmind": ("agentic/general", toolmind, "APIGen-MT -> support"),
    "r0b0tlab-distill": ("agentic/general", r0b0tlab, f"configs {R0B0T_CONFIGS} only"),
    "qwen4max-agentic": ("agentic/general", qwen4max, "non-flatten configs; reward >= 0.5 = success"),
    "teichai-dsv4pro-agent": ("agentic/coding", teichai, "pi coding-agent sessions (folder says general)"),
    "wildclaw-trajectories": ("agentic/assistant", wildclaw, "success = status ok and score >= 0.5"),
    "cascade2-convagent": ("agentic/support", cascade_convagent, ""),
    "exgentic-traces-v2": ("agentic/support", exgentic, "longest LLM span per session; category by benchmark"),
    "writ-2k": ("agentic/support", writ2k, ""),
    "openswe-dsv4flash": ("agentic/coding", openswe("openswe-dsv4flash"), ""),
    "openswe-qwen35-122b": ("agentic/coding", openswe("openswe-qwen35-122b"), ""),
    "openswe-qwen38-flash": ("agentic/coding", openswe("openswe-qwen38-flash"), ""),
    "glm53-swesmith": ("agentic/coding", glm53, ""),
    "dsv4flash-swe-cot": ("agentic/coding", dsv4_swe_cot, "sft_resolved_clean only (the others are supersets)"),
    "origent-sft": ("agentic/coding", origent, "already split into segments by the source"),
}
SKIPPED = {
    "toolscale": "task specs for an environment, no trajectories: an RL / generation environment",
    "kimi-k3-coding": "broken: tool-call arguments are empty and tool results are missing",
}
