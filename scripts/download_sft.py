"""Download the raw SFT / agent-trace sources into data/sft/raw/<category>/<name>/.

Raw means as published: nothing is converted, filtered or deduplicated here.
Pruning (filtering, dedup, length survey) and conversion to the chat format
(substrate/chat_format.py) come after, into data/sft/mid/ and data/sft/post/.

Three ways an entry is fetched:
  files    whole files matching glob patterns (small sets, chosen shards)
  stride   for one huge .jsonl: K evenly spaced chunks, each cut at line
           boundaries, written as <file>.sample.jsonl. A head sample would be
           one sub-source only (big mixtures are concatenated in order); evenly
           spaced chunks sample the whole file.
  shards   every n-th parquet/jsonl shard of a directory (evenly spaced)

Safe to re-run: finished entries carry a .done.json and are skipped (--force
redoes one); huggingface_hub resumes partial whole-file downloads.

  python scripts/download_sft.py --list              # plan + sizes, no download
  python scripts/download_sft.py                     # everything not yet done
  python scripts/download_sft.py --only wildchat-1m,coedit
  python scripts/download_sft.py --category agentic

Licenses: see credits.md ("SFT and agent-trace sources").
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "sft", "raw")
GB = 2 ** 30


def F(name, cat, repo, patterns, note=""):
    return dict(name=name, cat=cat, repo=repo, mode="files", patterns=patterns, note=note)


def S(name, cat, repo, path, gb, note=""):
    return dict(name=name, cat=cat, repo=repo, mode="stride", path=path, gb=gb, note=note)


def N(name, cat, repo, prefix, take, note=""):
    return dict(name=name, cat=cat, repo=repo, mode="shards", prefix=prefix, take=take, note=note)


CASCADE = "nvidia/Nemotron-Cascade-2-SFT-Data"
ULTRA_AGENT = "openbmb/UltraData-SFT-Agent-2609"
OSWE = "nvidia/Open-SWE-Traces"

MANIFEST = [
    # ------------------------------------------------------------ agentic
    N("ultradata-agent-general", "agentic/general", ULTRA_AGENT, "data/General_Agent/", 4,
      "4 of 32 parts; office / finance / general multi-tool"),
    F("ultradata-agent-tooluse", "agentic/general", ULTRA_AGENT, ["data/Tool_Use/*", "README.md"]),
    F("nemotron-agentic-v1", "agentic/general", "nvidia/Nemotron-Agentic-v1", ["data/*", "README.md"],
      "tool_calling + interactive_agent"),
    F("toolmind", "agentic/general", "Nanbeige/ToolMind", ["graph_syn_datasets/*", "open_datasets/*", "README.md"]),
    F("toolscale", "agentic/general", "nvidia/ToolScale", ["*"]),
    F("r0b0tlab-distill", "agentic/general", "r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation", ["*"],
      "Qwen3.8-Max / GLM-5.2 / Kimi K3; many configs incl. tools, agent, dialogue"),
    F("teichai-dsv4pro-agent", "agentic/general", "TeichAI/DeepSeek-v4-Pro-Agent", ["*"]),
    F("qwen4max-agentic", "agentic/general", "zake7749/Qwen4-Max-Agentic-Trajectories", ["*"],
      "includes cua-office (computer use), deep-research, decline-irrelevance"),
    S("cascade2-convagent", "agentic/support", CASCADE, "conversational_agent/conversational_agent.jsonl", 4,
      "4 GiB of 16"),
    F("exgentic-traces-v2", "agentic/support", "Exgentic/agent-llm-traces-v2", ["*"],
      "tau2 retail/airline/telecom, AppWorld, BrowseComp runs; has outcomes"),
    F("writ-2k", "agentic/support", "Henryoung/WRIT-2K", ["*"]),
    F("wildclaw-trajectories", "agentic/assistant", "internlm/WildClawBench-Trajectories", ["*"]),
    F("ultradata-agent-search", "agentic/search", ULTRA_AGENT, ["data/Search_Agent/*", "README.md"]),
    N("openswe-dsv4flash", "agentic/coding", OSWE, "data/openhands/deepseek_v4_flash_0731/", 2),
    N("openswe-qwen35-122b", "agentic/coding", OSWE, "data/openhands/qwen35_122b/", 2),
    N("openswe-qwen38-flash", "agentic/coding", OSWE, "data/claudecode/qwen38_flash_next/", 2),
    N("glm53-swesmith", "agentic/coding", "open-athena/GLM-5.3-tmax-swesmith-k8-traces-2026.10", "data/", 20),
    F("dsv4flash-swe-cot", "agentic/coding", "blythet/deepseek-v4-flash-swe-cot", ["*"]),
    F("kimi-k3-coding", "agentic/coding", "gbeck/kimi-k3-coding-and-debugging-traces", ["*"]),
    N("origent-sft", "agentic/coding", "ORIGENT/origent-sft-trajectories", "data/", 2, "2 of 17 shards"),
    # ---------------------------------------------------------- classical
    F("stackexchange", "classical/human", "HuggingFaceH4/stack-exchange-preferences",
      ["data/*/*.parquet", "README.md"],
      "all sites except Stack Overflow and the meta sites (see EXCLUDE)"),
    S("supralabs-reasoning", "classical/reasoning", "SupraLabs/reasoning-corpus-4K-5M-v1", "dataset.jsonl", 4,
      "4 GiB of 64"),
    S("cascade2-science", "classical/reasoning", CASCADE, "science/science.jsonl", 1),
    F("openthoughts-114k", "classical/reasoning", "open-thoughts/OpenThoughts-114k", ["data/*", "README.md"]),
    F("opus46-47-reasoning", "classical/reasoning", "snsayid/claude-opus-4.6-4.7-reasoning-8.7k", ["*"]),
    F("teichai-opus46-887x", "classical/reasoning", "TeichAI/Claude-Opus-4.6-Reasoning-887x", ["*"]),
    F("teichai-sonnet46-1100x", "classical/reasoning", "TeichAI/Claude-Sonnet-4.6-Reasoning-1100x", ["*"]),
    F("polymath-reasoning", "classical/reasoning", "MonumentalSystems/polymath-reasoning-v1", ["*"]),
    F("wcy-reasoning", "classical/reasoning", "ycmath/wcy-reasoning-traces", ["*"]),
    F("kimi-k3-cyber", "classical/reasoning", "p-research/kimi-k3-cyber-reasoning-distill", ["*"]),
    N("openmathreasoning-cot", "classical/math", "nvidia/OpenMathReasoning", "data/cot-", 8, "8 of 144 cot shards"),
    S("cascade2-math", "classical/math", CASCADE, "math/math_notool.jsonl", 1),
    S("cascade2-chat-1", "classical/chat", CASCADE, "chat/chat_part_1.jsonl", 1),
    S("cascade2-chat-2", "classical/chat", CASCADE, "chat/chat_part_2.jsonl", 1),
    S("cascade2-chat-3", "classical/chat", CASCADE, "chat/chat_part_3.jsonl", 1),
    S("cascade2-chat-4", "classical/chat", CASCADE, "chat/chat_part_4.jsonl", 1),
    F("wildchat-1m", "classical/chat", "allenai/WildChat-1M", ["data/*", "README.md"],
      "user turns as prompts; responses are GPT-3.5/4"),
    F("stindardlogic-if-sft", "classical/instruct", "stindardlogic/instruction-following-hard-sft-100k", ["*"]),
    F("cascade2-if", "classical/instruct", CASCADE, ["instruction_following/*", "README.md"]),
    F("cascade2-safety", "classical/instruct", CASCADE, ["safety/*"]),
    F("coedit", "classical/writing", "grammarly/coedit", ["*"]),
    S("nemotron-sft-arc", "classical/arc", "nvidia/Nemotron-SFT-ARC-AGI-v1",
      "data/small_reasoning_no_tools/data.jsonl", 1),
    # ------------------------------------------------- RL / preference (later)
    F("stindardlogic-if-dpo", "rl", "stindardlogic/instruction-following-dpo-100k", ["*"]),
    F("nemotron-rl-if-formatting", "rl", "nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1", ["*"]),
    F("nemotron-rl-arc", "rl", "nvidia/Nemotron-RL-ARC-AGI-v1", ["*"]),
]

# Stack Exchange: Stack Overflow is 12.6 of the 18.3 GiB and almost all code;
# meta sites are site-policy discussion.
EXCLUDE = {"stackexchange": ["data/Stackoverflow.com/*", "data/*.meta.*/*", "data/meta.*/*"]}


def dest(e):
    return os.path.join(RAW, *e["cat"].split("/"), e["name"])


def repo_files(api, repo, cache={}):
    if repo not in cache:
        info = api.dataset_info(repo, files_metadata=True)
        cache[repo] = {f.rfilename: (f.size or 0) for f in info.siblings}
    return cache[repo]


def plan(api, e):
    """[(path, bytes_to_fetch)] for an entry."""
    files = repo_files(api, e["repo"])
    if e["mode"] == "files":
        pick = [p for p in files if any(fnmatch.fnmatch(p, pat) for pat in e["patterns"])]
        ex = EXCLUDE.get(e["name"], [])
        pick = [p for p in pick if not any(fnmatch.fnmatch(p, pat) for pat in ex)]
        return [(p, files[p]) for p in sorted(pick)]
    if e["mode"] == "shards":
        shards = sorted(p for p in files if p.startswith(e["prefix"])
                        and p.endswith((".parquet", ".jsonl")))
        k = min(e["take"], len(shards))
        idx = [round(i * (len(shards) - 1) / max(1, k - 1)) for i in range(k)] if k > 1 else [0]
        return [(shards[i], files[shards[i]]) for i in sorted(set(idx))]
    size = files[e["path"]]
    return [(e["path"], min(size, int(e["gb"] * GB)))]


def fetch_files(e, paths):
    from huggingface_hub import hf_hub_download
    for p, _ in paths:
        for attempt in range(5):
            try:
                hf_hub_download(e["repo"], p, repo_type="dataset", local_dir=dest(e))
                break
            except Exception as ex:          # network blips: back off, retry
                if attempt == 4:
                    raise
                print(f"    retry {p}: {type(ex).__name__}", flush=True)
                time.sleep(10 * (attempt + 1))


def _range(url, a, b):
    """Bytes [a, b) over plain HTTP Range (huggingface_hub's file system is
    far slower on xet-backed files: minutes for what this does in seconds)."""
    import requests
    for attempt in range(6):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
            if r.status_code == 206:
                return r.content
            raise IOError(f"HTTP {r.status_code}")
        except Exception as ex:
            if attempt == 5:
                raise
            print(f"    retry range {a}: {type(ex).__name__}", flush=True)
            time.sleep(10 * (attempt + 1))


def fetch_stride(e, chunk_mb=64):
    """K evenly spaced chunks of a huge jsonl, cut to whole lines."""
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(e["repo"], e["path"], repo_type="dataset")
    size = repo_files(None, e["repo"])[e["path"]]
    want = min(size, int(e["gb"] * GB))
    chunk = chunk_mb * 2 ** 20
    k = max(1, want // chunk)
    out = os.path.join(dest(e), os.path.basename(e["path"]).replace(".jsonl", ".sample.jsonl"))
    os.makedirs(dest(e), exist_ok=True)
    tmp = out + ".part"
    offsets, lines = [], 0
    with open(tmp, "wb") as w:
        for i in range(k):
            off = (size - chunk) * i // max(1, k - 1) if k > 1 else 0
            end = min(size, off + chunk)
            buf = _range(url, off, end)
            if not buf.endswith(b"\n"):      # finish the last line, cut after it
                cut = buf.rfind(b"\n")
                tail = b""
                while end < size:
                    nxt = min(size, end + 4 * 2 ** 20)
                    piece = _range(url, end, nxt)
                    end = nxt
                    nl = piece.find(b"\n")
                    if nl >= 0:
                        tail += piece[:nl + 1]
                        break
                    tail += piece
                    if len(tail) > 256 * 2 ** 20:    # absurd row: drop it
                        tail = b""
                        buf = buf[:cut + 1]
                        break
                buf += tail
            if off > 0:                      # drop the partial first line
                nl = buf.find(b"\n")
                buf = buf[nl + 1:] if nl >= 0 else b""
            if buf and not buf.endswith(b"\n"):
                buf += b"\n"
            n = buf.count(b"\n")
            if n:
                w.write(buf)
                lines += n
                offsets.append(off)
            print(f"    chunk {i + 1}/{k} @ {off / GB:.2f} GiB: {n} rows", flush=True)
    os.replace(tmp, out)
    return dict(file_size=size, chunks=len(offsets), chunk_mb=chunk_mb, offsets=offsets, rows=lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the plan and sizes only")
    ap.add_argument("--only", default="", help="comma-separated entry names")
    ap.add_argument("--category", default="", help="prefix, e.g. agentic or classical/chat")
    ap.add_argument("--force", action="store_true", help="redo entries already marked done")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    only = set(filter(None, a.only.split(",")))
    entries = [e for e in MANIFEST if (not only or e["name"] in only)
               and e["cat"].startswith(a.category)]
    if only - {e["name"] for e in entries}:
        sys.exit(f"unknown entries: {sorted(only - {e['name'] for e in entries})}")
    total = 0
    for e in entries:
        done = os.path.join(dest(e), ".done.json")
        try:
            paths = plan(api, e)
        except Exception as ex:
            print(f"[skip] {e['name']}: {e['repo']} unavailable ({type(ex).__name__})")
            continue
        nbytes = sum(b for _, b in paths)
        total += nbytes
        state = "done" if os.path.exists(done) else "todo"
        print(f"[{state}] {e['cat']:20s} {e['name']:26s} {nbytes / GB:7.2f} GiB  "
              f"{len(paths):4d} file(s)  {e['repo']}", flush=True)
        if a.list or (state == "done" and not a.force):
            continue
        t0 = time.time()
        extra = fetch_stride(e) if e["mode"] == "stride" else fetch_files(e, paths) or {}
        rec = dict(repo=e["repo"], mode=e["mode"], note=e["note"],
                   files=[p for p, _ in paths], bytes=nbytes,
                   fetched=time.strftime("%Y-%m-%d %H:%M"), **extra)
        with open(done, "w", encoding="utf-8") as w:
            json.dump(rec, w, indent=1)
        print(f"    ok in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"total planned: {total / GB:.1f} GiB")


if __name__ == "__main__":
    main()
