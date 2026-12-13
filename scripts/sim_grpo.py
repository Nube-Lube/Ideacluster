"""Dr. GRPO + Judge simulator for testing RLAIF judge quality and group rewards.

Workflow:
  1. Generate N concurrent rollouts per prompt with fast bf16 generate_batch
     (from --prompt, --prompts-file [.txt/.json/.jsonl], or reload saved
     rollouts with --from-rollouts to compare multiple judges on the same batch).
  2. Free policy VRAM once (--unload-policy), optionally wake/sleep basalt
     (--basalt-sleep), and grade every rollout concurrently against an
     OpenAI-compatible endpoint (e.g. http://127.0.0.1:8086/v1).
  3. Compute Dr. GRPO advantages (no std division), length penalty on passing
     rollouts, DAPO variance check, and save .json + readable .md reports
     under bench/grpo_simulation/.

Examples:
  # Run all prompts from bench/grpo_simulation/prompts.jsonl
  python scripts/sim_grpo.py --prompts-file bench/grpo_simulation/prompts.jsonl ^
      --n 8 --max-new 1024 --judge-api-key <key>

  # Single prompt
  python scripts/sim_grpo.py --prompt "Hey! How are you doing today?" --n 8 --max-new 512

  # Re-grade an existing batch directory or rollout JSON with a different judge
  python scripts/sim_grpo.py --from-rollouts bench/grpo_simulation/run_.../ --judge-concurrency 1
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as _dt
import json
import os
import re
import shlex
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import torch

import _bootstrap  # noqa: F401
from chat import ChatSession
from generate import load_run
from probe_rlvr import split_rollout


DEFAULT_RUBRIC = """You are grading a candidate assistant response to a user prompt.
Evaluate the final response shown to the user (and whether the assistant followed instructions cleanly):
- Correctness and factual accuracy (if a reference answer is provided, compare against it).
- Helpfulness, relevance, and natural conversational tone (penalize unprompted robotic refusals, irrelevant caveats, or hallucinated padding).
- Clean completion (penalize repetitive loops, cut-off answers, or gibberish).

Output ONLY a single JSON object on one line with keys:
{"score": <float from 0.0 to 1.0>, "pass": <true or false>, "reason": "<brief 1-2 sentence explanation>"}"""


def _base_url(judge_url: str) -> str:
    return judge_url.split("/v1/")[0] if "/v1/" in judge_url else judge_url.rstrip("/").removesuffix("/v1")


def _chat_url(judge_url: str) -> str:
    u = judge_url.rstrip("/")
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return judge_url


def _http_json(url: str, payload: Optional[dict] = None, api_key: str = "",
               timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_model(judge_url: str, want: str, api_key: str) -> str:
    if want and want != "judge":
        return want
    base = _base_url(judge_url)
    try:
        d = _http_json(base + "/v1/models", payload=None, api_key=api_key, timeout=10)
        models = d.get("data") or []
        if models:
            return models[0].get("id", want)
    except Exception:
        pass
    return want


def _basalt_ctrl(judge_url: str, action: str, api_key: str) -> bool:
    base = _base_url(judge_url)
    try:
        res = _http_json(f"{base}/{action}", payload={}, api_key=api_key, timeout=60)
        print(f"[sim] basalt /{action} -> {res}")
        return True
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"[sim] basalt /{action} HTTP {e.code}: {body}")
        return False
    except Exception as e:
        print(f"[sim] basalt /{action} failed: {e}")
        return False


def _wait_for_server(judge_url: str, timeout_s: int, api_key: str = ""):
    base = _base_url(judge_url)
    probe_urls = [base + "/health", base + "/v1/models", base]
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        for u in probe_urls:
            try:
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                req = urllib.request.Request(u, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=3):
                    return
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    return
            except Exception:
                pass
        time.sleep(1.0)
    raise TimeoutError(f"Judge server did not become ready within {timeout_s}s at {base}")


def _infer_score_max(rubric: str, flag_max: float) -> float:
    if flag_max and flag_max > 0:
        return float(flag_max)
    if re.search(r"\b0\s*(?:-|–|to)\s*5\b|out of 5|scale of 0\s*to\s*5", rubric, flags=re.I):
        return 5.0
    return 1.0


def _parse_judge_json(text: str, score_max: float = 1.0) -> Dict[str, Any]:
    # Strip <think>...</think> if the judge itself emits reasoning
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    cleaned = re.sub(r"<\|think\|>.*?<\|/think\|>", "", cleaned, flags=re.S).strip()
    matches = re.findall(r"\{[^{}]*(?:\"score\"|\"pass\")[^{}]*\}", cleaned, flags=re.S)
    for raw in reversed(matches):
        try:
            obj = json.loads(raw)
            if "score" in obj and obj["score"] is not None:
                raw_score = float(obj["score"])
                norm = max(0.0, min(1.0, raw_score / score_max))
                passed = bool(obj.get("pass", norm >= 0.5))
            elif "pass" in obj:
                passed = bool(obj["pass"])
                raw_score = 1.0 if passed else 0.0
                norm = raw_score
            else:
                continue
            reason = str(obj.get("reason", "")).strip()
            out = {"score": norm, "pass": passed, "reason": reason, "raw": text}
            if score_max != 1.0:
                out["raw_score"] = raw_score
            return out
        except Exception:
            continue
    # Fallback: binary PASS / FAIL or standalone score number
    m_pf = re.search(r"\b(PASS|FAIL)\b", cleaned, flags=re.I)
    if m_pf and score_max == 1.0:
        passed = m_pf.group(1).upper() == "PASS"
        return {"score": 1.0 if passed else 0.0, "pass": passed,
                "reason": "parsed_pass_fail", "raw": text}
    m = re.search(r"\b(\d+(?:\.\d+)?)\b", cleaned)
    if m:
        raw_score = float(m.group(1))
        if raw_score <= score_max:
            norm = max(0.0, min(1.0, raw_score / score_max))
            out = {"score": norm, "pass": norm >= 0.5, "reason": "parsed_number", "raw": text}
            if score_max != 1.0:
                out["raw_score"] = raw_score
            return out
    return {"score": 0.0, "pass": False, "reason": "unparseable_judge_output", "raw": text}


def grade_one_http(idx: int, prompt: str, rollout: dict, rubric: str,
                   reference: Optional[str], judge_url: str,
                   judge_model: str, judge_temp: float,
                   judge_max_tokens: int, include_think: bool,
                   api_key: str = "", score_max: float = 1.0) -> Tuple[int, Dict[str, Any], float]:
    cand = rollout["full_text"] if include_think else rollout["answer_text"]
    if not cand:
        cand = "(empty / never closed think block)"
    user_parts = [f"## User Prompt\n{prompt}"]
    if reference:
        user_parts.append(f"## Reference Answer\n{reference}")
    user_parts.append(
        f"## Candidate Output (tokens={rollout['gen_tokens']}, "
        f"closed_think={rollout['closed_think']}, ended={rollout['ended']})\n{cand}"
    )
    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": rubric},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ],
        "temperature": judge_temp,
        "max_tokens": judge_max_tokens,
    }
    t0 = time.perf_counter()
    resp = _http_json(_chat_url(judge_url), payload, api_key=api_key, timeout=180)
    dt_s = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    parsed = _parse_judge_json(content, score_max=score_max)
    usage = resp.get("usage", {})
    parsed["judge_seconds"] = round(dt_s, 3)
    parsed["judge_tokens"] = usage.get("completion_tokens")
    return idx, parsed, dt_s


def grade_dryrun(rollout: dict) -> Dict[str, Any]:
    """Heuristic local dry-run scorer when no judge server is attached."""
    if not rollout["closed_think"]:
        return {"score": 0.0, "pass": False, "reason": "dryrun: unclosed think"}
    if not rollout["ended"]:
        return {"score": 0.2, "pass": False, "reason": "dryrun: hit max_new before <|end|>"}
    return {"score": 0.8, "pass": True, "reason": "dryrun: closed think and ended cleanly"}


def _slug(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:max_len] or "prompt")


def load_prompt_specs(args) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    if args.prompts_file:
        path = args.prompts_file
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        if path.lower().endswith(".json"):
            items = json.loads(raw)
            if not isinstance(items, list):
                raise SystemExit(f"[sim] {path} JSON must be a list")
        elif path.lower().endswith(".jsonl"):
            items = [json.loads(line) for line in raw.splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
        else:
            items = [line.strip() for line in raw.splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
        for i, item in enumerate(items):
            if isinstance(item, str):
                specs.append({"id": f"{i:02d}_{_slug(item)}", "prompt": item,
                              "reference": args.reference, "system": args.system,
                              "tools": args.tools})
            elif isinstance(item, dict) and "prompt" in item:
                pid = item.get("id") or f"{i:02d}_{_slug(item['prompt'])}"
                specs.append({
                    "id": pid,
                    "prompt": item["prompt"],
                    "reference": item.get("reference", args.reference),
                    "system": item.get("system", args.system),
                    "tools": item.get("tools", args.tools),
                })
            else:
                raise SystemExit(f"[sim] invalid prompt entry #{i} in {path}")
    for p in (args.prompt or []):
        specs.append({"id": f"{len(specs):02d}_{_slug(p)}", "prompt": p,
                      "reference": args.reference, "system": args.system,
                      "tools": args.tools})
    return specs


def generate_all_rollouts(args, specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)
        torch.cuda.manual_seed_all(args.seed)

    cfg, tok, model, info = load_run(args)
    dev = next(model.parameters()).device
    tool_cache: Dict[str, Any] = {}
    batches: List[Dict[str, Any]] = []

    for idx_p, spec in enumerate(specs, 1):
        tools = None
        if spec.get("tools"):
            tp = spec["tools"]
            if isinstance(tp, str):
                if tp not in tool_cache:
                    with open(tp, "r", encoding="utf-8") as f:
                        tool_cache[tp] = json.load(f)
                tools = tool_cache[tp]
            else:
                tools = tp
        sess = ChatSession(tok, cfg.model.seq_len, system=spec.get("system"), tools=tools)
        prompt_ids, overflow = sess.prompt(spec["prompt"], args.max_new)
        if overflow:
            raise SystemExit(f"[sim] prompt {spec['id']} exceeds seq_len={cfg.model.seq_len} "
                             f"with max_new={args.max_new}")
        x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)

        print(f"[sim] [{idx_p}/{len(specs)}] {spec['id']}: generating {args.n} rollouts on "
              f"{info['device']}/{info['dtype']} (step {info['step']}, max_new={args.max_new}, "
              f"temp={args.temperature})...", flush=True)
        t0 = time.perf_counter()
        res = model.generate_batch(
            x, max_new_tokens=args.max_new, num_return_sequences=args.n,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            eos_id=sess.end_id, repetition_penalty=args.repetition_penalty,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        gen_dt = time.perf_counter() - t0
        tot_tok = sum(res["lengths"])
        print(f"[sim]   done: {tot_tok:,} tok in {gen_dt:.2f}s "
              f"({tot_tok / max(gen_dt, 1e-6):.1f} agg tok/s)", flush=True)

        rollouts = []
        for i in range(args.n):
            g = res["sequences"][i]
            ans, closed_think, think_len, calls = split_rollout(tok, g, sess)
            full_text = sess.show(g, hide_think=False).replace("\033[2m", "").replace("\033[0m", "")
            rollouts.append({
                "idx": i,
                "gen_tokens": len(g),
                "think_tokens": think_len,
                "closed_think": closed_think,
                "ended": res["eos_reached"][i],
                "tool_calls": calls,
                "answer_text": ans,
                "full_text": full_text,
            })

        batches.append({
            "id": spec["id"],
            "timestamp": _dt.datetime.now().isoformat(),
            "ckpt": info["path"],
            "step": info["step"],
            "prompt": spec["prompt"],
            "reference": spec.get("reference"),
            "system": spec.get("system"),
            "n": args.n,
            "max_new": args.max_new,
            "temperature": args.temperature,
            "gen_seconds": round(gen_dt, 3),
            "total_gen_tokens": tot_tok,
            "rollouts": rollouts,
        })

    if args.unload_policy and dev.type == "cuda":
        model.clear_decode_cache()
        model.to("cpu")
        del model
        torch.cuda.empty_cache()
        print("[sim] policy offloaded from GPU for judge swap")

    return batches


def compute_dr_grpo(rollouts: List[dict], length_penalty: float,
                    pass_threshold: float, penalize_all: bool) -> Dict[str, Any]:
    rewards = []
    for r in rollouts:
        s = float(r["judge"]["score"])
        passed = s >= pass_threshold
        pen = length_penalty * r["gen_tokens"] if (penalize_all or passed) else 0.0
        final_r = s - pen
        r["length_penalty"] = round(pen, 6)
        r["final_reward"] = round(final_r, 6)
        rewards.append(final_r)

    mean_r = sum(rewards) / len(rewards)
    std_r = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    for r, fr in zip(rollouts, rewards):
        r["advantage"] = round(fr - mean_r, 6)

    passes = [r["judge"]["score"] >= pass_threshold for r in rollouts]
    return {
        "mean_reward": round(mean_r, 6),
        "std_reward": round(std_r, 6),
        "pass_count": sum(passes),
        "n": len(rollouts),
        "dapo_nonzero_variance": (0 < sum(passes) < len(passes)) or (std_r > 1e-6),
    }


def write_prompt_report(data: Dict[str, Any], out_path: str, args, judge_dt: float):
    grp = data["judge_meta"]["dr_grpo"]
    prompt = data["prompt"]
    reference = data.get("reference") or args.reference
    rollouts = data["rollouts"]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    md_path = os.path.splitext(out_path)[0] + ".md"
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write(f"# Dr. GRPO Simulation\n\n")
        mf.write(f"- **Checkpoint:** `{data.get('ckpt')}` (step {data.get('step')})\n")
        mf.write(f"- **Judge:** `{args.judge_mode}:{args.judge_model}` ({judge_dt:.2f}s, concurrency {args.judge_concurrency})\n")
        mf.write(f"- **Group:** N={grp['n']}, pass={grp['pass_count']}/{grp['n']}, "
                 f"mean_r={grp['mean_reward']:.4f}, std={grp['std_reward']:.4f}, "
                 f"dapo_nonzero={grp['dapo_nonzero_variance']}\n\n")
        mf.write(f"## Prompt\n\n```text\n{prompt}\n```\n\n")
        if reference:
            mf.write(f"## Reference Answer\n\n```text\n{reference}\n```\n\n")
        mf.write("## Summary Table\n\n")
        mf.write("| idx | len | think | end | score | pen | reward | adv | reason |\n")
        mf.write("|---:|---:|---:|:---:|---:|---:|---:|---:|---|\n")
        for r in rollouts:
            j = r["judge"]
            reason = j.get("reason", "").replace("|", "/").replace("\n", " ")
            mf.write(f"| {r['idx']} | {r['gen_tokens']} | {r['think_tokens']} | "
                     f"{'Y' if r['ended'] else 'N'} | {j['score']:.2f} | "
                     f"{r['length_penalty']:.4f} | {r['final_reward']:.4f} | "
                     f"{r['advantage']:+.4f} | {reason} |\n")
        mf.write("\n## Rollout Traces (sorted by reward)\n\n")
        for r in sorted(rollouts, key=lambda x: x["final_reward"], reverse=True):
            j = r["judge"]
            mf.write(f"### Rollout #{r['idx']} — score {j['score']:.2f}, reward {r['final_reward']:.4f}, adv {r['advantage']:+.4f}\n\n")
            mf.write(f"- **Tokens:** {r['gen_tokens']} total ({r['think_tokens']} think) | "
                     f"**closed_think:** {r['closed_think']} | **ended:** {r['ended']}\n")
            mf.write(f"- **Judge reason:** {j.get('reason', '')}\n\n")
            mf.write("```text\n" + r["full_text"].rstrip() + "\n```\n\n")
    return md_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Dr. GRPO + judge simulator")
    ap.add_argument("--config", default="configs/700m-post-b.yaml")
    ap.add_argument("--ckpt", default="ckpts/sub700m-post-b-0/sub700m-post-b-0_step00108000.pt")
    ap.add_argument("--prompt", action="append", default=None,
                    help="user prompt to roll out (repeatable)")
    ap.add_argument("--prompts-file", default=None,
                    help="file of prompts (.txt, .json, or .jsonl)")
    ap.add_argument("--system", default=None)
    ap.add_argument("--tools", default=None)
    ap.add_argument("--reference", default=None, help="optional reference answer for judge")
    ap.add_argument("--from-rollouts", default=None,
                    help="reuse saved rollout JSON or folder of rollout JSONs instead of regenerating")
    ap.add_argument("--out-dir", default=os.path.join("bench", "grpo_simulation"),
                    help="root directory for GRPO simulation outputs")
    ap.add_argument("--run-name", default=None,
                    help="subfolder name under --out-dir for multi-prompt runs")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unload-policy", action=argparse.BooleanOptionalAction, default=True,
                    help="free policy VRAM before launching/calling judge")
    # Judge options
    ap.add_argument("--judge-mode", choices=("http", "dryrun"), default="http")
    ap.add_argument("--judge-url", default="http://127.0.0.1:8086/v1")
    ap.add_argument("--judge-api-key", default=os.environ.get("BASALT_API_KEY") or os.environ.get("OPENAI_API_KEY") or "",
                    help="Bearer API key (or BASALT_API_KEY / OPENAI_API_KEY env var)")
    ap.add_argument("--judge-model", default="judge")
    ap.add_argument("--judge-concurrency", type=int, default=8)
    ap.add_argument("--judge-temp", type=float, default=0.0)
    ap.add_argument("--judge-max-tokens", type=int, default=512)
    ap.add_argument("--judge-include-think", action="store_true",
                    help="show <think> block to judge instead of final answer only")
    ap.add_argument("--rubric", "--rubric-file", dest="rubric", default=None,
                    help="path to a text file serving as the judge rubric")
    ap.add_argument("--score-max", type=float, default=0.0,
                    help="max score for rubric normalization (0 = auto-detect 5 vs 1)")
    ap.add_argument("--basalt-sleep", action="store_true",
                    help="call POST /wake before judging and POST /sleep after (Linux basalt)")
    ap.add_argument("--judge-start-cmd", default=None,
                    help="optional shell command to start the judge server")
    ap.add_argument("--judge-stop-cmd", default=None,
                    help="optional shell command to stop the judge server")
    ap.add_argument("--judge-timeout", type=int, default=120)
    # Dr. GRPO reward options
    ap.add_argument("--length-penalty", type=float, default=2e-5)
    ap.add_argument("--pass-threshold", type=float, default=0.5)
    ap.add_argument("--penalize-all", action="store_true",
                    help="apply length penalty even on failing rollouts (default: passing only)")
    ap.add_argument("--show-top", type=int, default=2,
                    help="print full text of top/bottom N rollouts by reward")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.from_rollouts:
        src = args.from_rollouts
        if os.path.isdir(src):
            files = sorted(
                os.path.join(src, fn) for fn in os.listdir(src)
                if fn.endswith(".json") and fn != "summary.json"
            )
            batches = []
            for fp in files:
                with open(fp, "r", encoding="utf-8") as f:
                    batches.append(json.load(f))
        else:
            with open(src, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            batches = loaded if isinstance(loaded, list) else [loaded]
        if args.prompt:
            batches[0]["prompt"] = args.prompt[0]
    else:
        specs = load_prompt_specs(args)
        if not specs:
            raise SystemExit("[sim] provide --prompt, --prompts-file, or --from-rollouts")
        batches = generate_all_rollouts(args, specs)

    rubric = DEFAULT_RUBRIC
    if args.rubric:
        with open(args.rubric, "r", encoding="utf-8") as f:
            rubric = f.read().strip()
    score_max = _infer_score_max(rubric, args.score_max)

    proc = None
    t_judge0 = time.perf_counter()
    try:
        if args.judge_mode == "dryrun":
            for data in batches:
                for r in data["rollouts"]:
                    r["judge"] = grade_dryrun(r)
        else:
            if args.judge_start_cmd:
                print(f"[sim] starting judge: {args.judge_start_cmd}")
                proc = subprocess.Popen(args.judge_start_cmd, shell=True)
                _wait_for_server(args.judge_url, args.judge_timeout, args.judge_api_key)
                print("[sim] judge server ready")
            if args.basalt_sleep:
                _basalt_ctrl(args.judge_url, "wake", args.judge_api_key)
            args.judge_model = _resolve_model(args.judge_url, args.judge_model, args.judge_api_key)
            with ThreadPoolExecutor(max_workers=max(1, args.judge_concurrency)) as pool:
                futs = {}
                for b_idx, data in enumerate(batches):
                    p_txt = data["prompt"]
                    ref_txt = data.get("reference") or args.reference
                    for r in data["rollouts"]:
                        fut = pool.submit(
                            grade_one_http, r["idx"], p_txt, r, rubric, ref_txt,
                            args.judge_url, args.judge_model, args.judge_temp,
                            args.judge_max_tokens, args.judge_include_think,
                            args.judge_api_key, score_max,
                        )
                        futs[fut] = b_idx
                for fut in as_completed(futs):
                    b_idx = futs[fut]
                    idx, parsed, _ = fut.result()
                    batches[b_idx]["rollouts"][idx]["judge"] = parsed
    finally:
        if args.basalt_sleep and args.judge_mode == "http":
            _basalt_ctrl(args.judge_url, "sleep", args.judge_api_key)
        if args.judge_stop_cmd:
            subprocess.run(args.judge_stop_cmd, shell=True, check=False)
        elif proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    judge_dt = time.perf_counter() - t_judge0

    multi = len(batches) > 1 or bool(args.prompts_file) or bool(args.run_name)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if multi and not args.out:
        run_dir = os.path.join(args.out_dir, args.run_name or f"run_{stamp}")
    else:
        run_dir = args.out_dir

    summary_rows = []
    for b_idx, data in enumerate(batches):
        rollouts = data["rollouts"]
        grp = compute_dr_grpo(rollouts, args.length_penalty, args.pass_threshold, args.penalize_all)
        pid = data.get("id") or f"{b_idx:02d}_{_slug(data['prompt'])}"
        print(f"\n[sim] [{pid}] judge={args.judge_mode}:{args.judge_model} | "
              f"pass={grp['pass_count']}/{grp['n']} | mean_r={grp['mean_reward']:.4f} | "
              f"std={grp['std_reward']:.4f} | dapo_nonzero={grp['dapo_nonzero_variance']}")
        print(" idx |  len | think | end | score |   pen   | reward  |    adv   | reason")
        print("-----+------+-------+-----+-------+---------+---------+----------+---------------------------")
        for r in rollouts:
            j = r["judge"]
            print(f" {r['idx']:3d} | {r['gen_tokens']:4d} | {r['think_tokens']:5d} | "
                  f"{'Y' if r['ended'] else 'N':3s} | {j['score']:5.2f} | "
                  f"{r['length_penalty']:7.4f} | {r['final_reward']:7.4f} | "
                  f"{r['advantage']:+8.4f} | {j.get('reason', '')[:60]}")

        if args.show_top > 0 and len(batches) == 1:
            ranked = sorted(rollouts, key=lambda r: r["final_reward"], reverse=True)
            for label, group in [("TOP", ranked[:args.show_top]), ("BOTTOM", ranked[-args.show_top:])]:
                print(f"\n=== {label} {len(group)} ROLLOUTS ===")
                for r in group:
                    print(f"--- #{r['idx']} (len={r['gen_tokens']}, score={r['judge']['score']:.2f}, "
                          f"adv={r['advantage']:+.4f}) ---")
                    print(r["answer_text"][:600] if r["answer_text"] else r["full_text"][:600])

        data["judge_meta"] = {
            "mode": args.judge_mode,
            "model": args.judge_model,
            "url": args.judge_url if args.judge_mode == "http" else None,
            "concurrency": args.judge_concurrency,
            "seconds": round(judge_dt / max(1, len(batches)), 3),
            "dr_grpo": grp,
        }
        out_path = args.out if (args.out and len(batches) == 1) else os.path.join(
            run_dir, f"{pid}.json" if multi else f"sim_grpo_{stamp}.json"
        )
        md_path = write_prompt_report(data, out_path, args, judge_dt)
        print(f"[sim] wrote {out_path}\n[sim] wrote {md_path}")
        summary_rows.append({
            "id": pid,
            "prompt": data["prompt"],
            "file": os.path.basename(md_path),
            "dr_grpo": grp,
        })

    if multi:
        os.makedirs(run_dir, exist_ok=True)
        sum_json = os.path.join(run_dir, "summary.json")
        sum_md = os.path.join(run_dir, "summary.md")
        with open(sum_json, "w", encoding="utf-8") as f:
            json.dump({"judge": f"{args.judge_mode}:{args.judge_model}",
                       "judge_seconds": round(judge_dt, 3),
                       "prompts": summary_rows}, f, indent=2)
        with open(sum_md, "w", encoding="utf-8") as mf:
            mf.write(f"# GRPO Simulation Batch Summary\n\n")
            mf.write(f"- **Judge:** `{args.judge_mode}:{args.judge_model}` ({judge_dt:.2f}s total, concurrency {args.judge_concurrency})\n")
            mf.write(f"- **Prompts:** {len(summary_rows)} | **DAPO nonzero:** "
                     f"{sum(1 for r in summary_rows if r['dr_grpo']['dapo_nonzero_variance'])}/{len(summary_rows)}\n\n")
            mf.write("| Prompt ID | Pass | Mean Reward | Std | DAPO | Trace File | Prompt |\n")
            mf.write("|---|---:|---:|---:|:---:|---|---|\n")
            for row in summary_rows:
                g = row["dr_grpo"]
                p_short = row["prompt"].replace("|", "/").replace("\n", " ")[:70]
                mf.write(f"| `{row['id']}` | {g['pass_count']}/{g['n']} | {g['mean_reward']:.4f} | "
                         f"{g['std_reward']:.4f} | {'YES' if g['dapo_nonzero_variance'] else 'no'} | "
                         f"[{row['file']}]({row['file']}) | {p_short} |\n")
        print(f"\n[sim] batch summary: {sum_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
