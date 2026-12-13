"""RLVR capability probe for a substrate checkpoint using fast bf16 generate_batch.

Evaluates pass@1, pass@N, <|/think|> closure rate, <|end|> termination rate,
length distributions (correct vs incorrect), DAPO non-zero-variance group rate,
and multi-turn tool execution across verifiable math, tool-use, Game of Life,
Make-24, and Python coding prompts.

    python scripts/probe_rlvr.py --config configs/700m-post-b.yaml ^
        --ckpt ckpts/sub700m-post-b-0/sub700m-post-b-0_step00108000.pt
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import operator
import os
import re
import statistics
import time
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import torch

import _bootstrap  # noqa: F401
from chat import ChatSession
from generate import load_run


# ---- Safe math / tool / puzzle verifiers

_AST_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_AST_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_frac(node: ast.AST, used: Optional[List[int]] = None) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_frac(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, int):
            if used is not None:
                used.append(int(node.value))
            return Fraction(int(node.value))
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _AST_UNARY:
        return _AST_UNARY[type(node.op)](_eval_frac(node.operand, used))
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPS:
        a = _eval_frac(node.left, used)
        b = _eval_frac(node.right, used)
        if isinstance(node.op, ast.Pow) and (abs(b) > 10 or b.denominator != 1):
            raise ValueError("exponent too large")
        return _AST_OPS[type(node.op)](a, b)
    raise ValueError(f"unsupported AST node {type(node).__name__}")


def safe_calc(expr: str) -> str:
    try:
        expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
        val = _eval_frac(ast.parse(expr.strip(), mode="eval"))
        if val.denominator == 1:
            return json.dumps({"expression": expr, "result": int(val.numerator)})
        return json.dumps({"expression": expr, "result": float(val)})
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_mock_tool(name: str, args: Dict[str, Any]) -> str:
    if name == "calculator":
        return safe_calc(str(args.get("expression", "")))
    if name == "get_weather":
        city = str(args.get("city", "unknown"))
        units = str(args.get("units", "metric")).lower()
        temp_c = {"paris": 16, "tokyo": 18, "london": 12}.get(city.lower(), 20)
        if units == "imperial":
            return json.dumps({"city": city, "temperature": round(temp_c * 9 / 5 + 32),
                               "unit": "F", "conditions": "partly cloudy"})
        return json.dumps({"city": city, "temperature": temp_c,
                           "unit": "C", "conditions": "partly cloudy"})
    if name == "search":
        q = str(args.get("query", ""))
        return json.dumps({"query": q, "results": [
            {"title": f"Info about {q}", "snippet": f"No live data; query was {q!r}."}
        ]})
    return json.dumps({"error": f"unknown tool {name!r}"})


def extract_answer_text(full_text: str, think_close_str: str = "</think>") -> str:
    # ChatSession.show isn't used here; we decode raw ids around special token ids
    if think_close_str in full_text:
        return full_text.split(think_close_str)[-1].strip()
    return ""


def _last_number(text: str) -> Optional[Fraction]:
    # Check \boxed{...} first
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = boxed[-1].replace(",", "").strip()
        try:
            return Fraction(cand)
        except Exception:
            pass
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return Fraction(nums[-1].replace(",", ""))
    except Exception:
        return None


def verify_number(expected: int | float | Fraction):
    exp = Fraction(expected)

    def _fn(ans: str, _calls: list) -> Tuple[bool, str]:
        if not ans:
            return False, "unclosed_or_empty"
        got = _last_number(ans)
        if got is None:
            return False, "no_number"
        return (got == exp), f"got={got}"
    return _fn


def verify_contains_any(needles: List[str], require_tool: Optional[str] = None):
    def _fn(ans: str, calls: list) -> Tuple[bool, str]:
        if not ans:
            return False, "unclosed_or_empty"
        called_names = [c.get("name") for c in calls]
        if require_tool and require_tool not in called_names:
            return False, f"missed_tool:{called_names}"
        ok = any(n.lower() in ans.lower() for n in needles)
        return ok, f"calls={called_names}"
    return _fn


def gol_step(grid: List[List[int]]) -> List[List[int]]:
    R, C = len(grid), len(grid[0])
    out = [[0] * C for _ in range(R)]
    for r in range(R):
        for c in range(C):
            nbrs = sum(
                grid[rr][cc]
                for rr in range(max(0, r - 1), min(R, r + 2))
                for cc in range(max(0, c - 1), min(C, c + 2))
                if (rr, cc) != (r, c)
            )
            if grid[r][c] == 1:
                out[r][c] = 1 if nbrs in (2, 3) else 0
            else:
                out[r][c] = 1 if nbrs == 3 else 0
    return out


def verify_gol(expected_grid: List[List[int]]):
    R, C = len(expected_grid), len(expected_grid[0])

    def _fn(ans: str, _calls: list) -> Tuple[bool, str]:
        if not ans:
            return False, "unclosed_or_empty"
        # Look for lines of 0/1 or ./# of exact width C
        rows = []
        for line in ans.splitlines():
            clean = re.sub(r"[\s|`]", "", line)
            if len(clean) == C and set(clean) <= {"0", "1"}:
                rows.append([int(ch) for ch in clean])
            elif len(clean) == C and set(clean) <= {".", "#"}:
                rows.append([1 if ch == "#" else 0 for ch in clean])
        if len(rows) < R:
            return False, f"found_{len(rows)}_rows"
        got = rows[-R:]
        return (got == expected_grid), ("exact" if got == expected_grid else "wrong_grid")
    return _fn


def verify_make24(nums: List[int]):
    target_sorted = sorted(nums)

    def _fn(ans: str, _calls: list) -> Tuple[bool, str]:
        if not ans:
            return False, "unclosed_or_empty"
        # Try code blocks, boxed, equals expressions, or standalone arithmetic lines
        cands = []
        cands += re.findall(r"\\boxed\{([^{}]+)\}", ans)
        cands += re.findall(r"([0-9+\-*/()\s.]+)=\s*24", ans)
        cands += [ln.strip() for ln in ans.splitlines() if re.search(r"[+\-*/]", ln)]
        for raw in reversed(cands):
            expr = raw.split("=")[0].strip().strip("`$.")
            expr = expr.replace("×", "*").replace("÷", "/")
            if not expr or any(ch not in "0123456789+-*/() " for ch in expr):
                continue
            try:
                used: List[int] = []
                val = _eval_frac(ast.parse(expr, mode="eval"), used)
                if sorted(used) == target_sorted and val == 24:
                    return True, f"expr={expr}"
            except Exception:
                continue
        return False, "no_valid_24_expr"
    return _fn


def verify_python(fn_name: str, tests: List[Tuple[tuple, Any]]):
    def _fn(ans: str, _calls: list) -> Tuple[bool, str]:
        if not ans:
            return False, "unclosed_or_empty"
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", ans, flags=re.S)
        code = blocks[-1] if blocks else ans
        ns: Dict[str, Any] = {}
        try:
            exec(compile(code, "<probe>", "exec"), {"__builtins__": {
                "len": len, "range": range, "enumerate": enumerate, "zip": zip,
                "min": min, "max": max, "sum": sum, "abs": abs, "int": int,
                "str": str, "list": list, "dict": dict, "set": set, "tuple": tuple,
                "bool": bool, "sorted": sorted, "reversed": reversed, "any": any, "all": all,
                "isinstance": isinstance,
            }}, ns)
            fn = ns.get(fn_name)
            if not callable(fn):
                return False, f"missing_{fn_name}"
            for args, exp in tests:
                if fn(*args) != exp:
                    return False, "failed_test"
            return True, "all_tests_pass"
        except Exception as e:
            return False, f"err:{type(e).__name__}"
    return _fn


def build_tasks() -> List[Dict[str, Any]]:
    g4 = [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    g5 = [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    g5_2 = gol_step(gol_step(g5))

    return [
        # Math (no tools)
        {"id": "math_easy_mul", "cat": "math", "tier": "easy", "tools": False,
         "prompt": "What is 17 * 24? Give the final integer.",
         "verify": verify_number(17 * 24)},
        {"id": "math_easy_mul2", "cat": "math", "tier": "easy", "tools": False,
         "prompt": "What is 43 * 68? Give the final integer.",
         "verify": verify_number(43 * 68)},
        {"id": "math_med_word", "cat": "math", "tier": "medium", "tools": False,
         "prompt": "A train travels at 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance in km?",
         "verify": verify_number(270)},
        {"id": "math_med_alg", "cat": "math", "tier": "medium", "tools": False,
         "prompt": "Solve for x: 5x - 13 = 2x + 20.",
         "verify": verify_number(11)},
        {"id": "math_hard_mul", "cat": "math", "tier": "hard", "tools": False,
         "prompt": "What is 347 * 582? Give the exact integer.",
         "verify": verify_number(347 * 582)},
        {"id": "math_hard_comb", "cat": "math", "tier": "hard", "tools": False,
         "prompt": "How many distinct 5-letter arrangements can be formed using all the letters of the word LEVEL?",
         "verify": verify_number(30)},
        # Tool-use RLVR
        {"id": "tool_calc_1", "cat": "tool", "tier": "medium", "tools": True,
         "prompt": "What is 4821 * 377?",
         "verify": verify_number(4821 * 377)},
        {"id": "tool_calc_2", "cat": "tool", "tier": "medium", "tools": True,
         "prompt": "Compute (913 * 482) - 17599.",
         "verify": verify_number(913 * 482 - 17599)},
        {"id": "tool_weather_paris", "cat": "tool", "tier": "easy", "tools": True,
         "prompt": "What is the current temperature in Paris in Fahrenheit?",
         "verify": verify_contains_any(["61"], require_tool="get_weather")},
        {"id": "tool_weather_tokyo", "cat": "tool", "tier": "easy", "tools": True,
         "prompt": "What is the weather in Tokyo right now?",
         "verify": verify_contains_any(["18", "64", "partly cloudy"], require_tool="get_weather")},
        # Conway's Game of Life
        {"id": "gol_4x4_1step", "cat": "puzzle", "tier": "easy", "tools": False,
         "prompt": ("Simulate 1 step of Conway's Game of Life (cells outside the 4x4 grid are dead).\n"
                    "Initial grid (1=alive, 0=dead):\n"
                    "0100\n0100\n0100\n0000\n"
                    "Output only the resulting 4x4 grid as 4 lines of 4 digits (0 or 1) at the end."),
         "verify": verify_gol(gol_step(g4))},
        {"id": "gol_5x5_2step", "cat": "puzzle", "tier": "hard", "tools": False,
         "prompt": ("Simulate 2 steps of Conway's Game of Life (cells outside the 5x5 grid are dead).\n"
                    "Initial grid (1=alive, 0=dead):\n"
                    "01000\n00100\n11100\n00000\n00000\n"
                    "Output the resulting 5x5 grid after 2 steps as 5 lines of 5 digits (0 or 1) at the end."),
         "verify": verify_gol(g5_2)},
        # Countdown / Make-24
        {"id": "make24_easy", "cat": "puzzle", "tier": "easy", "tools": False,
         "prompt": "Using the numbers 2, 3, 4, 6 each exactly once and +, -, *, / (and parentheses), write an arithmetic expression equal to 24.",
         "verify": verify_make24([2, 3, 4, 6])},
        {"id": "make24_hard", "cat": "puzzle", "tier": "hard", "tools": False,
         "prompt": "Using the numbers 3, 3, 8, 8 each exactly once and +, -, *, / (and parentheses), write an arithmetic expression equal to 24.",
         "verify": verify_make24([3, 3, 8, 8])},
        # Python coding
        {"id": "code_palindrome", "cat": "code", "tier": "easy", "tools": False,
         "prompt": "Write a Python function `is_palindrome(s: str) -> bool` that returns True if s is a palindrome ignoring spaces and case, and False otherwise.",
         "verify": verify_python("is_palindrome", [
             (("Race car",), True), (("hello",), False), (("A man a plan a canal Panama",), True),
             (("",), True), (("ab",), False), (("Was it a car or a cat I saw",), True),
         ])},
        {"id": "code_rle", "cat": "code", "tier": "medium", "tools": False,
         "prompt": "Write a Python function `rle_encode(s: str) -> str` that run-length encodes a string (e.g. 'aaabbc' -> 'a3b2c1', '' -> '').",
         "verify": verify_python("rle_encode", [
             (("aaabbc",), "a3b2c1"), (("",), ""), (("a",), "a1"), (("abbbcc",), "a1b3c2"),
         ])},
    ]


def split_rollout(tok, gen_ids: List[int], sess: ChatSession) -> Tuple[str, bool, int, List[dict]]:
    """Parse think length, closed_think, final answer text, and tool calls from generated ids."""
    to, tc = sess.think_open_id, sess.think_close_id
    co, cc = sess.call_open_id, sess.call_close_id
    closed_think = tc in gen_ids
    if to in gen_ids and closed_think:
        think_len = gen_ids.index(tc) - gen_ids.index(to) - 1
    elif to in gen_ids:
        think_len = len(gen_ids) - gen_ids.index(to) - 1
    else:
        think_len = 0

    calls = []
    idx = 0
    while True:
        try:
            s = gen_ids.index(co, idx)
            e = gen_ids.index(cc, s + 1)
            raw = tok.decode(gen_ids[s + 1:e]).strip()
            try:
                calls.append(json.loads(raw))
            except Exception:
                calls.append({"raw": raw})
            idx = e + 1
        except ValueError:
            break

    # Answer text is everything after the last </think> (excluding special tokens)
    if closed_think:
        last_tc = len(gen_ids) - 1 - gen_ids[::-1].index(tc)
        tail = [t for t in gen_ids[last_tc + 1:]
                if t not in {sess.end_id, co, cc, to, tc, *sess.extra_specials}]
        # Also remove tool_call body from final answer text if present
        ans_ids = []
        in_c = False
        for t in gen_ids[last_tc + 1:]:
            if t == co:
                in_c = True
            elif t == cc:
                in_c = False
            elif not in_c and t not in {sess.end_id, to, tc, *sess.extra_specials}:
                ans_ids.append(t)
        ans_text = tok.decode(ans_ids).strip()
    else:
        ans_text = ""
    return ans_text, closed_think, think_len, calls


def run_task_rollouts(model, tok, cfg, tools, task: Dict[str, Any],
                      n: int, max_new: int, temp: float, top_k: int, top_p: float):
    sess = ChatSession(tok, cfg.model.seq_len, tools=tools if task["tools"] else None)
    prompt_ids, _ = sess.prompt(task["prompt"], max_new)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=next(model.parameters()).device)

    t0 = time.perf_counter()
    res1 = model.generate_batch(
        x, max_new_tokens=max_new, num_return_sequences=n,
        temperature=temp, top_k=top_k, top_p=top_p, eos_id=sess.end_id,
    )
    if x.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    total_tok = sum(res1["lengths"])

    rollouts = []
    for i in range(n):
        g1 = res1["sequences"][i]
        ended1 = res1["eos_reached"][i]
        ans1, cthink1, tlen1, calls1 = split_rollout(tok, g1, sess)
        all_calls = list(calls1)
        total_gen = len(g1)
        final_ans = ans1
        final_closed = cthink1
        final_ended = ended1
        final_think = tlen1

        # Multi-turn tool continuation when Turn 1 emitted valid tool call(s)
        valid_calls = [c for c in calls1 if isinstance(c, dict) and "name" in c]
        trace_parts = [sess.show(g1, hide_think=False).replace("\033[2m", "").replace("\033[0m", "")]
        if task["tools"] and valid_calls and len(prompt_ids) + len(g1) + 64 < cfg.model.seq_len:
            turn_sess = ChatSession(tok, cfg.model.seq_len, tools=tools)
            turn_sess.prompt(task["prompt"], max_new)
            turn_sess.commit(g1)
            tool_outputs = [run_mock_tool(c["name"], c.get("arguments", {}) or {}) for c in valid_calls]
            rem = max(128, min(512, max_new, cfg.model.seq_len - len(prompt_ids) - len(g1) - 128))
            ids2, overflow = turn_sess.tool_prompt(tool_outputs, rem)
            if not overflow:
                for to_out in tool_outputs:
                    trace_parts.append(f"[tool] {to_out}")
                t1 = time.perf_counter()
                x2 = torch.tensor([ids2], dtype=torch.long, device=x.device)
                out2 = model.generate(
                    x2, max_new_tokens=rem, temperature=temp, top_k=top_k, top_p=top_p,
                    eos_id=turn_sess.end_id,
                )
                if x.device.type == "cuda":
                    torch.cuda.synchronize()
                dt += time.perf_counter() - t1
                g2 = torch.cat(out2).view(-1).tolist() if out2 else []
                total_tok += len(g2)
                total_gen += len(g2)
                ans2, cthink2, tlen2, calls2 = split_rollout(tok, g2, turn_sess)
                all_calls.extend(calls2)
                final_ans = ans2
                final_closed = cthink2
                final_ended = bool(g2 and g2[-1] == turn_sess.end_id)
                final_think += tlen2
                trace_parts.append(
                    turn_sess.show(g2, hide_think=False).replace("\033[2m", "").replace("\033[0m", "")
                )

        ok, note = task["verify"](final_ans, all_calls)
        rollouts.append({
            "idx": i,
            "correct": bool(ok),
            "note": note,
            "gen_tokens": total_gen,
            "think_tokens": final_think,
            "closed_think": final_closed,
            "ended": final_ended,
            "tool_calls": [c.get("name", "raw") for c in all_calls],
            "answer_preview": final_ans[:180],
            "trace": "\n\n".join(p for p in trace_parts if p),
        })

    return rollouts, total_tok, dt


def main() -> int:
    ap = argparse.ArgumentParser(description="RLVR capability probe")
    ap.add_argument("--config", default="configs/700m-post-b.yaml")
    ap.add_argument("--ckpt", default="ckpts/sub700m-post-b-0/sub700m-post-b-0_step00108000.pt")
    ap.add_argument("--tools", default="scripts/chat_tools_example.json")
    ap.add_argument("--n", type=int, default=16, help="rollouts per prompt")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)
        torch.cuda.manual_seed_all(args.seed)

    cfg, tok, model, info = load_run(args)
    with open(args.tools, "r", encoding="utf-8") as f:
        tools = json.load(f)
    tasks = build_tasks()
    print(f"[rlvr] {info['path']} (step {info['step']}, {info['device']}/{info['dtype']}) | "
          f"{len(tasks)} tasks x {args.n} rollouts, max_new={args.max_new}, temp={args.temperature}")

    out_path = args.out or os.path.join(
        "bench", f"rlvr_{os.path.splitext(os.path.basename(args.ckpt))[0]}.json"
    )
    md_path = os.path.splitext(out_path)[0] + ".md"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    def _write_reports(done_all: bool = False):
        n_usable = sum(1 for r in all_results if r["dapo_usable"])
        n_tasks = max(1, len(all_results))
        overall_pass = sum(r["n_ok"] for r in all_results) / (n_tasks * args.n)
        overall_closed = sum(r["closed_think_rate"] for r in all_results) / n_tasks
        overall_end = sum(r["ended_rate"] for r in all_results) / n_tasks
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": _dt.datetime.now().isoformat(),
                "ckpt": os.path.abspath(args.ckpt),
                "step": info["step"],
                "n": args.n,
                "max_new": args.max_new,
                "temperature": args.temperature,
                "complete": done_all,
                "summary": {
                    "pass_at_1": overall_pass,
                    "closed_think_rate": overall_closed,
                    "ended_rate": overall_end,
                    "dapo_usable_groups": n_usable,
                    "total_groups": len(all_results),
                    "total_tokens": tot_tokens,
                    "seconds": round(tot_secs, 1),
                },
                "tasks": all_results,
            }, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as mf:
            mf.write(f"# RLVR Capability Probe — step {info['step']}\n\n")
            mf.write(f"- **Checkpoint:** `{info['path']}`\n")
            mf.write(f"- **Config:** N={args.n} rollouts/task, max_new={args.max_new}, "
                     f"temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}\n")
            mf.write(f"- **Summary:** pass@1 `{100*overall_pass:.1f}%`, closed_think `{100*overall_closed:.1f}%`, "
                     f"ended `{100*overall_end:.1f}%`, DAPO usable groups `{n_usable}/{len(all_results)}`, "
                     f"{tot_tokens:,} tok in {tot_secs:.1f}s ({tot_tokens/max(tot_secs, 1e-6):.1f} tok/s)\n\n")
            mf.write("## Summary Table\n\n")
            mf.write("| Task | Category | Tier | Pass | Closed | Ended | Med Len | Med Ok Len | DAPO | tok/s |\n")
            mf.write("|---|---|---|---:|---:|---:|---:|---:|:---:|---:|\n")
            for r in all_results:
                mf.write(f"| `{r['id']}` | {r['cat']} | {r['tier']} | "
                         f"{r['n_ok']}/{r['n']} ({100*r['pass_rate']:.0f}%) | "
                         f"{100*r['closed_think_rate']:.0f}% | {100*r['ended_rate']:.0f}% | "
                         f"{r['med_len']} | {r['med_len_ok'] if r['med_len_ok'] is not None else '-'} | "
                         f"{'YES' if r['dapo_usable'] else 'no'} | {r['tok_s']:.1f} |\n")
            mf.write("\n## Full Traces by Task\n\n")
            for r in all_results:
                mf.write(f"### `{r['id']}` ({r['cat']}/{r['tier']}) — {r['n_ok']}/{r['n']} passed\n\n")
                mf.write(f"```text\n{r['prompt']}\n```\n\n")
                for ro in r["rollouts"]:
                    verdict = "PASS" if ro["correct"] else "FAIL"
                    mf.write(f"#### Rollout #{ro['idx']} [{verdict}] "
                             f"(len={ro['gen_tokens']}, think={ro['think_tokens']}, "
                             f"closed={ro['closed_think']}, end={ro['ended']}, "
                             f"calls={ro['tool_calls']}, note={ro['note']})\n\n")
                    mf.write("```text\n" + ro["trace"].rstrip() + "\n```\n\n")

    all_results = []
    tot_tokens, tot_secs = 0, 0.0
    for t in tasks:
        rolls, ntok, dt = run_task_rollouts(
            model, tok, cfg, tools, t, args.n, args.max_new,
            args.temperature, args.top_k, args.top_p,
        )
        tot_tokens += ntok
        tot_secs += dt
        n_ok = sum(1 for r in rolls if r["correct"])
        n_closed = sum(1 for r in rolls if r["closed_think"])
        n_ended = sum(1 for r in rolls if r["ended"])
        lens = [r["gen_tokens"] for r in rolls]
        ok_lens = [r["gen_tokens"] for r in rolls if r["correct"]]
        bad_lens = [r["gen_tokens"] for r in rolls if not r["correct"]]
        dapo_usable = 0 < n_ok < args.n
        rec = {
            "id": t["id"],
            "cat": t["cat"],
            "tier": t["tier"],
            "prompt": t["prompt"],
            "pass_rate": n_ok / args.n,
            "n_ok": n_ok,
            "n": args.n,
            "dapo_usable": dapo_usable,
            "closed_think_rate": n_closed / args.n,
            "ended_rate": n_ended / args.n,
            "med_len": int(statistics.median(lens)),
            "max_len": max(lens),
            "med_len_ok": int(statistics.median(ok_lens)) if ok_lens else None,
            "med_len_bad": int(statistics.median(bad_lens)) if bad_lens else None,
            "tok_s": round(ntok / dt, 1) if dt > 0 else 0.0,
            "rollouts": rolls,
        }
        all_results.append(rec)
        _write_reports(done_all=False)
        print(f"  {t['id']:18s} ({t['cat']:6s}/{t['tier']:6s}) | "
              f"pass={n_ok:2d}/{args.n} ({100*n_ok/args.n:4.0f}%) | "
              f"closed={n_closed:2d} end={n_ended:2d} | "
              f"med_len={rec['med_len']:4d} (ok={str(rec['med_len_ok']):>4s}) | "
              f"dapo={'YES' if dapo_usable else 'no ':3s} | {rec['tok_s']:6.1f} tok/s",
              flush=True)

    _write_reports(done_all=True)
    n_usable = sum(1 for r in all_results if r["dapo_usable"])
    overall_pass = sum(r["n_ok"] for r in all_results) / (len(all_results) * args.n)
    overall_closed = sum(r["closed_think_rate"] for r in all_results) / len(all_results)
    overall_end = sum(r["ended_rate"] for r in all_results) / len(all_results)
    print(f"\n[rlvr] summary: pass@1={100*overall_pass:.1f}% | closed_think={100*overall_closed:.1f}% | "
          f"ended={100*overall_end:.1f}% | DAPO usable groups={n_usable}/{len(all_results)} | "
          f"{tot_tokens:,} tok in {tot_secs:.1f}s ({tot_tokens/tot_secs:.1f} tok/s)")
    print(f"[rlvr] wrote {out_path}\n[rlvr] wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
