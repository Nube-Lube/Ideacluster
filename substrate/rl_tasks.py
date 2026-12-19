"""Verifiable non-agentic RLVR task pool, tool sandbox, and decontaminated loaders.

Covers four task families:
  - math   : tool-free diverse arithmetic, fractions, algebra, powers, remainders, GCD/LCM
  - word   : calculator-enabled word problems (exact Decimal templates + decontaminated GSM8K train)
  - tool   : multi-turn calculator, weather, and search tasks requiring exact tool use + faithful copying
  - format : decontaminated nemotron-rl-if-formatting regex / inline_prose checks (warmup)

Held-out indices of GSM8K train and nemotron-rl-if-formatting are reserved for RL eval
so training never samples eval rows, and all sources are screened against
data/sft/decontam/ngrams.pkl (plus optional tau-bench domain keyword exclusion).
"""
from __future__ import annotations

import ast
import glob
import json
import math
import operator
import os
import pickle
import random
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Tuple

from substrate.chat_format import (
    CALL_CLOSE, CALL_OPEN, END, ROLE_TOKENS, SPECIALS,
    THINK_CLOSE, THINK_OPEN, tools_text,
)

# ---- Safe expression evaluation & answer extraction ------------------------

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


def eval_frac(node: ast.AST, used: Optional[List[int]] = None) -> Fraction:
    """Evaluate a restricted arithmetic AST cleanly using exact Fractions."""
    if isinstance(node, ast.Expression):
        return eval_frac(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, int):
            if used is not None:
                used.append(int(node.value))
            return Fraction(int(node.value))
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _AST_UNARY:
        return _AST_UNARY[type(node.op)](eval_frac(node.operand, used))
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPS:
        a = eval_frac(node.left, used)
        b = eval_frac(node.right, used)
        if isinstance(node.op, ast.Pow) and (abs(b) > 12 or b.denominator != 1):
            raise ValueError("exponent too large")
        return _AST_OPS[type(node.op)](a, b)
    raise ValueError(f"unsupported AST node {type(node).__name__}")


def safe_calc(expr: str) -> str:
    """Safe AST calculator tool returning JSON string result."""
    try:
        clean = expr.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "").strip()
        val = eval_frac(ast.parse(clean, mode="eval"))
        if val.denominator == 1:
            return json.dumps({"expression": expr, "result": int(val.numerator)})
        return json.dumps({"expression": expr, "result": round(float(val), 8)})
    except Exception as e:
        return json.dumps({"error": str(e)})


def money_round(val: Decimal) -> str:
    """Round currency cleanly with ROUND_HALF_UP to two decimal places."""
    return f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


def extract_last_number(text: str) -> Optional[Fraction]:
    """Extract the final number or simple fraction (preferring \\boxed{...})."""
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = boxed[-1].replace(",", "").replace("$", "").strip()
        try:
            return Fraction(cand)
        except Exception:
            pass
    # Match signed integer, fraction a/b, or decimal (without swallowing trailing punctuation)
    nums = re.findall(r"-?\d[\d,]*(?:/\d+|\.\d+)?", text)
    if not nums:
        return None
    try:
        return Fraction(nums[-1].replace(",", ""))
    except Exception:
        return None


def contains_standalone_number(text: str, target: int | Fraction) -> bool:
    """True if target appears as an exact standalone numeric token (not a substring like 17 for 7)."""
    exp = Fraction(target)
    for tok in re.findall(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(?![\w.])", text):
        try:
            if Fraction(tok.replace(",", "")) == exp:
                return True
        except Exception:
            continue
    return False


def split_rollout(tok, gen_ids: List[int], vocab: Optional[Dict[str, int]] = None) -> Tuple[str, bool, int, List[dict]]:
    """Parse post-<|/think|> answer text, think closure, think tokens, and tool calls."""
    v = vocab if vocab is not None else tok.tok.get_vocab()
    to, tc = v[THINK_OPEN], v[THINK_CLOSE]
    co, cc = v[CALL_OPEN], v[CALL_CLOSE]
    end_id = v[END]
    extras = {v[s] for s in SPECIALS if s in v and s not in {END, THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE}}

    closed_think = tc in gen_ids
    if to in gen_ids and closed_think:
        think_len = max(0, gen_ids.index(tc) - gen_ids.index(to) - 1)
    elif to in gen_ids:
        think_len = max(0, len(gen_ids) - gen_ids.index(to) - 1)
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

    if closed_think:
        last_tc = len(gen_ids) - 1 - gen_ids[::-1].index(tc)
        ans_ids = []
        in_c = False
        for t in gen_ids[last_tc + 1:]:
            if t == co:
                in_c = True
            elif t == cc:
                in_c = False
            elif not in_c and t not in {end_id, to, tc, *extras}:
                ans_ids.append(t)
        ans_text = tok.decode(ans_ids).strip()
    else:
        ans_text = ""
    return ans_text, closed_think, think_len, calls


# ---- Verifier builders -----------------------------------------------------

def verify_number(expected: int | float | str | Fraction,
                  tol: Fraction = Fraction(0),
                  require_tool: Optional[str] = None) -> Callable[[str, List[dict], bool], Tuple[bool, str]]:
    """Verify closed thinking and final numeric answer (with optional required tool)."""
    exp = Fraction(str(expected).replace(",", ""))

    def _fn(ans: str, calls: List[dict], closed_think: bool) -> Tuple[bool, str]:
        if not closed_think or not ans:
            return False, "unclosed_or_empty"
        if require_tool:
            names = [c.get("name") for c in calls if isinstance(c, dict)]
            if require_tool not in names:
                return False, f"missed_tool:{names}"
        got = extract_last_number(ans)
        if got is None:
            return False, "no_number"
        ok = (abs(got - exp) <= tol)
        return ok, f"got={got} exp={exp}"

    return _fn


def verify_standalone_tool_number(expected: int,
                                  require_tool: str,
                                  arg_check: Optional[Dict[str, str]] = None
                                  ) -> Callable[[str, List[dict], bool], Tuple[bool, str]]:
    """Verify tool name/arguments and standalone expected number after <|/think|>."""
    def _fn(ans: str, calls: List[dict], closed_think: bool) -> Tuple[bool, str]:
        if not closed_think or not ans:
            return False, "unclosed_or_empty"
        matching = [c for c in calls if isinstance(c, dict) and c.get("name") == require_tool]
        if not matching:
            return False, f"missed_tool:{[c.get('name') for c in calls if isinstance(c, dict)]}"
        if arg_check:
            arg_ok = False
            for c in matching:
                args = c.get("arguments") or {}
                if all(str(args.get(k, "")).strip().lower() == str(v).strip().lower()
                       for k, v in arg_check.items()):
                    arg_ok = True
                    break
            if not arg_ok:
                return False, f"bad_args:{matching[-1].get('arguments')}"
        ok = contains_standalone_number(ans, expected)
        return ok, ("ok" if ok else f"missing_{expected}")

    return _fn


def verify_format(verifier_spec: Dict[str, Any]) -> Callable[[str, List[dict], bool], Tuple[bool, str]]:
    """Verify nemotron-rl-if-formatting regex / inline_prose check after <|/think|>."""
    patterns = list(verifier_spec.get("verify_regex") or [])
    min_matches = int(verifier_spec.get("verify_min_matches", 1))
    compiled = [re.compile(p, flags=re.MULTILINE) for p in patterns]

    def _fn(ans: str, _calls: List[dict], closed_think: bool) -> Tuple[bool, str]:
        if not closed_think or not ans or len(ans.strip()) < 16:
            return False, "unclosed_or_short"
        hits = 0
        for rx in compiled:
            hits += len(rx.findall(ans))
        ok = hits >= min_matches
        return ok, f"hits={hits}/{min_matches}"

    return _fn


# ---- Decontamination filter (reuses data/sft/decontam/ngrams.pkl) ----------

_WORD_RE = re.compile(r"[a-z0-9]+")
_TAU_DOMAIN_RE = re.compile(
    r"\b(airline|flight|baggage|boarding pass|retail|refund|exchange item|telecom|mobile plan|roaming|data plan)\b",
    re.I,
)


def _dc_words(text: str) -> List[int]:
    import zlib
    return [zlib.crc32(w.encode()) for w in _WORD_RE.findall(text.lower())]


def load_decontam_index(ngrams_path: str = "data/sft/decontam/ngrams.pkl"):
    if not ngrams_path or not os.path.exists(ngrams_path):
        return None
    with open(ngrams_path, "rb") as fh:
        t = pickle.load(fh)
    return int(t["n"]), t["table"], t["short"]


def is_contaminated(dc, *texts: str) -> bool:
    if dc is None:
        return False
    n, tab, short = dc
    for text in texts:
        ws = _dc_words(text)
        for i in range(len(ws) - n + 1):
            if hash(tuple(ws[i:i + n])) in tab:
                return True
        for length, hs in short.items():
            for i in range(0, max(0, len(ws) - length + 1)):
                if hash(tuple(ws[i:i + length])) in hs:
                    return True
    return False


# ---- Prompt + Verifier Task Dataclass --------------------------------------

@dataclass
class RLTask:
    task_id: str
    family: str            # "math" | "word" | "tool" | "format"
    prompt: str
    tools: Optional[List[dict]]
    verify: Callable[[str, List[dict], bool], Tuple[bool, str]]
    tool_env: Optional[Callable[[str, Dict[str, Any]], str]] = None
    system: Optional[str] = None


# ---- Synthetic generators --------------------------------------------------

def _m_order(rng: random.Random) -> RLTask:
    a, b, c, d, e = (rng.randint(2, 14) for _ in range(5))
    return RLTask("m_order", "math", f"Compute {a * e} - {b} × {c} + {d * e} ÷ {e}.",
                  None, verify_number(a * e - b * c + d))


def _m_fraction(rng: random.Random) -> RLTask:
    a, b, c, d = rng.randint(1, 6), rng.randint(2, 11), rng.randint(1, 6), rng.randint(2, 11)
    r = Fraction(a, b) + Fraction(c, d)
    return RLTask("m_fraction", "math",
                  f"What is {a}/{b} + {c}/{d}? Give the answer as a fraction in lowest terms.",
                  None, verify_number(r))


def _m_percent(rng: random.Random) -> RLTask:
    p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 60, 75])
    n = rng.choice([20, 40, 50, 60, 80, 120, 200, 300, 360])
    return RLTask("m_percent", "math", f"What is {p}% of {n}?",
                  None, verify_number(Fraction(p * n, 100)))


def _m_linear(rng: random.Random) -> RLTask:
    x, a, c = rng.randint(-12, 14), rng.randint(3, 11), rng.randint(1, 2)
    b = rng.randint(-25, 25)
    d = a * x + b - c * x
    cx = "x" if c == 1 else f"{c}x"
    return RLTask("m_linear", "math",
                  f"Solve for x: {a}x {'+' if b >= 0 else '-'} {abs(b)} = {cx} {'+' if d >= 0 else '-'} {abs(d)}.",
                  None, verify_number(x))


def _m_remainder(rng: random.Random) -> RLTask:
    n, k = rng.randint(30, 220), rng.randint(3, 15)
    return RLTask("m_remainder", "math",
                  f"What is the remainder when {n} is divided by {k}?",
                  None, verify_number(n % k))


def _m_units(rng: random.Random) -> RLTask:
    h = rng.choice([1.5, 2.25, 2.5, 3.25, 3.75, 4.5, 4.75])
    return RLTask("m_units", "math", f"How many minutes are in {h} hours?",
                  None, verify_number(int(h * 60)))


def _m_mean(rng: random.Random) -> RLTask:
    xs = [rng.randint(4, 35) for _ in range(4)]
    xs[-1] += (4 - sum(xs) % 4) % 4
    return RLTask("m_mean", "math",
                  f"What is the average of {', '.join(map(str, xs))}?",
                  None, verify_number(sum(xs) // 4))


def _m_power(rng: random.Random) -> RLTask:
    b, e = rng.choice([(2, rng.randint(5, 11)), (3, rng.randint(2, 6)), (rng.randint(11, 22), 2)])
    return RLTask("m_power", "math", f"What is {b}^{e}?",
                  None, verify_number(b ** e))


def _m_signed(rng: random.Random) -> RLTask:
    a, b, c = rng.randint(-30, -1), rng.randint(1, 40), rng.randint(1, 40)
    return RLTask("m_signed", "math", f"What is {a} + {b} - {c}?",
                  None, verify_number(a + b - c))


def _m_gcd(rng: random.Random) -> RLTask:
    g = rng.randint(2, 12)
    a, b = g * rng.randint(2, 9), g * rng.randint(2, 9)
    return RLTask("m_gcd", "math", f"What is the greatest common divisor of {a} and {b}?",
                  None, verify_number(math.gcd(a, b)))


MATH_GENS = [
    _m_order, _m_fraction, _m_percent, _m_linear, _m_remainder,
    _m_units, _m_mean, _m_power, _m_signed, _m_gcd,
]


def _default_calc_env(name: str, args: Dict[str, Any]) -> str:
    if name == "calculator":
        return safe_calc(str(args.get("expression", "")))
    return json.dumps({"error": f"tool {name!r} unavailable for this task"})


def _w_change(rng: random.Random, tools: List[dict]) -> RLTask:
    cents = rng.randint(125, 899)
    n = rng.randint(3, 14)
    bill = rng.choice([50, 100])
    if n * cents >= bill * 100:
        bill = 100 if n * cents < 10000 else 200
    price = Decimal(cents) / 100
    ans = money_round(Decimal(bill) - Decimal(n) * price)
    return RLTask(
        "w_change", "word",
        f"Notebooks cost ${price:.2f} each. Priya buys {n} notebooks and pays with a ${bill} bill. "
        "How much change does she get, in dollars?",
        tools, verify_number(ans, tol=Fraction(1, 200)), tool_env=_default_calc_env,
    )


def _w_inventory(rng: random.Random, tools: List[dict]) -> RLTask:
    boxes, per = rng.randint(120, 980), rng.randint(12, 48)
    shipped = rng.randint(boxes * per // 4, boxes * per // 2)
    return RLTask(
        "w_inventory", "word",
        f"A warehouse holds {boxes} boxes with {per} items in each box. "
        f"This week it ships {shipped:,} items. How many items are left?",
        tools, verify_number(boxes * per - shipped), tool_env=_default_calc_env,
    )


def _w_trip(rng: random.Random, tools: List[dict]) -> RLTask:
    s1, t1 = rng.randint(45, 95), rng.choice([1.5, 2, 2.5, 3])
    s2, t2 = rng.randint(40, 110), rng.choice([0.5, 1, 1.25, 2])
    total = Fraction(s1) * Fraction(str(t1)) + Fraction(s2) * Fraction(str(t2))
    return RLTask(
        "w_trip", "word",
        f"A bus drives at {s1} km/h for {t1} hours, then at {s2} km/h for {t2} hours. "
        "How many kilometres does it travel in total?",
        tools, verify_number(total), tool_env=_default_calc_env,
    )


def _w_discount(rng: random.Random, tools: List[dict]) -> RLTask:
    p, d, tax = rng.randint(40, 400), rng.choice([10, 15, 20, 25, 30]), rng.choice([5, 6, 8])
    ans = money_round(Decimal(p) * (Decimal(100 - d) / 100) * (Decimal(100 + tax) / 100))
    return RLTask(
        "w_discount", "word",
        f"A jacket is priced at ${p}. It is on sale for {d}% off, and then {tax}% sales tax is "
        "added to the sale price. What is the final cost, in dollars?",
        tools, verify_number(ans, tol=Fraction(1, 100)), tool_env=_default_calc_env,
    )


WORD_GENS = [_w_change, _w_inventory, _w_trip, _w_discount]

TRAIN_CITIES = ["Lisbon", "Nairobi", "Osaka", "Calgary", "Hanoi", "Montevideo", "Perth", "Zurich"]
TRAIN_PLACES = [
    ("the Varnholt Library", "Kessing"),
    ("the Orrin Street Bridge", "Lakemoor"),
    ("the Tessaly Observatory", "Brannock"),
    ("the Alderney Maritime Hall", "Portwell"),
    ("the Halcyon Botanical Dome", "Westmere"),
]
EVAL_CITIES = ["Reykjavik", "Mendoza", "Tbilisi", "Ghent"]
EVAL_PLACES = [
    ("the Kelso Civic Conservatory", "Dunedin"),
    ("the Marlow Stone Viaduct", "Brampton"),
]


def _t_calc(rng: random.Random, tools: List[dict]) -> RLTask:
    mode = rng.randrange(3)
    if mode == 0:
        a, b, c = rng.randint(1000, 9999), rng.randint(100, 999), rng.randint(10000, 99999)
        q = f"What is {a:,} × {b} − {c:,}?"
        ans = a * b - c
    elif mode == 1:
        a, b, c, d = rng.randint(120, 999), rng.randint(120, 999), rng.randint(100, 500), rng.randint(100, 500)
        q = f"Compute ({a:,} * {b:,}) + ({c:,} * {d:,})."
        ans = a * b + c * d
    else:
        a, b, c = rng.randint(250, 1500), rng.randint(250, 1500), rng.randint(17, 94)
        q = f"What is ({a:,} + {b:,}) × {c}?"
        ans = (a + b) * c
    return RLTask(
        "t_calc", "tool", q, tools,
        verify_number(ans, require_tool="calculator"),
        tool_env=_default_calc_env,
    )


def _t_weather(rng: random.Random, tools: List[dict], cities: List[str] = TRAIN_CITIES) -> RLTask:
    city = rng.choice(cities)
    units = rng.choice(["metric", "imperial"])
    temp = rng.randint(-5, 33) if units == "metric" else rng.randint(23, 92)
    cond = rng.choice(["light rain", "clear", "overcast", "snow showers", "fog"])
    hum = rng.randint(30, 95)
    unit_name = "Celsius" if units == "metric" else "Fahrenheit"

    def _env(name: str, args: Dict[str, Any]) -> str:
        if name == "get_weather":
            c = str(args.get("city", city))
            u = str(args.get("units", units)).lower()
            if c.strip().lower() == city.lower() and u == units:
                return json.dumps({"city": city, "temperature": temp, "unit": unit_name[0],
                                   "conditions": cond, "humidity": hum})
            # Return shifted value if caller requested wrong units/city so cheating fails
            return json.dumps({"city": c, "temperature": temp + (17 if u != units else 0),
                               "unit": "C" if u == "metric" else "F",
                               "conditions": cond, "humidity": hum})
        return _default_calc_env(name, args)

    return RLTask(
        "t_weather", "tool",
        f"What's the temperature in {city} right now, in {unit_name}?",
        tools,
        verify_standalone_tool_number(temp, "get_weather", {"city": city, "units": units}),
        tool_env=_env,
    )


def _t_search(rng: random.Random, tools: List[dict], places: List[Tuple[str, str]] = TRAIN_PLACES) -> RLTask:
    (place, town) = rng.choice(places)
    year = rng.randint(1871, 1994)

    def _env(name: str, args: Dict[str, Any]) -> str:
        if name == "search":
            return json.dumps({"results": [
                {"title": f"{place[4:]} - history", "url": "https://example.org/a",
                 "snippet": f"{place[4:]} in {town} opened to the public in {year} after six years of construction."},
                {"title": f"Visiting {town}", "url": "https://example.org/b",
                 "snippet": f"{town} is known for its harbour and old town."},
            ]})
        return _default_calc_env(name, args)

    return RLTask(
        "t_search", "tool",
        f"When did {place} in {town} open? Look it up.",
        tools,
        verify_standalone_tool_number(year, "search"),
        tool_env=_env,
    )


# ---- Task Pool (training + held-out eval separation) -----------------------

class NonAgenticTaskPool:
    """Decontaminated non-agentic RLVR task sampler with held-out validation split."""

    def __init__(
        self,
        tok,
        tools: List[dict],
        weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
        max_prompt_tokens: int = 16384,
        ngrams_path: str = "data/sft/decontam/ngrams.pkl",
        exclude_tau: bool = True,
        eval_holdout_per_source: int = 100,
    ):
        self.tok = tok
        self.tools = tools
        self.rng = random.Random(seed)
        self.weights = weights or {"math": 0.15, "word": 0.40, "tool": 0.40, "format": 0.05}
        self.max_prompt_tokens = int(max_prompt_tokens)
        dc = load_decontam_index(ngrams_path)

        # Load decontaminated GSM8K train (never test split)
        self.gsm_train: List[Tuple[int, str, str]] = []
        self.gsm_eval: List[Tuple[int, str, str]] = []
        gsm_files = glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet"
        ))
        if gsm_files:
            import pandas as pd
            df = pd.read_parquet(gsm_files[0])
            clean_gsm = []
            for i in range(len(df)):
                q = str(df.question[i])
                a = str(df.answer[i])
                if not is_contaminated(dc, q, a):
                    ans = a.split("####")[-1].strip()
                    clean_gsm.append((i, q, ans))
            if len(clean_gsm) > eval_holdout_per_source * 2:
                self.gsm_eval = clean_gsm[-eval_holdout_per_source:]
                self.gsm_train = clean_gsm[:-eval_holdout_per_source]
            else:
                self.gsm_train = clean_gsm

        # Load decontaminated nemotron-rl-if-formatting (optionally excluding tau-bench domains)
        self.fmt_train: List[Tuple[int, Optional[str], str, Dict[str, Any]]] = []
        self.fmt_eval: List[Tuple[int, Optional[str], str, Dict[str, Any]]] = []
        iff = "data/sft/raw/rl/nemotron-rl-if-formatting/ds2_freeform_train.jsonl"
        if os.path.exists(iff):
            clean_fmt = []
            with open(iff, encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    d = json.loads(line)
                    msgs = d["responses_create_params"]["input"]
                    full_txt = "\n".join(m.get("content") or "" for m in msgs if isinstance(m.get("content"), str))
                    if is_contaminated(dc, full_txt):
                        continue
                    if exclude_tau and _TAU_DOMAIN_RE.search(full_txt):
                        continue
                    # Fast char bound before tokenization check; exact check below
                    if len(full_txt) > self.max_prompt_tokens * 6:
                        continue
                    sys_m = next((m["content"] for m in msgs if m["role"] == "system"), None)
                    usr_m = msgs[-1]["content"]
                    if len(tok.encode(full_txt)) > self.max_prompt_tokens:
                        continue
                    clean_fmt.append((idx, sys_m, usr_m, d["verifier"]))
            if len(clean_fmt) > eval_holdout_per_source * 2:
                self.fmt_eval = clean_fmt[-eval_holdout_per_source:]
                self.fmt_train = clean_fmt[:-eval_holdout_per_source]
            else:
                self.fmt_train = clean_fmt

        self._active_families = [
            k for k, w in self.weights.items()
            if w > 0 and (k != "format" or len(self.fmt_train) > 0)
        ]
        if not self._active_families:
            raise ValueError("No active RLVR task families configured")
        self._cum_weights = []
        tot = sum(self.weights[k] for k in self._active_families)
        acc = 0.0
        for k in self._active_families:
            acc += self.weights[k] / tot
            self._cum_weights.append(acc)

    def _pick_family(self) -> str:
        r = self.rng.random()
        for fam, c in zip(self._active_families, self._cum_weights):
            if r <= c:
                return fam
        return self._active_families[-1]

    def sample_task(self) -> RLTask:
        fam = self._pick_family()
        if fam == "math":
            return self.rng.choice(MATH_GENS)(self.rng)
        if fam == "word":
            if self.gsm_train and self.rng.random() < 0.6:
                idx, q, ans = self.rng.choice(self.gsm_train)
                return RLTask(f"gsm8k_{idx}", "word", q, self.tools,
                              verify_number(ans), tool_env=_default_calc_env)
            return self.rng.choice(WORD_GENS)(self.rng, self.tools)
        if fam == "tool":
            r = self.rng.random()
            if r < 0.45:
                return _t_calc(self.rng, self.tools)
            if r < 0.725:
                return _t_weather(self.rng, self.tools, TRAIN_CITIES)
            return _t_search(self.rng, self.tools, TRAIN_PLACES)
        # format
        idx, sys_m, usr_m, ver = self.rng.choice(self.fmt_train)
        return RLTask(
            f"fmt_{ver.get('pattern_id', 'x')}_{idx}",
            "format", usr_m, None, verify_format(ver), system=sys_m,
        )

    def build_eval_suite(self, n_per_family: int = 8, seed: int = 99991) -> List[RLTask]:
        """Deterministic held-out RLVR tasks never sampled during training."""
        erng = random.Random(seed)
        suite: List[RLTask] = []
        for i in range(n_per_family):
            suite.append(MATH_GENS[i % len(MATH_GENS)](erng))
        for i in range(n_per_family):
            if self.gsm_eval and i % 2 == 0:
                idx, q, ans = self.gsm_eval[i % len(self.gsm_eval)]
                suite.append(RLTask(f"eval_gsm8k_{idx}", "word", q, self.tools,
                                    verify_number(ans), tool_env=_default_calc_env))
            else:
                suite.append(WORD_GENS[i % len(WORD_GENS)](erng, self.tools))
        for i in range(n_per_family):
            r = i % 3
            if r == 0:
                suite.append(_t_calc(erng, self.tools))
            elif r == 1:
                suite.append(_t_weather(erng, self.tools, EVAL_CITIES))
            else:
                suite.append(_t_search(erng, self.tools, EVAL_PLACES))
        if self.fmt_eval:
            for i in range(min(4, len(self.fmt_eval))):
                idx, sys_m, usr_m, ver = self.fmt_eval[i]
                suite.append(RLTask(
                    f"eval_fmt_{ver.get('pattern_id', 'x')}_{idx}",
                    "format", usr_m, None, verify_format(ver), system=sys_m,
                ))
        return suite
