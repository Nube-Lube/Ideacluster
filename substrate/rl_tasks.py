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
import hashlib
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
        clean = (
            str(expr)
            .replace("^", "**")
            .replace("×", "*")
            .replace("÷", "/")
            .replace("−", "-")
            .replace("–", "-")
            .replace("·", "*")
            .replace("⋅", "*")
            .replace(",", "")
            .strip()
        )
        if not clean:
            return json.dumps({"error": "empty expression"})
        if "%" in clean:
            # Never modulo: "15 % 80" meant as a percentage would silently return 15.
            return json.dumps({"error": "'%' is not supported; write percentages as division, "
                                        "e.g. 15% of 80 -> 15 / 100 * 80"})
        val = eval_frac(ast.parse(clean, mode="eval"))
        if val.denominator == 1:
            return json.dumps({"expression": expr, "result": int(val.numerator)})
        return json.dumps({"expression": expr, "result": round(float(val), 8)})
    except Exception as e:
        return json.dumps({"error": str(e)})


_VALID_GROUPED_NUM_RE = re.compile(r"^-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:/\d+|\.\d+)?$")


def _parse_strict_number(raw: str) -> Optional[Fraction]:
    """Parse plain digits or properly grouped Western thousands numbers; reject '79,966,40'."""
    s = raw.strip()
    if not _VALID_GROUPED_NUM_RE.match(s):
        return None
    try:
        return Fraction(s.replace(",", ""))
    except Exception:
        return None


def money_round(val: Decimal) -> str:
    """Round currency cleanly with ROUND_HALF_UP to two decimal places."""
    return f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


def extract_last_number(text: str) -> Optional[Fraction]:
    """Extract the final number or simple fraction (preferring \\boxed{...}).

    Accepts plain digits or properly grouped commas (e.g. 7,996,640 or 7996640);
    rejects misplaced comma groupings like 79,966,40.
    """
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = boxed[-1].replace("$", "").strip().rstrip(",")
        parsed = _parse_strict_number(cand)
        if parsed is not None:
            return parsed
        if "," in cand:
            return None
    # Match signed integer, fraction a/b, or decimal. [\d,]* also takes in a comma
    # that ends a clause ("44, which" -> "44,"); strip it so a correct answer is
    # not rejected as a misgrouped number.
    nums = re.findall(r"-?\d[\d,]*(?:/\d+|\.\d+)?", text)
    if not nums:
        return None
    return _parse_strict_number(nums[-1].rstrip(","))


def contains_standalone_number(text: str, target: int | Fraction) -> bool:
    """True if target appears as an exact standalone numeric token.

    Allows trailing sentence periods (e.g. '1897.') while rejecting substrings
    ('17' for '7'), decimals ('1897.5'), and misplaced commas ('1,259,90').
    """
    exp = Fraction(target)
    for tok in re.findall(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(?![\w]|\.\d)", text):
        parsed = _parse_strict_number(tok.rstrip(","))   # "1982, after" -> "1982"
        if parsed is not None and parsed == exp:
            return True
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
    subtask: str = ""

    def __post_init__(self):
        if not self.subtask:
            if self.task_id.startswith(("gsm8k_", "eval_gsm8k_")):
                self.subtask = "gsm8k"
            elif self.task_id.startswith(("fmt_", "eval_fmt_")):
                self.subtask = "format"
            else:
                self.subtask = self.task_id


# ---- Synthetic generators --------------------------------------------------

def _m_order(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    a, b, c, d, e = (rng.randint(2, 14) for _ in range(5))
    return RLTask("m_order", "math", f"Compute {a * e} - {b} × {c} + {d * e} ÷ {e}.",
                  tools, verify_number(a * e - b * c + d), tool_env=_default_calc_env)


def _m_fraction(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    a, b, c, d = rng.randint(1, 6), rng.randint(2, 11), rng.randint(1, 6), rng.randint(2, 11)
    r = Fraction(a, b) + Fraction(c, d)
    return RLTask("m_fraction", "math",
                  f"What is {a}/{b} + {c}/{d}? Give the answer as a fraction in lowest terms.",
                  tools, verify_number(r), tool_env=_default_calc_env)


def _m_percent(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 60, 75])
    n = rng.choice([20, 40, 50, 60, 80, 120, 200, 300, 360])
    return RLTask("m_percent", "math", f"What is {p}% of {n}?",
                  tools, verify_number(Fraction(p * n, 100)), tool_env=_default_calc_env)


def _m_linear(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    x, a, c = rng.randint(-12, 14), rng.randint(3, 11), rng.randint(1, 2)
    b = rng.randint(-25, 25)
    d = a * x + b - c * x
    cx = "x" if c == 1 else f"{c}x"
    return RLTask("m_linear", "math",
                  f"Solve for x: {a}x {'+' if b >= 0 else '-'} {abs(b)} = {cx} {'+' if d >= 0 else '-'} {abs(d)}.",
                  tools, verify_number(x), tool_env=_default_calc_env)


def _m_remainder(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    n, k = rng.randint(30, 220), rng.randint(3, 15)
    return RLTask("m_remainder", "math",
                  f"What is the remainder when {n} is divided by {k}?",
                  tools, verify_number(n % k), tool_env=_default_calc_env)


def _m_units(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    h = rng.choice([1.5, 2.25, 2.5, 3.25, 3.75, 4.5, 4.75])
    return RLTask("m_units", "math", f"How many minutes are in {h} hours?",
                  tools, verify_number(int(h * 60)), tool_env=_default_calc_env)


def _m_mean(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    xs = [rng.randint(4, 35) for _ in range(4)]
    xs[-1] += (4 - sum(xs) % 4) % 4
    return RLTask("m_mean", "math",
                  f"What is the average of {', '.join(map(str, xs))}?",
                  tools, verify_number(sum(xs) // 4), tool_env=_default_calc_env)


def _m_power(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    b, e = rng.choice([(2, rng.randint(5, 11)), (3, rng.randint(2, 6)), (rng.randint(11, 22), 2)])
    return RLTask("m_power", "math", f"What is {b}^{e}?",
                  tools, verify_number(b ** e), tool_env=_default_calc_env)


def _m_signed(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    a, b, c = rng.randint(-30, -1), rng.randint(1, 40), rng.randint(1, 40)
    return RLTask("m_signed", "math", f"What is {a} + {b} - {c}?",
                  tools, verify_number(a + b - c), tool_env=_default_calc_env)


def _m_gcd(rng: random.Random, tools: Optional[List[dict]] = None) -> RLTask:
    g = rng.randint(2, 12)
    a, b = g * rng.randint(2, 9), g * rng.randint(2, 9)
    return RLTask("m_gcd", "math", f"What is the greatest common divisor of {a} and {b}?",
                  tools, verify_number(math.gcd(a, b)), tool_env=_default_calc_env)


MATH_GENS = [
    _m_order, _m_fraction, _m_percent, _m_linear, _m_remainder,
    _m_units, _m_mean, _m_power, _m_signed, _m_gcd,
]


_MOCK_CONDS = ("clear", "overcast", "light rain", "fog", "snow showers")


def _conds_for(temp_c: int) -> Tuple[str, ...]:
    """Weather conditions plausible at temp_c: snow only near freezing, no fog in heat."""
    if temp_c <= 1:
        return ("snow showers", "overcast", "clear", "fog")
    if temp_c >= 25:
        return ("clear", "overcast", "light rain")
    return ("clear", "overcast", "light rain", "fog")


def _c_to_units(temp_c: int, units: str) -> int:
    return temp_c if units == "metric" else round(temp_c * 9 / 5 + 32)


def _mock_weather(city: str, units: str) -> Dict[str, Any]:
    """Deterministic weather for any city: one Celsius value per city, Fahrenheit converted
    from it, and conditions consistent with the temperature."""
    h = int.from_bytes(hashlib.blake2b(city.strip().lower().encode("utf-8"), digest_size=4).digest(), "little")
    temp_c = -5 + (h % 39)
    conds = _conds_for(temp_c)
    return {"city": city.strip(), "temperature": _c_to_units(temp_c, units),
            "unit": "C" if units == "metric" else "F",
            "conditions": conds[(h >> 8) % len(conds)], "humidity": 30 + ((h >> 12) % 66)}


def _default_calc_env(name: str, args: Dict[str, Any]) -> str:
    """Universal tool sandbox: calculator, get_weather, and search always functional."""
    if name == "calculator":
        if not isinstance(args, dict) or not str(args.get("expression", "")).strip():
            return json.dumps({"error": "missing required argument 'expression'"})
        return safe_calc(str(args["expression"]))
    if name == "get_weather":
        if not isinstance(args, dict) or not str(args.get("city", "")).strip():
            return json.dumps({"error": "missing required argument 'city'"})
        if not str(args.get("units", "")).strip():
            return json.dumps({"error": "missing required argument 'units' ('metric' or 'imperial')"})
        c = str(args["city"]).strip()
        u = str(args["units"]).strip().lower()
        if u not in ("metric", "imperial"):
            return json.dumps({"error": f"invalid units {u!r}; expected 'metric' or 'imperial'"})
        return json.dumps(_mock_weather(c, u))
    if name == "search":
        if not isinstance(args, dict) or not str(args.get("query", "")).strip():
            return json.dumps({"error": "missing required argument 'query'"})
        return json.dumps({"results": []})
    return json.dumps({"error": f"unknown tool {name!r}"})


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
    temp_c = rng.randint(-5, 33)
    temp = _c_to_units(temp_c, units)            # the answer, in the units the prompt asks for
    cond = rng.choice(_conds_for(temp_c))
    hum = rng.randint(30, 95)
    unit_name = "Celsius" if units == "metric" else "Fahrenheit"

    def _env(name: str, args: Dict[str, Any]) -> str:
        if name == "get_weather":
            if not isinstance(args, dict) or not str(args.get("city", "")).strip():
                return json.dumps({"error": "missing required argument 'city'"})
            if not str(args.get("units", "")).strip():
                return json.dumps({"error": "missing required argument 'units' ('metric' or 'imperial')"})
            c = str(args["city"])
            u = str(args["units"]).strip().lower()
            if u not in ("metric", "imperial"):
                return json.dumps({"error": f"invalid units {u!r}; expected 'metric' or 'imperial'"})
            if c.strip().lower() == city.lower():
                # Truthful in either unit; asking for the wrong units still fails the
                # verifier's argument check, so no reward leaks.
                return json.dumps({"city": city, "temperature": _c_to_units(temp_c, u),
                                   "unit": "C" if u == "metric" else "F",
                                   "conditions": cond, "humidity": hum})
            return json.dumps(_mock_weather(c, u))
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
            if not isinstance(args, dict) or not str(args.get("query", "")).strip():
                return json.dumps({"error": "missing required argument 'query'"})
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
        dynamic_balance: bool = True,
        dyn_f_low: float = 0.15,
        dyn_p0: float = 0.80,
        dyn_k: float = 3.0,
        dyn_f_hi: float = 0.10,
        dyn_max_gap: int = 5,
        ema_alpha: float = 0.15,
        cooldown_steps: int = 10,
    ):
        self.tok = tok
        self.tools = tools
        self.rng = random.Random(seed)
        self.weights = weights or {"math": 0.10, "word": 0.30, "tool": 0.55, "format": 0.05}
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.dynamic_balance = bool(dynamic_balance)
        self.dyn_f_low = float(dyn_f_low)
        self.dyn_p0 = float(dyn_p0)
        self.dyn_k = float(dyn_k)
        self.dyn_f_hi = float(dyn_f_hi)
        self.dyn_max_gap = int(dyn_max_gap)
        if not (0.0 <= self.dyn_p0 < 1.0):
            raise ValueError("dyn_p0 must be in [0, 1)")
        self.ema_alpha = float(ema_alpha)
        self.cooldown_steps = int(cooldown_steps)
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

        # Build per-subtask base weights (preserving family proportions at init p_k=0.5)
        self._subtask_gens: Dict[str, Callable[[], RLTask]] = {}
        self._subtask_family: Dict[str, str] = {}
        self.subtask_base_w: Dict[str, float] = {}
        if self.weights.get("math", 0) > 0:
            mw = float(self.weights["math"]) / len(MATH_GENS)
            for gen in MATH_GENS:
                name = gen.__name__.lstrip("_")
                self._subtask_gens[name] = lambda g=gen: g(self.rng, self.tools)
                self._subtask_family[name] = "math"
                self.subtask_base_w[name] = mw
        if self.weights.get("word", 0) > 0:
            ww = float(self.weights["word"])
            if self.gsm_train:
                self._subtask_gens["gsm8k"] = self._sample_gsm8k
                self._subtask_family["gsm8k"] = "word"
                self.subtask_base_w["gsm8k"] = ww * 0.6
                tpl_w = ww * 0.4 / len(WORD_GENS)
            else:
                tpl_w = ww / len(WORD_GENS)
            for gen in WORD_GENS:
                name = gen.__name__.lstrip("_")
                self._subtask_gens[name] = lambda g=gen: g(self.rng, self.tools)
                self._subtask_family[name] = "word"
                self.subtask_base_w[name] = tpl_w
        if self.weights.get("tool", 0) > 0:
            tw = float(self.weights["tool"])
            self._subtask_gens["t_calc"] = lambda: _t_calc(self.rng, self.tools)
            self._subtask_gens["t_weather"] = lambda: _t_weather(self.rng, self.tools, TRAIN_CITIES)
            self._subtask_gens["t_search"] = lambda: _t_search(self.rng, self.tools, TRAIN_PLACES)
            for nm in ("t_calc", "t_weather", "t_search"):
                self._subtask_family[nm] = "tool"
            self.subtask_base_w["t_calc"] = tw * 0.45
            self.subtask_base_w["t_weather"] = tw * 0.275
            self.subtask_base_w["t_search"] = tw * 0.275
        if self.weights.get("format", 0) > 0 and self.fmt_train:
            self._subtask_gens["format"] = self._sample_format
            self._subtask_family["format"] = "format"
            self.subtask_base_w["format"] = float(self.weights["format"])

        self.subtask_ema: Dict[str, float] = {k: 0.5 for k in self.subtask_base_w}
        self.subtask_counts: Dict[str, int] = {k: 0 for k in self.subtask_base_w}
        self.prompt_history: Dict[str, Dict[str, Any]] = {}
        self.current_step: int = 0
        self.family_last_step: Dict[str, int] = {f: 0 for f in self._active_families}

    def _sym_taper(self, p: float) -> float:
        """Peak-normalized 4p(1-p) with floor f_low, cubic mastery taper above p0, floor f_hi."""
        p = min(1.0, max(0.0, float(p)))
        base = max(self.dyn_f_low, 4.0 * p * (1.0 - p))
        if p <= self.dyn_p0:
            taper = 1.0
        else:
            taper = ((1.0 - p) / (1.0 - self.dyn_p0)) ** self.dyn_k
        return max(self.dyn_f_hi, base * taper)

    def _subtask_weights(self) -> List[Tuple[str, float]]:
        out: List[Tuple[str, float]] = []
        for k, base_w in self.subtask_base_w.items():
            if self.dynamic_balance:
                p_k = self.subtask_ema.get(k, 0.5)
                w = base_w * self._sym_taper(p_k)
            else:
                w = base_w
            out.append((k, w))
        return out

    def _pick_weighted(self, items: List[Tuple[str, float]]) -> str:
        tot = sum(w for _, w in items) or 1.0
        r = self.rng.random() * tot
        acc = 0.0
        for k, w in items:
            acc += w
            if r <= acc:
                return k
        return items[-1][0]

    def _pick_subtask(self) -> str:
        items = self._subtask_weights()
        if self.dyn_max_gap > 0 and self.family_last_step:
            overdue = [
                (self.current_step - self.family_last_step.get(f, self.current_step), f)
                for f in self._active_families
                if (self.current_step - self.family_last_step.get(f, self.current_step)) >= self.dyn_max_gap
            ]
            if overdue:
                max_gap = max(g for g, _ in overdue)
                tied = [f for g, f in overdue if g == max_gap]
                fam = self.rng.choice(tied)
                fam_items = [(k, w) for k, w in items if self._subtask_family.get(k) == fam]
                if fam_items:
                    chosen = self._pick_weighted(fam_items)
                    self.family_last_step[fam] = self.current_step
                    return chosen
        chosen = self._pick_weighted(items)
        fam = self._subtask_family.get(chosen)
        if fam is not None:
            self.family_last_step[fam] = self.current_step
        return chosen

    def _is_prompt_eligible(self, task_id: str) -> bool:
        rec = self.prompt_history.get(task_id)
        if not rec:
            return True
        if rec.get("retired"):
            return False
        if rec.get("n_ok", 1) == 0 and (self.current_step - int(rec.get("step", -999))) < self.cooldown_steps:
            return False
        return True

    def _sample_gsm8k(self) -> RLTask:
        # Try random probes first before scanning full list
        for _ in range(16):
            idx, q, ans = self.rng.choice(self.gsm_train)
            tid = f"gsm8k_{idx}"
            if self._is_prompt_eligible(tid):
                return RLTask(tid, "word", q, self.tools, verify_number(ans),
                              tool_env=_default_calc_env, subtask="gsm8k")
        cands = [row for row in self.gsm_train if self._is_prompt_eligible(f"gsm8k_{row[0]}")]
        idx, q, ans = self.rng.choice(cands if cands else self.gsm_train)
        return RLTask(f"gsm8k_{idx}", "word", q, self.tools, verify_number(ans),
                      tool_env=_default_calc_env, subtask="gsm8k")

    def _sample_format(self) -> RLTask:
        for _ in range(16):
            idx, sys_m, usr_m, ver = self.rng.choice(self.fmt_train)
            tid = f"fmt_{ver.get('pattern_id', 'x')}_{idx}"
            if self._is_prompt_eligible(tid):
                return RLTask(tid, "format", usr_m, self.tools, verify_format(ver),
                              tool_env=_default_calc_env, system=sys_m, subtask="format")
        cands = [row for row in self.fmt_train
                 if self._is_prompt_eligible(f"fmt_{row[3].get('pattern_id', 'x')}_{row[0]}")]
        idx, sys_m, usr_m, ver = self.rng.choice(cands if cands else self.fmt_train)
        return RLTask(f"fmt_{ver.get('pattern_id', 'x')}_{idx}", "format", usr_m, self.tools,
                      verify_format(ver), tool_env=_default_calc_env, system=sys_m, subtask="format")

    def record_group(self, task: RLTask, n_ok: int, n_total: int, step: Optional[int] = None):
        """Update subtask EMA and finite-prompt cooldown/retire history after a group finishes."""
        if n_total <= 0:
            return
        cur_step = self.current_step if step is None else int(step)
        k = task.subtask
        if k in self.subtask_ema:
            grp_p = float(n_ok) / float(n_total)
            prev = self.subtask_ema[k]
            self.subtask_ema[k] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * grp_p
            self.subtask_counts[k] = self.subtask_counts.get(k, 0) + 1
        if task.task_id.startswith(("gsm8k_", "fmt_")):
            self.prompt_history[task.task_id] = {
                "step": cur_step,
                "n_ok": int(n_ok),
                "n": int(n_total),
                "retired": (int(n_ok) == int(n_total)),
            }

    def dyn_summary(self) -> Dict[str, Any]:
        items = self._subtask_weights()
        tot = sum(w for _, w in items) or 1.0
        return {
            k: {
                "p": round(self.subtask_ema[k], 3),
                "share": round(w / tot, 4),
                "n": self.subtask_counts[k],
            }
            for k, w in items
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "subtask_ema": dict(self.subtask_ema),
            "subtask_counts": dict(self.subtask_counts),
            "prompt_history": dict(self.prompt_history),
            "current_step": int(self.current_step),
            "family_last_step": dict(self.family_last_step),
        }

    def load_state_dict(self, state: Dict[str, Any]):
        if not state:
            return
        if "rng" in state:
            self.rng.setstate(state["rng"])
        if "subtask_ema" in state:
            for k, v in state["subtask_ema"].items():
                if k in self.subtask_ema:
                    self.subtask_ema[k] = float(v)
        if "subtask_counts" in state:
            for k, v in state["subtask_counts"].items():
                if k in self.subtask_counts:
                    self.subtask_counts[k] = int(v)
        if "prompt_history" in state:
            self.prompt_history = dict(state["prompt_history"])
        if "current_step" in state:
            self.current_step = int(state["current_step"])
        if "family_last_step" in state:
            for f in self._active_families:
                if f in state["family_last_step"]:
                    self.family_last_step[f] = int(state["family_last_step"][f])
                else:
                    self.family_last_step[f] = self.current_step
        else:
            self.family_last_step = {f: self.current_step for f in self._active_families}

    def sample_task(self) -> RLTask:
        return self._subtask_gens[self._pick_subtask()]()

    def build_eval_suite(self, n_per_family: int = 8, seed: int = 99991) -> List[RLTask]:
        """Deterministic held-out RLVR tasks never sampled during training."""
        erng = random.Random(seed)
        suite: List[RLTask] = []
        for i in range(n_per_family):
            suite.append(MATH_GENS[i % len(MATH_GENS)](erng, self.tools))
        g_idx = 0
        w_idx = 0
        for i in range(n_per_family):
            if self.gsm_eval and i % 2 == 0:
                idx, q, ans = self.gsm_eval[g_idx % len(self.gsm_eval)]
                g_idx += 1
                suite.append(RLTask(f"eval_gsm8k_{idx}", "word", q, self.tools,
                                    verify_number(ans), tool_env=_default_calc_env))
            else:
                suite.append(WORD_GENS[w_idx % len(WORD_GENS)](erng, self.tools))
                w_idx += 1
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
                    "format", usr_m, self.tools, verify_format(ver),
                    tool_env=_default_calc_env, system=sys_m,
                ))
        return suite
