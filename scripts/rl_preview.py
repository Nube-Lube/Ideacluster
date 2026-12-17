"""Preview RL prompts exactly as the policy would see them (draft task generators).

Writes bench/rl_preview/examples.md: for each proposed task family, the full
token stream fed to the model (decoded with the special tokens kept), the
token count, and the reference answer / check that would score it. Nothing
here trains anything; the generators are drafts for the RL stage.

    venv\\Scripts\\python.exe -I scripts\\rl_preview.py

Run with -I: it reads downloaded data (nemotron-rl-if-formatting, GSM8K).
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import pickle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from substrate.config import load_config  # noqa: E402
from substrate.tokenizer import Tok  # noqa: E402
from chat import ChatSession  # noqa: E402
from sftprep.decontam import words as _dc_words, grams as _dc_grams  # noqa: E402

CFG = "configs/700m-post-b.yaml"
TOOLS = json.load(open("scripts/chat_tools_example.json", encoding="utf-8"))
IFF = "data/sft/raw/rl/nemotron-rl-if-formatting/ds2_freeform_train.jsonl"
NGRAMS = "data/sft/decontam/ngrams.pkl"
GSM = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet"))
OUT = "bench/rl_preview/examples.md"
MAX_NEW = 16384
rng = random.Random(0)


def _load_decontam():
    if not os.path.exists(NGRAMS):
        return None
    with open(NGRAMS, "rb") as fh:
        t = pickle.load(fh)
    return t["table"], t["short"]


def _is_contaminated(dc, *texts: str) -> bool:
    if dc is None:
        return False
    tab, short = dc
    for text in texts:
        ws = _dc_words(text)
        if any(g in tab for g in _dc_grams(ws)):
            return True
        for L, hs in short.items():
            for i in range(0, max(0, len(ws) - L + 1)):
                if hash(tuple(ws[i:i + L])) in hs:
                    return True
    return False


def _money_round(val: Decimal) -> str:
    return f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


# ---- math without tools (small numbers, varied operations) -----------------
def m_order():
    a, b, c, d, e = (rng.randint(2, 12) for _ in range(5))
    q = f"Compute {a * e} - {b} × {c} + {d * e} ÷ {e}."
    return q, a * e - b * c + d, "last number == answer"


def m_fraction():
    a, b, c, d = rng.randint(1, 5), rng.randint(2, 9), rng.randint(1, 5), rng.randint(2, 9)
    r = Fraction(a, b) + Fraction(c, d)
    ans = str(r)
    return (f"What is {a}/{b} + {c}/{d}? Give the answer as a fraction in lowest terms.",
            ans, "last fraction/number after <|/think|> == answer (lowest terms)")


def m_percent():
    p, n = rng.choice([5, 10, 15, 20, 25, 30, 40, 75]), rng.choice([20, 40, 60, 80, 120, 200, 360])
    return f"What is {p}% of {n}?", Fraction(p * n, 100), "last number == answer"


def m_linear():
    x, a, c = rng.randint(-9, 12), rng.randint(3, 9), rng.randint(1, 2)
    b = rng.randint(-20, 20)
    d = a * x + b - c * x
    cx = "x" if c == 1 else f"{c}x"
    return (f"Solve for x: {a}x {'+' if b >= 0 else '-'} {abs(b)} = {cx} {'+' if d >= 0 else '-'} {abs(d)}.",
            x, "last number == answer")


def m_remainder():
    n, k = rng.randint(30, 150), rng.randint(3, 12)
    return f"What is the remainder when {n} is divided by {k}?", n % k, "last number == answer"


def m_units():
    h = rng.choice([1.5, 2.5, 3.25, 4.75])
    return f"How many minutes are in {h} hours?", int(h * 60), "last number == answer"


def m_mean():
    xs = [rng.randint(4, 30) for _ in range(4)]
    xs[-1] += (4 - sum(xs) % 4) % 4               # keep the mean whole
    return f"What is the average of {', '.join(map(str, xs))}?", sum(xs) // 4, "last number == answer"


def m_power():
    b, e = rng.choice([(2, rng.randint(5, 10)), (3, rng.randint(2, 5)), (rng.randint(11, 19), 2)])
    return f"What is {b}^{e}?", b ** e, "last number == answer"


def m_signed():
    a, b, c = rng.randint(-20, -1), rng.randint(1, 30), rng.randint(1, 30)
    return f"What is {a} + {b} - {c}?", a + b - c, "last number == answer"


MATH = [m_order, m_fraction, m_percent, m_linear, m_remainder, m_units, m_mean, m_power, m_signed]


# ---- word problems (templates; calculator available) ------------------------
def w_change():
    cents = rng.randint(125, 899)
    n = rng.randint(3, 14)
    bill = rng.choice([50, 100])
    if n * cents >= bill * 100:
        bill = 100 if n * cents < 10000 else 200
    price = Decimal(cents) / 100
    ans = _money_round(Decimal(bill) - Decimal(n) * price)
    return (f"Notebooks cost ${price:.2f} each. Priya buys {n} notebooks and pays with a ${bill} bill. "
            f"How much change does she get, in dollars?", ans, "last number == answer (to the cent)")


def w_inventory():
    boxes, per, shipped = rng.randint(120, 980), rng.randint(12, 48), 0
    shipped = rng.randint(boxes * per // 4, boxes * per // 2)
    return (f"A warehouse holds {boxes} boxes with {per} items in each box. "
            f"This week it ships {shipped:,} items. How many items are left?",
            boxes * per - shipped, "last number == answer")


def w_trip():
    s1, t1, s2, t2 = rng.randint(45, 95), rng.choice([1.5, 2, 2.5, 3]), rng.randint(40, 110), rng.choice([0.5, 1, 1.25, 2])
    return (f"A bus drives at {s1} km/h for {t1} hours, then at {s2} km/h for {t2} hours. "
            f"How many kilometres does it travel in total?", f"{s1 * t1 + s2 * t2:g}", "last number == answer")


def w_discount():
    p, d, tax = rng.randint(40, 400), rng.choice([10, 15, 20, 25, 30]), rng.choice([5, 6, 8])
    ans = _money_round(Decimal(p) * (Decimal(100 - d) / 100) * (Decimal(100 + tax) / 100))
    return (f"A jacket is priced at ${p}. It is on sale for {d}% off, and then {tax}% sales tax is "
            f"added to the sale price. What is the final cost, in dollars?", ans,
            "last number == answer (to the cent)")


WORD = [w_change, w_inventory, w_trip, w_discount]


# ---- tool use (the answer depends on what the tool returns) -----------------
CITIES = ["Lisbon", "Nairobi", "Osaka", "Calgary", "Hanoi", "Montevideo", "Tromsø", "Perth"]
PLACES = [("the Varnholt Library", "Kessing"), ("the Orrin Street Bridge", "Lakemoor"),
          ("the Tessaly Observatory", "Brannock")]


def t_calc():
    a, b, c = rng.randint(1000, 9999), rng.randint(100, 999), rng.randint(10000, 99999)
    expr = f"{a} * {b} - {c}"
    val = a * b - c
    return {"q": f"What is {a:,} × {b} − {c:,}?",
            "call": {"name": "calculator", "arguments": {"expression": expr}},
            "result": json.dumps({"expression": expr, "result": val}),
            "answer": val,
            "check": "last number == result (commas allowed); must have called calculator"}


def t_weather():
    city, units = rng.choice(CITIES), rng.choice(["metric", "imperial"])
    temp = rng.randint(-5, 33) if units == "metric" else rng.randint(23, 92)
    cond = rng.choice(["light rain", "clear", "overcast", "snow showers", "fog"])
    hum = rng.randint(30, 95)
    unit = "Celsius" if units == "metric" else "Fahrenheit"
    return {"q": f"What's the temperature in {city} right now, in {unit}?",
            "call": {"name": "get_weather", "arguments": {"city": city, "units": units}},
            "result": json.dumps({"city": city, "temperature": temp, "unit": unit[0],
                                  "conditions": cond, "humidity": hum}),
            "answer": temp,
            "check": f"get_weather called with city={city}, units={units}; standalone number {temp} in final answer (after <|/think|>)"}


def t_search():
    (place, town), year = rng.choice(PLACES), rng.randint(1871, 1994)
    return {"q": f"When did {place} in {town} open? Look it up.",
            "call": {"name": "search", "arguments": {"query": f"{place} {town} opening year"}},
            "result": json.dumps({"results": [
                {"title": f"{place[4:]} - history", "url": "https://example.org/a",
                 "snippet": f"{place[4:]} in {town} opened to the public in {year} after six years of construction."},
                {"title": f"Visiting {town}", "url": "https://example.org/b",
                 "snippet": f"{town} is known for its harbour and old town."}]}),
            "answer": year,
            "check": f"search called; standalone year {year} in final answer (after <|/think|>; invented place, so memory can't help)"}


TOOLUSE = [t_calc, t_calc, t_weather, t_search]


# ---- rendering ----------------------------------------------------------------
def main() -> int:
    tok = Tok(load_config(CFG).tokenizer)
    seq = 32768
    dc = _load_decontam()

    def render(q, tools=None):
        s = ChatSession(tok, seq, None, tools)
        ids, _ = s.prompt(q, MAX_NEW)
        return s, ids, tok.tok.decode(ids, skip_special_tokens=False)

    def block(text):
        return "```text\n" + text + "\n```\n"

    md = ["# RL prompt preview (draft generators)\n",
          f"Made by `scripts/rl_preview.py` (seed 0) with the tokenizer of `{CFG}`. Each block is the "
          "exact token stream fed to the policy, decoded with special tokens kept. Generation "
          "starts right after the final `<|assistant|>`. The reference answer and check sit "
          "outside the block: the model never sees them.\n",
          "Tool prompts carry the tool list from `scripts/chat_tools_example.json` in the system "
          "turn, the same layout as `scripts/chat.py --tools`.\n"]

    md.append("\n## 1. Math, no tools (generated)\n")
    for i, f in enumerate(MATH):
        q, ans, chk = f()
        _, ids, txt = render(q)
        if i == 0:
            md.append(f"### {f.__name__} ({len(ids)} tokens), full stream\n" + block(txt))
        else:
            md.append(f"### {f.__name__} ({len(ids)} tokens)\n" + block(txt))
        md.append(f"Answer: `{ans}`. Check: {chk}.\n")

    md.append("\n## 2. Word problems, calculator available\n")
    md.append("### 2a. Generated templates\n")
    for i, f in enumerate(WORD):
        q, ans, chk = f()
        _, ids, txt = render(q, TOOLS)
        if i == 0:
            md.append(f"#### {f.__name__} ({len(ids)} tokens), full stream incl. tool list\n" + block(txt))
        else:
            md.append(f"#### {f.__name__} ({len(ids)} tokens), user turn only (system turn as above)\n"
                      + block("<|user|>" + q + "<|end|><|assistant|>"))
        md.append(f"Answer: `{ans}`. Check: {chk}.\n")

    md.append("### 2b. GSM8K train split\n")
    if GSM:
        import pandas as pd
        df = pd.read_parquet(GSM[0])
        keep_idx = [i for i in range(len(df))
                    if not _is_contaminated(dc, str(df.question[i]), str(df.answer[i]))]
        drop_gsm = len(df) - len(keep_idx)
        md.append(f"Source: `{GSM[0]}` ({len(keep_idx):,} kept / {len(df):,} total rows after excluding "
                  f"{drop_gsm} benchmark 13-gram hits; the test split is not used).\n")
        for i in random.Random(1).sample(keep_idx, 4):
            q, a = df.question[i], df.answer[i]
            _, ids, _ = render(q, TOOLS)
            md.append(f"#### row {i} ({len(ids)} tokens), user turn\n"
                      + block("<|user|>" + q + "<|end|><|assistant|>"))
            md.append(f"Answer: `{a.split('####')[-1].strip()}`. Check: last number == answer. "
                      f"Dataset's worked solution (not shown to the model):\n"
                      + block(a))
    else:
        md.append("GSM8K parquet not found in the Hugging Face cache.\n")

    md.append("\n## 3. Tool use\n")
    md.append("Only the first block is fixed by the task. The `<|tool_call|>` turn is generated by the "
              "model during the rollout; the one shown is a correct call, to show the layout. The "
              "environment runs the call, appends the `<|tool|>` turn, and the model continues.\n")
    for i, f in enumerate(TOOLUSE):
        t = f()
        s, ids, txt = render(t["q"], TOOLS)
        call = json.dumps(t["call"], ensure_ascii=False)
        gen = [s.call_open_id] + s._enc(call) + [s.call_close_id, s.end_id]
        s.commit(gen)
        ids2, _ = s.tool_prompt([t["result"]], MAX_NEW)
        cont = tok.tok.decode(ids2[len(ids):], skip_special_tokens=False)
        head = txt if i == 0 else "[system turn with tool list, as above]\n" + \
            tok.tok.decode(ids[len(s.prefix):], skip_special_tokens=False)
        md.append(f"### {f.__name__} ({len(ids)} tokens at first turn, {len(ids2)} at second)\n"
                  + block(head + cont))
        md.append(f"Answer: `{t['answer']}`. Check: {t['check']}.\n")

    md.append("\n## 4. Formatting (nemotron-rl-if-formatting)\n")
    raw_rows = [json.loads(line) for line in open(IFF, encoding="utf-8")]
    rows = [
        r for r in raw_rows
        if not _is_contaminated(
            dc,
            "\n".join(
                m.get("content") or ""
                for m in r["responses_create_params"]["input"]
                if isinstance(m.get("content"), str)
            ),
        )
    ]
    drop_iff = len(raw_rows) - len(rows)
    lens, by_pat = [], {}
    for r in rows:
        u = r["responses_create_params"]["input"]
        lens.append(sum(len(tok.encode(m["content"])) for m in u))
        by_pat.setdefault(r["verifier"].get("pattern_id"), []).append(r)
    lens.sort()
    q = lambda p: lens[int(p * (len(lens) - 1))]  # noqa: E731
    roles = {m["role"] for r in rows for m in r["responses_create_params"]["input"]}
    md.append(f"Source: `{IFF}` ({len(rows):,} kept / {len(raw_rows):,} total rows after excluding "
              f"{drop_iff} benchmark 13-gram hits, {len(by_pat)} pattern ids, roles {sorted(roles)}). "
              f"Prompt length in tokens: median {q(.5):,}, p90 {q(.9):,}, p99 {q(.99):,}, "
              f"max {lens[-1]:,}; {sum(x > 2048 for x in lens):,} rows are over 2,048 "
              f"(all fit inside 32k context at {MAX_NEW:,} max new).\n")
    md.append("The reward is the row's own regex check on the reply text after `<|/think|>`: at "
              "least `verify_min_matches` lines must match one of `verify_regex` (multiline). It "
              "checks shape, not content.\n")
    pick = random.Random(2)
    shown = 0
    for pat in sorted(by_pat, key=lambda p: -len(by_pat[p])):
        cands = [r for r in by_pat[pat]
                 if len(tok.encode(r["responses_create_params"]["input"][-1]["content"])) < 700]
        if not cands:
            continue
        r = pick.choice(cands)
        msgs = r["responses_create_params"]["input"]
        sysm = next((m["content"] for m in msgs if m["role"] == "system"), None)
        user = msgs[-1]["content"]
        s = ChatSession(tok, seq, sysm, None)
        ids, _ = s.prompt(user, MAX_NEW)
        md.append(f"### pattern `{pat}` ({len(ids)} tokens)\n"
                  + block(tok.tok.decode(ids, skip_special_tokens=False)))
        md.append("Verifier:\n" + block(json.dumps(r["verifier"], ensure_ascii=False, indent=1)))
        shown += 1
        if shown == 4:
            break

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
