"""Compare checkpoints side-by-side for RL regression and improvement checks.

Compares midtraining / post-training / RL checkpoints on:
  1. Fixed fineweb-edu held-out windows (catches pretraining/midtraining forgetting)
  2. Held-out RLVR suite (unseen math, GSM8K-eval/word, tool use, formatting)
  3. Optional lm-eval MCQ tasks (--mcq) reusing scripts/bench.py's SubstrateEval

Example:
    python scripts/eval_rl.py --config configs/700m-rlvr.yaml ^
        --ckpts ckpts/sub700m-post-b-0/sub700m-post-b-0_step00108000.pt ^
                ckpts/sub700m-rlvr-0/sub700m-rlvr-0_step00000100.pt
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from typing import Any, Dict, List

import torch

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.config import load_config
from substrate.data import build_heldout
from substrate.model import build_model
from substrate.rl_tasks import NonAgenticTaskPool
from substrate.rl_trainer import eval_rlvr_suite
from substrate.tokenizer import Tok
from substrate.trainer import eval_heldout


def _load_ckpt_weights(model, path: str, device: torch.device) -> int | str:
    pl = torch.load(path, map_location="cpu", weights_only=False)
    sd = pl["model"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k[len("_orig_mod."):]: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.clear_decode_cache()
    return pl.get("step", "?")


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare checkpoints on heldout LM loss and heldout RLVR")
    ap.add_argument("--config", default="configs/700m-rlvr.yaml")
    ap.add_argument("--ckpts", nargs="+", required=True, help="checkpoints to compare (first is baseline)")
    ap.add_argument("--tools", default="scripts/chat_tools_example.json")
    ap.add_argument("--n-per-family", type=int, default=8, help="heldout prompts per family")
    ap.add_argument("--group-size", type=int, default=4, help="rollouts per heldout prompt")
    ap.add_argument("--max-new", type=int, default=16384)
    ap.add_argument("--prompts-per-call", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=99991)
    ap.add_argument("--mcq", action="store_true", help="also score lm-eval default MCQ tasks (acc_norm)")
    ap.add_argument("--mcq-limit", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tok = Tok(cfg.tokenizer)
    with open(args.tools, encoding="utf-8") as fh:
        tools = json.load(fh)

    pool = NonAgenticTaskPool(
        tok=tok, tools=tools, seed=cfg.train.seed,
        max_prompt_tokens=max(1024, cfg.model.seq_len - args.max_new),
    )
    suite = pool.build_eval_suite(n_per_family=args.n_per_family, seed=args.seed)
    heldout = build_heldout(
        list(cfg.data.heldout_glob), tok,
        cfg.data.heldout_seq_len or cfg.model.seq_len,
        cfg.data.text_key, cfg.data.heldout_windows,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.95)
    amp = (device.type == "cuda") and bool(cfg.train.bf16)
    model = build_model(cfg.model)

    rows: List[Dict[str, Any]] = []
    for path in args.ckpts:
        if not os.path.isfile(path):
            raise SystemExit(f"[eval_rl] checkpoint not found: {path}")
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        step = _load_ckpt_weights(model, path, device)
        h_loss, h_ppl = eval_heldout(model, heldout, device, amp)
        model.clear_decode_cache()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ev = eval_rlvr_suite(
            model, tok, suite, seq_len=cfg.model.seq_len, max_new=args.max_new,
            group_size=args.group_size, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, prompts_per_call=args.prompts_per_call,
            amp=amp,
        )
        model.clear_decode_cache()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        mcq_scores = {}
        if args.mcq:
            from lm_eval import evaluator
            from bench import DEFAULT_TASKS, SubstrateEval
            ev_lm = SubstrateEval(model.eval(), tok, cfg.model.seq_len, device=str(device), batch_size=8)
            res_lm = evaluator.simple_evaluate(
                model=ev_lm, tasks=DEFAULT_TASKS.split(","),
                num_fewshot=0, limit=args.mcq_limit, log_samples=False,
            )["results"]
            mcq_scores = {
                t: round(float(m.get("acc_norm,none", m.get("acc,none", 0.0))), 4)
                for t, m in res_lm.items()
            }

        row = {
            "ckpt": path,
            "name": os.path.basename(path),
            "step": step,
            "heldout_loss": round(h_loss, 4) if h_loss is not None else None,
            "heldout_ppl": round(h_ppl, 2) if h_ppl is not None else None,
            "rlvr": ev,
            "mcq": mcq_scores,
        }
        rows.append(row)
        fams = " ".join(f"{k}:{100*v['pass']:.1f}%" for k, v in ev["by_family"].items())
        print(f"[eval_rl] {row['name']} (step {step}) | heldout={row['heldout_loss']} | "
              f"rlvr={100*ev['overall']['pass']:.1f}% ({fams}) | closed={100*ev['overall']['closed']:.1f}% | "
              f"med_len={ev['overall']['med_len']}")

    out_json = args.out or os.path.join("bench", f"eval_rl_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    out_md = os.path.splitext(out_json)[0] + ".md"
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump({"timestamp": _dt.datetime.now().isoformat(), "results": rows}, jf, indent=2)

    base = rows[0]
    with open(out_md, "w", encoding="utf-8") as mf:
        mf.write("# RL Comparison Report\n\n")
        mf.write("| Checkpoint | Step | Heldout Loss | Delta | RLVR Pass | Delta | Closed Think | Med Len | Math | Word | Tool | Format |\n")
        mf.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            ev = r["rlvr"]
            fams = ev["by_family"]
            dl = ("-" if r["heldout_loss"] is None or base["heldout_loss"] is None
                  else f"{r['heldout_loss'] - base['heldout_loss']:+.4f}")
            dp = f"{100*(ev['overall']['pass'] - base['rlvr']['overall']['pass']):+.1f}%"
            mf.write(
                f"| `{r['name']}` | {r['step']} | "
                f"{r['heldout_loss'] if r['heldout_loss'] is not None else '-'} | {dl} | "
                f"{100*ev['overall']['pass']:.1f}% | {dp} | "
                f"{100*ev['overall']['closed']:.1f}% | {ev['overall']['med_len']} | "
                + " | ".join(f"{100*fams.get(k, {}).get('pass', 0.0):.1f}%" for k in ("math", "word", "tool", "format"))
                + " |\n"
            )
    print(f"[eval_rl] wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
