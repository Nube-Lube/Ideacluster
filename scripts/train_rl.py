"""Non-agentic Dr. GRPO RLVR training entry point.

Example (pilot run from step 108,000):
    python scripts/train_rl.py --config configs/700m-rlvr.yaml ^
        --init-from ckpts/sub700m-post-b-0/sub700m-post-b-0_step00108000.pt --steps 100
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.config import load_config
from substrate.rl_tasks import NonAgenticTaskPool
from substrate.rl_trainer import fit_rl
from substrate.tokenizer import Tok
from substrate.utils import resolve_run, set_seed


def _parse_rl_mix(spec: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"bad --rl-mix entry {part!r}; expected NAME=W")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    if not out:
        raise SystemExit("--rl-mix was empty")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Dr. GRPO + DAPO RLVR trainer")
    ap.add_argument("--config", default="configs/700m-rlvr.yaml")
    ap.add_argument("--init-from", default="ckpts/sub700m-post-b-0/sub700m-post-b-0_step00108000.pt")
    ap.add_argument("--tools", default="scripts/chat_tools_example.json")
    ap.add_argument("--name", default=None)
    ap.add_argument("--new", action="store_true", help="start a fresh run folder")
    ap.add_argument("--run", type=int, default=None, help="resume explicit run index")
    ap.add_argument("--steps", type=int, default=None, help="override RL steps")
    ap.add_argument("--lr", type=float, default=None, help="override constant LR")
    ap.add_argument("--prompts-per-step", type=int, default=16, help="kept DAPO groups per optimizer step")
    ap.add_argument("--group-size", type=int, default=8, help="rollouts per prompt (G)")
    ap.add_argument("--max-new", type=int, default=8192, help="max generated tokens per rollout")
    ap.add_argument("--prompts-per-call", type=int, default=3, help="max prompts packed per fallback generate_batch call")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--len-penalty", type=float, default=2e-5, help="per-token penalty on correct rollouts only")
    ap.add_argument("--tool-penalty", type=float, default=4e-3, help="per-tool-call penalty on correct rollouts only")
    ap.add_argument("--loss-norm", choices=("dapo", "drgrpo"), default="dapo")
    ap.add_argument("--rl-mix", default="math=0.10,word=0.30,tool=0.55,format=0.05",
                    help="task family weights (e.g. 'math=0.10,word=0.30,tool=0.55,format=0.05')")
    ap.add_argument("--include-tau", action="store_true", help="do not filter tau-bench domain keywords from formatting")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--no-cudagraph", action="store_true")
    ap.add_argument("--engine-slots", type=int, default=None, help="override continuous-batch slots (auto-sized if omitted)")
    ap.add_argument("--sync-every", type=int, default=8, help="decode steps per GPU->CPU EOS/NaN sync")
    ap.add_argument("--loop-threshold", type=int, default=128, help="verbatim repeat length that aborts looping rollouts (score 0)")
    ap.add_argument("--no-continuous", action="store_true", help="disable continuous batching (use legacy generate_batch)")
    ap.add_argument("--no-offload-opt", action="store_true", help="keep AdamW state on GPU during rollouts/backward")
    ap.add_argument("--dyn-f-low", type=float, default=0.15, help="floor on 4p(1-p) before mastery taper")
    ap.add_argument("--dyn-p0", type=float, default=0.80, help="pass rate where cubic mastery taper begins")
    ap.add_argument("--dyn-k", type=float, default=3.0, help="exponent of mastery taper ((1-p)/(1-p0))^k")
    ap.add_argument("--dyn-f-hi", type=float, default=0.10, help="minimum weight multiplier once mastered")
    ap.add_argument("--dyn-max-gap", type=int, default=5, help="max steps any task family may go unsampled (0 disables)")
    ap.add_argument("--no-dynamic-balance", action="store_true", help="disable dynamic subtask balancing & keep static weights")
    ap.add_argument("--cooldown-steps", type=int, default=10, help="steps to cool down 0/G finite prompts (gsm8k/format)")
    ap.add_argument("--max-stale-steps", type=int, default=2, help="carry unfinished DAPO groups across up to N optimizer steps (0 disables)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.name:
        cfg.name = args.name
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.lr is not None:
        cfg.train.lr = args.lr
        cfg.train.lr_points = None
    if args.eval_every is not None:
        cfg.train.eval_every = args.eval_every
    if args.save_every is not None:
        cfg.train.save_every = args.save_every

    tok = Tok(cfg.tokenizer)
    set_seed(cfg.train.seed)
    with open(args.tools, encoding="utf-8") as fh:
        tools = json.load(fh)

    weights = _parse_rl_mix(args.rl_mix)
    max_prompt_tok = max(1024, cfg.model.seq_len - args.max_new)
    pool = NonAgenticTaskPool(
        tok=tok,
        tools=tools,
        weights=weights,
        seed=cfg.train.seed,
        max_prompt_tokens=max_prompt_tok,
        exclude_tau=not args.include_tau,
        dynamic_balance=not args.no_dynamic_balance,
        dyn_f_low=args.dyn_f_low,
        dyn_p0=args.dyn_p0,
        dyn_k=args.dyn_k,
        dyn_f_hi=args.dyn_f_hi,
        dyn_max_gap=args.dyn_max_gap,
        cooldown_steps=args.cooldown_steps,
    )
    print(f"[rl] task pool ready: mix={pool.weights} | gsm_train={len(pool.gsm_train)} "
          f"gsm_eval={len(pool.gsm_eval)} | fmt_train={len(pool.fmt_train)} fmt_eval={len(pool.fmt_eval)}")

    base = cfg.name
    run_name, run_dir, resuming = resolve_run(cfg.train.out_dir, base, new=args.new, run=args.run)
    cfg.name = run_name
    print(f"[rl] run {run_name} -> {run_dir} ({'resuming' if resuming else 'new'})")

    fit_rl(
        cfg=cfg,
        tok=tok,
        pool=pool,
        run_dir=run_dir,
        steps=cfg.train.steps,
        init_from=args.init_from,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        max_new=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        len_penalty=args.len_penalty,
        tool_penalty=args.tool_penalty,
        loss_norm=args.loss_norm,
        prompts_per_call=args.prompts_per_call,
        eval_every=cfg.train.eval_every,
        save_every=cfg.train.save_every,
        log_every=cfg.train.log_every,
        use_cudagraph=not args.no_cudagraph,
        use_continuous=not args.no_continuous,
        engine_slots=args.engine_slots,
        sync_every=args.sync_every,
        loop_threshold=args.loop_threshold,
        offload_opt=not args.no_offload_opt,
        max_stale_steps=args.max_stale_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
