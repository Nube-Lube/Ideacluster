"""Standard benchmarks for a substrate checkpoint, through lm-evaluation-harness.

    python scripts/bench.py --config configs/700m.yaml \
        --ckpt ckpts/backup/sub700m-0_step00070000.pt --limit 500

    python scripts/bench.py --config configs/700m.yaml --ckpt <file> \
        --tasks gsm8k --num-fewshot 5 --limit 100      # generation task

Scores multiple-choice tasks by log-likelihood of each option, exactly as
lm-eval does for HF models (acc and length-normalized acc_norm), so numbers
compare with published small-model results. Runs on CPU by default so it never
competes with a training run for the GPU; --device cuda when the GPU is free.
Results also go to --out as JSON (default bench/<ckpt name>.json).

Constant-LR checkpoints score below what the same weights reach after the LR
decays, but comparisons between checkpoints of one run are valid. Default
tasks: arc_easy arc_challenge piqa sciq hellaswag openbookqa. Needs
`pip install lm-eval` (task data downloads from the HF hub on first use).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import _bootstrap  # noqa: F401 - locates the substrate package

from substrate.config import load_config
from substrate.model import build_model
from substrate.tokenizer import Tok

try:
    from lm_eval.api.model import LM
except ImportError:          # the module still imports; main() explains
    LM = object

DEFAULT_TASKS = "arc_easy,arc_challenge,piqa,sciq,hellaswag,openbookqa"


class SubstrateEval(LM):
    """lm-eval model wrapper around a SubstrateLM + Tok."""

    def __init__(self, model, tok, seq_len: int, device: str = "cpu",
                 batch_size: int = 8):
        if LM is not object:
            super().__init__()
        self.model = model
        self.tok = tok
        self.seq_len = int(seq_len)
        self._dev = device
        self.bs = int(batch_size)
        self.amp = device.startswith("cuda")

    # ---- helpers
    def _enc(self, s: str):
        return [int(x) for x in self.tok.encode(s)]

    def _pair(self, context: str, continuation: str):
        """Context / continuation token ids, split the way lm-eval's HF model
        does: trailing spaces of the context move to the continuation, and the
        continuation is what the whole string adds after the context."""
        n = len(context) - len(context.rstrip())
        if n:
            continuation = context[-n:] + continuation
            context = context[:-n]
        whole = self._enc(context + continuation)
        ctx = self._enc(context)
        cont = whole[len(ctx):]
        if not ctx:
            ctx = [self.tok.eos_id]      # nothing to condition on: start a document
        return ctx, cont

    @torch.no_grad()
    def _logprobs(self, seqs):
        """seqs: list of (ctx_ids, cont_ids). Returns [(sum logprob, greedy)].
        Right-padded batches: with causal attention padding at the end cannot
        change any earlier position."""
        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]) - len(seqs[i][1]))
        for b0 in range(0, len(order), self.bs):
            idx = order[b0:b0 + self.bs]
            rows, spans = [], []
            for i in idx:
                ctx, cont = seqs[i]
                full = (ctx + cont)[-(self.seq_len + 1):]
                inp = full[:-1]
                rows.append(inp)
                spans.append((len(inp) - len(cont), len(cont), full[-len(cont):]))
            width = max(len(r) for r in rows)
            x = torch.full((len(rows), width), self.tok.eos_id, dtype=torch.long)
            for j, r in enumerate(rows):
                x[j, :len(r)] = torch.tensor(r)
            x = x.to(self._dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                logits = self.model(x)
            logp = F.log_softmax(logits.float(), dim=-1)
            for j, i in enumerate(idx):
                start, n, target = spans[j]
                lp = logp[j, start:start + n]
                t = torch.tensor(target, device=lp.device)
                total = lp.gather(1, t[:, None]).sum().item()
                greedy = bool((lp.argmax(-1) == t).all().item())
                out[i] = (total, greedy)
        return out

    # ---- lm-eval API
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        return self._logprobs([self._pair(*r.args) for r in requests])

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
        res = []
        for r in requests:
            (string,) = r.args
            windows = [make_disjoint_window(w) for w in get_rolling_token_windows(
                token_list=self._enc(string), prefix_token=self.tok.eos_id,
                max_seq_len=self.seq_len, context_len=1)]
            res.append(sum(lp for lp, _ in self._logprobs(
                [(list(c), list(t)) for c, t in windows])))
        return res

    @torch.no_grad()
    def generate_until(self, requests, disable_tqdm: bool = False):
        res = []
        for r in requests:
            context, kw = r.args
            until = kw.get("until") or []
            if isinstance(until, str):
                until = [until]
            max_new = int(kw.get("max_gen_toks", 256))
            ids = self._enc(context)[-(self.seq_len - max_new):] or [self.tok.eos_id]
            x = torch.tensor([ids], device=self._dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                out = self.model.generate(x, max_new_tokens=max_new, temperature=0.0,
                                          eos_id=self.tok.eos_id)
            text = self.tok.decode(torch.cat(out).view(-1).tolist()) if out else ""
            for stop in until:
                if stop and stop in text:
                    text = text[:text.index(stop)]
            res.append(text)
        return res


def load_model(cfg_path: str, ckpt: str, device: str):
    cfg = load_config(cfg_path)
    tok = Tok(cfg.tokenizer)
    model = build_model(cfg.model)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in payload["model"].items()}
    model.load_state_dict(sd)
    model.eval().to(device)
    return cfg, tok, model, payload.get("step")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="the checkpoint's config (model block + tokenizer)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--limit", type=float, default=None,
                    help="examples per task (int) or fraction (<1); omit for all")
    ap.add_argument("--num-fewshot", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    ap.add_argument("--seq-len", type=int, default=0,
                    help="context for scoring; 0 = the config's seq_len")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if LM is object:
        print("[bench] lm-eval is not installed: venv\\Scripts\\python -m pip install lm-eval")
        return 2
    from lm_eval import simple_evaluate
    from lm_eval.utils import make_table

    if args.device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    cfg, tok, model, step = load_model(args.config, args.ckpt, args.device)
    seq_len = args.seq_len or cfg.model.seq_len
    lm = SubstrateEval(model, tok, seq_len, args.device, args.batch_size)
    limit = args.limit
    if limit is not None and limit >= 1:
        limit = int(limit)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"[bench] {args.ckpt} (step {step}) on {args.device}, context {seq_len}, "
          f"tasks {tasks}, limit {limit}")
    t0 = time.perf_counter()
    results = simple_evaluate(model=lm, tasks=tasks, num_fewshot=args.num_fewshot,
                              limit=limit, batch_size=args.batch_size,
                              log_samples=False, bootstrap_iters=1000)
    out = args.out or os.path.join(
        "bench", os.path.splitext(os.path.basename(args.ckpt))[0] + ".json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ckpt": os.path.abspath(args.ckpt), "step": step, "limit": limit,
                   "num_fewshot": args.num_fewshot, "seq_len": seq_len,
                   "seconds": round(time.perf_counter() - t0, 1),
                   "results": results.get("results", {})}, f, indent=2, default=str)
    # lm-eval's table uses arrows a cp1252 Windows console cannot encode
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    print(make_table(results))
    print(f"[bench] wrote {out} ({time.perf_counter() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
