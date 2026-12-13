r"""Sample text from a trained checkpoint (also: KV-cache selftest).

Usage (from the repo root, cmd.exe):
  python scripts/generate.py --config configs/debug.yaml
  python scripts/generate.py --config configs/debug.yaml --prompt "The"
  python scripts/generate.py --config configs/180m.yaml --name sweep1b --prompt "Once upon a time"

Checkpoint resolution: --ckpt <path> wins; --run N pins run <name>-N;
otherwise the newest folder under ckpts/ that holds a checkpoint.

--selftest compares cached incremental generation against a full forward
(greedy). They must agree token-for-token; this exercises the KV-cache
code path that training never touches.
"""
import argparse
import os
import sys

import numpy as np
import torch

import _bootstrap  # noqa: F401 - locates the substrate package
from _lastargs import parse_with_resume

from substrate.config import load_config
from substrate.tokenizer import Tok
from substrate.model import build_model, count_params
from substrate.utils import find_run_ckpt
from substrate.loopguard import add_guard_args, guard_from_args, guard_note


def strip_prefix(sd):
    """torch.compile'd checkpoints carry an _orig_mod. prefix; drop it."""
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k[len("_orig_mod."):]: v for k, v in sd.items()}
    return sd


def load_run(args):
    """Config + tokenizer + model + weights. Returns (cfg, tok, model, info)."""
    cfg = load_config(args.config)
    if getattr(args, "name", None):
        cfg.name = args.name
    tok = Tok(cfg.tokenizer)

    if getattr(args, "ckpt", None):
        path = args.ckpt
    else:
        path = find_run_ckpt(cfg.train.out_dir, cfg.name,
                             getattr(args, "run", None))
        if path is None:
            sys.exit(f"[gen] no checkpoint found under {cfg.train.out_dir} "
                     f"for {cfg.name}. Pass --ckpt <path> or train first.")

    model = build_model(cfg.model)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = strip_prefix(payload["model"])
    emb = sd.get("tok_emb.weight")
    if emb is not None and emb.shape[0] != cfg.model.vocab_size:
        sys.exit(f"[gen] {path} has a {emb.shape[0]:,}-token vocabulary but "
                 f"{args.config} builds {cfg.model.vocab_size:,}. Use the config "
                 f"the checkpoint was trained with: midtraining / post-training "
                 f"checkpoints (extended vocab, chat special tokens) need their "
                 f"stage config, e.g. configs/700m-mid-a.yaml.")
    model.load_state_dict(sd)
    model.eval()
    payload_step = payload.get("step")
    del payload, sd
    want_dtype = torch.float32 if getattr(args, "fp32", False) else None
    device = place_model(model, getattr(args, "device", "auto"), dtype=want_dtype)
    dtype_name = "bf16" if next(model.parameters()).dtype == torch.bfloat16 else "fp32"
    info = {"path": path, "step": payload_step, "device": device, "dtype": dtype_name}
    return cfg, tok, model, info


# Room left on the GPU beyond the weights: KV cache + activations + allocator
# slack. Generation is batch 1, so this is generous even at long contexts.
_CUDA_HEADROOM = 1.5 * 2**30


def _model_bytes(model, dtype=None) -> int:
    itemsize = torch.tensor([], dtype=dtype).element_size() if dtype is not None else None
    return sum(t.numel() * (itemsize if itemsize is not None else t.element_size())
               for t in list(model.parameters()) + list(model.buffers()))


def place_model(model, want: str = "auto", dtype=None) -> str:
    """Put the model on the GPU if it fits, else keep it on CPU / system RAM.

    want: "auto" (GPU when free VRAM covers weights + headroom), "cuda", "cpu".
    dtype: target dtype on CUDA (default torch.bfloat16; CPU stays fp32).
    Even when the free-memory check passes, a CUDA OOM while moving falls back
    to CPU instead of crashing (another process can grab VRAM in between)."""
    if want == "cpu" or not torch.cuda.is_available():
        if want == "cuda":
            print("[gen] --device cuda asked for, but CUDA is not available; using CPU")
        return "cpu"
    cuda_dtype = dtype if dtype is not None else torch.bfloat16
    need = _model_bytes(model, cuda_dtype) + _CUDA_HEADROOM
    if want == "auto":
        try:
            free, total = torch.cuda.mem_get_info()
        except RuntimeError as e:          # a full GPU can fail context creation
            print(f"[gen] CUDA unusable ({str(e).splitlines()[0]}); using CPU + system RAM")
            return "cpu"
        if free < need:
            print(f"[gen] GPU has {free / 2**30:.1f} GiB free of {total / 2**30:.1f}, "
                  f"model needs ~{need / 2**30:.1f}; using CPU + system RAM "
                  f"(--device cuda to force)")
            return "cpu"
    try:
        model.to(device="cuda", dtype=cuda_dtype)
        return "cuda"
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e):
            raise
        if hasattr(model, "clear_decode_cache"):
            model.clear_decode_cache()
        model.to(device="cpu", dtype=torch.float32)
        torch.cuda.empty_cache()
        print("[gen] CUDA out of memory while loading; using CPU + system RAM")
        return "cpu"


def generate_safe(model, info, ids, **kw):
    """model.generate on info["device"]; on a CUDA OOM mid-generation (long
    prompt, growing KV cache, something else took the VRAM) move the model to
    CPU for the rest of the session and retry once there."""
    try:
        return model.generate(ids.to(info["device"]), **kw)
    except torch.cuda.OutOfMemoryError:
        if info["device"] != "cuda":
            raise
        if hasattr(model, "clear_decode_cache"):
            model.clear_decode_cache()
        model.to(device="cpu", dtype=torch.float32)
        torch.cuda.empty_cache()
        info["device"] = "cpu"
        info["dtype"] = "fp32"
        print("[gen] CUDA out of memory during generation; moved the model to "
              "CPU + system RAM for the rest of this session (slower)")
        return model.generate(ids.to("cpu"), **kw)


def encode_prompt(tok, cfg, prompt, device):
    ids = tok.encode(prompt)
    if len(ids) == 0:
        ids = np.array([tok.eos_id], dtype=np.int64)
    ids = ids[-cfg.model.seq_len:]  # keep inside the trained context window
    return torch.from_numpy(np.asarray(ids, dtype=np.int64)).unsqueeze(0).to(device)


def run_generate(model, tok, cfg, prompt, args, info, guard=None):
    t = encode_prompt(tok, cfg, prompt, info["device"])
    out = generate_safe(
        model, info, t, max_new_tokens=args.max_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p, eos_id=tok.eos_id,
        repetition_penalty=args.repetition_penalty, guard=guard)
    gen_ids = torch.cat(out).view(-1).tolist() if out else []
    text = tok.decode(gen_ids) if gen_ids else ""
    print("-" * 64)
    print(f"{prompt}\u2550{text}")   # heavy line marks where the model takes over
    print("-" * 64)
    if guard_note(guard):
        print(f"[gen] {guard_note(guard)}")
    return gen_ids


def selftest(model, tok, cfg, device, n=24):
    """Greedy cached generation must match a full (uncached) forward."""
    prompt = "The history of science shows"
    ids = encode_prompt(tok, cfg, prompt, device)
    L0 = ids.shape[1]
    out = model.generate(ids, max_new_tokens=n, temperature=0.0, eos_id=None)
    seq = torch.cat([ids] + out, dim=1)
    with torch.no_grad():
        full = model(seq)  # single causal forward, no cache
    pred = full[:, L0 - 1:-1, :].argmax(-1).squeeze(0)  # predicts tokens L0..L0+n-1
    got = seq[0, L0:]
    n_ok = int((pred == got).sum())
    ok = n_ok == n
    print(f"[gen] KV-cache selftest: {'PASS' if ok else 'FAIL'} "
          f"({n_ok}/{n} positions match full forward)")
    if not ok:
        bad = (pred != got).nonzero().flatten().tolist()[:5]
        for i in bad:
            print(f"  pos {i}: cached picked {got[i].item()} "
                  f"({tok.decode([got[i].item()])!r}), full forward wanted "
                  f"{pred[i].item()} ({tok.decode([pred[i].item()])!r})")
    return ok


def main():
    ap = argparse.ArgumentParser(description="generate from a trained checkpoint")
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None, help="run name (default: config's name)")
    ap.add_argument("--ckpt", default=None, help="explicit .pt path (default: latest)")
    ap.add_argument("--run", type=int, default=None,
                    help="run index under ckpts/ (default: newest run with a checkpoint)")
    ap.add_argument("--prompt", default=None,
                    help="prompt text; omit for interactive mode")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="penalize tokens already in prompt/output "
                         "(1.0 = off; 1.1-1.3 typical)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="auto = GPU if the model fits in free VRAM, else CPU + RAM")
    ap.add_argument("--fp32", action="store_true",
                    help="keep weights in fp32 on CUDA instead of bf16")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--selftest", action="store_true",
                    help="run the KV-cache-vs-full-forward check and exit")
    add_guard_args(ap)
    args = parse_with_resume(ap, "generate")

    if args.seed is not None:
        torch.manual_seed(args.seed)

    cfg, tok, model, info = load_run(args)
    n_params = count_params(model)["total"]
    print(f"[gen] ckpt {info['path']} (step {info['step']}) "
          f"| {n_params/1e6:.1f}M params | {info['device']}/{info['dtype']}")

    if args.selftest:
        ok = selftest(model, tok, cfg, info["device"])
        sys.exit(0 if ok else 1)

    print(f"[gen] sampling: temp={args.temperature} top_k={args.top_k} "
          f"top_p={args.top_p} rep_penalty={args.repetition_penalty} "
          f"max={args.max_tokens} tokens")

    guard = guard_from_args(args, tok)
    if args.prompt is not None:
        run_generate(model, tok, cfg, args.prompt, args, info, guard)
        return

    print("[gen] interactive mode: type a prompt, empty line or 'q' to quit")
    while True:
        try:
            line = input("prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() in ("q", "quit", "exit"):
            break
        run_generate(model, tok, cfg, line, args, info, guard)


if __name__ == "__main__":
    main()
