"""Seed, schedule, param groups, checkpoint IO."""
from __future__ import annotations

import glob
import os
import random

import numpy as np
import torch


def unwrap(model):
    """The plain SubstrateLM under DDP (.module) and torch.compile (._orig_mod).

    Checkpoints must hold unprefixed keys, or a compiled run's weights cannot
    be loaded by an uncompiled one (--init-from, eval.py, chat.py).
    """
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif isinstance(getattr(model, "module", None), torch.nn.Module):
            model = model.module
        else:
            return model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sched_value(spec, step: int) -> float:
    """A number, or a schedule [[step, value], ...]: linear between points,
    flat before the first and after the last."""
    if not isinstance(spec, (list, tuple)):
        return float(spec)
    pts = [(int(s), float(v)) for s, v in spec]
    if step <= pts[0][0]:
        return pts[0][1]
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if step <= s1:
            return v0 + (v1 - v0) * (step - s0) / (s1 - s0)
    return pts[-1][1]


def lr_at(step: int, total_steps: int, cfg) -> float:
    """Linear warmup, then cosine decay or a constant plateau.

    train.lr_schedule:
      "cosine"   - decay to min_lr_pct * lr by the final step (default)
      "constant" - hold lr flat for every step after warmup
    train.lr_points (when set) replaces all of that with an explicit
    piecewise-linear schedule over the GLOBAL step.
    """
    if getattr(cfg, "lr_points", None):
        return sched_value(cfg.lr_points, step)
    warmup = max(1, int(cfg.warmup_pct * total_steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    if getattr(cfg, "lr_schedule", "cosine") == "constant":
        return cfg.lr
    t = (step - warmup) / max(1, total_steps - warmup)
    import math
    cos = 0.5 * (1 + math.cos(math.pi * t))
    return cfg.lr * (cfg.min_lr_pct + (1 - cfg.min_lr_pct) * cos)


def param_groups(model, weight_decay: float):
    """Decay only 2-D matrices; norms/embeddings stay untouched (standard recipe)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "norm" in name or "tok_emb" in name or "lm_head" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": weight_decay},
    ]


def save_ckpt(out_dir: str, name: str, step: int, model, optimizer, cfg, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}_step{step:08d}.pt")
    payload = {
        "step": step,
        "model": unwrap(model).state_dict(),
        "opt": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "cfg_hash": extra.get("cfg_hash") if extra else None,
    }
    # merge everything else too, so callers can record anything they need to
    # recognise this checkpoint later (e.g. the data mix)
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic: never a half-written "latest"
    # prune, keep last k
    keep = getattr(cfg.train, "keep_last_k", 2)
    all_ck = sorted(glob.glob(os.path.join(out_dir, f"{name}_step*.pt")))
    for old in all_ck[:-keep]:
        try:
            os.remove(old)
        except OSError:
            pass
    return path


def latest_ckpt(out_dir: str, name: str):
    if not os.path.isdir(out_dir):
        return None
    cands = sorted(glob.glob(os.path.join(out_dir, f"{name}_step*.pt")))
    return cands[-1] if cands else None


def list_runs(out_dir: str, base: str):
    """Existing run folders for `base`: [(index, run_name, run_dir)], sorted.

    Numbered runs are `base-<n>` with index n; a legacy unnumbered folder
    (`base`, from before per-run folders) gets index -1 and sorts first.
    """
    runs = []
    if os.path.isdir(out_dir):
        for entry in os.listdir(out_dir):
            if not os.path.isdir(os.path.join(out_dir, entry)):
                continue
            if entry == base:
                runs.append((-1, entry, os.path.join(out_dir, entry)))
            elif entry.startswith(base + "-") and entry[len(base) + 1:].isdigit():
                runs.append((int(entry[len(base) + 1:]), entry,
                             os.path.join(out_dir, entry)))
    runs.sort(key=lambda r: r[0])
    return runs


def resolve_run(out_dir: str, base: str, new: bool = False, run: int | None = None):
    """Pick this training session's folder: (run_name, run_dir, resuming).

    Default auto-resumes the latest existing run (the legacy unnumbered
    folder counts when it is the only one); with no runs yet - or with
    new=True - the next number after the highest existing is used
    (`base-0` on an empty out_dir).

    run=<index> selects one explicitly, so you can resume an older run once a
    newer one exists: -1 is the legacy unnumbered folder, 0 is `base-0`, etc.
    """
    runs = list_runs(out_dir, base)
    if run is not None:
        for i, name, path in runs:
            if i == run:
                return name, path, True
        avail = ", ".join(f"{i} = {name}" for i, name, _ in runs) or "(none exist yet)"
        raise SystemExit(
            f"no run with index {run} for base {base!r} under {out_dir}.\n"
            f"  available: {avail}\n"
            f"  (list them with: python {os.path.join('scripts', 'train.py')} "
            f"--config <cfg> --list-runs)")
    if runs and not new:
        _, name, path = runs[-1]
        return name, path, True
    nxt = max((i for i, _, _ in runs if i >= 0), default=-1) + 1
    name = f"{base}-{nxt}"
    return name, os.path.join(out_dir, name), False


def find_run_ckpt(out_dir: str, base: str, run=None):
    """Latest checkpoint of run `base-<run>`, or of the newest run folder that
    actually contains one. None if nothing matches."""
    if run is not None:
        name = f"{base}-{run}"
        return latest_ckpt(os.path.join(out_dir, name), name)
    for _, name, path in reversed(list_runs(out_dir, base)):
        ck = latest_ckpt(path, name)
        if ck:
            return ck
    return None


_VOCAB_KEYS = ("tok_emb.weight", "lm_head.weight")


def grow_vocab_state(model_sd: dict, target_sd: dict):
    """Copy of `model_sd` whose vocab rows grow to the target's row count.

    Only the embedding / LM head may differ, and only by growing: old rows
    are copied, new rows start at the mean of the old ones (so a new token's
    logit starts at the average logit rather than at a random spike). With
    tied embeddings both keys hold the same tensor and grow identically.
    Returns (state_dict, (old_rows, new_rows)) or (state_dict, None).
    """
    out = dict(model_sd)
    grown = None
    for k in _VOCAB_KEYS:
        if k not in out or k not in target_sd:
            continue
        old, tgt = out[k], target_sd[k]
        if old.shape == tgt.shape:
            continue
        if old.shape[1:] != tgt.shape[1:] or old.shape[0] > tgt.shape[0]:
            raise ValueError(f"{k}: checkpoint {tuple(old.shape)} cannot grow into "
                             f"{tuple(tgt.shape)} (only extra vocab rows are allowed)")
        new = old.new_empty(tgt.shape)
        new[: old.shape[0]] = old
        new[old.shape[0]:] = old.float().mean(0).to(old.dtype)
        out[k] = new
        grown = (old.shape[0], tgt.shape[0])
    return out, grown


def grow_optimizer_state(opt_sd: dict, optimizer) -> dict:
    """Adam state from a smaller-vocab checkpoint, padded to this optimizer's
    parameter shapes: per-parameter tensors (exp_avg, exp_avg_sq) that are
    short on dim 0 get zero rows. Every other shape must already match."""
    params = [p for g in optimizer.param_groups for p in g["params"]]
    state = {}
    for idx, st in opt_sd["state"].items():
        p = params[int(idx)]
        st2 = {}
        for name, t in st.items():
            if torch.is_tensor(t) and t.dim() >= 1 and t.shape != p.shape:
                if t.shape[1:] != p.shape[1:] or t.shape[0] > p.shape[0]:
                    raise ValueError(f"optimizer state {name} of param {idx}: "
                                     f"{tuple(t.shape)} vs param {tuple(p.shape)}")
                pad = t.new_zeros((p.shape[0] - t.shape[0],) + tuple(t.shape[1:]))
                t = torch.cat([t, pad], 0)
            st2[name] = t
        state[idx] = st2
    return {"state": state, "param_groups": opt_sd["param_groups"]}


def load_ckpt(path: str, model, optimizer=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    unwrap(model).load_state_dict(payload["model"])
    if optimizer is not None and payload.get("opt"):
        try:
            optimizer.load_state_dict(payload["opt"])
        except ValueError:
            pass  # optimizer class changed between runs; fresh opt, resume weights only
    if torch.cuda.is_available() and payload.get("cuda_rng"):
        try:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        except Exception:
            pass
    if payload.get("rng") is not None:
        torch.set_rng_state(payload["rng"])
    return payload
