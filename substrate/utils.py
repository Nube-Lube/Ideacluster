"""Seed, schedule, param groups, checkpoint IO."""
from __future__ import annotations

import glob
import os
import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_at(step: int, total_steps: int, cfg) -> float:
    """Linear warmup -> cosine to min_lr_pct*lr."""
    warmup = max(1, int(cfg.warmup_pct * total_steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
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
        "model": (model.module if hasattr(model, "module") else model).state_dict(),
        "opt": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "cfg_hash": extra.get("cfg_hash") if extra else None,
    }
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


def load_ckpt(path: str, model, optimizer=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(payload["model"])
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
