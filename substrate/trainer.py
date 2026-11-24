"""Trainer: bf16 autocast, grad accumulation, grad checkpointing, fused/8-bit
AdamW, cosine schedule, heldout eval, atomic checkpoints with auto-resume."""
from __future__ import annotations

import dataclasses
import json
import os
import time

import numpy as np
import torch

from .config import SubstrateConfig, config_stable_hash
from .data import (PackedPretrainDataset, SFTPackDataset, build_heldout,
                   mix_sources, require_train_data, sft_collate, _iter_files)
from .graceful import InterruptGuard
from .model import build_model, count_params
from .utils import lr_at, param_groups, set_seed, save_ckpt, latest_ckpt, load_ckpt, unwrap


def build_optimizer(model, cfg):
    groups = param_groups(model, cfg.train.weight_decay)
    if cfg.train.opt8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(groups, lr=cfg.train.lr, betas=cfg.train.betas,
                                       eps=cfg.train.adam_eps)
        except ImportError:
            print("[trainer] bitsandbytes not available; using fused AdamW")
    if cfg.train.fused_adam and torch.cuda.is_available():
        return torch.optim.AdamW(groups, lr=cfg.train.lr, betas=cfg.train.betas,
                                  eps=cfg.train.adam_eps, fused=True)
    return torch.optim.AdamW(groups, lr=cfg.train.lr, betas=cfg.train.betas,
                             eps=cfg.train.adam_eps)


@torch.no_grad()
def eval_heldout(model, heldout, device, amp):
    """Mean CE over fixed heldout windows. Returns (loss, ppl)."""
    if heldout is None:
        return None, None
    model.eval()
    losses = []
    for i in range(0, heldout.shape[0], 8):
        batch = heldout[i:i + 8].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(batch)
        shift_logits = logits[:, :-1].float()
        shift_ids = batch[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_ids.reshape(-1))
        losses.append(loss.item() * batch.shape[0])
    model.train()
    n = heldout.shape[0]
    loss = sum(losses) / n
    return loss, float(np.exp(loss))


def lm_loss(model, ids, labels, amp: bool):
    """Forward + next-token CE as ONE function, so torch.compile can fuse the
    loss into the graph. Compiling only the model leaves the CE eager, which
    materializes a full fp32 copy of the [B, L, vocab] logits (~2 GB at
    8 x 2048 x 32k) plus its gradient.

    labels: the ids themselves for pretraining, or SFT labels with -100 on
    masked (prompt/pad) positions. Shifted here: position t predicts t+1.
    """
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(ids)
    logits = logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
        ignore_index=-100)


def _fmt_mix(mix) -> str:
    """'fineweb-edu 67% / reddit-curated 33%' for one-line reporting."""
    if not mix:
        return "(no mix - single corpus over train_glob)"
    total = sum(mix.values()) or 1.0
    return " / ".join(f"{k} {100*v/total:.0f}%" for k, v in
                      sorted(mix.items(), key=lambda kv: -kv[1]))


def _tb_writer(cfg, quiet=False):
    """SummaryWriter at <tb_dir>/<name>, or None (disabled or tensorboard missing)."""
    if not cfg.train.tensorboard:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as e:
        if not quiet:
            print(f"[trainer] tensorboard unavailable ({e}); "
                  f"run: pip install tensorboard")
        return None
    logdir = os.path.join(cfg.train.tb_dir, cfg.name)
    os.makedirs(logdir, exist_ok=True)
    return SummaryWriter(logdir)


def fit(cfg: SubstrateConfig, tokenizer, quiet=False, interrupt=None):
    # ---- preflight: fail in <1s with a readable report, before any GPU work
    require_train_data(cfg.data)
    sft_mode = bool(cfg.data.sft_chat_glob)
    if sft_mode:
        chat_files = _iter_files(cfg.data.sft_chat_glob)
        if not chat_files:
            print(f"[trainer] SFT chat globs matched no files: "
                  f"{cfg.data.sft_chat_glob}\n"
                  f"  build them first: see the SFT section of the README")
            raise SystemExit(2)
        if not quiet:
            print(f"[trainer] sft mode: {len(chat_files)} chat file(s), "
                  f"chat share {cfg.data.sft_chat_share:.0%}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg.train.bf16 and device == "cuda"
    set_seed(cfg.train.seed)

    model = build_model(cfg.model).to(device)
    model.grad_ckpt = cfg.train.grad_ckpt and device == "cuda"
    # Compile the forward+loss function rather than the model: the loss is
    # fused into the graph, and `model` stays a plain module (clean
    # checkpoint keys, eager heldout eval).
    loss_fn = lm_loss
    if cfg.train.compile and hasattr(torch, "compile") and device == "cuda":
        try:
            loss_fn = torch.compile(lm_loss)
        except Exception as e:
            print(f"[trainer] compile skipped: {e}")
    if not quiet:
        print(json.dumps(count_params(model), indent=2))
        native_gqa = any(b.attn.native_gqa for b in model.blocks)
        mc = cfg.model
        print(f"[trainer] device={device} amp={amp} grad_ckpt={model.grad_ckpt} "
              f"attn={'cudnn+gqa' if native_gqa else 'sdpa-default'} "
              f"(attn_backend={mc.attn_backend})")
        print(f"[trainer] attention: head_dim="
              f"{mc.head_dim or mc.d_model // mc.n_heads} "
              f"rope_style={mc.rope_style} qk_norm={mc.qk_norm} "
              f"nope_every={mc.nope_every}")

    opt = build_optimizer(model, cfg)
    heldout = build_heldout(cfg.data.heldout_glob, tokenizer, cfg.model.seq_len,
                            cfg.data.text_key, cfg.data.heldout_windows)
    if heldout is not None and not quiet:
        print(f"[trainer] heldout: {tuple(heldout.shape)} windows")
    elif heldout is None and not quiet:
        print("[trainer] WARNING: heldout glob matched nothing - eval disabled")

    if sft_mode:
        doc_globs = list(cfg.data.train_glob)
        train_ds = SFTPackDataset(
            cfg.data.sft_chat_glob, doc_globs, tokenizer,
            seq_len=cfg.model.seq_len, chat_len=cfg.data.sft_chat_len,
            chat_share=cfg.data.sft_chat_share,
            shuffle_buffer=cfg.data.shuffle_buffer, seed=cfg.train.seed)
        loader = torch.utils.data.DataLoader(
            train_ds, batch_size=cfg.train.micro_bs,
            num_workers=cfg.data.num_workers, pin_memory=(device == "cuda"),
            drop_last=True, persistent_workers=cfg.data.num_workers > 0,
            collate_fn=sft_collate)
    else:
        sources = mix_sources(cfg.data)
        if not quiet and len(sources) > 1:
            print("[trainer] data mix (share of training tokens):")
            for s in sorted(sources, key=lambda s: -s.weight):
                print(f"    {s.weight:6.1%}  {s.name}")
        train_ds = PackedPretrainDataset(cfg.data.train_glob, tokenizer, cfg.model.seq_len,
                                         cfg.data.text_key, cfg.data.shuffle_buffer,
                                         seed=cfg.train.seed, sources=sources)
        loader = torch.utils.data.DataLoader(
            train_ds, batch_size=cfg.train.micro_bs, num_workers=cfg.data.num_workers,
            pin_memory=(device == "cuda"), drop_last=True,
            persistent_workers=cfg.data.num_workers > 0)

    # ------- schedule length: steps or tokens -> steps
    per_step_tokens = cfg.train.micro_bs * cfg.train.grad_accum * cfg.model.seq_len
    total_steps = cfg.train.steps
    if total_steps is None and cfg.train.tokens:
        total_steps = max(1, cfg.train.tokens // per_step_tokens)
    total_steps = int(total_steps)

    # ------- resume
    run_dir = os.path.join(cfg.train.out_dir, cfg.name)
    start_step = 0
    last = latest_ckpt(run_dir, cfg.name)
    cfg_hash = config_stable_hash(cfg)
    # What the data mix actually IS this session, recorded in the checkpoint so
    # a resume can't silently swap corpora. The config hash only covers the
    # model, so without this two runs of the same config are indistinguishable.
    if sft_mode:
        want_mix = {"sft-chat": round(cfg.data.sft_chat_share, 6),
                    "sft-doc": round(1.0 - cfg.data.sft_chat_share, 6)}
    else:
        want_mix = {s.name: round(s.weight, 6) for s in sources}
    ckpt_extra = {"cfg_hash": cfg_hash, "data_mix": want_mix,
                  "data_train_glob": (list(cfg.data.sft_chat_glob) +
                                      list(cfg.data.train_glob)) if sft_mode
                  else list(cfg.data.train_glob)}
    # file count per source: a recorded read position only means something
    # while the source's file list is the one it was recorded against
    data_files = ({} if sft_mode else
                  {s.name: len(_iter_files(s.globs)) for s in sources})
    if data_files:
        ckpt_extra["data_files"] = data_files
    carried_state = {}   # positions of sources dropped from the mix, kept for later
    if last is None and cfg.train.init_from:
        if not os.path.isfile(cfg.train.init_from):
            print(f"[trainer] --init-from found no file: {cfg.train.init_from}")
            raise SystemExit(2)
        pl = torch.load(cfg.train.init_from, map_location="cpu", weights_only=False)
        unwrap(model).load_state_dict(pl["model"], strict=True)
        if not quiet:
            print(f"[trainer] init: weights from {cfg.train.init_from} "
                  f"(source step {pl.get('step', '?')}); optimizer starts fresh")
    if last:
        payload = load_ckpt(last, model, opt)
        if payload.get("cfg_hash") != cfg_hash:
            print(f"[trainer] config changed since checkpoint ({last}); refusing to mix. "
                  f"Pass --new for a fresh run, or delete {run_dir}.")
            raise SystemExit(1)
        had_mix = payload.get("data_mix")
        if had_mix is None and not getattr(cfg, "assume_mix", False):
            # This checkpoint was written before the mix was recorded, so we
            # cannot prove the corpus matches. Refuse rather than risk
            # continuing a run on a different dataset than it started with.
            print(f"[trainer] {last} predates mix recording, so its corpus is "
                  f"unknown.\n"
                  f"    continuing would train it on THIS run's mix "
                  f"({_fmt_mix(want_mix)}), which may not be what it used.\n"
                  f"  If you know it used this mix, re-run with --assume-mix "
                  f"(it gets recorded from here on).\n"
                  f"  Otherwise pass --mix with the mix it actually used.")
            raise SystemExit(1)
        if had_mix is None:
            print(f"[trainer] --assume-mix: adopting {_fmt_mix(want_mix)} for "
                  f"{last}; it will be recorded in every checkpoint from now on.")
        elif {k: round(float(v), 6) for k, v in had_mix.items()} != want_mix:
            if sft_mode or not getattr(cfg, "change_mix", False):
                print(f"[trainer] data mix changed since checkpoint ({last}); refusing.\n"
                      f"    checkpoint: {_fmt_mix(had_mix)}\n"
                      f"    config:     {_fmt_mix(want_mix)}\n"
                      f"  Resume it with its original mix (--mix ...), pass "
                      f"--change-mix to switch this run to the new mix on purpose, "
                      f"or pass --new to start a fresh run.")
                raise SystemExit(1)
            if not quiet:
                names = list(dict.fromkeys(list(had_mix) + list(want_mix)))
                print(f"[trainer] --change-mix: switching the data mix at step "
                      f"{payload['step']}")
                for n in names:
                    a, b = float(had_mix.get(n, 0.0)), float(want_mix.get(n, 0.0))
                    tag = ("new" if n not in had_mix else
                           "dropped" if n not in want_mix else "")
                    print(f"    {n:28s} {a:6.1%} -> {b:6.1%}  {tag}")
        start_step = payload["step"] + 1
        if not quiet:
            print(f"[trainer] resumed from {last} at step {start_step}")
        # Data position. Without this the stream restarts from the top with
        # the same seed and replays exactly the documents already trained on.
        data_state = payload.get("data_state")
        if data_state and not sft_mode:
            # keep each source on the shuffle seed it was recorded with: older
            # checkpoints salted by position in the mix they were saved with
            salts = payload.get("data_salts")
            if salts is None and had_mix is not None:
                salts = {n: i for i, n in enumerate(had_mix)}
            train_ds.salts = dict(salts) if salts is not None else None
            rec_files = payload.get("data_files") or {}
            for n in list(data_state):
                if n not in data_files:
                    carried_state[n] = data_state[n]
                elif n in rec_files and rec_files[n] != data_files[n]:
                    if not quiet:
                        print(f"[trainer] data: {n} has {data_files[n]} files now vs "
                              f"{rec_files[n]} when recorded - restarting its read "
                              f"position (its file order changed)")
                    data_state = {k: v for k, v in data_state.items() if k != n}
        if data_state and cfg.data.num_workers == 0:
            train_ds.resume_state = data_state
            if not quiet:
                print("[trainer] data: continuing from the recorded read position "
                      f"({', '.join(f'{k} {v:,} rows' for k, v in data_state.items())})")
        else:
            # No recorded position (older checkpoint, or worker processes whose
            # streams the trainer can't observe): a fresh shuffle order at
            # least avoids a step-for-step replay of the start of the run.
            train_ds.seed = cfg.train.seed + start_step
            if not quiet:
                why = ("num_workers > 0" if data_state else
                       "checkpoint has no data position")
                print(f"[trainer] data: {why} - reshuffling (seed "
                      f"{train_ds.seed}) instead of replaying from the top")

    if not quiet:
        print(f"[trainer] total_steps={total_steps} "
              f"({per_step_tokens} tok/step, ~{total_steps * per_step_tokens / 1e9:.2f}B tokens)")

    writer = _tb_writer(cfg, quiet)
    if writer is not None:
        if not quiet:
            print(f"[trainer] tensorboard: {os.path.join(cfg.train.tb_dir, cfg.name)} "
                  f"(view: tensorboard --logdir {cfg.train.tb_dir})", flush=True)
        writer.add_text("config",
                        "```json\n" + json.dumps(dataclasses.asdict(cfg),
                                                 indent=2, default=str) + "\n```")

    def _with_data(extra):
        """Checkpoint extras + the data read position (main-process streams
        only; with workers the positions live in other processes)."""
        state = train_ds.data_state() if cfg.data.num_workers == 0 else None
        if state and carried_state:
            state = {**carried_state, **state}
        return {**extra, "data_state": state} if state else extra

    if not sft_mode:
        ckpt_extra["data_salts"] = train_ds.data_salts()

    model.train()
    it = iter(loader)
    t0 = time.perf_counter()  # monotonic: immune to wall-clock jumps
    tokens_seen = start_step * per_step_tokens
    best_held = float("inf")
    log = []

    guard = interrupt if interrupt is not None else InterruptGuard(quiet=quiet)
    guard.install()
    paused = False

    for step in range(start_step, total_steps):
        if guard.requested:
            p = save_ckpt(run_dir, cfg.name, step, model, opt, cfg, _with_data(ckpt_extra))
            if not quiet:
                print(f"  saved {p}", flush=True)
            paused = True
            break
        lr = lr_at(step, total_steps, cfg.train)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)

        # ---- accumulate micro-batches
        accum_loss = 0.0
        for _ in range(cfg.train.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            if sft_mode:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                xb, labels = b["ids"], b["labels"]
            else:
                xb = batch.to(device, non_blocking=True)
                labels = xb  # pretraining ids are never -100
            loss = loss_fn(model, xb, labels, amp)
            (loss / cfg.train.grad_accum).backward()
            accum_loss += loss.detach()

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()

        loss_v = accum_loss.item() / cfg.train.grad_accum
        tokens_seen += per_step_tokens
        log.append({"step": step, "loss": loss_v, "lr": lr})

        if writer is not None:
            writer.add_scalar("train/loss", loss_v, step + 1)
            writer.add_scalar("train/lr", lr, step + 1)
            writer.add_scalar("train/grad_norm", float(gnorm), step + 1)
            writer.add_scalar("train/tokens_seen", tokens_seen, step + 1)

        # ---- cadence
        if (step + 1) % cfg.train.log_every == 0:
            el = time.perf_counter() - t0
            tps = (step + 1 - start_step) * per_step_tokens / el
            if not quiet:
                print(f"step {step + 1:6d} | loss {loss_v:6.3f} | lr {lr:.2e} | "
                      f"{tps:8.0f} tok/s | elapsed {el / 60:5.1f}m", flush=True)
            if writer is not None:
                writer.add_scalar("train/tokens_per_sec", tps, step + 1)
                writer.flush()  # bound event loss if the run is interrupted

        if (step + 1) % cfg.train.eval_every == 0 or step + 1 == total_steps:
            h, ppl = eval_heldout(model, heldout, device, amp)
            if h is not None:
                if not quiet:
                    print(f"  heldout loss {h:6.3f} | ppl {ppl:7.1f}", flush=True)
                best_held = min(best_held, h)
                if writer is not None:
                    writer.add_scalar("eval/heldout_loss", h, step + 1)
                    writer.add_scalar("eval/heldout_ppl", ppl, step + 1)
                    writer.add_scalar("eval/best_heldout_loss", best_held, step + 1)
                    writer.flush()

        if (step + 1) % cfg.train.save_every == 0 or step + 1 == total_steps:
            p = save_ckpt(run_dir, cfg.name, step + 1, model, opt, cfg, _with_data(ckpt_extra))
            if not quiet:
                print(f"  saved {p}", flush=True)

    guard.restore()
    if writer is not None:
        writer.close()
    if not quiet:
        if paused:
            print(f"[trainer] paused cleanly at step {start_step + len(log)} "
                  f"({os.path.basename(p)}); re-run this command to resume "
                  f"from there", flush=True)
        else:
            print(f"[trainer] done. best heldout loss: "
                  f"{best_held if best_held < float('inf') else 'n/a'}")
    return model, log
