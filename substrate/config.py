"""Config system: one dataclass tree + YAML loading + stability hash.

The hash is stored inside checkpoints so a resume with a changed model config
fails loudly instead of corrupting state.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    # transformer core
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16          # query heads
    n_kv_heads: int = 4        # GQA: kv heads < n_heads
    seq_len: int = 1024
    vocab_size: int = 32768
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    # head_dim 0 = d_model // n_heads (the original, "square" attention).
    # Set it explicitly for models that break that identity, e.g. Qwen3-0.6B:
    # d_model 1024, 16 heads, head_dim 128 -> q_proj 1024->2048.
    head_dim: int = 0
    # "interleaved" = frequency c rotates (2c, 2c+1)  [what substrate trained
    # with]      "half"        = HuggingFace/Qwen halves (c, c+hd/2)
    rope_style: str = "interleaved"
    # Per-head RMSNorm on q and k before RoPE (Qwen3). Adds blocks.*.attn.q_norm
    # / .k_norm parameters, so it is part of the config hash.
    qk_norm: bool = False
    # SDPA backend preference: cudnn_first | flash_first | efficient_first |
    # default. Which kernel actually wins differs between the Windows and
    # Linux torch builds, so measure tok/s and pick per machine.
    attn_backend: str = "cudnn_first"

    # pluggable token-level module. "dense" = standard SwiGLU FFN.
    # The idea cluster registers its own name later (see IDEA_CLUSTER.md).
    ffn: str = "dense"
    ffn_kwargs: Dict[str, Any] = field(default_factory=dict)

    # positional encoding: 0 = RoPE in every layer; 4 = noPE every 4th layer
    # (3 RoPE : 1 noPE, the SmolLM3 pattern).
    nope_every: int = 0


@dataclass
class DataConfig:
    train_glob: List[str] = field(default_factory=lambda: ["data/train/*.jsonl"])
    heldout_glob: List[str] = field(default_factory=lambda: ["data/heldout/*.jsonl"])
    text_key: str = "text"
    shuffle_buffer: int = 50000     # docs
    num_workers: int = 0            # >0 shards files across workers
    heldout_windows: int = 256      # fixed eval set size (windows)

    # ---- weighted mixing (see configs/sources.yaml and scripts/mix_data.py)
    # mix maps a source NAME from the registry to a weight. Weights are
    # normalized at load, so 0.5/0.5 and 5/1 mean the same thing. Empty mix =
    # legacy single-corpus behaviour over train_glob.
    sources_file: str = "configs/sources.yaml"
    mix: Dict[str, float] = field(default_factory=dict)

    # ---- SFT stage (empty sft_chat_glob = plain pretraining mode)
    # chat rows are loss-masked turn pairs (scripts/sft_data.py); doc rows are
    # plain packed prose from train_glob, blended to fight forgetting.
    sft_chat_glob: List[str] = field(default_factory=list)
    sft_chat_share: float = 0.7
    sft_chat_len: int = 512


@dataclass
class TrainConfig:
    # batching / length of run (set exactly one of steps / tokens; both -> steps wins)
    micro_bs: int = 8
    grad_accum: int = 8
    steps: Optional[int] = 100000
    tokens: Optional[int] = None

    # optimization
    lr: float = 2.5e-3
    lr_schedule: str = "cosine"    # "cosine" | "constant" (flat after warmup)
    min_lr_pct: float = 0.10        # cosine floor as fraction of lr
    warmup_pct: float = 0.02
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    adam_eps: float = 1e-8

    # memory / speed knobs
    bf16: bool = True               # autocast on CUDA (ignored on CPU -> fp32)
    grad_ckpt: bool = True
    opt8bit: bool = False           # bitsandbytes AdamW8bit (recommended >= ~1B params on 32GB)
    fused_adam: bool = True         # torch fused AdamW on CUDA
    compile: bool = False           # torch.compile (off by default; try on 5090)

    # cadence
    eval_every: int = 1000
    log_every: int = 50
    save_every: int = 5000
    keep_last_k: int = 2

    # tensorboard: one event dir per run at <tb_dir>/<name> (same lifecycle as
    # ckpts/<name>: resume re-opens the same dir, --name isolates runs)
    tensorboard: bool = True           # false = no event files at all
    tb_dir: str = "runs"               # view: tensorboard --logdir <tb_dir>

    seed: int = 1234
    out_dir: str = "ckpts"

    # --init-from <ckpt>: load model WEIGHTS only into a fresh run (SFT start)
    init_from: Optional[str] = None


@dataclass
class SubstrateConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    name: str = "run"
    tokenizer: str = "tokenizer.json"   # local path or "hf:<hub id>"


def _build(dc: type, d: Dict[str, Any]):
    """Construct dataclass `dc` from dict `d`, ignoring unknown keys.
    Numeric strings like '1e-3' (valid YAML 1.1 footgun: 1e-3 without a dot
    is a str) are coerced to the field's declared type."""
    names = {f.name for f in dataclasses.fields(dc)}
    clean = {k: v for k, v in d.items() if k in names}
    hints = {f.name: f.type for f in dataclasses.fields(dc)}
    for k, v in list(clean.items()):
        if isinstance(v, str):
            t = hints.get(k)
            try:
                if t is int or t == "int":
                    clean[k] = int(float(v))
                elif t is float or t == "float":
                    clean[k] = float(v)
                elif t is bool or t == "bool":
                    low = v.strip().lower()
                    if low in ("true", "yes", "on"):
                        clean[k] = True
                    elif low in ("false", "no", "off"):
                        clean[k] = False
            except (TypeError, ValueError):
                pass  # let the dataclass raise its own clearer error
    if dc is TrainConfig and "betas" in clean and isinstance(clean["betas"], list):
        clean["betas"] = tuple(clean["betas"])
    return dc(**clean)


def load_config(path: str) -> SubstrateConfig:
    import yaml
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    cfg = SubstrateConfig(
        name=raw.get("name", "run"),
        tokenizer=raw.get("tokenizer", "tokenizer.json"),
        model=_build(ModelConfig, raw.get("model", {})),
        data=_build(DataConfig, raw.get("data", {})),
        train=_build(TrainConfig, raw.get("train", {})),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: SubstrateConfig) -> None:
    m, t = cfg.model, cfg.train
    d = cfg.data
    assert m.d_model % m.n_heads == 0, "d_model must divide n_heads"
    assert m.n_heads % m.n_kv_heads == 0, "n_heads must divide into n_kv_heads groups (GQA)"
    assert m.seq_len >= 64
    assert m.nope_every >= 0, "model.nope_every must be >= 0"
    assert m.head_dim >= 0, "model.head_dim must be >= 0 (0 = d_model // n_heads)"
    assert m.head_dim % 2 == 0, "model.head_dim must be even (RoPE pairs dims)"
    assert m.rope_style in ("interleaved", "half"), (
        f"model.rope_style must be 'interleaved' or 'half', got {m.rope_style!r}")
    assert m.attn_backend in ("cudnn_first", "flash_first", "efficient_first",
                              "default"), (
        f"model.attn_backend must be cudnn_first|flash_first|efficient_first"
        f"|default, got {m.attn_backend!r}")
    assert t.steps is None or t.tokens is None or t.steps is not None, "set steps or tokens, not both goals"
    if t.steps is None and t.tokens is None:
        raise ValueError("set train.steps or train.tokens")
    assert 0.0 <= t.min_lr_pct <= 1.0 and 0.0 <= t.warmup_pct < 0.5
    assert t.lr_schedule in ("cosine", "constant"), (
        f"train.lr_schedule must be 'cosine' or 'constant', got {t.lr_schedule!r}")
    # Mix weights are normalized at load time, so only the sign matters here;
    # that the names actually exist is checked by require_train_data (the
    # preflight) so config.py stays free of the sources-file dependency.
    for name, w in (d.mix or {}).items():
        if w <= 0:
            raise ValueError(f"data.mix[{name!r}] must be > 0, got {w}")


def config_stable_hash(cfg: SubstrateConfig) -> str:
    """Hash of the model-affecting parts (data/train cadence excluded)."""
    model = dataclasses.asdict(cfg.model)
    # Fields added after the original hash: omit each one at its default so
    # checkpoints written before the field existed still resume.
    for field_name, default in (("nope_every", 0), ("head_dim", 0),
                                ("rope_style", "interleaved"),
                                ("qk_norm", False)):
        if model.get(field_name) == default:
            model.pop(field_name, None)
    # Attention kernel choice changes speed, not the model: never hashes.
    model.pop("attn_backend", None)
    payload = {
        "model": model,
        "seq_len": cfg.model.seq_len,
        "version": 1,
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
