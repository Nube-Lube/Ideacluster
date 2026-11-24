"""Import a HuggingFace Qwen3 checkpoint into substrate.

    python scripts/convert_qwen.py                       # models/Qwen3-0.6B
    python scripts/convert_qwen.py --src models/Qwen3-0.6B --seq-len 1024
    python scripts/convert_qwen.py --ppl data/heldout/reddit/reddit-heldout.jsonl --windows 8

Writes two files and touches nothing else:

  configs/qwen3-0.6b.yaml                        substrate config for the model
  ckpts/qwen3-0.6b/qwen3-0.6b_step00000000.pt    step-0 checkpoint (weights only,
                                                 stamped with cfg_hash + data mix)

After that `python scripts/train.py --config configs/qwen3-0.6b.yaml` continues
training from Qwen's own weights, and generate.py / eval.py / chat.py work as
usual. Re-running the converter overwrites both (it says so first).

WHAT IS AND IS NOT CONVERTED
---------------------------
Qwen3 and substrate are the same recipe (pre-norm, GQA, RoPE, RMSNorm eps 1e-6,
SwiGLU, tied embeddings), so the mapping is one-to-one except for three things
this script handles explicitly:

  head_dim   Qwen3-0.6B is d_model 1024 with 16 heads and head_dim 128, so
             q_proj is 1024 -> 2048. model.head_dim (0 = d_model/n_heads)
             carries that; the old code assumed head_dim = d_model/n_heads.
  q/k norm   Qwen3 puts a per-head RMSNorm (q_norm/k_norm, size head_dim) on q
             and k before RoPE. model.qk_norm: true builds them.
  rope layout  HF rotates the halves (c, c + hd/2); substrate rotates adjacent
             pairs (2c, 2c+1). Same math under a permutation of the head-dim
             axis, and q/k weights + q_norm/k_norm are permuted here to match
             model.rope_style (default "interleaved"; pass --keep-rope-layout to
             keep HF's halves and set rope_style: half instead).

NOT supported (the script refuses rather than importing something subtly
different): attention_bias, rope_scaling, sliding window attention, M-RoPE,
expert/MoE layers, and any hidden_act other than silu.

The tokenizer is NOT copied: the config points straight at
models/Qwen3-0.6B/tokenizer.json, and substrate inserts document boundaries by
id (its own <eos>; Qwen's  = 151643), so nothing about the BPE changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import _bootstrap  # noqa: F401 - locates the substrate package

import torch

from substrate.config import (DataConfig, ModelConfig, SubstrateConfig,
                              TrainConfig, config_stable_hash, load_config)
from substrate.data import _iter_files, mix_sources
from substrate.model import SubstrateLM
from substrate.tokenizer import Tok

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

# safetensors dtype code -> (torch dtype, itemsize)
_DTYPES = {"F64": (torch.float64, 8), "F32": (torch.float32, 4),
           "BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2),
           "I64": (torch.int64, 8), "I32": (torch.int32, 4),
           "I16": (torch.int16, 2), "I8": (torch.int8, 1),
           "U8": (torch.uint8, 1), "BOOL": (torch.bool, 1)}


# ------------------------------------------------------------- safetensors IO
def read_safetensors(path: str):
    """{name: tensor} for a single-file safetensors, without the dependency.

    The format is [u64 header length][JSON header][blob]. Every tensor is a
    contiguous slice of the blob, so one open() + one seek + one read per
    tensor is all it takes; torch.frombuffer then np.reshape would be a
    copy, so this uses the storage/fromblob equivalent.
    """
    with open(path, "rb") as f:
        head_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(head_len))
        out = {}
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            dtype, size = _DTYPES[spec["dtype"]]
            lo, hi = spec["data_offsets"]
            f.seek(8 + head_len + lo)
            raw = f.read(hi - lo)
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            count = 1
            for d in spec["shape"]:
                count *= d
            if dtype is torch.bool:
                t = t.to(torch.bool)
            else:
                t = t.view(dtype)
            out[name] = t.view(spec["shape"]) if spec["shape"] else t
    return out


# ----------------------------------------------------------------- rope layout
def hf_to_interleaved(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Rows of q_proj/k_proj (or a q_norm/k_norm vector, with n_heads=1).

    HF head order per head is [L0..Lh/2-1, H0..Hh/2-1] and rotates (c, c+h/2);
    substrate rotates (2c, 2c+1), i.e. wants [L0, H0, L1, H1, ...]. That is a
    transpose of the (2, head_dim/2) axes - done for every head at once.
    """
    d = w.shape[-1]
    return (w.view(n_heads, 2, head_dim // 2, d)
             .transpose(1, 2).reshape(n_heads * head_dim, d).contiguous())


def hf_vec_to_interleaved(w: torch.Tensor, head_dim: int) -> torch.Tensor:
    d = w.shape[-1]
    return w.view(2, head_dim // 2).transpose(0, 1).reshape(d).contiguous()


# --------------------------------------------------------------------- import
def model_from_hf_config(hf: dict) -> ModelConfig:
    unsupported = []
    if hf.get("attention_bias"):
        unsupported.append("attention_bias (substrate's q/k/v/o are bias-free)")
    if hf.get("hidden_act", "silu") != "silu":
        unsupported.append(f"hidden_act={hf.get('hidden_act')} (substrate is SwiGLU/silu)")
    if hf.get("rope_scaling"):
        unsupported.append(f"rope_scaling={hf.get('rope_scaling')}")
    if hf.get("use_sliding_window") or hf.get("sliding_window"):
        unsupported.append("sliding-window attention")
    if hf.get("model_type") not in ("qwen3", "qwen2"):
        unsupported.append(f"model_type={hf.get('model_type')}")
    if hf.get("num_experts") or hf.get("num_experts_per_tok"):
        unsupported.append("MoE")
    if unsupported:
        raise SystemExit("[qwen] refusing to import; unsupported in substrate:\n  - "
                         + "\n  - ".join(unsupported))
    return ModelConfig(
        d_model=hf["hidden_size"], n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"], n_kv_heads=hf["num_key_value_heads"],
        head_dim=int(hf.get("head_dim") or 0),
        seq_len=1024,                     # --seq-len overrides
        vocab_size=hf["vocab_size"],
        rope_theta=float(hf.get("rope_theta", 10000.0)),
        tie_embeddings=bool(hf.get("tie_word_embeddings", True)),
        rope_style="interleaved",         # --keep-rope-layout -> "half"
        qk_norm=True,                     # q_norm/k_norm exist in Qwen3
        attn_backend="cudnn_first",
        ffn="dense",
        ffn_kwargs={"hidden": int(hf["intermediate_size"])},
        nope_every=0,
    )


def convert_state_dict(hf: dict, sd: dict, m: ModelConfig, permute: bool):
    """HF tensor names -> substrate names. Returns (state_dict, notes)."""
    out, notes = {}, []
    hd = m.head_dim or m.d_model // m.n_heads

    out["tok_emb.weight"] = sd["model.embed_tokens.weight"]
    if m.tie_embeddings:
        # HF stores lm_head.weight as a second copy of the embedding for tied
        # models; substrate ties by sharing the tensor, so take one of them.
        out["lm_head.weight"] = out["tok_emb.weight"]
        if "lm_head.weight" in sd:
            notes.append("lm_head.weight: tied to tok_emb (HF stored a copy)")
    else:
        out["lm_head.weight"] = sd["lm_head.weight"]
    out["final_norm.weight"] = sd["model.norm.weight"]

    prefix = "model.layers."
    n_src = max(int(k[len(prefix):k.index(".", len(prefix))]) for k in sd
                if k.startswith(prefix)) + 1
    if n_src != m.n_layers:
        raise SystemExit(f"[qwen] checkpoint has {n_src} layers, config says {m.n_layers}")

    for i in range(m.n_layers):
        s, d = f"{prefix}{i}.", f"blocks.{i}."
        out[d + "attn_norm.weight"] = sd[s + "input_layernorm.weight"]
        out[d + "ffn_norm.weight"] = sd[s + "post_attention_layernorm.weight"]
        for dst, src in (("attn.wv.weight", "self_attn.v_proj.weight"),
                         ("attn.wo.weight", "self_attn.o_proj.weight"),
                         ("ffn.w_gate.weight", "mlp.gate_proj.weight"),
                         ("ffn.w_up.weight", "mlp.up_proj.weight"),
                         ("ffn.w_down.weight", "mlp.down_proj.weight")):
            out[d + dst] = sd[s + src]

        # q and k carry the rope layout in their row order, and q_norm/k_norm
        # scale exactly those head-dim axes - so all four move together.
        if permute:
            out[d + "attn.wq.weight"] = hf_to_interleaved(
                sd[s + "self_attn.q_proj.weight"], m.n_heads, hd)
            out[d + "attn.wk.weight"] = hf_to_interleaved(
                sd[s + "self_attn.k_proj.weight"], m.n_kv_heads, hd)
        else:
            out[d + "attn.wq.weight"] = sd[s + "self_attn.q_proj.weight"]
            out[d + "attn.wk.weight"] = sd[s + "self_attn.k_proj.weight"]
        for key in ("q_norm", "k_norm"):        # under self_attn, size head_dim
            src_key = s + "self_attn." + key + ".weight"
            if src_key in sd:
                src = sd[src_key]
                out[d + "attn." + key + ".weight"] = (
                    hf_vec_to_interleaved(src, hd) if permute else src)

    notes.append("q/k rows + q_norm/k_norm reordered: HF rope halves -> "
                 "substrate adjacent pairs"
                 if permute else "q/k left in HF half layout (rope_style: half)")
    return out, notes


# ----------------------------------------------------------------- file output
def write_config(src_dir: str, out_yaml: str, m: ModelConfig, seq_len: int,
                 name: str, overwrite: bool):
    if os.path.exists(out_yaml) and not overwrite:
        print(f"[qwen] keeping existing {out_yaml} (pass --overwrite to rewrite)")
        return
    tok_path = os.path.join(src_dir, "tokenizer.json")
    rel_src = os.path.relpath(src_dir, ROOT)
    text = f"""# Generated by scripts/convert_qwen.py from {rel_src}/config.json
# Qwen3: {m.n_layers} layers, d_model {m.d_model}, {m.n_heads}q/{m.n_kv_heads}kv
# heads of head_dim {m.head_dim} (!= d_model/n_heads = {m.d_model // m.n_heads}),
# per-head QK-norm on, SwiGLU {m.ffn_kwargs['hidden']}, embeddings tied,
# vocab {m.vocab_size}. Do not hand-edit the model block: the checkpoint's
# config hash has to keep matching it.
#
# Weights come from ckpts/{name}/{name}_step00000000.pt - train.py auto-resumes
# it, so this config plus that file is the whole import. The step-0 file is the
# pristine Qwen import: keep_last_k below is >1 so pruning does not eat it in
# the first few saves; copy it aside if you want it forever.
#
# To test an idea-cluster module: set ffn: idea_cluster (+ its ffn_kwargs) and
# start it as a NEW run (--new or a new name) - the config hash covers the
# model block, so a dense checkpoint cannot be resumed into a different module.
name: {name}
tokenizer: {os.path.relpath(tok_path, ROOT)}
model:
  d_model: {m.d_model}
  n_layers: {m.n_layers}
  n_heads: {m.n_heads}
  n_kv_heads: {m.n_kv_heads}
  head_dim: {m.head_dim}          # 0 would mean d_model/n_heads = {m.d_model // m.n_heads}
  seq_len: {seq_len}
  vocab_size: {m.vocab_size}
  rope_theta: {m.rope_theta!r}   # written as a float literal, not 1e+06
  tie_embeddings: {str(m.tie_embeddings).lower()}
  qk_norm: {str(m.qk_norm).lower()}
  rope_style: {m.rope_style}
  attn_backend: {m.attn_backend}   # cudnn_first|flash_first|efficient_first|default
  nope_every: {m.nope_every}
  ffn: dense
  ffn_kwargs: {{hidden: {m.ffn_kwargs['hidden']}}}
data:
  # One source so it runs out of the box. For the full reasoning pool, copy the
  # `mix:` block from configs/700m.yaml (same sources.yaml registry).
  train_glob: ["data/raw/**/*.parquet", "data/raw/**/*.jsonl"]
  heldout_glob: ["data/heldout/fineweb-edu/*.parquet"]
  mix:
    fineweb-edu: 1.0
  shuffle_buffer: 20000
  heldout_windows: 128
train:
  micro_bs: 8
  grad_accum: 4          # 8 x 4 x {seq_len} = {8 * 4 * seq_len:,} tok/step
  steps: 20000
  lr: 1.0e-4             # continued pretraining: far below a from-scratch run
  lr_schedule: cosine
  min_lr_pct: 0.1
  warmup_pct: 0.02
  weight_decay: 0.1
  bf16: true
  grad_ckpt: true
  compile: false
  eval_every: 1000
  log_every: 50
  save_every: 1000
  keep_last_k: 3
  seed: 1234
"""
    os.makedirs(os.path.dirname(out_yaml) or ".", exist_ok=True)
    with open(out_yaml, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"[qwen] wrote {out_yaml}")


def write_checkpoint(cfg: SubstrateConfig, sd: dict, out_pt: str, src_dir: str,
                     overwrite: bool):
    if os.path.exists(out_pt) and not overwrite:
        print(f"[qwen] keeping existing {out_pt} (pass --overwrite to rewrite)")
        return False
    # Everything the trainer's resume guards expect, so train.py picks this up
    # as run 0 of its own name instead of tripping a guard.
    sources = mix_sources(cfg.data)
    extra = {
        "cfg_hash": config_stable_hash(cfg),
        "data_mix": {s.name: round(s.weight, 6) for s in sources},
        "data_train_glob": list(cfg.data.train_glob),
        "data_files": {s.name: len(_iter_files(s.globs)) for s in sources},
        "data_salts": {s.name: i for i, s in enumerate(sources)},
        "imported_from": os.path.join(src_dir, "model.safetensors"),
    }
    os.makedirs(os.path.dirname(out_pt) or ".", exist_ok=True)
    torch.save({"step": 0, "model": sd, "opt": None,
                "rng": torch.get_rng_state(), "cfg_hash": extra["cfg_hash"],
                **extra}, out_pt)
    print(f"[qwen] wrote {out_pt} ({os.path.getsize(out_pt) / 1e6:.0f} MB, "
          f"step 0, weights only)")
    return True


# --------------------------------------------------------------------- checks
def check_ppl(cfg: SubstrateConfig, sd: dict, jsonl: str, windows: int,
              seq_len: int) -> float:
    """Mean CE of the IMPORTED substrate model on raw text.

    The only end-to-end proof that head_dim / qk_norm / rope_style came across
    right: a wrong rope layout or an unpermuted q_norm leaves the model
    coherent-but-confused, and this number shows it immediately. Measured for a
    correct Qwen3-0.6B import on this repo's data: ppl 18-38 over three
    512-token windows of data/heldout/reddit, 16.9 on the fineweb heldout at
    1024 tokens. Hundreds or worse means the conversion is wrong.
    """
    tok = Tok(cfg.tokenizer)
    from substrate.data import build_heldout
    from substrate.model import build_model
    ids = build_heldout([jsonl], tok, seq_len, "text", windows)
    if ids is None:
        raise SystemExit(f"[qwen] --ppl: no text read from {jsonl}")
    model = build_model(cfg.model)
    model.load_state_dict(sd)          # strict: also proves the shapes line up
    model.eval()
    with torch.no_grad():
        logits = model(ids)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.size(-1)),
        ids[:, 1:].reshape(-1), ignore_index=-100)
    print(f"[qwen] check: {ids.shape[0]}x{seq_len} windows of {jsonl} -> "
          f"loss {loss.item():.3f} | ppl {float(torch.exp(loss)):.1f} "
          f"\n[qwen]        reference for a correct import: 18-38 ppl on "
          f"data/heldout/reddit\n[qwen]        at this window size; hundreds "
          f"means the rope/qk_norm conversion is wrong")
    return float(loss)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join("models", "Qwen3-0.6B"),
                    help="directory holding config.json + model.safetensors")
    ap.add_argument("--name", default=None, help="run/config name (default: qwen3-0.6b)")
    ap.add_argument("--seq-len", type=int, default=1024,
                    help="training window (Qwen itself was trained to 40960; "
                         "substrate's data is packed to this length)")
    ap.add_argument("--attn-backend", default="cudnn_first",
                    choices=("cudnn_first", "flash_first", "efficient_first", "default"))
    ap.add_argument("--keep-rope-layout", action="store_true",
                    help="keep HuggingFace's half-split rope (rope_style: half) "
                         "and leave q/k rows as they are, instead of reordering "
                         "them to substrate's interleaved layout")
    ap.add_argument("--config-out", default=None)
    ap.add_argument("--ckpt-out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--ppl", default=None, metavar="JSONL",
                    help="after converting, score this text file with the "
                         "imported model (conversion sanity check)")
    ap.add_argument("--ppl-windows", type=int, default=8)
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    cfg_json = os.path.join(src, "config.json")
    st_file = os.path.join(src, "model.safetensors")
    if not os.path.isfile(cfg_json):
        raise SystemExit(f"[qwen] no {cfg_json}. Fetch the model first, e.g.:\n"
                         f"  pip install -U huggingface_hub && "
                         f"huggingface-cli download Qwen/Qwen3-0.6B "
                         f"--local-dir {args.src}")
    if not os.path.isfile(st_file):
        raise SystemExit(f"[qwen] no {st_file}")

    hf = json.load(open(cfg_json, encoding="utf-8"))
    m = model_from_hf_config(hf)
    m.seq_len = args.seq_len
    m.attn_backend = args.attn_backend
    if args.keep_rope_layout:
        m.rope_style = "half"
    name = args.name or os.path.basename(src.rstrip(os.sep)).lower().replace("_", "-")

    print(f"[qwen] {src}: {m.n_layers} layers, d_model {m.d_model}, "
          f"{m.n_heads}q/{m.n_kv_heads}kv heads x head_dim {m.head_dim or m.d_model // m.n_heads}, "
          f"vocab {m.vocab_size}, rope_theta {m.rope_theta:g}, qk_norm={m.qk_norm}, "
          f"tied={m.tie_embeddings}, rope_style -> {m.rope_style}")

    print(f"[qwen] reading {os.path.basename(st_file)} "
          f"({os.path.getsize(st_file) / 1e6:.0f} MB)...")
    sd = read_safetensors(st_file)
    permute = m.rope_style == "interleaved"
    out_sd, notes = convert_state_dict(hf, sd, m, permute)

    cfg_yaml = args.config_out or os.path.join(ROOT, "configs", f"{name}.yaml")
    out_pt = args.ckpt_out or os.path.join(ROOT, "ckpts", name,
                                           f"{name}_step00000000.pt")
    cfg = SubstrateConfig(name=name, tokenizer=os.path.relpath(
        os.path.join(src, "tokenizer.json"), ROOT), model=m,
        data=DataConfig(), train=TrainConfig())
    write_config(src, cfg_yaml, m, args.seq_len, name, args.overwrite)

    # Re-read what we just wrote so the checkpoint is stamped with the hash of
    # the file train.py will actually load (not of this in-memory guess).
    cfg = load_config(cfg_yaml)
    write_checkpoint(cfg, out_sd, out_pt, src, args.overwrite)
    for n in dict.fromkeys(notes):
        print(f"[qwen]   {n}")

    # Strict shape check against the real module - free, and it turns a silent
    # architecture mismatch into an error right here.
    model = SubstrateLM(cfg.model)
    model.load_state_dict(out_sd)     # raises on any missing/unexpected key
    n = sum(p.numel() for p in model.parameters())
    print(f"[qwen] substrate build ok: {n / 1e6:.1f}M parameters, "
          f"{len(out_sd)} tensors loaded strict")

    if args.ppl:
        ppl_file = args.ppl if os.path.isabs(args.ppl) else os.path.join(ROOT, args.ppl)
        check_ppl(cfg, out_sd, ppl_file, args.ppl_windows, cfg.model.seq_len)
    print(f"[qwen] next: python {os.path.join('scripts', 'train.py')} "
          f"--config {os.path.relpath(cfg_yaml, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
