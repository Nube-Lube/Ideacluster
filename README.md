# substrate

Base LLM + training stack for the idea-cluster project. Dense backbone only —
the idea cluster plugs in later (see `IDEA_CLUSTER.md`).

Stack: GQA + RoPE + RMSNorm + SwiGLU, pre-norm, tied embeddings, packed
sequences. bf16 autocast, grad checkpointing, fused or 8-bit AdamW, cosine LR,
atomic checkpoints with auto-resume, fixed heldout eval.

## Quickstart (Windows 11, RTX 5090)

```powershell
# 1. sanity check, zero downloads (~2-5 min)
python scripts\smoke_test.py

# 2. data (default 2 files = ~4.3 GB / ~1.5B tokens)  ->  data\raw\fineweb-edu\
python scripts\download_data.py            # add --files 6 for a 2-4B-token run (13 GB)

# 3. tokenizer (32k BPE)  ->  tokenizer.json
python scripts\train_bpe.py --vocab 32768

# 4. train
python scripts\train.py --config configs\debug.yaml      # 10 min, get the feel
python scripts\train.py --config configs\370m.yaml        # first real run
python scripts\train.py --config configs\1.4b.yaml        # ceiling for 32 GB
```

## Testing a trained model

```cmd
:: held-out loss + ppl on a fixed eval set (comparable across runs)
python scripts\eval.py --config configs\debug.yaml
python scripts\eval.py --config configs\180m.yaml --name sweep1b --data "data\holdout\*.parquet" --windows 128

:: free-run generation (single prompt, or interactive if --prompt omitted)
python scripts\generate.py --config configs\debug.yaml --prompt "The"
python scripts\generate.py --config configs\180m.yaml --name sweep1b --max-tokens 300

:: KV-cache correctness (cached incremental generation == full forward, greedy)
python scripts\generate.py --config configs\debug.yaml --selftest
```

- Both scripts auto-load the latest `ckpts\<name>\<name>_step*.pt`; pass
  `--ckpt <path>` to pick an older one.
- `eval.py` uses the *same* window-building as the trainer's in-run
  `heldout loss` lines, so numbers are directly comparable across runs and
  checkpoints as long as `--data`/`--windows` are identical.
- It also prints a preview of the hardest window + a data-sanity verdict -
  a fast way to catch a broken tokenizer (mojibake preview = bad tokenizer).

**Clean hold-out for scaling sweeps.** The default `heldout_glob` points inside
`data/raw`, i.e. the same files the model trains on - fine for debug, not for
comparable numbers. Reserve one file outside the train glob:

```cmd
mkdir data\holdout
move data\raw\fineweb-edu\sample\100BT\000_00000.parquet data\holdout\
```
and set `heldout_glob: ["data/holdout/*.parquet"]` in the config (or always
pass `--data "data\holdout\*.parquet"` to eval.py).

**Every sweep run gets a fresh `--name`.** `--steps` changes the schedule but
not the model config, so the config-hash guard does not fire - re-running with
the same name silently *resumes* the previous run instead of starting fresh.
`sweep05b`, `sweep1b`, `sweep2b`, `sweep4b` ... keeps checkpoints separate and
forces fresh starts.

**What to expect** (more tokens -> better text; don't panic at debug scale):

| stage | heldout loss | generation |
|---|---|---|
| debug (33M tokens, 13M params) | ~4.5-5.5 | word-shaped fragments, no grammar - normal |
| 180m @ 0.5B | ~4.1-4.4 | real words, loose bigrams, topic drift |
| 180m @ 1B | ~3.8-4.0 | phrase-level coherence, grammar-ish |
| 180m @ 2B | ~3.5-3.7 | mostly grammatical simple sentences |
| 180m @ 4B | ~3.3-3.5 | coherent paragraphs, confident factual nonsense |

Red flags: loss stuck > 7 or NaN; loss drops to ~1.5 suspiciously fast (byte
tokenizer, no merges - check `tokenizer.json` has real merges); generation
repeats one token forever (try temperature 0.8, not 0); preview is mojibake.

## Layout

```
substrate/          the package (model, data, trainer, config, tokenizer, ffns)
configs/            debug.yaml / 370m.yaml / 1.4b.yaml
scripts/            train.py, train_bpe.py, download_data.py, smoke_test.py,
                    generate.py (sampling + KV selftest), eval.py (held-out loss)
data/raw/           put .jsonl or .parquet anywhere under here (any depth)
data/smoke/         synthetic corpus for the smoke test
ckpts/              checkpoints (auto-resume: re-run the same command)
tokenizer.json      created by train_bpe.py
```

## Configs

| config | params (verified) | seq | tokens/step | rough 5090 speed* |
|---|---|---|---|---|
| debug | 12.9M | 512 | 16k | minutes |
| 180m | 176M | 1024 | 131k | ~15-25k tok/s |
| 370m | 372M | 1024 | 131k | ~8-13k tok/s |
| 750m | 719M | 2048 | 131k | ~4-7k tok/s |
| 1.4b | 1.42B | 2048 | 131k | ~2-3.5k tok/s; opt8bit + grad_ckpt |

*measure on your first run and extrapolate ~linearly in params; see README tuning notes.

Tokenizer vocab must be <= `model.vocab_size`. Re-run `train_bpe.py --vocab N`
if you change it.

## Notes

- **5090**: needs torch >= 2.7 with the cu128 index (see requirements.txt).
  Everything runs native Windows; no WSL required.
- **Resume is automatic** — same config + same run name continues from the last
  checkpoint. A changed model config is refused (config hash mismatch); use a
  new `--name` or delete the run folder.
- **Watch**: `step | loss | lr | tok/s` every 50 steps; `heldout loss | ppl` at
  eval intervals. Loss ~10.5 at init; <3.5 within the first hour on 370m.
- **Data budgeting**: FineWeb-Edu 100BT sample = 286 GB total (140 files;
  ~2.15 GB and ~0.75B tokens per file). `download_data.py --files N` pulls
  exactly N files. Tokens seen = steps x (micro_bs x grad_accum x seq_len);
  steps = target_tokens / 131k. Examples: 1B tokens = 7,630 steps; 4B = 30,500.
- **Where to get more data** (same loader, drop under `data/raw/`):
  FineWeb-Edu (default), DCLM, FineCode, OpenWebMath. Parquet or jsonl, any
  nesting, `.zst` jsonl also supported.
- **Idea cluster**: do not modify the backbone. Register a module and switch the
  config — see `IDEA_CLUSTER.md`.

## "No data files matched" triage

Interrupted HuggingFace downloads stay as `<name>.parquet.incomplete` - they are
NOT usable data and are ignored by the loader. `train.py` now preflights and
prints exactly what is on disk before building the model:

- `N interrupted (*.incomplete)` -> a download was cancelled; re-run
  `python scripts\download_data.py --files 2` - it resumes, not restarts.
- `0 of everything` -> run `download_data.py` first.
- files exist but glob misses -> they landed somewhere else; check the printed
  globs vs the actual path and fix `train_glob` in the config.
