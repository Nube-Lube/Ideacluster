# sub700m training pipeline

The full plan for the 705M model, from pretraining to RL, and the reasons for
each decision. Agreed on 2026-11-26. One step is always 131,072 tokens.

## Model

| | |
|---|---|
| Parameters | about 705M (d_model 1536, 32 layers, FFN 3072) |
| Attention | 24 query / 8 KV heads (GQA), head_dim 64 |
| Positions | RoPE in 24 layers, no RoPE (NoPE) in every 4th layer (3, 7, ..., 31) |
| Vocab | 32,768 BPE (`tokenizer-mix32k.json`, digits split), grows to 32,832 at step 70k |
| Embeddings | tied input/output |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 |

## The pipeline

| Steps | Stage | Tokens | LR | Pretrain / SFT (token share) | Context | RoPE θ |
|---|---|---|---|---|---|---|
| 0 – 1.8k | pretraining warmup | 0.24B | 0 → 1e-3 | 100 / 0 | 2k | 10k |
| 1.8k – 70k | pretraining | 8.94B | 1e-3 flat | 100 / 0 | 2k | 10k |
| 70.0k – 71.5k | midtraining: format ramp (classical SFT only) | 0.20B | 1e-4 → 1e-3 over 500 steps, then flat | 100/0 → 60/40 | 2k | 10k |
| 71.5k – 72.5k | midtraining: context extension | 0.13B | 1e-3 | 60 / 40 (held) | 2k → 8k | 1M |
| 72.5k – 76k | midtraining: plateau | 0.46B | 1e-3 | 60/40 → 56/44 | 8k | 1M |
| 76k – 85k | midtraining: decay, short thinking | 1.18B | 1e-3 → 6.6e-4 | 56/44 → 46/54 | 8k | 1M |
| 85k – 100k | midtraining: decay, long thinking | 1.97B | 6.6e-4 → 1e-4 | 46/54 → 30/70 | 16k | 1M |
| 100k – 103k | post-training A | 0.39B | 1e-4 flat (cut at 103k: loss flat from ~101.5k) | 10 / 90 | up to 32k | 1M |
| 103k – 108k | post-training B | 0.66B | 1e-4 → 0 | 10 / 90 | up to 32k | 1M |
| after 108k | RL (GRPO) | budgeted in GPU-hours | about 1e-6, own optimizer | rollouts only | 8k – 32k | 1M |

Total trained tokens: about 14.2B (9.17B pretraining, 3.93B midtraining,
1.05B post-training), plus RL rollouts.

```
LR
1e-3 ┤   ┌──────────────────────────┐  ┌────────┐
     │  /                           │ /          \
     │ /                            │/            \
     │/                             ·              \            (linear)
1e-4 ┤                              ·               ──────┐
     │                              ·                      \___
   0 ┼──────────────────────────────┴──────┴───────┴──────┴────┴→ step
     0 1.8k                        70k   76k     85k     100k  108k
     └──────── pretraining ─────────┴──── midtraining ────┴─ post ┘
                                    ↑ 500-step re-warmup from 1e-4
```

### What changes at each boundary

| Step | Changes | Does not change |
|---|---|---|
| 70.0k | vocab +64 special tokens; document masking on; SFT share starts ramping; LR re-warmup over 500 steps | context (2k), RoPE θ, Adam state (carried over) |
| 71.5k | context 2k → 8k; RoPE θ 10k → 1M; arXiv upsampled | data mix, LR, Adam state |
| 72.5k | the 60/40 → 30/70 gradient starts | everything else |
| 76k | LR decay starts | everything else |
| 85k | context 8k → 16k; short-thinking traces → long-thinking traces | LR line, mix gradient, Adam state |
| 100k | post-training data and format; context up to 32k | LR line (continues from 1e-4), Adam state |
| 108k | RL: new optimizer, frozen reference model | — |

The Adam state carries across every boundary up to 108k, so each boundary is a
resume of one continuous run rather than a restart. New embedding rows start
with zero Adam state; with β2 = 0.95 their first updates stay at most about
1.1× normal size, so no special handling is needed.

## Data

### Pretraining (0 – 70k)
Steps 0 – 20k used the original mix (Procedural 25%, FineWeb 20%, arXiv
18.3%, OWM 16.7%, AlgStack 10%, SciCoding 10%). From step 20k, a broader mix
(see `configs/700m.yaml`): FineWeb-Edu 49% total, Cosmopedia 9, Wikipedia 5,
Natural Reasoning (pretraining half) 5, QASC corpus 2, Procedural 10,
ProofWriter 1, OWM 6, arXiv 3, AlgStack 4, SciCoding 6.

### Midtraining: the pretraining part

| Source | Share |
|---|---|
| FineWeb-Edu-2 | 30% |
| Procedural Pile | 15% |
| Proof-Pile-2 OpenWebMath | 13% |
| Nemotron Scientific Coding | 10% |
| Wikipedia (en) | 10% |
| Natural Reasoning (pretraining half) | 9% |
| Proof-Pile-2 arXiv | 8% |
| Proof-Pile-2 Algebraic Stack | 5% |

Dropped from pretraining: Cosmopedia (overlaps FineWeb and Wikipedia; no
agentic content), QASC corpus (plain science facts, not useful for agentic
work), original FineWeb-Edu files, ProofWriter.

Epochs per source over the whole plan (review of 2026-11-28, measured on
the full files): natural-reasoning-pt 1.65, fineweb-edu-2 1.34,
wikipedia-en 1.19, proofwriter 1.14 (1.83 counting rows read), the rest
below 1. An earlier estimate of "no source passes one epoch" came from
`mix_data.py` sampling the head of the first file, which undercounts the two
biggest sources by 1.5–1.9×. Up to about 4 epochs is harmless, so nothing is
capped; TensorBoard logs `data/<source>/epochs` for every source of the mixed
stream. Until 2026-11-28 every resume also skipped the documents in each
source's shuffle buffer (20,000 docs; for arXiv about 350M tokens per
resume), which is why rows read run ahead of tokens trained. Checkpoints now
store those rows' positions and a resume replays them
(`docs/optimizations.md`, "Exact resume").

### Midtraining: the SFT part
- **Sources:** about 15% high-quality human work, 85% chains of thought from
  concise frontier models. Agentic trajectories come only from models
  released from about April 2026 on. Domains are broad (research, customer
  assistance, robotics, game navigation, some math), and code is kept to a
  modest share.
- **Agentic share** of SFT rises from 15% to 50% across midtraining (about
  0.75B agentic tokens, 1.45B classical). Unique agentic data can be capped
  around 250M tokens and repeated about 3 times.
- **Trace length:** short-thinking traces in the 2k and 8k stages, long-thinking
  traces in the 16k stage. Small models learn better from shorter chains of
  thought (Li et al. 2025, "Small Models Struggle to Learn from Strong
  Reasoners"), so teachers are chosen for concision.
- **No telegraphic ("caveman") compression** of traces. Article dropping saves
  under about 7% of tokens and fights the fluent English learned in
  pretraining; the RL length penalty compresses reasoning instead, where
  accuracy allows.
- **Thinking is always on.** Every assistant turn has a think block. There is
  no no-think mode.
- **Expert answers without reasoning:** not wrapped in invented think blocks.
  Natural Reasoning stays a plain document source in the pretraining part;
  Cosmopedia is out of midtraining. Answer style comes from the final answers
  of real traces; in post-training, rejection sampling keeps the model's own
  reasoning only where it reaches the expert answer.

### Post-training (100k – 108k)
Light behavioral refinement: multi-turn chat, Q&A format, tool calls, frequent
search use (a 700M model cannot hold much knowledge), long agentic loops up
to 32k context. 10% pretraining mix against forgetting.

## Format and tokenizer
64 special tokens are appended (ids 32768 – 32831). The vocab becomes 32,832
(= 64 × 513, aligned for Tensor Cores). New embedding rows start at the mean
of the existing rows.

| Token | Use |
|---|---|
| `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>` | turn roles |
| `<|end|>` | end of turn (`<eos>` stays the document terminator) |
| `<|think|>`, `<|/think|>` | reasoning span in an assistant turn |
| `<|tool_call|>`, `<|/tool_call|>` | a tool call from the assistant |
| `<|reserved_9|>` … `<|reserved_63|>` | unassigned |

Special tokens are inserted by id only. Literal strings such as `<|think|>`
inside documents or user text stay plain text, so data cannot forge them.
Agent trajectories from other harnesses are re-rendered into this one format.

## Long context
- **Document masking** from step 70k: tokens attend only within their own
  document in a packed window, and position ids restart at 0 for each
  document. Packed SFT rows are masked the same way, for attention and loss.
  Without it, a 16k window of FineWeb (about 1.2k tokens per document) would be
  about 13 unrelated documents attending to each other.
- **RoPE θ** is raised once, 10k → 1M, at the 2k → 8k step and kept through
  16k and 32k, so there is one positional disruption instead of three.
  Precedents: Llama 2 Long 10k → 500k for 32k; Code Llama 10k → 1M at 16k;
  SmolLM3 50k → 2M for 32k (from its training YAMLs; the blog says 1.5M)
  and 5M for 64k. Only the 24 RoPE layers are affected.
- **Comparison with SmolLM3:** same NoPE pattern (every 4th layer) and
  document masking. SmolLM3 extended context after its full LR decay, at
  2e-5 (1/10 of peak); this run extends at peak LR, which is why the step-70k
  changes are staggered.

## RL (after 108k)
- **Algorithm:** GRPO with the Dr. GRPO corrections: no division by the
  group's reward std, and no per-response 1/|o| length normalization (use a
  fixed constant or total batch tokens, as in DAPO). Groups where every sample
  has the same correctness can be dropped (DAPO dynamic sampling).
- **LR:** about 1e-6 to 5e-6, its own optimizer, frozen reference model (or no
  KL term).
- **Tasks:** Reasoning Gym, plus agentic puzzles and games (Game of Life,
  rated chess puzzles, and others), with difficulty tiers calibrated on the
  end-of-midtraining checkpoint so pass rates sit between about 20% and 80%.
  ARC-AGI is out of reach at this size.
- **Rewards:** verifiable rewards first. Open-ended prompts are graded by a
  local judge of about 30B parameters (an MoE model, 4-bit), given reference
  answers.
- **Length penalty:** 2e-5 per token, on correct answers only, counting only
  tokens the model writes. Without the std division, two correct answers
  1,000 tokens apart differ by 0.02 in reward against about 0.5 for correct
  versus wrong.
- **Memory on one RTX 5090 (32 GB):** each RL step takes turns. Generate
  rollouts, then swap the judge's weights from pinned CPU RAM onto the GPU to
  grade, then swap it out and update the policy. Policy training state is
  about 11.3 GB (fp32 weights, grads, Adam). The rollout KV cache is 64 KiB
  per token (16 rollouts at 16k = 16 GB). The judge is about 17 – 19 GB.
- **OS:** RL runs on Linux. On Windows the driver spills VRAM into system RAM
  instead of failing (the "CUDA – Sysmem Fallback Policy" setting can turn
  this off).

## Evaluation
- **Per checkpoint:** lm-eval-harness multiple-choice tasks (ARC-E/C, PIQA,
  SciQ, HellaSwag, OBQA) plus GSM8K; exact match on held-out Procedural Pile
  problems; held-out Reasoning Gym tasks. Checkpoints at constant LR score
  below what the same weights reach after decay, but comparisons between
  checkpoints are valid.
- **Baseline:** the step-70k checkpoint, backed up before midtraining starts
  (`keep_last_k: 1` would otherwise delete it).
- **Final:** the τ-bench series (tool use with a simulated user). Training data
  stays out of its domains (airline, retail, telecom).
- **Contamination:** RL and SFT problems are deduplicated against every
  benchmark test set.

## Sampling: the loop guard
Small models trained on a bigger model's reasoning tend to repeat themselves.
`substrate/loopguard.py` adds two controls to `chat.py` and `generate.py`.
Both are off by default, and training never uses them.

| Flag | Default | Effect |
|---|---|---|
| `--dry` | 0 (off; try 0.8) | lowers the score of a token that would continue an exact copy |
| `--dry-allowed` | 24 | copied tokens that are free |
| `--dry-base` | 1.75 | penalty growth per extra copied token (capped at 30) |
| `--max-think` | 0 (off) | forces `<|/think|>` after this many reasoning tokens |

```
python scripts/chat.py --config configs/700m-mid-c.yaml --run 1 --tools scripts/chat_tools_example.json --temperature 0.7 --max-new 2048 --dry 0.8 --max-think 1024
```

- **What counts as a copy:** only text written in the current reply. Quoting
  the user or a tool result is free. Each special token starts a new section,
  so an answer may reuse what the reasoning drafted.
- **Never penalized:** special tokens and tool-call arguments.
- **No breaker characters.** Other DRY versions reset on newlines, quotes and
  so on, which lets loops containing them survive (arXiv 2610.24715).
- **Limits:** it stops exact copies, not going in circles with new words, and
  it does not catch the same tool call made again and again. The lasting fix
  is training.
- **Why not `--repetition-penalty`:** it hits every token already in the
  context, including `<|end|>`, so it can make stopping harder.
- The default numbers are guesses and have not been tuned on this model.
- Tests: `python scripts/test_loopguard.py`.

## Running it

| Stage | Config | Start from |
|---|---|---|
| pretraining | `configs/700m.yaml` (ends at 70,000) | the live run |
| midtraining A (2k) | `configs/700m-mid-a.yaml` | `ckpts/sub700m-0/sub700m-0_step00070000.pt` |
| midtraining B (8k) | `configs/700m-mid-b.yaml` | `ckpts/sub700m-mid-a-0/sub700m-mid-a-0_step00071500.pt` |
| midtraining C (16k) | `configs/700m-mid-c.yaml` | `ckpts/sub700m-mid-b-0/sub700m-mid-b-0_step00085000.pt` |
| post-training A (32k, constant 1e-4) | `configs/700m-post-a.yaml` | `ckpts/sub700m-mid-c-1/sub700m-mid-c-1_step00100000.pt` |
| post-training B (32k, taper to 0) | `configs/700m-post-b.yaml` | `ckpts/sub700m-post-a-0/sub700m-post-a-0_step00103000.pt` (A's final checkpoint) |

Each stage after pretraining:

```
python scripts/train.py --config configs/700m-mid-a.yaml --continue-from <start checkpoint>
```

`--continue-from` starts a new run that carries the weights, Adam state,
global step and every source's read position from the checkpoint; the
vocab may grow, and `seq_len` and `rope_theta` may change. Re-running the same
command later resumes the stage as usual. All schedules (LR, SFT share, mix
weights) are in global steps in `configs/700m-mid-base.yaml`, which every
stage extends.

Before step 70k:

1. `python scripts/extend_vocab.py` (already done: `tokenizer-mix32k-ext.json`).
2. Copy `sub700m-0_step00070000.pt` to `ckpts/backup/`.
3. Benchmark it: `python scripts/bench.py --config configs/700m.yaml --ckpt <it> --limit 500`.
4. `python scripts/test_midtrain.py --gpu` (compiled FlexAttention on CUDA;
   passed 2026-11-26; everything else is covered on CPU by
   `python scripts/test_midtrain.py`). Throughput, memory and time per stage
   are in `docs/optimizations.md`.
5. Write the SFT data with `scripts/sftprep/stage3.py` into
   `data/sft/mid/{2k,8k,16k}/<category>/` and `data/sft/post/<category>/`
   (`docs/sft-prep.md`). Each (context, category) is its own source in
   `configs/sources.yaml`, so the stage configs set category shares
   directly. Stage A is classical only; ARC-AGI is not used in midtraining.

TensorBoard shows `data/sft_share_scheduled` against `data/sft_share_actual`,
and `data/<source>/dropped_long` (conversations longer than the stage's
context).

## Decisions considered and rejected
- **A 90k-step pretraining run with an anneal.** Replaced by 70k steps of
  pretraining plus 30k steps of midtraining. The constant LR made the branch
  point free to choose.
- **RL during midtraining.** Policy-gradient updates at midtraining LRs
  (around 5e-4) would destabilize the model, and a model at step 70k scores
  near zero on hard tasks, so GRPO groups give no gradient.
- **Separate midtraining stages with a hard switch.** Replaced by a linear
  gradient of the SFT share, alongside the LR decay.
- **An extra LR step from 1e-4 to 5e-5 at the end of midtraining.** One
  straight line to 1e-4, then post-training continues to 0. Decaying to 0 and
  warming back up would undo part of the anneal.
- **Changing RoPE θ at every context stage.** One change, at 8k.
- **Invented "filler" think blocks for expert-answer data.** Hundreds of
  millions of teacher tokens for little gain, and a risk of teaching the model
  that its answer need not follow from its thinking.

## Open
- LR decay shape: linear for now; 1 − √t (Hägele et al. 2024) is a candidate
  ablation.
- RoPE θ: 1M chosen from precedent; 500k against 2M on the 180m model would
  settle it.
- Exact judge model, RL difficulty tiers, the agentic dataset list.
