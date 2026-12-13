# Speed and memory optimizations

Every throughput or memory optimization in the substrate trainer: what it is,
why it was needed, and what it measured. Companion to `docs/pipeline.md`.

**Setup for all numbers:** RTX 5090 (32 GB, sm120), Windows 11, torch
2.11.0+cu128 with triton-windows, the 705M model (`configs/700m.yaml`: d_model
1536, 32 layers, 24 query / 8 KV heads, SwiGLU 3072, tied embeddings), bf16,
compiled, 131,072 tokens per optimizer step. "Peak" is peak reserved VRAM.
The stage benchmarks (2026-11-26) used random weights and random tokens with
the real model, optimizer and loss. Their 2k baseline, 29.1k tok/s, matches
the live run, so they carry over to real training.

## Summary

| Optimization | Where | Effect |
|---|---|---|
| cuDNN-first attention with native GQA | `model.attn_backend`, `set_attn_backend` | ~12% faster steps at 2k, ~19% at 4k; avoids a 5× slower fallback |
| Compile forward + loss as one function | `trainer.lm_loss` | no eager fp32 copy of the logits (~2 GB at 8 × 2048 × 32k); makes micro_bs 4 without checkpointing fit |
| Gradient checkpointing off for pretraining | `configs/700m.yaml` | ~18% faster than checkpointing at the same tokens per step |
| Partial gradient checkpointing | `train.grad_ckpt_layers` | 16k: 16.5k → 23.0k tok/s (+39%); 32k: 16.5k → 17.5k |
| FlexAttention document masking | `doc_attention_mask` | masking at no measured cost (2k: 29.7k vs 29.1k unmasked) |
| Block mask built by a compiled kernel | `create_block_mask(_compile=True)` | never materializes the L × L mask (1G entries at 32k) |
| Static-shape positions and RoPE | `rope_for_positions` | one compile per stage, no recompiles |
| Fused AdamW, fp32 states | `train.fused_adam` | one kernel for the optimizer step; 8-bit Adam not needed at 705M |
| bf16 autocast | `train.bf16` | standard; fp32 master weights and loss |
| Batch shape per stage | stage configs | constant 131,072 tokens per step from 2k to 32k context |
| No host sync per micro-batch | `fit` loop | loss summed on the GPU, read once per step |
| Pinned memory, non-blocking copies | data loaders | input copy overlaps compute |
| Streaming parquet by row group | `data._read_parquet` | bounded RAM; resume skips rows using the parquet footer |
| Checkpoint retention | `train.keep_last_k: 1` | ~8.5 GB on disk instead of a growing pile |

## Attention

### cuDNN first, with native GQA

SDPA's stock kernel order is flash, memory-efficient, math, cuDNN. sm120 has
no flash kernel, so the memory-efficient (cutlass) kernel wins, and it cannot
do grouped-query attention without materializing 3 copies of K and V (24
query heads over 8 KV heads). Asking it for native GQA silently drops to the
reference math kernel, which is about 5× slower and uses about 16× the
attention memory.

cuDNN's Blackwell kernel does native GQA and is faster on its own. Per layer,
forward plus backward, micro-batch 4:

| Context | Memory-efficient | cuDNN |
|---|---|---|
| 2048 | 11.1 ms | 9.8 ms |
| 4096 | 28.4 ms | 23.0 ms |

That is about 12% less wall time per training step at 2k and 19% at 4k.
`set_attn_backend` reorders SDPA's priority through a private torch hook. Every
failure path leaves dispatch untouched, and the trainer prints which kernel it
got (`attn=cudnn+gqa`). The Linux torch build ships a different kernel set,
so `attn_backend` is a per-machine choice measured by tok/s. It is excluded
from the config hash, so switching never invalidates a run.

### FlexAttention for document masking

Midtraining packs documents and conversations into one window, and each must
attend only to itself (`docs/pipeline.md`, "Format and tokenizer"). SDPA
kernels take a dense mask or `is_causal`, not a per-document one, and a dense
boolean mask at 16k is 268M entries per sequence. So the masked path uses
FlexAttention with a `BlockMask` from `mask_mod = same document & causal`:

- **Block-sparse.** Tiles that lie wholly across a document boundary are
  skipped, so short documents make attention cheaper, not dearer.
- **Native GQA** (`enable_gqa=True`); K and V are never repeated.
- **Compiled lazily** on first use on CUDA. CPU tests run the eager version
  against a dense SDPA mask; both match each document run alone.
- **The block mask is built by a compiled kernel** (`_compile=True`). The
  eager builder evaluates the mask over all L × L pairs first, which is 1G
  entries at 32k.
- **Pretraining is untouched.** With no positions or mask passed, the model
  runs the original cuDNN path bit for bit.

Measured cost at 2k, micro-batch 4, no checkpointing:

| Path | tok/s | Peak |
|---|---|---|
| cuDNN, plain causal (live run) | 29.1k | 21.6 GB |
| FlexAttention, document mask, vocab 32,832 | 29.7k | 21.7 GB |

Neither the switch to FlexAttention nor the 64 extra vocabulary rows
(32,832 = 64 × 513, no longer a multiple of 128) cost anything measurable.
Compiling the flex kernels adds about a minute to each stage's first step.

### Positions as a static-shape tensor

`rope_for_positions` builds the RoPE table from `pos.shape[-1]`, not from
the largest position in the batch. The table's shape is then fixed per
stage, so torch.compile compiles once and never recompiles as documents
change length. Restarting positions per document costs nothing extra.

## Memory

### The loss compiled into the graph

`lm_loss` is one function: forward, slice, upcast to fp32, cross-entropy.
torch.compile compiles that function, not the model. Compiling only the
model leaves the cross-entropy eager, and eager materializes a full fp32 copy
of the `[B, L, vocab]` logits plus its gradient: about 2 GB at
8 × 2048 × 32k. Fused, the logits are consumed in the kernel that produces
them. Two side effects are wanted: the model stays a plain module, so
checkpoint keys are clean, and held-out evaluation runs eagerly with no
compile of its own.

This is what lets pretraining run micro-batch 4 without gradient
checkpointing.

### Gradient checkpointing: all, none, or some

Checkpointing a block drops its activations in the forward pass and
recomputes them in the backward pass, about a third more compute for that
block. Measured when `configs/700m.yaml` was set up (2k context, same tokens
per step):

| Setting | tok/s | Peak |
|---|---|---|
| micro_bs 8, all blocks checkpointed | 21.9k | 17.6 GB |
| micro_bs 2, none | 23.3k | 21.1 GB |
| **micro_bs 4, none (chosen)** | **25.9k** | **27.8 GB** |
| micro_bs 8, none | ~300 | 41 GB, spilled to system RAM |

The live run has since measured 29.1k tok/s at 21.6 GB with the same
settings. The gap to the table was not investigated.

Long context makes "none" impossible: at 16k a single sequence's activations
exceed the card. `train.grad_ckpt_layers: N` checkpoints only the first N
of the 32 blocks and keeps the rest, so memory can be spent until it is
nearly full. Every checkpointed block saves about 0.55 GB at 16k. Measured
at 16k, micro-batch 1, document mask (documents ~1.2k tokens):

| Blocks checkpointed | tok/s | Peak |
|---|---|---|
| all 32 | 16.5k | 14.9 GB |
| 20 | 19.9k | 22.2 GB |
| 16 | 21.4k | 24.4 GB |
| **12 (stage C)** | **23.0k** | **26.6 GB** |
| 8 | 25.0k | 28.9 GB |
| none | out of memory | over 30.2 GB |

With documents that fill the whole 16k window, 12 blocks gives 13.9k tok/s
against 10.8k for all 32. At 32k, attention dominates and the gain is
smaller:

| Blocks checkpointed, 32k | tok/s | Peak |
|---|---|---|
| all 32 | 16.5k | 20.4 GB |
| **28 (post-training)** | **17.5k** | **24.2 GB** |
| 24 | 18.6k | 28.6 GB (too close to 32) |

The gradients are identical either way; `scripts/test_midtrain.py` checks
that checkpointing all, some or no blocks gives the same gradients.

### Windows spills instead of failing

On Windows, CUDA allocations beyond the card silently spill into system RAM
and throughput collapses (to ~300 tok/s in the micro_bs 8 row above). Linux
raises `OutOfMemoryError`. So every benchmark here caps the process at 95% of
the card (`torch.cuda.set_per_process_memory_fraction(0.95)`): an overflow
becomes an error instead of a slow, plausible-looking run. Configs keep
at least 5 GB of headroom on top for the desktop and allocator fragmentation.
If a stage's tok/s collapses, the fix is one more checkpointed block group:
stage C's fallback is 16.

### Optimizer

Fused AdamW (`fused=True`) does the whole update in one kernel. Its fp32
states for 705M parameters (5.6 GB) fit, so `opt8bit` (bitsandbytes 8-bit
Adam) stays off; it is there for the 1.4B config.

## Keeping the GPU fed

- **Same tokens per step at every context length.** micro-batch ×
  accumulation × context is 131,072 in every stage (4 × 16 × 2k, 1 × 16 × 8k,
  1 × 8 × 16k, 1 × 4 × 32k). Gradient noise and the LR schedule mean the same
  thing across stages.
- **No host sync per micro-batch.** The loss is summed on the GPU
  (`loss.detach()`) and read with `.item()` once per optimizer step.
- **Pinned host memory and `non_blocking` copies**, so the next batch's copy
  overlaps the current step.
- **Streaming parquet reads.** Files are read one row group at a time, text
  column only, in 2,048-row batches, so RAM stays bounded for any corpus
  size. On resume, whole files are skipped by the row count in their footer,
  not by re-reading them.
- **`num_workers: 0`**, a deliberate trade. Single-process reading keeps the
  GPU fed from NVMe on this machine, and it is what makes data-position resume
  exact. More workers would shard files across processes and reshuffle on
  resume. The mixed midtraining stream requires 0.
- **Packing, not padding.** Pretraining documents are concatenated and cut
  into full windows. SFT conversations are packed first-fit into windows from
  a 64-conversation buffer; only the leftover tail of a window is padding, and
  it gets no loss.
- **Exact resume** (added 2026-11-28). A checkpoint stores each source's
  read position (`data_state`) and the positions of rows read but not yet
  trained on (`data_pending`): those sitting in the shuffle buffer, the SFT
  packing buffer and the window being built. A resume starts the cursor just
  before the oldest pending row and, up to the saved position, hands out
  only the pending ones, so nothing is skipped or repeated. The cost is one
  re-read from that oldest row (no tokenizing of the rows passed over).
  Before this, each resume skipped a whole buffer per source: 20,000 docs,
  about 350M tokens for arXiv. The one thing still not replayed is the
  partial window of a document source (under one window of tokens).
  Checkpoints from before the change have no `data_pending` and resume as
  before.
- **Token-capped shuffle buffer** (`data.shuffle_buffer_tokens`, 50M in
  midtraining). A buffer of 20,000 arXiv papers is 1.4 GB of RAM and a long
  re-read on resume; capped by estimated tokens (characters / 4) it holds
  about 2,800. Short-document sources still hit the document limit first.

## Per-stage throughput

| Stage | Context | Shape | Checkpointing | tok/s | Peak | Time |
|---|---|---|---|---|---|---|
| pretraining | 2k | 4 × 16 | none | 29.1k | 21.6 GB | live run |
| midtraining A | 2k | 4 × 16 | none | 29.7k | 21.7 GB | ~1.8 h |
| midtraining B | 8k | 1 × 16 | none | 28.1k | 21.3 GB | ~17.5 h |
| midtraining C | 16k | 1 × 8 | first 12 blocks | 13.9k – 23.0k | 26.6 GB | ~24 – 39 h |
| post-training | 32k | 1 × 4 | first 28 blocks | 17.5k* | 24.2 GB | ~17 h* |

The ranges run from documents of ~1.2k tokens to documents that fill the
window; real data falls in between. With every block checkpointed, stage C
would take 33 – 51 h.

\* With ~1.2k-token documents. Not measured with 28 blocks for full-window
documents; with all 32 that case ran 9.4k tok/s (~31 h).

Every stage's first step takes 1 – 1.5 minutes to compile.

## Checkpoints and disk

- **Atomic saves.** Each checkpoint is written to `.tmp` and renamed, so an
  interrupted save never leaves a half-written latest checkpoint.
- **`keep_last_k: 1`.** A checkpoint with Adam state is ~8.5 GB, ~17 GB
  briefly while the next one is written. Checkpoints worth keeping (step 70k,
  each stage's end) are copied to `ckpts/backup/` by hand.

## Inference and evaluation

- **Static KV cache + CUDA-graph decode** in `SubstrateLM.generate` and
  `SubstrateLM.generate_batch`: preallocated `[B, n_kv_heads, max_len, head_dim]`
  buffers (`StaticKVCache`), a shared RoPE table (`get_rope_table`), grouped-head
  GQA (`[B, n_kv_heads, n_rep, head_dim]`, avoiding `repeat_interleave` of K/V),
  and bucketed CUDA graphs (`256, 512, ..., max_len`) under `EFFICIENT_ATTENTION`.
  cuDNN's incremental `L=1` decode re-plans per KV length (`3.0 tok/s` eager on
  bf16), whereas grouped GQA + CUDA graphs hit **~133 – 168 tok/s** end-to-end
  in `chat.py` (with `--dry`, warm graph; up to **254 tok/s** pure decode at
  `kv_cap=512`), **1,716 agg tok/s** at `N=16`, and **2,978 agg tok/s** at
  `N=27` (`max_new=512`, early EOS retirement). `N=28` fits up to `16,384` KV
  (`29.47 GiB` peak reserved under the 95% cap, `738 agg tok/s` at full `16,384`
  KV). `generate.py` and `chat.py` default to `bf16` on CUDA (`--fp32` opts out)
  and fall back to `fp32` CPU on OOM. `scripts/test_generate.py` and
  `generate.py --selftest` verify parity against full forward.
- **Loop guard cost** (`substrate/loopguard.py`, CPU bookkeeping only): 0.7 µs
  per token with no repeats, 18 – 22 µs inside a loop (16,000 tokens). The GPU
  work for changing a token's score is not included. Each reply also reads the
  prompt ids back once.
- **Generation speed ceiling** on a 5090 (1,792 GB/s, every weight read once
  per token, 704.8M parameters): 636 tok/s in fp32, 1,271 in bf16 (used by
  `generate.py` and `chat.py` on CUDA), 2,542 at 8 bits.
- **Batched benchmark scoring** in `scripts/bench.py`: continuations are
  right-padded and scored in batches; results are identical to scoring one at
  a time (`scripts/test_bench.py`).

## Tried and not used

| Option | Why not |
|---|---|
| Memory-efficient attention kernel (SDPA default on sm120) | no native GQA; slower than cuDNN by 12 – 19% |
| Dense boolean mask for document masking on GPU | 268M entries per sequence at 16k; no block skipping |
| micro_bs 8 without checkpointing at 2k | 41 GB, spills on Windows |
| No checkpointing at 16k | out of memory |
| 8-bit Adam at 705M | not needed; fp32 states fit |
| `num_workers > 0` | breaks exact data resume; the loader is not the bottleneck |
