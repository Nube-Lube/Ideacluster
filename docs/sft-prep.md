# SFT data preparation

How the raw sources in `data/sft/raw/` (catalogue: `docs/sft-data.md`) become
the training folders `data/sft/mid/*` and `data/sft/post/` that
`configs/sources.yaml` points at. Three stages. Each writes a new folder and
never modifies the one before it, so every stage can be rerun, and reviewed,
on its own.

| Stage | Folder | Done by | Needs GPU |
|---|---|---|---|
| 1. normalize, count, mechanical filters | `data/sft/stage1/` | `scripts/sftprep/stage1.py` | no |
| 2. judge passes (quality, truncation, category, agreement) | `data/sft/stage2/` | local model, batched (vLLM / SGLang) | yes |
| 3. select, split, mix, write training files | `data/sft/mid/`, `data/sft/post/` | `scripts/sftprep/stage3.py`, `split.py` | no |

Review of all three: `docs/sft-review-rubric.md`. Generated data
(`docs/sft-generation-spec.md`) enters at stage 1 like any other source.

## The normalized record

One JSON object per line, in every stage:

```json
{"id": "...", "source": "writ-2k", "category": "agentic/support",
 "teacher": "Claude Opus 4.6" | null, "outcome": "success" | "failure" | null,
 "tools": [{"type": "function", "function": {"name", "description", "parameters"}}] | null,
 "messages": [
   {"role": "system", "content": "..."},
   {"role": "user", "content": "..."},
   {"role": "assistant", "content": "...", "thinking": "...",
    "tool_calls": [{"name": "...", "arguments": {...}}], "train": false},
   {"role": "tool", "content": "..."}],
 "meta": {...source-specific...},
 "stats": {"tokens", "train_tokens", "bucket", "n_assistant", "n_calls",
           "think_frac", "complete", "n_tool_errors"},
 "h_conv": "...", "h_prompt": "..."}
```

`messages` + `tools` is exactly what `substrate/chat_format.py` renders; the
rest is metadata. `stats.tokens` is the rendered length with the real
tokenizer, so `bucket` (`8k`, `16k`, `32k`, `over`) is the smallest context
the record fits.

Categories: `agentic/{general, assistant, support, search, coding, computer}`
and `classical/{human, reasoning, math, chat, instruct, writing, arc}`. An
adapter's default comes from its folder. Mixed sources set it per record
where the source says (benchmark name, config); stage 2 reclassifies the rest.

## Stage 1 (mechanical)

`python scripts/sftprep/stage1.py --category agentic --workers 4`

Per source, in `scripts/sftprep/agentic.py` and `classical.py`, an
adapter converts the raw rows. Stage 1 then drops, and counts, in this order:

| Reason | Rule |
|---|---|
| `parse_error` | the raw row is not valid JSON |
| `empty` | no messages after conversion |
| `no_trainable_assistant` | no assistant turn with loss (`segments()` is None) |
| `non_english` | more than 5% of letters in user + assistant text are CJK, Cyrillic, Arabic, Hebrew, Thai or Devanagari (tool output is not counted) |
| `mojibake` | 5 or more U+FFFD characters in user + assistant text |
| `duplicate` | same conversation hash as an earlier record of the same source |
| `failed_outcome` | the source labels the trajectory a failure. Written to `_failed/`, not discarded: RL and recovery mining can use it |

Not filtered in stage 1, only recorded: length (`bucket`), whether the trace
ends with a final answer (`complete`), the reasoning share (`think_frac`),
tool errors seen. Cross-source duplicates are counted by `--summarize` and
removed in stage 3, which decides which copy to keep.

Outputs: `<category>/<source>.jsonl`, `_failed/<source>.jsonl`,
`_reports/<source>.json` (counts, drop reasons with example ids, tokens and
rows per category and bucket, teachers, outcomes, 6 sample records) and
`_reports/SUMMARY.md`.

## Stage 2 (judge passes, local model)

Runs after step 70k, when the GPU is free of pretraining. One batched pass
per judge over stage 1 records; each judge reads a compact view of a record
(task, a trimmed middle, the final turns), not the whole trace, and returns
JSON. Outputs go to `data/sft/stage2/<category>/<source>.jsonl` as the stage
1 record plus a `judge` object:

```json
"judge": {"v": 1, "quality": 1-5, "truncated": bool, "category": "...",
          "agrees": true|false|null, "flags": ["..."], "note": "..."}
```

Judges (prompts versioned under `scripts/sftprep/judges/`, temperature 0):

1. **Quality, 1–5.** 5: correct, efficient, well reasoned, final answer
   addresses the request. 4: correct with minor waste. 3: usable but
   meandering or partly wrong. 2: mostly wrong, looping, or ignores the user.
   1: broken (garbage, wrong language, refuses a benign task). Flags:
   `hallucinated_tool_result`, `loop`, `ignores_tool_error`, `unsafe`,
   `identity_leak` (teacher names itself), `screenshot_dependent`,
   `placeholder_text`, `pii`.
2. **Truncated.** Does the trace stop mid-task, or end without addressing
   the request? (Segments of a chopped source are exempt.)
3. **Category.** One of the categories above, from the task and tools, not
   the source name. This is what makes the agentic split
   (30 general / 25 assistant / 13 coding / 13 support / 10 computer /
   9 search) possible on mixed sources.
4. **Agreement** (records with a reference answer, e.g. Stack Exchange
   questions answered by a model): does the final answer agree with the
   reference on substance?

Default keep rule for stage 3: `quality >= 4`, not truncated, no blocking
flag, `agrees != false`. Thresholds are per category so a thin category can
keep 3s; the choice is recorded in stage 3's manifest.

Cost: prefill dominates (the judge writes ~50 tokens). Judge only what can
be used: records in buckets a stage will train on, after stage 1.

## Stage 3 (select and write)

Decisions of 2026-11-28 (review findings 3–5):

- **No ARC-AGI in midtraining.** `classical/arc` is left out of every
  midtraining folder; its few records under 32k are an option for post-training.
- **Benchmark decontamination.** `scripts/sftprep/decontam.py` lists records
  whose system, user or assistant text shares a 13-word span (after
  lowercasing, words only) with any item of the benchmarks `bench.py` can
  score: ARC-Easy/Challenge, PIQA, SciQ, HellaSwag, OpenBookQA, GSM8K, MMLU
  (`_reports/contamination.jsonl`). Stage 3 drops them. Paraphrases are not
  caught; the stage 2 judge can flag them.
- **Stack Exchange is its own category** (`human`), held to 15% of classical
  by weight. In one shared folder it would have been about 30% of short
  classical tokens, because it is the largest pool, and its turns have no
  reasoning (an empty, masked think block).
- **Length buckets match the stage contexts:** 2k, 8k, 16k, 32k. A record is
  written once, to the smallest bucket it fits; each stage's source reads its
  bucket and all shorter ones (`configs/sources.yaml`). Stage A (2k) is
  classical only, so agentic records are not chopped to 2k.

Steps:

- **Cross-source dedup:** one copy per conversation hash, preferring the
  source with an outcome label, then the newer teacher. Prompts shared by
  several teachers are capped at 2 copies.
- **Splitting agentic traces over 16k** (`scripts/sftprep/split.py`,
  2026-11-28: whole steps only, nothing truncated or summarized). A piece is
  the header (every message before the first assistant turn: system prompt
  with the tool list, the task) followed by whole consecutive steps (a step
  is an optional user message, the assistant turn and the tool results it
  got). The step just before a piece's first one is carried as context
  (`"train": false`) when it fits, so the first trained step sees the tool
  result it answers. A step that uses a path, URL, id, file name or long
  number seen earlier in the full trace but in nothing the piece shows is
  kept as context with `"train": false` (visibility check). Tool lists stay
  verbatim; a header over 60% of a context gets no pieces there (OpenClaw's
  17.7k header: none at 16k), and only a header too long for every context
  (exgentic's ~470 tools) is cut to the tools the trace calls plus random
  others. Each long trace takes one form: 16k pieces in `mid/16k` (stage C
  and post), chosen until a category's 16k-usable data (native plus pieces)
  is about twice what stage C needs, otherwise whole (16k–32k) or 32k pieces in
  `post`. Stage B (8k) reads whole traces only. UltraData General_Agent is
  relabelled `assistant` (it is the OpenClaw personal-assistant harness).
- **Split to training folders** by bucket and category:
  `data/sft/mid/2k/<category>/` (≤2,048 tokens), `mid/8k/` (2,049–8,192),
  `mid/16k/` (8,193–16,384), `data/sft/post/<category>/` (16,385–32,768).
  Category names drop the classical/agentic prefix (`human`, `reasoning`,
  `math`, `chat`, `instruct`, `writing`; `general`, `assistant`, `coding`,
  `support`, `search`, later `computer`).
- **Manifest:** `data/sft/MANIFEST-<side>.json` with units (records or
  pieces), tokens and epochs expected per category at the planned schedule,
  plus split statistics (pieces, steps used, steps masked by the visibility
  check), so over-repetition shows before training.
