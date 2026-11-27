# Review rubric for the SFT data pipeline

For the review agents checking `scripts/sftprep/` and `data/sft/stage1/`
(later stage 2 and 3, and generated data). Read first: `docs/pipeline.md`,
`docs/sft-data.md`, `docs/sft-prep.md`, `substrate/chat_format.py`,
`scripts/sftprep/common.py`, `scripts/sftprep/agentic.py`,
`scripts/sftprep/stage1.py`, and the conversation export if you have it.

## Ground rules

1. **Never write to `data/sft/raw/`.** It is the only copy of the downloads.
2. **Don't hand-edit outputs.** Every fix is a change to an adapter or a
   filter, followed by a rerun of that source:
   `python scripts/sftprep/stage1.py --only <source>`.
3. **Write findings to `data/sft/review/<agent>/<source>.md`**, and code
   changes as patches in `data/sft/review/<agent>/patches/` or on a git
   branch named `review/<agent>`. Don't commit to `master`.
4. **No GPU before step 70k.** Pretraining is running and Windows spills
   VRAM into system RAM instead of failing, which slows training to a crawl.
   CPU work only, at most 4 processes in total across all agents.
5. **Never import or run code from the downloads.** `r0b0tlab-distill`
   ships `.py` files. Read data files as data, with `python -I`.
6. **Evidence or it didn't happen.** Every finding cites record ids, the
   raw file and row, and a short quote.

## Assignments (8 agents)

| Agent | Scope |
|---|---|
| 1 | ultradata-agent-general, ultradata-agent-tooluse |
| 2 | ultradata-agent-search, qwen4max-agentic, exgentic-traces-v2 |
| 3 | nemotron-agentic-v1, cascade2-convagent, writ-2k, toolmind |
| 4 | r0b0tlab-distill, wildclaw-trajectories, teichai-dsv4pro-agent |
| 5 | openswe-dsv4flash, openswe-qwen35-122b, openswe-qwen38-flash, glm53-swesmith, dsv4flash-swe-cot, origent-sft |
| 6 | classical: stackexchange, wildchat-1m, cascade2-chat-* (once `classical.py` exists) |
| 7 | classical: reasoning, math, instruct, writing, arc sources |
| 8 | cross-cutting: `chat_format.py`, `common.py`, `stage1.py`, tests, `SUMMARY.md` numbers, the skipped-source decisions |

## Severity

- **Blocker:** corrupts what the model learns. Loss on the wrong tokens,
  roles swapped or dropped, reasoning left inside the answer text, tool
  calls left as raw text or with stringified arguments, tool results lost,
  failed trajectories kept as successes, a whole category mislabeled.
- **Major:** a filter drops good data or keeps bad data at scale (over 2% of
  a source), wrong teacher or outcome mapping, token counts wrong.
- **Minor:** edge cases under 2%, cosmetic metadata, report gaps.

## Checklist per source

Mark each item PASS / FAIL / UNSURE with evidence. Take at least 30 random
kept records per source (`random.sample` over line numbers, seed recorded),
plus the 6 samples in `_reports/<source>.json`, plus every drop reason's
`drop_examples`.

### A. Conversion fidelity (compare against the raw row)
1. Turn order and count match the raw conversation: nothing dropped,
   merged or duplicated. Synthetic status messages (WildClaw's
   "TRACE ERROR" marker) are the only allowed removals.
2. Roles: system / developer → `system`; tool results → `tool`, including
   results the source sends as user turns wrapped in `<tool_response>`.
3. Reasoning is in `thinking`, never in `content`. No `<think>`,
   `</think>`, `<tool_call>`, `<function=`, `<parameter=` text left in any
   `content`.
4. Tool calls: `name` matches the raw call; `arguments` is a dict (not a
   JSON string, not a Python repr string) and equals the raw arguments.
5. `tools`: present whenever the raw row had tool definitions; names and
   parameter schemas intact (including `parameters_json` sources).
6. Per-message training flags (`trainable`, `train`, `step_loss_mask`) map
   to `"train": false` exactly where the source meant "no loss".
7. Text intact: no truncation by the adapter, no encoding damage introduced
   (compare a few non-ASCII strings with the raw bytes).

### B. Rendering and loss
1. `ChatFormat(Tok("tokenizer-mix32k-ext.json")).render(record)` succeeds.
   Decode it and read the whole thing for 5 records.
2. Labels are -100 on system, user and tool turns, on the tool list, and on
   every role token; assistant turns train through `<|end|>`.
3. Empty think blocks carry no loss; `train: false` turns carry no loss.
4. `stats.tokens == len(ids)` and `stats.train_tokens == sum(l != -100)`
   for 20 records.

### C. Outcome and teacher
1. The outcome mapping matches the source's own documentation. Check the
   thresholds in `agentic.py` (WildClaw: status ok and score ≥ 0.5;
   Qwen4-Max: reward ≥ 0.5; Exgentic: `success`; SWE sources: resolved /
   passed). Look at 10 successes and 10 failures by hand: does "success"
   look like success?
2. `teacher` is right, or null when unknown. If the README names the
   teacher, propose filling it in.
3. Teacher rules (`docs/pipeline.md`): agentic traces from models older
   than about April 2026 are allowed only from the sources the user
   approved (Nemotron-Agentic-v1, ToolMind, Opus 4.5). Flag others.

### D. Filters
1. `non_english`: of the `drop_examples`, how many are actually English?
   Of 30 kept records, any non-English dialogue?
2. `mojibake`, `duplicate`, `no_trainable_assistant`: same false-positive
   and false-negative check.
3. Anything that should have been dropped and was not: empty final answers,
   the assistant replying to itself, broken JSON in tool results, repeated
   identical tool calls in a loop.

### E. Category
1. Does `category` fit the task (general / assistant / support / search /
   coding / computer)? Estimate the mislabel rate on 30 records.
2. Computer use: are any observations screenshots or image references
   ("see the screenshot", base64, image parts)? Those must be flagged.

### F. Contamination and safety
1. Benchmarks the user will evaluate on must not appear in training:
   tau3-bench tasks, ARC-AGI evaluation tasks, SWE-bench Verified instance
   ids, BrowseComp(-Plus) questions with answers. Training on tau-bench and
   tau2-bench is allowed. Report any matches with ids.
2. Secrets and PII in tool outputs or prompts: API keys, real emails, phone
   numbers, addresses.
3. The teacher naming itself ("As Claude…", "I'm Qwen…"): count it; stage
   2 flags `identity_leak`.

### G. Numbers
1. `SUMMARY.md` tokens per category and bucket are consistent with the
   per-source reports.
2. For the planned schedule (`docs/pipeline.md`; agentic consumption per
   stage in this conversation: about 205M tokens at 8k and 506M at 16k in
   midtraining), how many epochs would each category need? Flag anything
   over 4.

## Report format

```markdown
# <source> — reviewed by <agent>, <date>

Sample: 30 records, seed <n>; lines <...>

| Item | Result | Evidence |
|---|---|---|
| A1 turn order | PASS | ids ... |
| A3 reasoning placement | FAIL (blocker) | id X: content starts with "<think>" (raw row 1234) |
...

## Findings
1. **[blocker]** what is wrong, how many records, how found.
   Fix: the change to the adapter (patch file name).

## Numbers
rows in / kept / dropped by reason; tokens per bucket; your estimate of
usable tokens after stage 2.

## Recommendation
keep / keep with fix / drop the source, and why.
```

## Reviewing stage 2 and 3 (later)

- **Judges:** 50 records per judge with a human-style read. Agreement with
  the judge's score at least 80%? Is a quality-5 trace actually good?
- **Chopping:** every piece has the header, `train: false` on repeated
  turns, no turn trained twice across pieces.
- **Mix:** `MANIFEST.json` epochs per source stay at 4 or under; the
  category split in tokens matches the plan within ±2 points.

## Reviewing generated data

Same checklist, plus the generation spec's own acceptance tests
(`docs/sft-generation-spec.md`, "Acceptance").
