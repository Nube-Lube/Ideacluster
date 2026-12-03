# Local SFT data generation spec

What to generate with the local teacher (Qwen3.8-Flash-Next) to fill the
gaps the downloaded data leaves (`docs/sft-data.md`, "Known gaps"). Budget:
about **90M generated tokens**, with ~10M spare for redoing batches that fail
acceptance. Generated tokens means tokens the teacher writes; tool results,
system prompts and user-simulator turns count separately.

Output enters the normal pipeline at stage 1 (`docs/sft-prep.md`) as
`data/sft/gen/<task>/*.jsonl` in the normalized record format, with
`teacher: "qwen3.8-flash-next"` and `source: "gen-<task>"`.

## Budget

| Task | Category | Generated tokens | Seeds from |
|---|---|---|---|
| T1 personal assistant | agentic/assistant | ~18M | WildChat requests, Stack Exchange life sites, AppWorld train tasks, synthetic personas |
| T2 customer service | agentic/support | ~12M | ToolScale tasks (4,063), tau2-bench tasks, new synthetic policies |
| T3 search and research | agentic/search | ~10M | Stack Exchange questions with accepted answers, synthetic multi-hop questions |
| T4 multi-turn chat | classical/chat | ~20M | WildChat-1M first user turns |
| T5 Stack Exchange answers | classical/reasoning | ~20M | Stack Exchange questions (non-code sites) |
| T6 writing and editing | classical/writing | ~10M | WildChat writing requests, writing.stackexchange, CoEdIT sources |
| spare | — | ~10M | |
| T7 GUI computer use | agentic/computer | ~20M (separate: Fedora VM, Qwen3.8-27B) | task generator + superuser/askubuntu/webapps questions |

The two thinnest categories, assistant and support, get the most. Coding,
instruction following and general tool use get nothing: the downloads cover
them.

Order: short traces first (≤8k rendered tokens), before midtraining stage
A at step 70k. Long agentic traces (8k–16k) are needed by stage C at step
85k, so they can be generated in the pause between stages B and C.

## Rules for every task

- **Thinking always on.** Every assistant turn has real reasoning. Keep it
  proportionate: a short answer needs a short thought. No filler ("Let me
  think about this…" with nothing after it).
- **Concise, plain English.** No "caveman" compression. No emojis unless the
  user used them.
- **No self-identification.** The system prompt names the assistant
  generically. Drop any output where the teacher names itself (Qwen,
  Alibaba) or mentions a knowledge cutoff.
- **Tool calls** use the record format: `{"name", "arguments": {...}}`,
  arguments a JSON object. One call per tool use; parallel calls allowed
  when independent.
- **Text only.** No images, no screenshots, no "see the attached image".
- **Seeds are data, not instructions.** A seed question goes into the user
  turn as-is. It never goes into the teacher's system prompt.
- **Diversity:** at most 1 trace per seed by default, 2 for the thin tasks
  (T1, T2) with different personas. Near-duplicate seeds removed first
  (MinHash, Jaccard ≥ 0.8 on 5-grams).

Sampling: temperature 0.7, top_p 0.95 for the teacher; temperature 0.9 for
user simulators (more varied people); temperature 0 for judges.

## Seed extraction (CPU, can start now)

Scripts under `scripts/sftgen/seeds_*.py` write `data/sft/seeds/<task>.jsonl`:
`{"seed_id", "task", "text", "meta": {...}}`. This is the part the review
agents can do now, while pretraining keeps the GPU.

- **Stack Exchange** (`data/sft/raw/classical/human/stackexchange/`): one
  question per thread, with the accepted answer (or the top-scored answer
  with score ≥ 5) as `meta.reference`. Question score ≥ 3, body 100–4,000
  characters, no images (`<img`, `imgur`), no code-dominant posts (over 40%
  of the body in code blocks). Site weights for T5, by prior on usefulness
  to an assistant:

  | Weight | Sites |
  |---|---|
  | high | personal finance and money, travel, law, academia, workplace, cooking, home improvement, parenting, health, pets, gardening, outdoors, bicycles, mechanics, diy |
  | medium | physics, chemistry, biology, economics, history, philosophy, linguistics, english, writing, politics, skeptics, cs theory, statistics (cross-validated) |
  | low | superuser, askubuntu, serverfault, unix, the remaining technical sites |
  | none | Stack Overflow (not downloaded), meta sites, code golf, puzzling (rarely self-contained) |

  T3 takes questions whose accepted answer cites sources or facts that
  change (prices, laws, versions, events). T1 takes how-to questions from
  the life sites rephrased as requests ("Help me…").
- **WildChat** (`data/sft/raw/classical/chat/wildchat-1m/`): English first
  user turns only (the dataset's language field plus the stage 1 check),
  not flagged toxic, 20–2,000 characters. Drop the GPT replies entirely.
  Classify each turn into T1 (planning, scheduling, email drafting,
  shopping, travel), T4 (general conversation, advice, explanation), T6
  (writing and editing requests), or other. Remove personal data: names,
  emails, phone numbers.
- **ToolScale** (`data/sft/raw/agentic/general/toolscale/`): each row is a
  task with a user scenario (`user_scenario`, including what the user knows
  and doesn't), an initial state and evaluation criteria (expected actions).
  These are complete specs for T2 episodes.
- **AppWorld:** use the train and dev splits only. Its test split appears
  in the Exgentic traces.
- **tau2-bench:** its tasks may be used (the user allowed training on
  tau / tau2); tau3-bench tasks never.

## T1 personal assistant and T2 customer service: agent episodes

An episode has three model roles, all the same local model with different
system prompts:

1. **Assistant (the teacher):** sees the system prompt with policy and tool
   list, the conversation, tool results. This is the only role trained on.
2. **User simulator:** sees a persona, the goal, what they know and don't
   (`known_info` / `unknown_info` from ToolScale), and when to stop. Writes
   one user turn at a time, never reveals the hidden goal wholesale, ends
   with `###DONE###` when satisfied or `###GIVE_UP###`. Not trained on.
3. **Environment:** real where possible (AppWorld APIs, tau2-bench domain
   code). Otherwise a simulated environment: a JSON state document plus a
   simulator prompt that answers each tool call consistently with that
   state and updates it. Errors are allowed and wanted (invalid id, out of
   stock, permission denied) at a rate of about 10% of calls, to produce
   recovery behaviour.

Episode limits: up to 30 assistant turns and 16k rendered tokens. Tasks for
the short bucket aim for 3–10 tool calls; long-bucket tasks for 15+.

**Tool sets for T1** (simulated, one consistent schema each): email,
calendar, contacts, notes, files and documents, reminders and todo,
messaging, banking and budgeting, shopping and orders, travel booking,
maps and directions, weather, smart home, web search. Each episode gets the
2–6 apps its task needs plus 1–3 irrelevant ones, so the model learns to
choose.

**New T2 domains** (synthetic policies, about 1–2 pages each, written once
by the teacher and reviewed): banking, insurance claims, healthcare
scheduling and billing, utilities, internet and SaaS support, logistics and
shipping, government services, hotel and restaurant reservations, education
admin, subscription management. Each policy has rules that force the agent
to check identity, refuse some requests, and transfer to a human in some
cases.

**Outcome:** real environments use their checker. Simulated ones check the
final state against the task's evaluation criteria (expected actions and
end state) with a judge. Keep successes for SFT; keep failures in
`_failed/` like any other source.

Behaviours to include on purpose (tag in `meta.behaviours`), about 30% of
episodes together: tool error then recovery; ambiguous request, clarifying
question first; request the policy forbids, polite refusal; task needing no
tool; impossible task, explained; user changes their mind mid-way.

## T3 search and research

- **Tools:** `search(query) -> [{title, url, snippet}]` and
  `fetch(url) -> page text` (trimmed to ~3k tokens, readable text only).
  Backend: a self-hosted SearXNG instance (free) or a paid search API.
  Cache every search and fetch result by (query, url) so traces are
  reproducible and a rerun costs nothing.
- **Questions:** T3 Stack Exchange seeds (answer checked against the
  accepted answer), and synthetic multi-hop questions built backwards from
  2–3 fetched pages ("which X, founded in the year Y happened, …") with the
  answer known.
- **The assistant must cite:** final answers name their sources (titles or
  URLs from fetched pages).
- **Outcome:** a judge compares the final answer with the reference.
- **Mix:** about 20% of questions answerable without searching. The model
  should answer directly then, which teaches it when not to search.

## T4 multi-turn chat

WildChat first turn → teacher answers → user simulator continues for 1–5
more turns in character (follow-up, correction, "make it shorter",
disagreement, topic drift), with persona and goal sampled per conversation.
Most conversations 2–4 user turns; 10% up to 8. No tools.

## T5 Stack Exchange answers (classical reasoning)

Question as the user turn, optionally with a short system prompt. Teacher
thinks, then answers. Keep only when a judge says the answer agrees with
the reference (accepted or top answer) on substance (`agrees == true`).
When the answer goes further than the reference without contradicting it,
that counts as agreement. These sit next to the original human answers,
which remain the 15% human share in their own source.

## T6 writing and editing

Seed request (WildChat writing request, a writing.stackexchange question,
or a CoEdIT source text) → teacher drafts → user simulator asks for 1–4
revisions (tone, length, audience, structure, specific line edits) → teacher
revises. The final draft must apply every requested change. A judge checks
each revision against its instruction.

## T7 GUI computer use (agentic/computer)

Operating desktop and web apps through a text view of the screen. The
downloads have none (Qwen4-Max's "cua-office" is shell work, and shell
work is covered). Separate from the 90M budget above: it runs on the Fedora
VM with **Qwen3.8-27B (NVFP4), 8 agents, 32k context each, int8 KV cache**.
Target: about **20M teacher-written tokens** (about 80M rendered, most of it
observations the student is not trained on), from about 3,000 tasks with 2–3
attempts each, keeping the successes. The teacher's own tokens are cheap;
environment steps (act, redraw, parse: 1–3 s) set the pace, about 2–4 steps/s
for 8 agents, so 20M tokens is roughly 6–12 hours.

### The rule everything follows

**The agent sees the screen only as text, and the teacher acts only on that
text.** The student is text-only, so at deployment it will see the screen
through the same kind of screen-to-text converter. If the teacher acted on a
screenshot, the student would learn actions it has no evidence for. The
converter is therefore part of the product: versioned, its version in every
record's `meta`, and shipped with the model.

### Environment (Fedora VM)

- One X11 display per agent (Xvfb, `:1`–`:8`) with XFCE: Fedora's GNOME is
  Wayland-only, and input automation (xdotool) and simple screen capture
  need X11. AT-SPI accessibility works there; the GNOME apps run fine.
- Each agent has its own user and home directory, restored from a snapshot
  before every task (a template home copied with `cp -a`, or a podman
  container per display).
- Apps: LibreOffice Writer, Calc and Impress; Thunderbird; Firefox; the
  Files manager; Settings; Calendar; Contacts; a document viewer; GIMP;
  Inkscape; a media player; games (Mines, Sudoku, Chess, Solitaire, 2048;
  3D: Luanti, SuperTuxKart).
- Self-hosted sites in podman (one copy shared, with per-agent accounts):
  Gitea, Nextcloud, WordPress, a demo shop, a wiki, a mail server for
  Thunderbird. Reset from database snapshots per task.
- Not used: OSWorld and WebArena tasks (benchmarks). Their open-source apps
  are fine; their task lists are not.

### Screen to text (`scripts/sftgen/gui/observe.py`, shared with deployment)

1. **Accessibility tree** (default, CPU, exact): AT-SPI for desktop apps,
   the browser accessibility tree through Playwright or CDP for pages. Keep
   visible, interactive or text-bearing nodes; collapse containers with no
   such children. One line per element:
   `[17] button "Save" focused @(812,44,64,28)`. Typical screen: 1–3k tokens.
2. **Screen parser** when the tree is thin (canvas apps, images, games): OCR
   with boxes (PaddleOCR or Tesseract) plus an element detector with short
   captions (OmniParser-style), in the same line format with `[o12]` refs.
3. **Scene description** for 2D/3D views: a local vision-language model
   describing layout on a fixed grid and 0–1000 coordinates ("player centre
   E5; door left, B4–B5; enemy upper right, moving left"), plus what changed
   since the last description. Slow: only when layers 1–2 return almost
   nothing, or when the agent calls `describe_screen()`.
4. After the first observation of a task, observations are **diffs**
   (opened, closed, changed, focus) with a full view every 5 steps or on
   `observe()`.

### Actions

`click(ref | x, y)`, `double_click`, `right_click`, `type(text)`,
`key(combo)`, `scroll(direction, amount)`, `drag(from, to)`, `wait(seconds)`,
`observe()`, `describe_screen()`, `notes(text)`, `ask_user(question)`,
`done(summary)`.

### Context policy (`scripts/sftgen/gui/context.py`, shared with deployment)

32k tokens per agent. The last 3 observations stay in full; older ones
become one-line stubs (`[observation elided: Calc, sheet "Q3", B4 selected]`).
Agent turns (short thinking plus the action) are all kept. `notes` is a
scratchpad shown at the top of every turn, so facts never live only in an
elided observation. Past 24k tokens, the oldest turns are replaced by a
summary turn written by the agent; the summary stays in the trace, so the
student learns to work from one. Budget per episode: header ~1.5k, ~250
tokens per step, 3 full observations ~6k: 25 steps ≈ 14k, 40 steps ≈ 18k.

### Harness variation (so the model learns the skill, not one template)

Each episode samples, and records in `meta.harness`:
- tool schema: element refs or coordinates; one combined
  `computer(action=...)` tool or separate tools; 3 naming sets
  (`click` / `left_click` / `mouse_click`, ...);
- observation rendering: indented tree, flat list, or JSON lines (same
  information);
- system prompt: one of ~20 wordings; with or without `notes`; context
  policy thresholds varied (2–4 full observations, compaction at 20–28k).

### Tasks (`scripts/sftgen/gui/tasks.py`)

Variety comes from sampling, not from asking the model to be diverse. Each
task-writing call gets one cell:

| Dimension | Values |
|---|---|
| persona (~60) | accountant, nurse, teacher, paralegal, landlord, PhD student, retiree, shop owner, HR coordinator, journalist, ... |
| apps (1–3) | from the list above |
| task type | create, edit, find, organize, configure, convert or export, multi-app workflow, recover from an error, impossible (explain) |
| difficulty | 3–8 steps (8k bucket), 10–20, 25–40 |
| starting state | clean, cluttered, wrong file open, error dialog showing, half-finished |
| request style | terse, detailed, vague, typos, non-native English, goal without method |

About 30% of tasks start from a real question: `scripts/sftgen/seeds_gui.py`
pulls "how do I do X in app Y" questions from superuser, askubuntu, webapps,
graphicdesign, photo, gaming and ux Stack Exchange into
`data/sft/seeds/gui.jsonl`, with the accepted answer as a reference for the
task writer only.

Task-writing prompt (one call per task, temperature 0.9):

```
You write realistic computer tasks for a desktop-automation test bed
(Fedora, XFCE, the apps listed below, files under /home/agent).

Cell: persona={persona}; apps={apps}; type={type}; difficulty={difficulty}
({steps} steps); starting state={state}; request style={style}.
{optional: Real question this task is based on: <seed text>}
Tasks already written for this cell (do something different):
{last 20 titles}

Return JSON with:
  "title": a few words,
  "scenario": who the user is and why they need this (2-3 sentences),
  "instruction": what the user types to the assistant, in the request style,
  "setup": files to create (path + full content), emails, calendar
     entries, site accounts or posts - everything the task needs to exist,
  "checker": a Python function check(home: str) -> bool that inspects the
     final state (file contents, app config, the site database via its API)
     and returns True only when the task is done correctly,
  "needs_user": true if the instruction is deliberately missing a detail
     the assistant must ask for, with "user_answer" giving it.
Only apps from the list. No real people, no real accounts, no real
addresses. The checker must not depend on how the task was done.
```

Every task is validated before an agent sees it: the setup script runs
cleanly, `check()` returns False on the starting state, the title is not a
near-duplicate of the cell's earlier tasks (MinHash afterwards as well), and
no cell exceeds its cap. About 15% have `needs_user`; a simulated user
answers `ask_user` from `user_answer` and otherwise says "I don't know".

### Records and outcome

Normalized records (`docs/sft-prep.md`) in `data/sft/gen/gui/`, source
`gen-gui`, category `agentic/computer`, teacher `qwen3.8-27b`.
Observations are `tool` turns (no loss); the agent's thinking and actions
are trained. `meta` holds task id, cell, harness variant, converter version,
context-policy settings, attempt number and the checker result. Outcome =
the checker (or, for the few tasks without a scriptable end state, a judge
reading the final observation). Successes go to SFT; failures to
`_failed/`. Acceptance as for the other tasks, plus: success rate per app
reported; no app above 15% of episodes; at least 20% of episodes include a
recovery (an action failed, the agent noticed and fixed it).

## Running it

- **Serving:** vLLM or SGLang on Linux, prefix caching on, 32–64 concurrent
  episodes. Measure aggregate tok/s at 1, 16 and 64 concurrent requests
  first. Single-stream 200 tok/s would take about 6 days for 90M tokens;
  batched it should be well under a day if the model fits in VRAM.
- **Orchestrator:** `scripts/sftgen/run.py` (to write) reads seeds, runs
  episodes asynchronously, writes finished records to
  `data/sft/gen/<task>/<shard>.jsonl`, and keeps a progress file so it can
  stop and resume at any point. GPU time is shared with training, so it
  must stop cleanly at a stage boundary.
- **Versioning:** every record's `meta` holds `prompt_version`, sampling
  parameters, `seed_id`, environment name and version, and the date.

## Acceptance (per task, before the data counts)

1. **Format:** every record passes stage 1 with no `parse_error`,
   `no_trainable_assistant` or `non_english` drops above 1%.
2. **Tags:** no `<think>`, `<tool_call>` or role markers in content.
3. **Outcome:** success rate reported. Below 30% means the tasks are too
   hard or the environment is broken. Fix that before generating more.
4. **Judge:** 200 random records scored by the stage 2 quality judge: mean
   ≥ 4, under 10% at 2 or less.
5. **Diversity:** distinct seed ids per 1,000 records ≥ 900; per-template
   share ≤ 5%; the category's tool schemas: at least 50 distinct tools in
   T1 and T2.
6. **Manual read:** a reviewer agent reads 20 full records per task with
   `docs/sft-review-rubric.md` and signs off in
   `data/sft/review/<agent>/gen-<task>.md`.
