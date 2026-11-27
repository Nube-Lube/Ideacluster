# SFT and agent-trace data

Raw sources for midtraining and post-training (`docs/pipeline.md`), as
downloaded by `scripts/download_sft.py`. Everything here is **raw**:
unconverted, unfiltered, not deduplicated. Pruning and conversion to the chat
format (`substrate/chat_format.py`) come next and write to `data/sft/mid/`
and `data/sft/post/`, which are the folders `configs/sources.yaml` points at.

`data/` is git-ignored as a whole (`data/*` in `.gitignore`), so none of this
is ever committed. Each entry's folder holds a `.done.json` that records the
files fetched, the sampling offsets and the date.

## Layout

```
data/sft/raw/
  agentic/
    general/     multi-tool, office, finance, general tool calling
    support/     customer service, policy-bound agents (tau2-style)
    assistant/   personal assistant
    search/      search and deep research
    coding/      SWE and terminal (kept small on purpose)
  classical/
    human/       human-written answers (Stack Exchange)
    reasoning/   LLM reasoning traces, all domains
    math/        verified math solutions
    chat/        multi-turn chat; WildChat for user turns only
    instruct/    instruction following with constraints, safety
    writing/     editing
    arc/         ARC-AGI reasoning
  rl/            preference pairs, verifiable prompts, RL environments (later)
  download.log
```

## How big files are sampled

The largest sets are single jsonl files of 16–64 GiB, concatenated
sub-source by sub-source, so their first N GiB would be one sub-source.
`stride` mode instead reads K evenly spaced 64 MiB chunks across the whole
file over HTTP range requests and cuts each to whole rows. Sharded sets take
every n-th shard. Both are recorded in `.done.json`, so a sample can be
extended later without repeating rows.

## Sources

Sizes are what was downloaded, not the full dataset. "Teachers" come from the
dataset cards and research notes, and are not verified row by row; check them
during pruning.

### Agentic

| Entry | Repo | Fetched | License | Notes |
|---|---|---|---|---|
| ultradata-agent-general | openbmb/UltraData-SFT-Agent-2609 | 4 of 32 parts, 3.6 GiB | Apache-2.0 | General_Agent: office, finance, multi-tool |
| ultradata-agent-tooluse | openbmb/UltraData-SFT-Agent-2609 | all, 3.5 GiB | Apache-2.0 | Tool_Use. Code_Agent deliberately skipped |
| ultradata-agent-search | openbmb/UltraData-SFT-Agent-2609 | all, 1.5 GiB | Apache-2.0 | Search_Agent |
| nemotron-agentic-v1 | nvidia/Nemotron-Agentic-v1 | all, 5.4 GiB | CC-BY-4.0 | tool_calling + interactive_agent; older teachers, varied domains |
| toolmind | Nanbeige/ToolMind | all, 3.7 GiB | Apache-2.0 | graph-synthesized + open sets; `*-query.jsonl` may be prompts only |
| toolscale | nvidia/ToolScale | all, tiny | other (NVIDIA) | **task specs, not trajectories** (user scenario, initial state, expected actions): a generation / RL environment |
| r0b0tlab-distill | r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation | all, 0.8 GiB | other | individual uploader; many configs (tools, agent, dialogue, reasoning) |
| teichai-dsv4pro-agent | TeichAI/DeepSeek-v4-Pro-Agent | all, 0.3 GiB | none stated | pi coding-agent sessions: **coding**, despite the folder |
| qwen4max-agentic | zake7749/Qwen4-Max-Agentic-Trajectories | all, tiny | other | includes cua-office (computer use), deep-research, decline-irrelevance |
| cascade2-convagent | nvidia/Nemotron-Cascade-2-SFT-Data | 4 of 16 GiB, strided | NVIDIA Open Model License | conversational agents (customer service style) |
| exgentic-traces-v2 | Exgentic/agent-llm-traces-v2 | all, 0.2 GiB | none stated | tau2 retail/airline/telecom, AppWorld, BrowseComp; has outcomes |
| writ-2k | Henryoung/WRIT-2K | all, 0.06 GiB | MIT | long multi-turn write-read agent trajectories |
| wildclaw-trajectories | internlm/WildClawBench-Trajectories | all, 0.2 GiB | MIT | personal assistant (productivity, social, search, code) |
| openswe-dsv4flash | nvidia/Open-SWE-Traces | 2 shards | CC-BY-4.0 | OpenHands, DeepSeek-V4-Flash |
| openswe-qwen35-122b | nvidia/Open-SWE-Traces | 2 shards | CC-BY-4.0 | OpenHands, Qwen3.5-122B |
| openswe-qwen38-flash | nvidia/Open-SWE-Traces | 2 shards | CC-BY-4.0 | Claude Code harness, Qwen3.8-Flash-Next |
| glm53-swesmith | open-athena/GLM-5.3-tmax-swesmith-k8-traces-2026.10 | 20 of 266 files | other | |
| dsv4flash-swe-cot | blythet/deepseek-v4-flash-swe-cot | all, 0.2 GiB | MIT | use `resolved_clean` |
| kimi-k3-coding | gbeck/kimi-k3-coding-and-debugging-traces | all, tiny | CC-BY-4.0 | **unusable**: tool-call arguments empty, tool results missing |
| origent-sft | ORIGENT/origent-sft-trajectories | 2 of 17 shards | none stated | |

### Classical

| Entry | Repo | Fetched | License | Notes |
|---|---|---|---|---|
| stackexchange | HuggingFaceH4/stack-exchange-preferences | all sites except Stack Overflow and meta, 5.4 GiB | CC-BY-SA-4.0 | human core; 2023 snapshot; tech sites (superuser, serverfault, askubuntu…) still need downweighting |
| supralabs-reasoning | SupraLabs/reasoning-corpus-4K-5M-v1 | 4 of 64 GiB, strided | Apache-2.0 | aggregated from 60+ repos: check whether the 5K cap truncated traces; dedupe against OpenThoughts |
| cascade2-science | nvidia/Nemotron-Cascade-2-SFT-Data | 1 of 43 GiB, strided | NVIDIA Open Model License | |
| openthoughts-114k | open-thoughts/OpenThoughts-114k | data only, 1 GiB | Apache-2.0 | R1-era; verbose |
| opus46-47-reasoning | snsayid/claude-opus-4.6-4.7-reasoning-8.7k | all | Apache-2.0 | small; row count vs name mismatch to check |
| teichai-opus46-887x | TeichAI/Claude-Opus-4.6-Reasoning-887x | all | Apache-2.0 | the research's "500x" set does not exist; this is the real one |
| teichai-sonnet46-1100x | TeichAI/Claude-Sonnet-4.6-Reasoning-1100x | all | Apache-2.0 | the research listed it under "ansulev" |
| polymath-reasoning | MonumentalSystems/polymath-reasoning-v1 | all | CC-BY-4.0 | monologue documents, not conversations: not converted |
| wcy-reasoning | ycmath/wcy-reasoning-traces | all | CC-BY-4.0 | non-standard format, tiny: not converted yet |
| kimi-k3-cyber | p-research/kimi-k3-cyber-reasoning-distill | all | WTFPL | |
| openmathreasoning-cot | nvidia/OpenMathReasoning | 8 of 144 cot shards | CC-BY-4.0 | keep the shortest correct solution per problem |
| cascade2-math | nvidia/Nemotron-Cascade-2-SFT-Data | 1 GiB of math_notool, strided | NVIDIA Open Model License | |
| cascade2-chat-1..4 | nvidia/Nemotron-Cascade-2-SFT-Data | 1 GiB from each of 4 parts, strided | NVIDIA Open Model License | **contains Chinese rows** (Nemotron-3-Nano source): filter to English |
| wildchat-1m | allenai/WildChat-1M | all, 3.1 GiB | ODC-BY | seed source only (first user turns); not converted to SFT |
| stindardlogic-if-sft | stindardlogic/instruction-following-hard-sft-100k | all | Apache-2.0 | **unusable**: 22 distinct conversations repeated to 100,000 rows |
| cascade2-if | nvidia/Nemotron-Cascade-2-SFT-Data | all, 3.3 GiB | NVIDIA Open Model License | |
| cascade2-safety | nvidia/Nemotron-Cascade-2-SFT-Data | all, tiny | NVIDIA Open Model License | |
| coedit | grammarly/coedit | all | Apache-2.0 (per HF card) | single-turn editing |
| nemotron-sft-arc | nvidia/Nemotron-SFT-ARC-AGI-v1 | 1 of 3.5 GiB (small_reasoning_no_tools), strided | Apache-2.0 / CC-BY-4.0 / MIT | keep ARC evaluation tasks out |

### RL and preference (for after 108k)

| Entry | Repo | License | Notes |
|---|---|---|---|
| stindardlogic-if-dpo | stindardlogic/instruction-following-dpo-100k | Apache-2.0 | same uploader as the duplicated SFT set: check distinct rows before use |
| nemotron-rl-if-formatting | nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1 | CC-BY-4.0 | regex-checkable formatting reward |
| nemotron-rl-arc | nvidia/Nemotron-RL-ARC-AGI-v1 | Apache-2.0 / CC-BY-4.0 / MIT | ARC RL prompts |

## Not downloaded

| Source | Why |
|---|---|
| openbmb/UltraData-SFT-2605 (297 GiB) | gated: needs a Hugging Face login and accepting its terms. No Deep-Thinking config exists; configs are IF, Knowledge, Math, Code and multilingual. |
| xlangai/osworld2.0-trajectory (241 GiB) | gated, and screenshot-based: 100,000 files, mostly images |
| togethercomputer/CoderForge-Preview | dropped: Qwen3-Coder-480B, coding only, no reasoning |
| Nemotron-Cascade-2 math (rest), swe, terminal_agent | math is covered; coding is capped |
| UltraData Code_Agent | coding is capped |
| MPCCD-MLF, MSLR | Chinese; the tokenizer and model are English |
| ChemPile-Reasoning, LongPage, CiteTrace, ScholaWrite, Reviser, ASCENT, P-FOLIO | low priority, or not published |
| HLE, GPQA | evaluation only (HLE asks not to be trained on) |

## Conversion

`scripts/sftprep/` converts these to the normalized format and filters them
(`docs/sft-prep.md`). Sources marked unusable or "not converted" above are
listed as skipped in `data/sft/stage1/_reports/SUMMARY.md`.

## Known gaps after this download

- **Computer use with text observations:** only qwen4max-agentic's
  cua-office slice. Generate, or search again.
- **Personal assistant, customer service, search:** still thin; these are
  the main targets of the ~90M locally generated tokens.
