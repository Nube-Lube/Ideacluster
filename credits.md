# Credits

Every external corpus, dataset and model this project trains on, with the
source, the license, the citation to use, and how it is used here.

Data is downloaded into `data/` (gitignored) and converted to the canonical
format by `scripts/sft_data.py` / `scripts/sft_convert.py`. Nothing in this
file is redistributed with the repo.

---

## 1. SFT chat additions (Tier B)

Added to the SFT stage to widen the conversational distribution: the locally
collected Reddit corpus covers one month and ~550 subreddits, so the chat
objective was data-starved (20,743 pairs / 4.26M trainable tokens).

| Repo | Rows | Download | Used as |
|---|---|---|---|
| `sentence-transformers/eli5` | 325,475 | 113 MB | chat rows (user=question, assistant=answer) |
| `stanfordnlp/SHP` | 385,563 | 167 MB | chat rows (user=`history`, assistant=preferred comment) + preference pairs for a later DPO stage |
| `HuggingFaceTB/smoltalk2` (SFT config, 6 splits) | 600,871 | 533 MB | chat rows (already `messages` role/content) |

Total: ~813 MB.

### 1.1 `sentence-transformers/eli5`

- **Repo:** <https://huggingface.co/datasets/sentence-transformers/eli5>
- **Upstream:** the ELI5 dataset (Facebook AI Research, 2019) — 270K threads from
  r/explainlikeimlike5 — taken from
  `sentence-transformers/embedding-training-data`.
- **Size:** 325,475 rows, 112,893,890 bytes. Columns: `question`, `answer`.
- **License:** no license declared in the dataset card. Upstream ELI5 is Reddit
  user content redistributed by FAIR; treat as research/personal use.
- **Citation:** Fan, A., Jernite, Y., Perez, E., Grangier, D., Weston, J.,
  Auli, M. *ELI5: Long Form Question Answering.* arXiv:1907.09190.
- **Why:** the closest structural match to the local Reddit QA format, but with
  *long* answers (r/explainlikeimlike5 style), which is what the local corpus
  lacks — local answers average 345 characters, ELI5 answers are multi-paragraph.
  r/explainlikeimlike5 is **not** in `lubriscraper/plan/subreddits.md`, so it
  adds a genuinely new register rather than duplicating the local corpus.

### 1.2 `stanfordnlp/SHP`

- **Repo:** <https://huggingface.co/datasets/stanfordnlp/SHP>
- **Upstream:** Reddit, 18 subreddits (askculinary, askbaking, askengineers,
  legaladvice, askdocs, explainlikeimlike5, askacademia, askscience,
  askhistorians, askphilosophy, askphysics, askvet, askanthropology,
  asksciencefiction, asksocialscience, askhr, changemyview, askcarguys).
- **Size:** 385,563 rows (train 348,718 / validation 18,436 / test 18,409),
  166,631,371 bytes as parquet (827,255,243 bytes as the original JSONL).
  Columns: `history`, `human_ref_A`, `human_ref_B`, `labels` (1 = A preferred),
  `score_A`, `score_B`, `created_at_utc_A`, `created_at_utc_B`, `post_id`,
  `domain`.
- **License:** no formal license declared. The card states the data was scraped
  under the Reddit API Terms of Use, where user content remains owned by the
  users and Reddit grants a non-exclusive, non-transferable, non-sublicensable,
  revocable licence. Research use only.
- **Citation:** Ethayarajh, K., Choi, Y., Swayamdipta, S. *Understanding
  Dataset Difficulty with V-Usable Information.* ICML 2022, PMLR v162, 5988-6008.
  <https://proceedings.mlr.press/v162/ethayarajh22a.html>
- **Why:** 385K *real, human-written* responses with a collective human
  preference label derived from timestamps + scores — no LLM in the loop. For
  SFT take the preferred comment as the assistant turn; keep `human_ref_A/B`
  for a later preference stage.
- **Note:** 7 of the 18 subreddits (askculinary, askscience, askhistorians,
  askphilosophy, askphysics, askhr, changemyview) are already in
  `lubriscraper/plan/subreddits.md`, and SHP posts are all pre-2023 while the
  local corpus is 2026 — so there is no post-level overlap, but there is
  deliberate subreddit-level overlap.

### 1.3 `HuggingFaceTB/smoltalk2` — the SmolLM3 team's post-training mixture

- **Repo:** <https://huggingface.co/datasets/HuggingFaceTB/smoltalk2>
- **Upstream:** HuggingFaceTB (the SmolLM team). The SFT config of the mixture
  behind SmolLM3-3B: 3,383,242 rows / 31.4 GB across 25 subsets. Only the six
  subsets below are pulled (565 MB).
- **Size of the pulls:**

  | Split (path under `SFT/`) | Rows | Bytes | Upstream source |
  |---|---:|---:|---|
  | `smoltalk_smollm3_everyday_conversations_no_think` | 2,260 | 899,491 | `HuggingFaceTB/everyday-conversations-llama3.1-2k` |
  | `smoltalk_smollm3_systemchats_30k_no_think` | 33,997 | 47,169,730 | 30k subset of `cognitivecomputations/SystemChat-2.0` |
  | `smoltalk_smollm3_explore_instruct_rewriting_no_think` | 30,391 | 5,342,845 | 30k subset of `Wanfq/Explore_Instruct_Rewriting_32k` |
  | `smoltalk_smollm3_smol_rewrite_no_think` | 53,262 | 38,520,379 | Smol-rewrite (new, Apache-2.0) |
  | `smoltalk_smollm3_smol_summarize_no_think` | 96,061 | 117,437,641 | Smol-summarize (new, Apache-2.0) |
  | `OpenHermes_2.5_no_think` | 384,900 | 323,141,045 | `teknium/OpenHermes-2.5` |

- **License:** the new SmolLM3 subsets are Apache-2.0; for the reused public
  datasets see the original dataset. `OpenHermes-2.5` carries its own licence
  (see its card).
- **Citation:** the SmolLM2 paper for the SmolTalk family —
  Allal, L. B. et al. *SmolLM2: When Smol Goes Big — Data-Centric Training of a
  Small Language Model.* arXiv:2502.02737 — and the SmolLM3 blog post
  <https://huggingface.co/blog/smollm3> for SmolTalk2. Training recipe:
  <https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm3>
- **Why:** it is the mixture the SmolLM3 team actually shipped, and their recipe
  does two things worth copying: the big synthetic sets are **down-weighted**
  (smol-magpie-ultra 0.5, OpenHermes-2.5 0.5, everything else 1.0), and every
  subset is **decontaminated against the evaluation benchmarks and stripped of
  emoji** before mixing.

---

## 2. Pretraining corpora already in use

### 2.1 FineWeb-Edu

- **Repo:** <https://huggingface.co/datasets/HuggingFaceFW/fineweb> (config
  `fineweb-edu`, sample `100BT`).
- **Size in use:** 6 parquet files, 12,316 MB, ~5.69B tokens.
- **License:** ODC-By v1.0.
- **Citation:** Penedo, G. et al. *The FineWeb Datasets: Decanting the Web for
  the Finest Text Data at Scale.* arXiv:2406.17557.
- **Use:** the web half of the pretraining mix (`data.mix: fineweb-edu 0.67`).

### 2.2 Reddit via Arctic Shift

- **Source of truth:** <https://github.com/ArthurHeitmann/arctic_shift>
  (monthly `RS_*.zst` submissions / `RC_*.zst` comments dumps, torrent-only).
- **Pipeline:** `lubriscraper/pipeline/reddit_bulk.py` — subreddit allowlist
  from `lubriscraper/plan/subreddits.md`, `--profile curated-list-only`,
  `--min-comment-score 4`.
- **Size in use:** 3 months, 543,936 documents, ~174.3M tokens.
- **License:** Reddit user content, per the Reddit Terms of Use — owned by the
  users, not Reddit. Research/personal use.
- **Use:** the Reddit half of the pretraining mix (0.33) and the source of the
  SFT chat pairs (`data/sft/chat_*.jsonl`).

---

## 3. Models and tooling

| Component | Source | License |
|---|---|---|
| Tokenizer | own 32k byte-level BPE, trained with `tokenizers` (HuggingFace) | MIT |
| Distillation model | locally served `qwen3.8-27b-nvfp4` (`C:\Users\secre\ninfer`) | per upstream model card |
| `Qwen/Qwen3-0.6B` (base weights, imported by `scripts/convert_qwen.py`) | <https://huggingface.co/Qwen/Qwen3-0.6B> | Apache-2.0 |
| `datasets` / `huggingface_hub` / `pyarrow` / `tokenizers` | HuggingFace | Apache-2.0 / MIT |

### 3.1 `Qwen/Qwen3-0.6B` — architecture testbed

- **Repo:** <https://huggingface.co/Qwen/Qwen3-0.6B> (downloaded 2026-11-24,
  `model.safetensors` = 1,503,300,328 bytes, bf16, single shard).
- **Size / shape:** 596M parameters (untied-equivalent, embeddings tied),
  28 layers, d_model 1024, 16 query / 8 KV heads of head_dim 128, SwiGLU
  intermediate 3072, per-head QK-norm, RoPE theta 1e6, vocab 151,936
  (`tokenizers` reports 151,669 ids including specials), trained context 40,960.
- **License:** Apache-2.0 (see `models/Qwen3-0.6B/LICENSE`). Redistribution of
  the weights is not part of this repo (`models/` is gitignored); derivatives
  such as `ckpts/qwen3-0.6b/*` inherit the same notice, so keep this entry next
  to any release that ships one.
- **Citation:** Yang, R. et al. *Qwen3 Technical Report.* arXiv:2505.09388, 2025.
- **Why it is here:** a published, coherent 0.6B model to test the idea cluster
  inside. Its MLP is exactly substrate's `DenseSwiGLU(hidden=3072)`, so an
  idea-cluster module can be swapped into a real modern backbone and A/B'd
  against dense at matched FLOPs, and continued-pretrained on the substrate mix
  at a price (~0.6B) where a falsification experiment is an afternoon, not a
  week. Not used for any corpus collection or scoring.
- **Not interchangeable with the own-BPE runs:** its 151,669-id BPE segments
  text differently, so token counts and ppl are only comparable within a
  tokenizer. Mixes, heldout files and window counts are comparable across both.

---

## 4. Obligations to check before any release

1. **Reddit-derived data (local corpus, ELI5, SHP, Arctic Shift) is not
   cleanly licensed.** Reddit grants a non-exclusive, non-transferable,
   non-sublicensable, revocable licence to user content. ELI5 and SHP declare
   no formal licence at all. Fine for research and personal use; do not
   redistribute or ship commercially without a review.
2. **Apache-2.0 attribution** applies to the new SmolLM2/SmolLM3 subsets
   (Smol-rewrite, Smol-summarize and the SmolTalk2 additions). Keep this file
   with the project.
3. **Decontaminate before evaluating.** ELI5 (2019) and SHP (pre-2023) are old
   enough to overlap standard evaluation sets, and the local Reddit corpus
   shares 7 subreddits with SHP. SmolLM3's team decontaminates every subset
   against their eval benchmarks — the same check should be applied here.
4. **Emoji / format differences.** SmolTalk2 is emoji-stripped; the local
   Reddit corpus is not. Mixing them without normalising gives the model two
   conflicting conventions for the same role labels.

---

## 4b. SFT and agent-trace sources (midtraining / post-training)

The ~45 sources in `data/sft/raw/` (downloaded by `scripts/download_sft.py`)
are listed with their repos and licenses in `docs/sft-data.md`. Licenses to
check before any release: Stack Exchange is CC-BY-SA-4.0 (attribution,
share-alike); Nemotron-Cascade-2 and ToolScale use NVIDIA's own licenses;
r0b0tlab, GLM-5.3 SWE-smith and Qwen4-Max-Agentic say "other"; Exgentic,
ORIGENT and TeichAI DeepSeek-v4-Pro-Agent state no license.

---

## 5. Downloads

```powershell
# Tier B - SFT chat additions
venv\Scripts\hf.exe download sentence-transformers/eli5 --repo-type dataset `
    --local-dir data\sft\src\eli5

venv\Scripts\hf.exe download stanfordnlp/SHP --repo-type dataset `
    --local-dir data\sft\src\shp

venv\Scripts\hf.exe download HuggingFaceTB/smoltalk2 --repo-type dataset `
    --include "SFT/smoltalk_smollm3_everyday_conversations_no_think*" `
    --include "SFT/smoltalk_smollm3_systemchats_30k_no_think*" `
    --include "SFT/smoltalk_smollm3_explore_instruct_rewriting_no_think*" `
    --include "SFT/smoltalk_smollm3_smol_rewrite_no_think*" `
    --include "SFT/smoltalk_smollm3_smol_summarize_no_think*" `
    --include "SFT/OpenHermes_2.5_no_think*" `
    --local-dir data\sft\src\smoltalk2
```

Note: `substrate/data.py:_read_parquet` only yields rows when the file has a
`text` column, so these files must be converted to the canonical
`{"messages": [{"role", "content"}, ...]}` JSONL before the loader sees them.
