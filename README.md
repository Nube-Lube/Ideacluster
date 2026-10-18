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

# 5. watch live curves in a second terminal (loss, lr, grad_norm, tok/s, heldout)
tensorboard --logdir runs        # -> http://localhost:6006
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

- Both scripts auto-load the newest run — `ckpts\<name>-<n>\<name>-<n>_step*.pt`
  (highest n that actually contains a checkpoint); `--run N` picks a specific
  run, `--ckpt <path>` an exact file.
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

**Sweep runs.** `--steps` changes the schedule but not the model config, so the
config-hash guard does not fire - re-running with the same name silently
*resumes* the latest run instead of starting fresh. Pass `--new` to start the
next numbered folder (`180m-0`, `180m-1`, ...) for each sweep point, or keep
using a distinct `--name` per sweep variant (`sweep05b`, `sweep1b`, ...) -
folders and TensorBoard dirs number per name. Changing only `data.mix` does not
trip the model config hash either, but it *is* caught by the mix guard below,
which refuses a resume whose mix differs from the checkpoint's.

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

## Mixing data sources by weight

`data.mix` weights named corpora from `configs/sources.yaml`. Every `seq_len`
window is drawn from exactly one source, so a weight is a share of **tokens**,
not of documents - which matters here, because FineWeb docs average ~5k chars
and reddit posts ~500, so mixing by document would hand reddit roughly a tenth
of the token share you asked for.

Weights are normalized at load, so `0.5/0.5` and `5/1` are the same mix and
you never have to make them add to 1.0.

```cmd
REM what's registered, and how much data is really behind each source
python scripts\mix_data.py

REM the shipped 67/33 ratio against the 370m run's token budget
python scripts\mix_data.py --mix fineweb-edu=0.67,reddit-curated=0.33 --config configs\370m.yaml

REM write a different ratio into the config (prints a diff first; --write applies)
python scripts\mix_data.py --mix fineweb-edu=0.8,reddit-curated=0.2 ^
                           --config configs\370m.yaml --apply configs\370m.yaml --write
```

`configs/370m.yaml` ships with `fineweb-edu: 0.67, reddit-curated: 0.33`. An
empty `mix:` falls back to the old single-corpus `train_glob` behaviour, so
every other config is unaffected.

**A weight is a claim about data you may not have.** A source smaller than its
share of the budget silently re-epochs - the run starts fine and just trains
the same documents over and over - so `mix_data.py` prints an epoch count per
source and flags anything past `--max-epochs` (default 1.0). As shipped:

| source | docs | ~tokens | at 67/33 of a 786M-token run |
|---|---|---|---|
| fineweb-edu | 4.35M | 5.6B | 0.09 epochs - fine |
| reddit-curated | 288,879 | 92.6M | **~2.8 epochs** |

The curated count excludes a 2% held-out slice (below).

**Measured, from the first real month (2026-03), at `--min-comment-score 4`:**

| stage | scanned | kept |
|---|---|---|
| 1 - submissions | 45,737,584 posts | 279,341 (0.61%) |
| 2 - comments | 339,413,472 comments | 1,046,175 of 5,434,981 matched (19.3%) |
| 3 - assemble | - | 279,341 records: **62,178 conversation**, 217,163 document |

**90.9M tokens in ~42 min** (stage 1 ~19 min, stage 2 ~23 min) from 68.40 GB of
dumps. ~4 more months reach 393M tokens, i.e. ~275 GB more downloading.

Comment volume responds steeply to `--min-comment-score`:

| `--min-comment-score` | comments kept | conversations | total tokens | comment share |
|---|---|---|---|---|
| 10 (default) | 450,428 | 35,838 | 78.0M | ~15% |
| **4** | **1,046,175** | **62,178** | **90.9M** | **~27%** |

Posts still dominate (~73%), and `--comments-per-post 15` is **not** the
binding constraint - answered posts average only 5.3 answers each, so raising
the cap changes nothing. The live lever is `--min-comment-score`; drop it to 1
if comments should outnumber post text.

The mix is correct but still repeats the reddit half ~2.8x until more months
land. At this budget the 786M tokens are only **2.12 tokens/param** against
Chinchilla's ~20, so the run is ~10x under-trained in absolute terms - which is
why a few extra epochs are far from the binding constraint. Adding unique data
is worth much more than avoiding the passes; see the mix table above for the
epoch cost of any other ratio.

### Measuring the reddit half

Every config's `heldout_glob` points at FineWeb, so the training-time
`heldout loss` only ever measures the web half. With a third of the tokens
coming from reddit that is a real blind spot - memorisation of the reddit
corpus would show up nowhere in the logs.

`scripts/split_heldout.py` moves a deterministic 2% slice of the curated corpus
out of `data/raw/reddit/` and into `data/heldout/reddit/`:

```cmd
python scripts\split_heldout.py                  # 2% (default)
python scripts\split_heldout.py --fraction 0.05
python scripts\split_heldout.py --dry-run
```

It **removes** those docs from the source files rather than copying them aside,
because other configs use the catch-all `data/raw/**/*.jsonl` glob and a heldout
file parked inside `data/raw` would leak straight back into training. Selection
is a hash of the post id, so it is stable across runs and picks the same
documents every time; re-running after collecting a new month just adds that
month's slice. Verified: 0 id overlap between the two sets.

Then measure it alongside the built-in one:

```cmd
python scripts\eval.py --config configs\370m.yaml                       # FineWeb
python scripts\eval.py --config configs\370m.yaml ^
    --data "data\heldout\reddit\*.jsonl" --windows 128                  # Reddit
```

If FineWeb loss keeps falling while reddit loss stalls or climbs, the reddit
share is being memorised rather than learned - lower the weight or collect more
months.

## Collecting curated Reddit

Raw Arctic Shift dumps live in `data/raw/reddit/dumps/` and are *not* matched
by any train glob (only `*.parquet` and `*.jsonl` are). Recent months are
**torrent-only** - there is no per-file HTTPS link, so a month cannot be
range-sliced. Each monthly torrent carries both halves:

| file | size | role |
|---|---|---|
| `RS_YYYY-MM.zst` | ~21.6 GB | submissions; carries `_meta`, `depth`, `is_self`, `stickied`, `post_hint` |
| `RC_YYYY-MM.zst` | ~46.8 GB | comments - the bulk of the corpus |

**68.40 GB per month** (verified byte-exact against the torrent metadata for
2026-03). The torrent preserves an internal `comments/` + `submissions/`
folder, so move the two `.zst` files **flat** into the dumps dir - `--months`
looks for `RS_<month>.zst` / `RC_<month>.zst` directly in it.

```cmd
REM 1. print the magnet link, sizes and target filenames for a month
python lubriscraper\pipeline\reddit_bulk.py --print-magnet 2026-03

REM 2. add that magnet in qBittorrent; let it finish; leave both .zst files
REM    in data\raw\reddit\dumps\ with their exact names

REM 3. filter it into data\raw\reddit\, then delete the ~62 GB of dumps
python lubriscraper\pipeline\reddit_bulk.py --months 2026-03 ^
    --profile curated-list-only --tag reddit-curated --min-comment-score 4 ^
    --delete-after-filter
```

Several months in one go, stopping once the token target is met:

```cmd
python lubriscraper\pipeline\reddit_bulk.py ^
    --months 2026-03,2026-02,2026-01,2025-12,2025-11,2025-10 ^
    --profile curated-list-only --tag reddit-curated --min-comment-score 4 ^
    --target-tokens 400M --delete-after-filter
```

`--target-tokens` accepts `400M`/`2_500_000`; the loop reports cumulative yield
after each month and prints how many more months it projects you need.
A month missing its `.zst` is skipped with the magnet to fetch it, not fatal.
Both `.zst` and plain `.jsonl` dumps are accepted, so small fixtures work too.

**Disk and SSD.** `--delete-after-filter` removes each month's dumps once
filtered, so peak disk is **one month (~47 GB)** rather than the whole run. But
**keep the dumps until you are happy with the filter settings** - re-running
with different comment thresholds is then free, and re-downloading 68 GB is
not (this is how the `--min-comment-score` table above was produced, twice over
the same dumps). Measured total for 5 months: ~340 GB downloaded, peak disk
~70 GB. Endurance counts bytes written and deleting costs nothing, so ~340 GB
is ~0.06% of a 1 TB drive's 600 TBW rating - wear is a non-issue. Free space is
the real constraint.

### Why `--profile curated-list-only`

The original floors (`plan/reddit-scraper.md`: score >=100 Tier A / >=25 Tier B,
>=20 comments) are far too strict to reach 400M tokens. Measured on the same
2.53M-submission slice:

| profile | posts | tokens | months for 400M |
|---|---|---|---|
| `curated` (original floors) | 672 | 0.21M | ~96 months (8 years) |
| `+ min_comments 10, min_score 25` | 1,384 | 0.40M | ~51 months (4.2 yr) |
| **`curated-list-only`** | **15,410** | **3.55M** | **~7.7 months** |

(all measured on the same 44.5-hour slice, so the three rows are directly
comparable; a real month under this profile yields **78.0M tokens**)

`min_comments 20->10` is not the lever - it only moves 182 posts. The score
floors are: relaxing them is worth **16.9x**. `curated-list-only` therefore
keeps the subreddit allowlist as the only quality gate (plus `min_body` 100,
removed / nsfw / bot / mod / link-post, and unverified `?` subs), which is the
curation argument `subreddits.md` already makes - "a 3k-member trade sub never
produces a 100-point post". Per-flag overrides still win over the preset.

The local `RS_2026-01.zst` is a **truncated** slice - 2026-01-01 00:00 ->
01-02 20:31, ~44.5 hours - and there is no `RC_*` dump for it, so every record
is `kind: "document"` with no answers. A full month including comments is what
produces the Q&A `conversation` records the distillation work needs. Replace
that slice rather than keeping it alongside a full 2026-01, or the pipeline
counts the same posts twice.

**`num_workers` caveat.** Per-source file sharding needs at least one file per
worker *per source*. With fewer, every worker reads that source whole: the
token ratio still holds (each worker emits its full weighted share) but the
documents repeat a bit more, and the loader prints a `[data]` note saying so.
Single-file sources hit this at `num_workers > 1`.

## Layout

```
substrate/          the package (model, data, trainer, config, tokenizer, ffns)
configs/            debug.yaml / 370m.yaml / 1.4b.yaml
configs/sources.yaml  named data sources for weighted mixing (data.mix)
scripts/            train.py, train_bpe.py, download_data.py, smoke_test.py,
                    generate.py (sampling + KV selftest), eval.py (held-out loss),
                    mix_data.py (weigh + combine corpora),
                    split_heldout.py (2% curated hold-out for reddit eval),
                    test_resume.py (run selection + mix resume guard)
data/raw/           put .jsonl or .parquet anywhere under here (any depth)
data/raw/reddit/    dumps/ = raw Arctic Shift .zst (not trainable);
                    reddit-curated_*.jsonl = the built corpora
data/heldout/reddit/ curated docs held out of training (reddit eval set)
data/smoke/         synthetic corpus for the smoke test
ckpts/              per-run folders ckpts/<name>-<n> (180m-0, 180m-1, ...);
                    re-run auto-resumes the latest, --new starts the next number
runs/               tensorboard event files, one dir per run (tensorboard --logdir runs)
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
- **Per-run checkpoint folders**: every training session lives in
  `ckpts\<name>-<n>` (`180m-0`, `180m-1`, ...). Re-running the same command
  auto-resumes the latest folder; `--new` starts the next number (`--name`
  still isolates differently-named experiments). `keep_last_k` pruning applies
  *within* a folder, so earlier runs are never touched. A changed model config
  is refused on resume (config hash mismatch) - pass `--new`.
- **Choosing WHICH run to resume**: once a newer run exists, the default always
  picks it, so older runs need `--run`. `-1` is the legacy unnumbered folder
  (`ckpts\sub180m`), then `0`, `1`, ... See the table with `--list-runs`:

  ```cmd
  python scripts\train.py --config configs\180m.yaml --list-runs
  ```

```
    --run  -1  sub180m      step 12,000    (unrecorded - pre-mix-era)
    --run   0  sub180m-0    step  6,002    fineweb-edu 67% / reddit-curated 33%
  ```

- **Resuming runs that used different data mixes**: the model config hash does
  not see the data, so every checkpoint also records the mix it was trained on
  and a resume with a *different* mix is refused (both are printed). Pass the
  right one per run with `--mix`, so one config can drive several runs:

  ```cmd
  REM continue the 100% fineweb run (sub180m, step 12000). It predates mix
  REM recording, so the first resume needs --assume-mix.
  python scripts\train.py --config configs\180m.yaml --run -1 ^
      --mix fineweb-edu=1.0 --assume-mix

  REM continue the 67/33 run (sub180m-0) - its mix is recorded, so it just works
  python scripts\train.py --config configs\180m.yaml --run 0
  ```

  Checkpoints written before this was added record no mix; resuming one needs
  `--assume-mix` to adopt the current mix (recorded from then on) or the
  correct `--mix`. Once a run has been stamped, every later resume of it is
  checked automatically.
- **Ctrl+C pauses cleanly**: press Ctrl+C once and the run finishes its current
  step, saves a checkpoint (with the mix recorded) and exits - re-running the
  same command resumes from there. A second Ctrl+C force-quits as before, and
  either way you only ever lose steps back to the last periodic checkpoint
  (`keep_last_k` pruning still applies).
- **Watch**: `step | loss | lr | tok/s` every 50 steps; `heldout loss | ppl` at
  eval intervals. Loss ~10.5 at init; <3.5 within the first hour on 370m.
- **TensorBoard**: every run also writes `runs\<name>-<n>` beside
  `ckpts\<name>-<n>` — resume appends to the same event dir, `--new`/`--name`
  keep runs separate. Scalars:
  `train/loss`, `train/lr`, `train/grad_norm`, `train/tokens_seen`,
  `train/tokens_per_sec` (at `log_every`), `eval/heldout_loss`,
  `eval/heldout_ppl`, `eval/best_heldout_loss` (at `eval_every`), plus the full
  config on a `config` text tab. Open with `tensorboard --logdir runs`; set
  `tensorboard: false` in the config to turn it off (or if the package is
  missing — training warns once and continues).
- **Data budgeting**: FineWeb-Edu 100BT sample = 286 GB total (140 files;
  ~2.15 GB and ~0.75B tokens per file). `download_data.py --files N` pulls
  exactly N files. Tokens seen = steps x (micro_bs x grad_accum x seq_len);
  steps = target_tokens / 131k. Examples: 1B tokens = 7,630 steps; 4B = 30,500.
- **Where to get more data** (same loader, drop under `data/raw/`):
  FineWeb-Edu (default), DCLM, FineCode, OpenWebMath. Parquet or jsonl, any
  nesting, `.zst` jsonl also supported.
- **Idea cluster**: do not modify the backbone. Register a module and switch the
  config — see `IDEA_CLUSTER.md`.
- **Mixing**: `data.mix: {name: weight}` against `configs/sources.yaml` draws
  that share of *tokens* per source; `scripts/mix_data.py` builds the block and
  reports the epoch cost. See "Mixing data sources by weight" above — the
  weights shipped in `370m.yaml` are honest about the ratio but **not** about
  how many times the reddit half repeats.

## "No data files matched" triage

Interrupted HuggingFace downloads stay as `<name>.parquet.incomplete` - they are
NOT usable data and are ignored by the loader. `train.py` now preflights and
prints exactly what is on disk before building the model:

- `N interrupted (*.incomplete)` -> a download was cancelled; re-run
  `python scripts\download_data.py --files 2` - it resumes, not restarts.
- `0 of everything` -> run `download_data.py` first.
- files exist but glob misses -> they landed somewhere else; check the printed
  globs vs the actual path and fix `train_glob` in the config.
