# MTG-699: Scale Scene to w160l8+ and compare Transformer vs packed GRU program encoders

## Outcome & "Done when"

Advance `ml-research` (`GOAL.md`) by measuring whether scaling Scene's width and
depth to `w160l8` and `w384l8` (and testing width/depth trade-offs) produces
verified playing-strength gains over matched v11 controls at declared cost on
TLA, and by settling whether the sinusoidal Transformer or packed GRU program
encoder is stronger and faster per unit cost at scale.

Done when:
1. A committed L4 scaling bench measures throughput (`s/upd`, collection/learning/prep
   breakdown, `ms/row`), VRAM (`coordinates/vram_peak_bytes`), RSS
   (`coordinates/rss_bytes`), dispatched SDPA kernels, `behavior_log_ratio_*`,
   and CUDA BF16 collection/learner parity across `w160l8` (`gru` and
   `transformer`), `w160l4`, `w256l8`, `w384l4`, and `w384l8` (`gru` and
   `transformer`), selecting the chunk size (`collection_rows`/`learner_rows`)
   and confirming zero CUDA BF16 bugs before full runs launch.
2. A two-seed (`40901`, `40902`) controlled comparison of `Scene w160l8`
   (`5×32` heads, `depth=8`) with `encoder="transformer"` (5.31M params) vs
   `encoder="gru"` (5.05M params) finishes 400 updates on the 7,859-pool TLA
   trophy split with zero nonfinite gradients or rejected steps, and is scored
   on **64+ held-out TLA deals** (`held_out_deal(0..63)`, 256+ crossed games
   per seed-pair, Command-replayed) head-to-head and against `native-v4`.
3. `Scene w160l8` is compared head-to-head against matched retained `v11 w160l8`
   controls (`tla-v2` `screen-ep2@4090{1,2}` and 1-epoch `screen-ep1@4090{1,2}`)
   on 64+ held-out TLA deals at equal updates (`u400`) and equal active L4
   training time (plus the `w160l8@u2000` anchor), with whole-deal 95%
   bootstrap intervals and backend/device execution receipts.
4. `Scene w384l8` (`6×64` heads, `depth=8`, 29.11–30.59M params) and one
   width/depth contrast arm (`w160l4` or `w384l4`, chosen from Pass 1's bench)
   train to 400 updates and are scored on 64+ held-out TLA deals against
   `Scene w160l8`, `native-v4`, and a matched `v11 w384l8` (`tla-v3`) control
   (reusing R2 `tla_w384l8_promotion/w384l8-qk` if complete, else training one
   matched seed on the same L4 class).
5. `experiments/reports/tla_scene_scale.md` publishes the committed pre-scoring
   finding paragraph, all training/eval tables, launcher-reported costs (within
   the USD 25 ceiling), guard readings, and a concrete recommendation on both
   Scene scaling and the default program encoder.

## Demo

Run the offline experiment validation, local smoke, and report view:

```sh
uv run --no-sync etude check experiments/tla_scene_scale.py
uv run --no-sync python -m pytest -qs tests/training/test_scene_self_play.py -k "train_mode_collection_and_learner_agree or tla_scene_scale"
etude report experiments/tla_scene_scale.py --source r2://manabot/jobs --open
```

Expected result: `etude check` validates every training/eval declaration with
aligned head widths; the parity test passes for both `gru` and `transformer` at
`w160l8` before and after a fused Adam step; and the report opens with the
encoder head-to-head, `Scene` vs `v11` (equal-update and equal-time), `w160l8`
vs `w384l8` / width-depth trade-off curves, `native-v4` progress curves, and
the `ML`/`PERF` health panels.

## Acceptance check

Headless end-to-end verification through the recipe, checkpoint store, and
vector evaluator (before launching paid runs, and again on final checkpoints):

```sh
ETUDE_HOME=$(mktemp -d) uv run --no-sync python -m pytest -qs \
  tests/training/test_scene_self_play.py \
  tests/model/test_scene_checkpoint.py
uv run --no-sync python scripts/public_api.py check
```

Expected result:
- Both `gru` and `transformer` `ScenePolicy(160, 5, depth=8)` pass train-mode
  collection/learner parity before and after fused Adam, save/reload cleanly
  through `TorchBackend.save_policy`/`load_policy` with exact logits/values,
  and complete a 1-update CPU smoke on TLA trophy decks through
  `experiments/tla_scene_scale.py`.
- `scripts/public_api.py check` reports zero diff against `tests/public_api.json`.
- For every scored paid run, 100% of scheduled 64-deal (256-game/pair) endpoint
  matches deliver valid, Command-replayed outcomes with recorded execution
  receipts, `numerical/rejected_steps == 0`, and `numerical/nonfinite_count == 0`.

## De-risking findings (measured locally on `50dd3c8fa9`)

1. **Parameter counts (`ScenePolicy` vs `ActorCritic`):**
   Measured directly against `managym.WORLD_SETUP` (`tla-v2`/`tla-v3` layout):

   | Architecture | `w` | `h` | `d` | `head_dim` → jagged pad | MLP hidden | Params (GRU) | Params (Transformer) |
   | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
   | `v11 w64l2` | 64 | 4 | 2 | 16 | 256 | 0.87M | — |
   | `v11 w160l8` (`tla-v2`) | 160 | 5 | 8 | 32 | 1280 | 6.87M | — |
   | `v11 w384l8` (`tla-v3`) | 384 | 6 | 8 | 64 | 1536 | 25.35M | — |
   | `Scene w64l2` (MTG-609) | 64 | 4 | 2 | 16 → 24 | 256 (4×) | 0.49M | 0.53M |
   | **`Scene w160l8`** | 160 | 5 | 8 | 32 → 40 | 800 (5×) | **5.05M** | **5.31M** |
   | `Scene w160l4` | 160 | 5 | 4 | 32 → 40 | 800 (5×) | 3.09M | — |
   | `Scene w256l8` | 256 | 4 | 8 | 64 → 72 | 1024 (4×) | 11.21M | — |
   | `Scene w384l4` | 384 | 6 | 4 | 64 → 72 | 2304 (6×) | 16.69M | — |
   | **`Scene w384l8`** | 384 | 6 | 8 | 64 → 72 | 2304 (6×) | **29.11M** | **30.59M** |

   - `ScenePolicy` already has `qk_rms_norm(q, k, 1.3)` built into every
     `SceneBlock` (`manabot/backends/torch/scene_policy.py:123`), so depth-8
     attention stability is already present.
   - `ScenePolicy`'s default head selection (`head_width ∈ {64, 32, 16, 8}`)
     yields 8-aligned `head_dim` (`32` for `w160`, `64` for `w256`/`w384`),
     8-aligned `multiplicity_keys` padded width (`40` and `72`), and 8-aligned
     4-head program Transformer `head_dim` (`40`, `64`, `96`).
   - `SceneBlock.mlp` hardcodes hidden width `heads * width`
     (`scene_policy.py:105`), giving `5×` at `w160l8 h5` and `6×` at
     `w384l8 h6`. Keeping `SceneConfig` and `SceneBlock` unchanged avoids
     checkpoint-schema churn and merge conflicts with sibling branches MTG-697
     and MTG-698; Pass 1 verifies whether `w384l8` fits comfortably in 11 GiB
     VRAM per L4 slot.
2. **`encoder="transformer"` parity, BF16, and checkpointing:**
   - Verified locally on `ScenePolicy(160, 5, depth=8, encoder="transformer")`:
     checkpoint save/reload via `TorchBackend.save_policy`/`load_policy`
     reproduces logits and values to `0.000e+00`.
   - CPU and MPS float32 train-mode collection/learner parity after fused Adam:
     `max_lp = 0.000e+00`, `max_v = 4.77e-7` for both `gru` and `transformer`.
   - **Caught BF16 nuance on `transformer`:** `packed_gru` explicitly disables
     autocast (`manabot/backends/torch/packed_gru.py:56`) and runs in float32,
     whereas `nn.TransformerEncoderLayer` (`scene_policy.py:317`) runs inside
     BF16 autocast AND triggers PyTorch's prototype nested-tensor fast path
     under `torch.no_grad()` (`SceneInference`). On MPS BF16, `max_lp` stayed
     tiny (`1.26e-5`), while `max_v` hit `1.56e-2` (1 BF16 ULP at `|v|≈2.5`
     because collection encoded `Island` in a 1-card batch while the learner
     encoded 4 cards together). **Pass 1 MUST test CUDA BF16 parity and
     `behavior_log_ratio_*` for `transformer` on L4**; if CUDA BF16 hits a
     dtype mismatch or parity drift > tolerance, we will disable autocast around
     `self.transformer` (matching `packed_gru`'s float32 contract) or bypass
     the nested-tensor fast path in Pass 1 before running Pass 2.
3. **Program structure and local timing on real TLA games (64-row chunk):**
   - Real TLA games average `65.0` nodes and `7.5` edges per decision, with
     `48` distinct cards (`5,513` card tokens) and `1,282` runtime tokens per
     64-row chunk.
   - `gru` executes `162` sequential recurrent steps for cards and `109` for
     runtime text; `transformer` packs all cards into just `5` power-of-two
     buckets `[(44, 64), (27, 125), (22, 32), (6, 15), (3, 162)]` and runtime
     text into `6` buckets. Host prep is identical (`0.17–0.18 ms/row` on M4
     Max).
   - Single-game CPU/MPS eval speed for `w160l8` is `11.7–12.9 ms/decision`
     (`~2.1 s/game` scalar) and `w384l8` is `13.7–17.1 ms/decision`, so 64-deal
     vectorized evaluation on local Apple Silicon / `mini-r2` runs in minutes
     for USD 0.
4. **Operational tooling & corpus findings:**
   - `manabot/recipes/tla_trophy_pools.py` reads
     `experiments/data/mtg409/pools-v2/corpus.json` (7,859 train / 873 held-out
     pools). In a fresh worktree, fetch locally with
     `uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json`
     (Etude stages `corpus_input()` automatically on remote pods).
   - `pyproject.toml` locks `etude-sdk==0.5.1`, while `~/.etude/launcher.sqlite`
     uses schema `>= 0.5.3` (`ondemand_startup_allowance`). Remote launches,
     status, and quotes use `/Users/jack/.local/bin/etude` (`etude`), whereas
     isolated offline fixtures use `ETUDE_HOME=$(mktemp -d) uv run --no-sync etude ...`.
   - `SelfPlay` for Scene requires `checkpoint_learner=False`,
     `run_settings=RunSettings(combat_probe_every=0)` (v11 combat probe reads
     `ObservationSpace.layout.arrays`), `bucketed_shapes=False`,
     `live_tokens=False`, and `unreadable_threshold=0.01`.

## Design choices (made headless — for review)

1. **Training population & baseline recipe (Chosen: standing 7,859-pool TLA
   trophy corpus + `tla-v2`/`tla-v3` hyperparameters; Passed over: 134-deck
   `tla_frontier` corpus).**
   - Why: The brief requires **50+ held-out TLA deals**. `tla_frontier.py` has
     only 16 training-corpus deals with no held-out split, whereas
     `tla_trophy_pools.py` / `tla_trophy_deals.py` provides 436 disjoint
     held-out deals (`held_out_deal(0..435)`) and pinned R2 `v11 w160l8`
     controls (`tla-v2` `screen-ep2@4090{1,2}`, plus 1-epoch `screen-ep1@4090{1,2}`).
   - Shared learning settings across Scene arms: `streams=256`, `transitions=64`,
     `workers=4`, `threads=2`, `schedule_steps=2000`, `tau_scale=0.1`,
     `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`,
     `epochs=1` (matching `tla-v3` and `screen-ep1`; `tla-v2`'s `screen-ep2`
     still serves as the standing equal-time bar!), `logit_z_loss=1e-4`,
     `checkpoint_every=50`, `checkpoint_weights="raw"`, `bf16` on CUDA, fused
     Adam, `unreadable_threshold=0.01`, `combat_probe_every=0`.
2. **Keep `SceneConfig` and `SceneBlock` schema untouched (Passed over: adding
   `feedforward_dim` to decouple `MLP = heads * width`).**
   - Why: Avoids checkpoint format changes and merge conflicts with parallel
     MTG-697/MTG-698 branches stacked on MTG-609. Both `w160l8 h5` (5.05M) and
     `w384l8 h6` (29.11M) already match v11's parameter scale closely (6.87M
     and 25.35M) and keep 8-aligned head widths. Revisit only if Pass 1 shows
     `w384l8` exceeds 11 GiB VRAM on 2-slot L4.
3. **Evaluation grid: 64 held-out deals at endpoints, 32 at milestones
   (`u100, u200, u300`), with optional top-up to 160 deals on close H2H pairs
   (Passed over: fixed 50-deal custom split or full 160 deals on every arm).**
   - Why: `held_out_deal(0..63)` aligns with `tla_control`'s `DEALS=32` /
     `ENDPOINT_DEALS=160` indexing (zero overlap with `anchor` deals `160..191`),
     exceeds the 50+ deal requirement (256 games/seed-pair; 1,024 games for the
     2×2 encoder H2H), and plays at `$0.00` on local Apple Silicon / `mini-r2`.
4. **Rental target & budget cap: 2-slot Colab L4 (`colab-l4-4x-s2`, fallback
   `rp-l4-s2` / `rp-l40s-s6`) under a strict USD 24.00 total experiment ceiling
   (under the USD 25 autonomous limit).**
   - Why: Matches the `tla-v2` control machine class (2-slot Colab L4) so
     equal-time comparisons are valid without voiding, and keeps ~7–8 full
     400-update runs + the 8-update bench comfortably inside USD 25. If Colab
     L4 is unavailable and we fall back to RunPod L4/L40S, we will mark
     cross-host equal-time comparisons against Colab `tla-v2` with the machine
     caveat per `docs/experiments.md#objective-and-guards`, and keep same-host
     equal-time comparisons (GRU vs Transformer, `w160l8` vs `w384l8`) exact.

## Source of truth

- **Experiment declaration:** `experiments/tla_scene_scale.py` (`Config`,
  `settings`, `train`, `training_jobs`, `eval_jobs`, `report`).
- **Model & checkpoint contract:** `manabot/scene/config.py` (`SceneConfig`),
  `manabot/backends/torch/scene_policy.py` (`ScenePolicy`, `SceneBlock`,
  `SceneInference`), `manabot/scene/checkpoint.py`.
- **Population & evaluation arena:** `manabot/recipes/tla_trophy_pools.py`
  (`pools-v2/corpus.json`), `manabot/eval/tla_trophy_deals.py` (`held_out_deal`,
  `play_batch`, `trophy_environment`, `trophy_heuristic`), and
  `manabot/recipes/tla_trophy_cohort.py` (`V2_MEDIUM_40901`, `V2_MEDIUM_40902`,
  `LARGE_40902`).
- **Record & findings:** `experiments/reports/tla_scene_scale.md` plus Etude
  records under `r2://manabot/jobs/tla_scene_scale/`.

## Affected surfaces and consumers

- `experiments/tla_scene_scale.py` (new Etude experiment module)
- `experiments/reports/tla_scene_scale.md` (new report; opening finding
  paragraph committed before Pass 2 scoring launches)
- `tests/training/test_scene_self_play.py` (extend parity test to cover both
  `gru` and `transformer` at `w160l8`, plus offline recipe/smoke check for
  `experiments/tla_scene_scale.py`)
- `manabot/backends/torch/scene_policy.py` (**only if** Pass 1 exposes a real
  CUDA BF16 parity/dtype bug in `encode_program_tokens` for `transformer`)
- Unchanged consumers that must keep working: `manabot/eval/batch_play.py`
  (`play_deals` mixed Scene/v11 device routing), `manabot/eval/tla_control.py`,
  `manabot/scene/checkpoint.py`, `scripts/public_api.py check`, and
  `tests/test_package_boundaries.py`.

## Absent and error states

- **Unreadable Scene decisions:** `GameErrorPolicy(unreadable_threshold=0.01,
  recover_capacity=True)` settles isolated unreadable games with durable
  receipts and stops the run if the rate exceeds 1% (zero unreadable games
  occurred across 13,473 TLA games in `tla_scene_parity`).
- **Missing R2 control checkpoints:** Pass 1 checks whether
  `tla_aligned_bf16/screen-ep1@4090{1,2}` and
  `tla_w384l8_promotion/w384l8-qk@4090{1,2}` exist and reopen cleanly on the
  current engine before Pass 2/3 depend on them; if `w384l8-qk` is absent,
  Pass 3 trains a matched fresh `v11-w384l8` seed.
- **Incomplete or failed eval deals:** Any match with `< 4` valid Command-replayed
  legs is excluded from scores, diagnosed from its play logs, and retried via
  `--retry-failed` or explicit deal recovery before citing results.
- **Provider capacity refusals:** Queued runs spend zero attempts; if Colab L4
  declines capacity after retries, switch to `rp-l4-s2` or `rp-l40s-s6` and
  record the dated change in `experiments/reports/tla_scene_scale.md`.
- **Numerical instability:** `Learner` rejects nonfinite losses/gradients
  without stepping; any arm with `numerical/rejected_steps > 0`,
  `numerical/nonfinite_count > 0`, or `behavior_log_ratio_selected_abs_max >= 0.2`
  stops promotion and is recorded as a refuting/guard failure.

## Operational boundary

- **Memory (2-slot L4):** per-process `coordinates/rss_bytes <= 24 GiB` and
  `coordinates/vram_peak_bytes <= 11 GiB`.
- **Budget:** hard experiment ceiling **USD 24.00** (under USD 25 `--max-usd`),
  broken down as:
  - Pass 1 bench (8 updates × 8 arms): cap USD 3.00 (expected ~$0.80–1.50).
  - Pass 2 `w160l8` GRU vs Transformer (400 updates × 2 seeds × 2 encoders):
    cap USD 12.00 (expected ~$6–8 on 2-slot Colab L4).
  - Pass 3 `w384l8` + width/depth contrast (+ matched `v11-w384l8` if needed):
    cap USD 9.00 (expected ~$4–6 on 2-slot Colab L4).
  - Pass 4 evaluation (64+ held-out deals): **USD 0.00** on local Apple Silicon
    / `mini-r2`.
- **Wall clock per run:** Pass 1 measures exact `s/upd` on L4. If any `w384l8`
  or `w160l8` arm at `streams=256` projects > 20 hours for 400 updates on L4,
  Pass 1 documents the exact trade-off and adjusts `collection_rows` /
  `learner_rows` (or `streams`) cleanly before launching Pass 2.
- **Security & privacy:** No auth, credentials, telemetry, untrusted inputs, or
  deployment surfaces change; `lf security-review` is not needed.

## Exclusions

- **MTG-697 scope:** No custom CUDA/C++ kernels, Rust/Python host-prep
  rewrites, or `torch.compile` integration for Scene throughput optimization.
- **MTG-698 scope:** No `ObjectNode` Rust schema changes (explicit card stats,
  evergreen keywords, sideboard disclosure).
- **No MLX Scene backend:** Scene stays Torch-only (CUDA training; CUDA/MPS/CPU
  evaluation via `play_deals`' automatic family-aware routing).
- **No kickstarting or `checkpoint_learner` warm forks for Scene:** All Scene
  runs train from scratch (`pretrained=None`, `teacher=None`,
  `checkpoint_learner=False`).
- **No `w64l2` retrain:** MTG-609 (`tla_scene_parity`) already established
  `w64l2`; this Task starts at `w160l8` and scales upward (plus a `l4` depth
  ablation).

## What goes

- No existing code, models, tests, or fixtures are deleted (this is an additive
  scaling and encoder-comparison study stacked on MTG-609).
- Old MTG-609 `scratch/plan.md` content is replaced by this MTG-699 plan; other
  archived MTG-609 files in `scratch/` remain untouched so rebasing onto `main`
  after PR #711 merges stays conflict-free.

## Passes

### Pass 1: Recipe, CUDA BF16 parity gate, and 8-update L4 scaling bench (De-risks everything)

- **Goal:** Prove (or falsify) that `ScenePolicy` at `w160l8` and `w384l8` with
  both `gru` and `transformer` encoders runs cleanly in CUDA BF16 with
  acceptable VRAM, speed, FlashAttention dispatch, and collection/learner
  parity — before spending > USD 2.
- **Work:**
  1. Fetch `experiments/data/mtg409/pools-v2/corpus.json` locally and check
     availability/reopenability of R2 controls (`tla-v2` `screen-ep2@4090{1,2}`,
     `screen-ep1@4090{1,2}`, and `tla_w384l8_promotion/w384l8-qk@4090{1,2}`).
  2. Extend `tests/training/test_scene_self_play.py::test_train_mode_collection_and_learner_agree_before_and_after_update`
     to test both `gru` and `transformer` at `w160l8` (and fix any CUDA BF16
     parity/dtype bug in `scene_policy.py` if L4 smoke exposes one).
  3. Create `experiments/tla_scene_scale.py` with bench arms (`updates=8`,
     `seed=40901`) covering:
     - Chunking: `w160l8-gru` at `collection_rows=learner_rows=64` vs `256`
     - Encoder: `w160l8-transformer` (`chunk=256` or best)
     - Width/depth grid: `w160l4-gru`, `w256l8-gru`, `w384l4-gru`,
       `w384l8-gru`, `w384l8-transformer`
     plus a one-forward SDPA op dispatch receipt (`sdpa_receipt.json`,
     mirroring `tla_aligned_bf16.py`) and the CUDA parity test in bench setup.
  4. Launch the 8-update bench on 2-slot L4 (`--max-usd 3.00`), record exact
     `s/upd`, phase breakdown, VRAM, RSS, `behavior_log_ratio_*`, and SDPA ops
     in `experiments/reports/tla_scene_scale.md` (Exploratory bench section).
- **Exit gate:** Exact L4 `s/upd` and VRAM measured for every arm; zero CUDA
  BF16 crashes or parity violations; chunk size and `w384l8` feasibility
  settled; choice of width/depth contrast arm (`w160l4` vs `w384l4` vs
  `w256l8`) locked from measured cost/capacity ratio.

### Pass 2: Controlled `w160l8` Transformer vs packed GRU comparison (400 updates, 2 seeds)

- **Goal:** Settle the encoder comparison (`transformer` vs `gru` at `w160l8`)
  and measure `Scene w160l8` against matched `v11 w160l8` controls (`tla-v2`
  and `screen-ep1`).
- **Work:**
  1. Commit the **pre-scoring finding paragraph** in
     `experiments/reports/tla_scene_scale.md` (question, numeric expectation,
     strongest confound, cost cap <= USD 24) before launching training.
  2. Launch 4 runs (`scene-w160l8-gru` and `scene-w160l8-tf` on seeds `40901`,
     `40902`, `updates=400`, `checkpoint_every=50`, raw weights, using the
     chunk size selected in Pass 1) on 2-slot L4 (`max_usd <= 3.00`/run).
  3. Run local/free-pool (`$0`) evaluation on **64 held-out TLA deals**
     (`held_out_deal(0..63)`) at `u400` and **32 held-out deals** at `u100`,
     `u200`, `u300`:
     - `scene-w160l8-tf` vs `scene-w160l8-gru` head-to-head (all 4 seed
       pairings = 1,024 games at `u400`, plus equal-time pairing if pace
       differs by > 10%)
     - Both arms vs `native-v4`
     - Both arms vs retained `v11 w160l8` controls (`tla-v2` `screen-ep2` at
       equal updates and equal active time; `screen-ep1` at equal updates if
       pinned on R2) and vs `LARGE_40902` (`w160l8@u2000`, deals `160..191`).
  4. Verify all guards (numerics, VRAM, RSS, `behavior_log_ratio_*`, 100%
     Command replay) and pick the winning program encoder for Pass 3.

### Pass 3: Scale to `w384l8` and width/depth trade-off (400 updates)

- **Goal:** Test whether scaling Scene beyond `w160l8` to `w384l8` (and a
  width/depth contrast arm) improves held-out playing strength per update and
  per L4 hour, and compare against a matched `v11 w384l8` (`tla-v3`) control.
- **Work:**
  1. Launch `scene-w384l8` (winning encoder from Pass 2, seed `40901` — plus
     `40902` if remaining budget comfortably permits) and the selected
     width/depth contrast arm (`scene-w160l4` or `scene-w384l4`, seed `40901`),
     plus `v11-w384l8` (`tla-v3` recipe, seed `40901`, ONLY if
     `tla_w384l8_promotion/w384l8-qk@40901` is not available on R2).
  2. Score all Pass 3 endpoints (`u400`) on the same **64 held-out TLA deals**
     (`held_out_deal(0..63)`) and milestones (`u100, u200, u300`) on 32 deals:
     - `scene-w384l8` vs `scene-w160l8` (equal updates & equal active time)
     - `scene-w384l8` vs matched `v11 w384l8` and `tla-v2` `v11 w160l8`
     - Width/depth contrast arm vs `scene-w160l8` and `scene-w384l8`
     - All arms vs `native-v4` and `LARGE_40902` anchor.

### Pass 4: Optional high-power top-up, final report, and verification

- **Goal:** Close any narrow confidence interval and leave a complete,
  reproducible report and clean PR.
- **Work:**
  1. If the primary `transformer` vs `gru` H2H or `Scene w160l8` vs `v11` H2H
     95% CI at 64 deals is within ±4 pp of 50%, top up that pair to **160
     held-out deals** (`held_out_deal(0..159)`) on `$0` local/mini-r2 eval.
  2. Complete `experiments/reports/tla_scene_scale.md` with plain-language
     verdict, whole-deal 95% bootstrap intervals, checkpoint SHA-256 digests,
     execution backend/device receipts, launcher-reported costs, guard summary,
     and explicit recommendation (adopt/keep-as-switch/drop) for both model
     scale and program encoder.
  3. Confirm all rentals terminated (`etude status`), run tests and
     `scripts/public_api.py check`, and verify `etude report` renders cleanly.
