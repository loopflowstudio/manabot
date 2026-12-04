# MTG-699: Scale Scene to w160l8+ and compare Transformer vs packed GRU program encoders

## Outcome & "Done when"

Advance `ml-research` (`GOAL.md`) by measuring whether scaling Scene's width and
depth to `w160l8` and `w384l8` (and testing width/depth trade-offs) produces
verified playing-strength gains at declared cost on TLA (within-Scene
comparisons, with archived v11 recipes as benchmarks), and by settling whether the sinusoidal Transformer or packed GRU program
encoder is stronger and faster per unit cost at scale.

Done when:
1. A committed L4 scaling bench measures throughput (`s/upd`, collection/learning/prep
   breakdown, `ms/row`), VRAM (`coordinates/vram_peak_bytes`), RSS
   (`coordinates/rss_bytes`), dispatched SDPA kernels, `behavior_log_ratio_*`,
   and CUDA BF16 collection/learner parity across `w160l8` (`gru` and
   `transformer`), `w160l4`, `w256l8`, `w384l4`, and `w384l8` (`gru` and
   `transformer`), selecting the chunk size (`collection_rows`/`learner_rows`)
   and confirming zero CUDA BF16 bugs before full runs launch.
2. *(Endpoint amended to u300 for budget; see Decisions taken headless 1.)*
   A two-seed (`40901`, `40902`) controlled comparison of `Scene w160l8`
   (`5×32` heads, `depth=8`) with `encoder="transformer"` (5.31M params) vs
   `encoder="gru"` (5.05M params) finishes 400 updates on the 7,859-pool TLA
   trophy split with zero nonfinite gradients or rejected steps, and is scored
   on **64+ held-out TLA deals** (`held_out_deal(0..63)`, 256+ crossed games
   per seed-pair, Command-replayed) head-to-head and against `native-v4`.
3. `Scene w160l8` is compared head-to-head against the archived `v11 w160l8`
   recipe benchmarks (`tla-v2` `screen-ep2@4090{1,2}` and 1-epoch
   `screen-ep1@4090{1,2}`, each seated as it ran; they lack QK norm and z-loss,
   so a result names whole recipes, not the Scene representation)
   on 64+ held-out TLA deals at equal updates (`u400`) and equal active L4
   training time (plus the `w160l8@u2000` anchor; equal-time only where
   machine class and process packing match the archive, else reported void), with whole-deal 95%
   bootstrap intervals and backend/device execution receipts.
4. `Scene w384l8` (`6×64` heads, `depth=8`, 29.11–30.59M params) and one
   width/depth contrast arm (`w160l4` or `w384l4`, chosen from Pass 1's bench)
   train to 400 updates and are scored on 64+ held-out TLA deals against
   `Scene w160l8`, `native-v4`, and the archived `v11 w384l8` recipe benchmark
   (`tla_w384l8_promotion/w384l8-qk@4090{1,2}`, verified available; no paid v11
   control run).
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
encoder head-to-head, `Scene` vs archived `v11` recipes (equal-update and equal-time), `w160l8`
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
     encoded 4 cards together).
   - **Concept review re-measured (MPS BF16, w160l8, 16 decisions, 0.002
     tolerance): both critics fail before any optimizer step, by different
     mechanisms.** GRU: value differs 3.54e-3 with identical prepared input,
     grad enabled vs disabled (no cache involved). Transformer: 0 for grad
     mode, 7.81e-3 cold vs warm printing batch. Max legal log-prob error
     2.0e-5 / 4.1e-5. CPU float32 at w160l8 and w384l8, both encoders: exact
     log-probs, value ≤ 9.54e-7 before/after fused Adam. The fix is not
     pre-chosen: on L4, isolate grad mode from cache grouping and name the
     differing stage (program encoder vs jagged trunk SDPA) before changing
     precision or math. A small `behavior_log_ratio_*` cannot certify the
     critic.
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
   - **Archived opponents verified (concept review):** all seven raw endpoints
     downloaded and reopened with `TorchBackend.load_policy`; Etude outcomes
     finished. SHA-256 prefixes (seed 40901 / 40902), active seconds:
     `screen-ep1 u400` f7a23886b03b / ae53acd268c6, 25,462 / 26,027;
     `screen-ep2 u400` c4c90b1b86aa / 270fe6f64875, 31,286 / 32,458 (match pins);
     `w384l8-qk u400` d69f44914b3e / 6eea03deb735, 26,674 / 27,509 (one epoch,
     QK norm, z-loss; both seeds shared one 2-slot Colab L4; source
     `68810557954e`); `w160l8 u2000@40902` 26ff27b76cff, 206,866 (8 heads,
     deals 160–191). Declare pins with full digest, byte count and clock from
     the archived milestone. `screen-ep1` reopens with QK norm disabled and its
     revision `19cf5408d24b` predates z-loss.
   - Corpus verified: 7,859 playable train pools, 873 held-out, four-leg
     pairings valid at indices 0–191.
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

5. **What each comparison claims (concept review; Chosen: within-Scene
   comparisons decide, archived v11 endpoints are recipe benchmarks. Passed
   over: a fresh v11 arm with matched stabilizers, rollout and compute to
   attribute differences to the representation — a separate research outcome
   needing a paid control run).**
   - Encoder: change only `SceneConfig.encoder` at `w160l8`. Scale: hold the
     chosen encoder fixed across widths/depths on the same corpus
     (`w160l4` vs `w160l8` is the direct depth comparison). v11: each archive
     seated as it ran; published head-to-heads name the whole recipe per seat.
     Attributing a v11 gap to graph edges, or a width gap to attention width,
     is a confound to state, not a claim.
   - One frozen implementation for all paired arms: no MTG-697 kernel or
     MTG-698 input-column change lands between arms of a comparison; such a
     change means repeating the affected comparison.
6. **Decision rule, frozen before scores (chosen headless, for review).**
   - Primary encoder endpoint: fixed `held_out_deal(0..63)`, all four seed
     pairings, at equal eligible active time, with `u400` beside it. Average
     the four crossed legs and seed-pair scores within each deal, then
     bootstrap the 64 deal indices; show individual seeds. The interval
     conditions on these four trained policies (two seeds per encoder; the
     encoders consume different init draws even at the same seed).
   - Switch the default to `transformer` only if its equal-time score has a
     95% lower bound above 50% and a point estimate ≥ 55%. Anything else keeps
     GRU (the incumbent and v11's encoder) for the wide run, claiming
     superiority only if GRU clears the same bar. Passed over: a
     cost-adjusted margin, harder to freeze before pace is measured.
   - Any score-triggered extension beyond 64 deals is exploratory, not
     primary. A single-seed wide arm is exploratory.
7. **Research result, not standing-recipe verification.** The combat
   saturation probe (`manabot/training/combat_probe.py:40`) needs v11 columns and
   stays off; the report marks the standing combat guard unmeasured. Each
   score is published with replay coverage, first-64 drops, unreadable games
   and numerical guards.
8. **Fixed Torch float32 scoring** for every comparison, including fresh
   `native-v4` anchor games; archived heuristic curves may differ in precision
   or heuristic version and stay out of the primary tables.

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
- **Missing R2 control checkpoints:** settled; all seven archived endpoints
  exist and reopen (De-risking 4).
- **Incomplete or failed eval deals:** Any match with `< 4` valid Command-replayed
  legs is excluded from scores, diagnosed from its play logs, and retried via
  `--retry-failed` or explicit deal recovery before citing results.
- **Provider capacity refusals:** Queued runs spend zero attempts; if Colab L4
  declines capacity after retries, switch to `rp-l4-s2` or `rp-l40s-s6` and
  record the dated change in `experiments/reports/tla_scene_scale.md`. A
  different machine class or packing voids the equal-time comparison against
  the Colab archives (no caveat path); equal-update games and comparisons
  between equally placed Scene arms still stand. Report actual clocks and
  placements for every arm.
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
  Pass 1 adjusts only `collection_rows` / `learner_rows` (physical
  chunking). `streams=256` and the 64-transition floor stay fixed: they define
  experience per update and per schedule step. An unaffordable arm is
  shortened or reported unaffordable, never run with fewer streams.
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

## Passes

- Pass 1a `736f9bc88`: recipe, both CPU smokes through saved checkpoints, four Command-replayed legs vs pinned `screen-ep2@40901`, rendered report.
- Pass 1b `c592d4035`: Stage A colocated gates; Transformer pre-Adam BF16 critic failure; eight solo GRU updates.
- Pass 1c `a65a875bc`, `2f1316248`: float32 final critic MLP; both `w160l8` encoders pass CUDA BF16 parity and finish eight shared updates.
- Pass 1d `ca93b4060`..`cc994277a`: Stage B and row limits. 256 rows for the `w160l8` pair and `w384l8` GRU. Measured shared pace 68.25 (GRU) / 97.01 (Transformer) active s/update. `w384l4` GRU failed warm-printing critic parity (0.002026 vs 0.002 tolerance). `w384l8` Transformer passed parity, logged six solo updates, then stalled in native collection (stack, 256-slot snapshot and u6 rolling save in R2). About USD 0.80 of USD 3.00 bench committed.

### What Pass 1 taught (realign 2026-12-04, from `scratch/concept-review.html` at `5dc6ef531`)

- The u400 Pass 2 objective does not fit its USD 12 allocation on any
  placement we can get: 256 rows on RunPod L4 projects USD 15.22; Colab
  refused allocation. The plan's own rule is that an unaffordable arm is
  shortened, never run with fewer streams.
- The experiment has no production path from training to an encoder
  decision: `experiments/tla_scene_scale.py` declares only 8-update bench
  stages and a smoke-tag `report()`; no u-endpoint jobs, no seating of saved
  raw players by line/update/digest/clock, no deal-level estimate.
- The old `tla_scene_parity` smoke's pytest selector now matches fourteen wide
  cases and zero `w64l2` cases, so it can fail on `w384l4` before testing its
  own model (regression on this branch).
- The recipe copies width/heads/depth into a v11 `ModelConfig` for shape
  validation and precision (`tla_scene_scale.py:49–64`), which records a v11
  FFN of 1,536 beside Scene's actual 800. One attempt, two model descriptions.
- The `w384l4` warm/cold critic gap comes from program vectors differing by
  1.75e-5 propagating through trunk and readout; the trunk itself is
  grad-mode-invariant. Not yet bounded at its source.
- Native stall: locally, stream 56 of the snapshot takes ~50.5 s on
  `DeclineChoice` at turn 33 upkeep (action 235); the other 20 suspect streams
  replay in < 7 s. Cause (Rust function) unknown.
- Depth contrast as proposed (`w160l4`@64 rows vs `w160l8`@256 rows) changes
  two things; row limits alone moved eight-update game counts (2,067 vs 2,058).

### Decisions taken headless (for review)

1. **Pass 2 endpoint u300, two seeds, both encoders, USD 12 allocation kept**
   (review recommendation; ~USD 11.50 for two paired RunPod L4 windows incl.
   startup). Done-when 2 and 3 read `u300` for the equal-update endpoint; the
   original u400 objective is recorded as unmet in the report, before scoring.
   Schedule stays 2,000 steps, 256 streams, 50-update raw milestones, 64
   primary deals. Passed over: keep u400 and move USD 3.22 from Pass 3 (total
   ≈ USD 23.0 of 24 with < USD 1 margin on variable game lengths, and no price
   yet for a Transformer-selected Pass 3). Archived equal-update opponents
   need verified u300 pins; their u400 policies stay as named strength anchors.
2. **Equal-time vs the Colab archives is void on RunPod** (already the plan's
   rule); within-Scene equal time uses the common eligible time all four
   players reach with comparable occupancy, else "primary endpoint unavailable".
3. **`w384l4` is diagnosed and excluded** from the scaling set; Done-when 1's
   all-candidate requirement is met by the selected models plus a recorded
   diagnosis. Passed over: requiring it to clear the gate and finish eight
   updates (spends bench budget on an arm no pass uses; `w160l4` is the depth
   contrast).
4. **Depth contrast at equal row limits:** `w160l4` and `w160l8` both at 256
   physical rows, priced before Pass 3. Passed over: each at its tested limit,
   which would publish a configuration comparison, not depth.

### Pass 1e (next): Production path, gate repair, shape authority, stall and critic diagnosis — no paid training

- **Endpoint and scorer.** Declare `scene-w160l8-{gru,transformer}@{40901,40902}`
  to u300 (schedule 2,000, 256 streams, 256 rows, raw milestones every 50).
  Seat each saved raw player by training line, update, digest and active
  clock through existing `held_out_deal`, `play_batch`, Etude seatings and
  `bootstrap_mean_interval`: H2H at u300 and at the common eligible time
  (15% tolerance, actual occupied slots), each vs `native-v4`, vs archived
  `screen-ep1`/`screen-ep2` at u300 (verify and pin u300 milestones: digest,
  bytes, clock) with u400 as anchors, and the `u2000` anchor on deals 160–191.
  Pool four crossed legs × four seed pairings per deal, bootstrap the 64 deal
  means, report each seed pair and every eligibility failure. Exercise the
  whole seating grid offline against local fixture checkpoint records.
- **Gate repair.** Restore the `tla_scene_parity` smoke to selecting only its
  `w64l2` GRU case; scale jobs pass their declared architecture; share the
  parity assertions. Smoke seatings come from the stored smoke roots of the
  declared jobs (or only the two supported smokes). Run the old smoke and one
  wide job through their own selectors. Keep historical Etude names.
- **One shape authority.** `validate_training_model` and precision selection
  read the actual Scene width/heads at the recipe boundary; reported FFN and
  parameter counts come from the loaded Scene policy. Older attempts stay
  readable with their recorded v11 companion.
- **Critic diagnosis (`w384l4`).** Feed saved warm and cold program vectors
  through the same forward mode; compare block outputs, `value_node`, pooled
  features, final value. Test the smallest precision correction under the
  original 0.002 tolerance. If the shared forward changes, re-run the
  `w160l8` pair parity at the new revision before Pass 2 launches.
- **Stall diagnosis.** Profile snapshot stream 56 (one-slot CPU vector, small
  RSS) around action 235 on the writing revision; name the Rust function.
  Fix in this branch if it is an engine blow-up on the shared path, else file
  a Task with the reproduction. Required before any long wide-Transformer
  rental; does not block the GRU-selected Pass 3 path.
- **Report:** add the endpoint amendment (u300, u400 unmet, void Colab
  equal-time) above the scoring section before any Pass 2 score.
- Teaches: whether the scorer produces a deal-level estimate from real
  checkpoint records, and whether the critic and stall issues are local
  precision/engine defects.

### Pass 2: `w160l8` encoder pair to u300 (2 seeds), scoring

- Launch both seed pairs on two-slot RunPod L4 under `--max-usd` within the
  USD 12 allocation at one frozen revision. Score as declared in Pass 1e on
  Torch float32 locally; milestones u100/u200 on 32 deals. Publish guards
  beside each score. Apply Design choice 6 to pick the Pass 3 encoder.

### Pass 3: `w384l8` and `w160l4` contrast (u300, Pass 2 encoder)

- Price `w160l4`@256 rows (and the wide Transformer only if selected and the
  stall is resolved) under shared load before launch; train on the same
  placement within USD 9 minus overrun. Score vs `scene-w160l8`, archived
  `w384l8-qk`, `screen-ep2`, `native-v4`, anchor. Single-seed is exploratory.

### Pass 4: Report, verification, cleanup

- Complete the report (answer, one chart per question, deal bootstrap,
  digests, receipts, launcher costs once, guards incl. combat guard
  unmeasured, recommendation on scale and encoder). Confirm rentals
  terminated, run acceptance tests and `scripts/public_api.py check`, render
  `etude report`, delete `scratch/`.

## Review targets

The next concept review passes when:

1. `experiments/tla_scene_scale.py` declares the u300 `w160l8` pair (two
   seeds) and an `eval_jobs`/`report` path that seats each saved raw player
   by line, update, digest and clock; an offline fixture run of that grid
   produces a 64-deal (or fixture-sized) deal-bootstrap estimate and lists
   eligibility failures.
2. The `tla_scene_parity` smoke selector collects exactly its `w64l2` case,
   and a scale job's selector collects exactly its declared architecture.
3. Training records one model description: precision/alignment and the
   reported FFN/parameter count derive from the Scene model, not a v11
   `ModelConfig` copy.
4. The `w384l4` critic gap is attributed to a named stage with a test, and
   either a precision fix passes at 0.002 (with the `w160l8` pair rechecked)
   or the arm stays excluded with the diagnosis in the report.
5. The stream-56 slow step is attributed to a named native function with a
   reproduction, fixed or filed.
6. The report records the u300 endpoint amendment and void Colab equal-time
   before any Pass 2 score; u300 archive pins are verified.

## Docs written

- `experiments/reports/tla_scene_scale.md`: pre-scoring experiment report with
  the opening finding paragraph, offline validation / inspection commands,
  shared training design, architecture parameter table, staged L4 execution and
  placement rules, 64-deal scoring/guard protocol, and archived `v11` recipe
  benchmark table. No other user-facing docs (`manabot/README.md`, `docs/`,
  `experiments/README.md`) change because MTG-699 leaves `SceneConfig`,
  `SceneBlock`, public APIs, CLI flags, and Academy unchanged (`manabot/README.md`
  already documents `SceneConfig`).
- **Open question from `write-docs`:** `docs/experiments.md#how-a-claim-gets-made`
  says a finding's opening paragraph should not hold a pre-chosen numeric
  threshold that decides whether a result is a win (deciding after reading the
  evidence), whereas `AGENTS.md` asks for a numeric prediction/refutation and
  Design choice 6 freezes a `≥ 55%` point estimate + `> 50%` 95% lower-bound
  bar for switching from `gru` to `transformer`. The report reconciles this by
  framing `≥ 55%` / `> 50%` as the **Pass 3 operational selection rule** (which
  encoder advances into `w384l8` within USD 24) while leaving the final
  default-encoder recommendation to be decided after reading the full strength,
  throughput, and cost evidence. Confirm whether to keep that split or replace
  the Pass 3 operational gate with a judgment call after Pass 2.

## Deferred findings

- **Fresh matched v11 arm (File Task):** attributing a Scene vs v11 gap to the
  representation needs a v11 run with QK norm, z-loss and identical rollout,
  learning and compute. Separate research outcome; paid.
- **Scene combat saturation probe (File Task):** formal promotion of Scene to
  the standing recipe needs attack/block saturation readings with the same
  final-50-update thresholds; this study reports strength without it.
- **`SceneBlock` feedforward width decoupling (Drop for now):** Scene MLP is
  800 vs v11 1,280 at w160l8 and 2,304 vs 1,536 at w384l8; stated as a
  confound rather than changed, to avoid checkpoint churn.
