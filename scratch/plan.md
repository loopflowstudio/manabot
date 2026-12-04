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
2. A two-seed (`40901`, `40902`) controlled comparison of `Scene w160l8`
   (`5×32` heads, `depth=8`) with `encoder="transformer"` (5.31M params) vs
   `encoder="gru"` (5.05M params) finishes 300 updates on the 7,859-pool TLA
   trophy split with zero nonfinite gradients or rejected steps, and is scored
   on **64+ held-out TLA deals** (`held_out_deal(0..63)`, 256+ crossed games
   per seed-pair, Command-replayed) head-to-head and against `native-v4`.
3. `Scene w160l8` is compared head-to-head against the archived `v11 w160l8`
   recipe benchmarks (`tla-v2` `screen-ep2@4090{1,2}` and 1-epoch
   `screen-ep1@4090{1,2}`, each seated as it ran; they lack QK norm and z-loss,
   so a result names whole recipes, not the Scene representation)
   on 64+ held-out TLA deals at equal updates (`u300`), with the `u400` and
   `w160l8@u2000` strength anchors. The RunPod/Colab equal-time comparison
   is void. Report whole-deal 95%
   bootstrap intervals and backend/device execution receipts.
4. `Scene w384l8` (`6×64` heads, `depth=8`, 29.11–30.59M params) and one
   width/depth contrast arm (`w160l4` or `w384l4`, chosen from Pass 1's bench)
   train to 300 updates and are scored on 64+ held-out TLA deals against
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
- Pass 1e `3e8c63053`: four u300 jobs, pinned archive and fixture-scored replay grid, exact smoke selectors, Scene-owned settings, w384l4 critic diagnostic and retained mana-planning stall filed as MTG-701. No paid run.


### Review 3 (`94fbdf47a`): frozen trial failed on Scene reads

All four frozen u300 runs (`06dc2acf6d65`) stopped before u50 with
`unreadable_game_rate_exceeded`; replay attributed 21 prefixes to flashback
offers and 5 to Force of Negation's exile payment. ≈USD 1.31 committed. Pass
2d repaired both reads; Review 4 confirmed all five repair targets.

### Decision taken headless 2026-12-04 (for review)

**Close the frozen trial as a negative feasibility result, repair both Scene
reads, then launch a fresh synchronized two-seed encoder pair on the
corrected revision.** The fresh pair is a new comparison (new freeze =
new commit + Etude run IDs), not a resume: the repairs change Scene word keys
and inputs, so no frozen line can continue. Budget: ≈USD 1.5 spent of the
USD 24 study ceiling; the fresh pair keeps its USD 12 cap (quoted ≈USD 11.8)
and Pass 3 keeps USD 9, ≈USD 22.5 total, under USD 25. Passed over: stopping
after the repairs with throughput only (leaves Done-when 2–4 unanswered with
budget unspent); resuming or substituting single seeds (mixes policy inputs,
changes the estimate); raising the unreadable threshold. The review left
this allocation open (its question 2); `ship-review` surfaces it.

### Pass 2: `w160l8` encoder pair (frozen trial, closed)

- 2/2b `8c625cf6a`, `bf5ddc778`, `3c06791d3`: four u300 launches; typed JSON
  readout, startup eligibility, Scene roster admission, archive pin,
  diagnostics. 40901 equal time ineligible (Transformer u0 13.339 s before
  GRU writer start). All four failed as above (`7ab443d18`).

- Pass 2d `0bd3912a7` repaired flashback and exile-from-hand Scene reads, removed the v11 model companion, verified all 26 prefixes and both CPU policies, and closed the frozen trial in the report.

- Pass 2e `04b6fe460`..`511e390fa`: four writers packed on one Blackwell; GRU 40902 failed CUDA critic parity pre-Adam, three peers cancelled, zero checkpoints, rental deleted.

- Pass 2f `106ea580e`..`e66e064b3`: traced the original forwards; first
  variation was runtime program pooling (atomic span sums). Ordered pooling
  (`ScenePolicy.pool_programs`) fixed it: Blackwell probes `516e95df5ae9`,
  `40b1fd6a2e7c` (four writers, both encoders, pre/post Adam) peaked at
  2.38e-7 same-input and 0.00177 warm-printing, within 0.002. ≈USD 0.27,
  rentals deleted. Setup-failure/queued readout fixtures added. Synced
  catalog moved the replay next-state digest `b60121ffc859` → `b7601f713389`;
  all 26 frames and 132/90 branches still pass. No u300 checkpoint exists yet.

### Review 5 (`scratch/concept-review.html` at `ca7de917d`)

Targets 1, 2, 3, 5, 6 met; target 4 (live R2 report read) failed only because
the shared launcher timed out over SSH and the report aborted. Findings, all
`Fix here` before another allocation (scheduled in Pass 2g):

1. **Cohort identity.** The default declaration still names the same four
   addresses (`scene-w160l8-paired-{gru,transformer}` @ 40901/40902) as the
   failed `04b6fe460` allocation; failure discovery (`tla_scene_scale.py:440`)
   matches job+seed+config across the study, so old failures would leak into
   the new selection.
2. **Launcher outage.** `tla_scene_scale.py:1287` lets a launcher SSH timeout
   suppress the whole report.
3. **Replay digest per catalog.** `replay_scene_scale_failures.py:27` hard-codes
   one expected digest for two catalogs.
4. **Wide release before scoring.** `wide_encoder` (`tla_scene_scale.py:1219`)
   returned `selected · transformer` from equal-time scores alone with the
   u300 grid absent.
5. Front-door launch text (report ~lines 145–147) still says one seed per L4;
   mark historical and point at the four-writer rule.

Separate outcomes stay deferred (matched v11 arm, Scene combat probe).
MTG-701 owns the wide-Transformer stall; recheck its retained action on
current main (`469207c16` changed coupled Delve search) before a wide
Transformer arm.

### Decision taken headless 2026-12-04 (for review)

- **Fresh job names inside the existing `tla_scene_scale` study** (review
  question 1). Passed over: a new experiment address — isolates evidence but
  splits the spending ledger and needs the hard-coded study reader changed.
- **Show the equal-time encoder statistic as soon as it exists, release the
  wide run only after the required u300 grid completes** (review question 2).
  Passed over: gating the statistic itself, which hides evidence.

### Pass 2g: fresh cohort, outage-tolerant readout, then the u300 pair

Delivers: the four corrected writers under fresh names, launched on one
four-slot Blackwell at the corrected revision (quote under the remaining
USD 12 cap), with a report that reads without the launcher. Teaches: the
encoder answer at w160l8 (equal-time + u300 grid) — Done-when 2 and 3.

1. Fresh u300 job names; derive launch, smoke selection, failure lookup,
   metric reads and checkpoint discovery from the same two declarations;
   record the four addresses and the source revision before training. Old
   records stay readable at their addresses.
2. Fetch launcher standings once; on unavailability use the stored-state
   reader with the same scoped listing and say placement/terminal cause are
   unavailable, keeping scores, diagnostics and verified checkpoints.
3. Bind each expected replay digest to its catalog identity.
4. Split `wide_encoder`: encoder choice from equal-time; wide readiness only
   when the u300 grid (H2H, `native-v4`, archives) is complete; list what
   remains.
5. Fix the front-door launch instructions; re-freeze the catalog; launch;
   score on 64 deals at USD 0 after review.

Implemented in `e93dd021f` from `85c1ed626104735726ceb37139edc8e44b572b69`.
The scoped verifier passed in 79.590 s (245 passed, eight CUDA skips). Public
API matched and package boundaries passed (51 passed, one skip in 206.60 s).
The rebuilt target-clause catalog `5d818e86266e` verified all 26 frames,
132 native branches and 90 Command branches in 32.29 s with next-state digest
`d89dd21e3f58`. The verifier also passed on the prior `79289fca66c6` catalog
and rejected the original catalog's digest against it. Both CPU smoke
checkpoints reopened and delivered four valid Torch CPU legs each. The live
R2 readout returned results with standings available and with an injected
launcher failure. The four-job Blackwell quote was USD 11.70.
Submission `7b189c41d53b` admitted all four fresh addresses on
`rp-pro6000-s4-94a2d412b7f2` at `e93dd021f423`.

**Counterexample for review.** The synced catalog replay and CPU smoke
passed, and all four Blackwell attempts then failed CUDA BF16 warm-printing
critic parity. Both GRUs reached 0.00251484 after one fused Adam step;
both Transformers reached 0.00209719 before Adam (tolerance 0.002).
Same preparation and cold printings were within 2.38e-7, and ordered
pooling stayed exact on identical token states. This leaves a reproducible
warm-cache discrepancy on the frozen revision. Review the retained traces
and compare cold and warm program-vector stages before another paid
training run. Etude deleted the rental at 16:24:49 UTC for about USD 0.14
estimated. No writer opened, no policy was saved and no strength scoring
ran. Pass 3 and Done-when 2–5 remain open.

### Review 6 (`scratch/concept-review.html` at `c26f47f61`, reviewing `24b4c1baf`)

All five Pass 2g targets met (fresh addresses, outage readout, per-catalog
digests, provisional vs wide readiness, launch under USD 12). The trial still
produced zero policies: printing-cache hit patterns change the critic.
Findings, both `Fix here`:

1. **Printing reuse is visible to the critic.** `SceneInference.printings`
   (`scene_policy.py:498–511`) encodes only cache misses together; warming one
   of four cards changes GRU packing / Transformer buckets. Blackwell warm
   errors 0.002515 (GRU after Adam), 0.002097 (Transformer before Adam), cold
   ≤ 2.38e-7. The first differing CUDA stage is unknown: the test's stage
   hooks start after both collection calls (`test_scene_self_play.py:160–189`).
   A local MPS instrumented run gave a different picture (Transformer cold vs
   grad-enabled learner 0.002485, warm = cold), so only the actual CUDA warm
   pair can name the stage. Enlarging the tolerance or more FP32 is not a fix.
2. **Size the next freeze from Scene's measured pace.** The 4.1 h window
   (`tla_scene_scale.py:101`) allows ≤ 49.2 s/update; Scene's only measured
   pace is 68.25 / 97.01 s on L4; the 36.6 s Blackwell number is v11. Fresh
   job names again (the `scene-w160l8-u300-*` addresses own terminal
   failures). Put current u300 status beside the frozen u400 prediction at
   the top of the report, keeping the original prediction and dated
   amendments.

Separate outcomes unchanged (matched v11 arm, Scene combat probe, MTG-701
before any wide Transformer).

### Decisions taken headless 2026-12-04 (for review)

- **Repair by a per-printing reference (review Q1 → recommended).** Encode
  each printing independently through the shared differentiable encoder as
  the reference; keep packed execution only where CUDA outputs, gradients and
  measured throughput match it. Passed over: tolerance change, FP32 program
  encoder (hides the source), permanent one-call-per-card (unpriced).
- **Window from the slower corrected arm's measured four-writer pace, inside
  the USD 20 encoder-comparison cap** (report §"Four-run placement
  amendment"; review Q2). If that pace puts u300 above the remaining
  comparison cap, record the endpoint unaffordable rather than shorten it.
  Passed over: holding the USD 12 staging quote, which the window cannot fit.

### Pass 2h: printing-invariant critic, priced re-freeze, launch

Delivers: a Scene critic whose value does not depend on which printings the
collector cached, proven on CUDA for both encoders, and a fresh u300 pair
launched with a window sized from measured Scene pace. Teaches: the first
divergent stage on CUDA, the cost of printing-stable batching, and (if the
writers run) the encoder answer at w160l8 — Done-when 2 and 3.

1. Instrument the CUDA warm fixture: capture per-definition, per-program
   vectors at token encoding, span pooling, the program-to-printing sum
   (`scene_policy.py:~352`), the assembled table and the critic, for cold,
   partial-hit and full-hit collection and for the learner. Retain first
   divergent stage, worst warm row, weight and prepared-input digests, and a
   same-table injection control. One probe rental, cap ≈ USD 2.
2. Add the per-printing reference and fix the shared printing path
   (`ScenePolicy.encode_printings` / `SceneInference`) with the smallest
   change that makes a printing's vector independent of its batch-mates;
   collection caches stay scoped to fixed weights; learner recomputation stays
   differentiable. Test cold/partial/full hits, both encoders, before and
   after Adam, at 0.002, plus gradient agreement with the reference.
3. Measure four-writer Scene pace on Blackwell for the slower arm in the same
   probe; price u300; declare fresh job names; update report top (u300
   status beside frozen u400 prediction); re-freeze and launch, or record
   unaffordable.

**Pass 2h result.** Started at `ca5400c6a`. `012b023fa` makes each printing's
packed shapes independent of the collection cache and binds the synced
Reality Fracture catalog's replay digest. Both CPU smokes reopened and
delivered four valid Command-replayed legs apiece. The verifier through
`8b3451a32` passed 260 tests with eight CUDA skips in 147.785 s. The public
API matched and package boundaries passed (51 passed, one skip in 20.38 s).

**Counterexample for review.** The single paid probe (`6ccc9a430e57`) hit
two fixture comparisons before all four writers could open. The GRU
forwards matched across cache patterns and the reversed-order gradient
comparison differed by `6.10e-5`. The Transformer differed first at
printing token encoding (`0.005859375`) between cold inference mode and
warm no-grad mode. Under the collector's no-grad mode, the Transformer
partial and full paths matched the learner before Adam. The fixture now
isolates cache hits, forward ordering, and gradient agreement. Both
encoders passed the corrected fixture on CPU and MPS BF16 before and after
Adam. Etude confirmed machine deletion at 17:00:09 UTC and estimated
USD 0.09. There is no post-Adam CUDA pass, four-writer pace, or priced u300
window. Review the corrected fixture and the retained CUDA trace before
authorizing another probe. Done-when 2–5 remain open.

### Pass 3: `w384l8` and `w160l4` contrast (u300, GRU unless the bar switches)

- Gate: the fresh u300 comparison on the corrected revision completes its guards
  and grid after review. Price `w160l4`@256 and
  `w384l8`@256 under the intended shared load; USD 9 minus overrun; an
  unaffordable pair stays unrun. Score vs `scene-w160l8`, `w384l8-qk`,
  `screen-ep2`, `native-v4`, anchor. Wide Transformer needs MTG-701.

### Pass 4: Report, verification, cleanup

- Complete report (answer, one chart per question, deal bootstrap, digests,
  receipts, launcher costs once, guards incl. combat unmeasured,
  recommendation). Confirm rentals terminated, acceptance tests,
  `public_api.py check`, render `etude report`, delete `scratch/`.

## Review targets

The next concept review passes when:

1. A committed CUDA trace names the first stage where warm and cold
   collection differ for the frozen fixture (or shows none after the fix),
   with weight/input digests and a same-table injection control.
2. The parity fixture passes at 0.002 on CUDA BF16 for both encoders with
   cold, partial and full printing-cache hits, before and after fused Adam,
   and a per-printing reference agrees with the packed path on vectors and
   gradients. No tolerance or precision change carries the pass.
3. The report records the chosen batching's measured throughput cost for both
   encoders against the previous packed pace.
4. The next freeze uses fresh job names, a window computed from the slower
   corrected Scene arm's measured four-writer pace, and a quote within the
   USD 20 comparison cap; it is launched at the recorded revision, or the
   report records it unaffordable.
5. The report opens with current u300 status beside the frozen u400
   prediction, with the original prediction and dated amendments preserved.

## Docs written

- `experiments/reports/tla_scene_scale.md`: pre-scoring experiment report with
  the opening finding paragraph, offline validation / inspection commands,
  shared training design, architecture parameter table, staged L4 execution and
  placement rules, 64-deal scoring/guard protocol, and archived `v11` recipe
  benchmark table. Pass 2d records the failed trial and CPU verification.
- `docs/engine.md` describes the projected flashback route, stack exit and
  exile payment. `manabot/README.md` describes Scene self-play settings.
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
