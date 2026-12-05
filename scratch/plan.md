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

- Pass 2g `e93dd021f`: fresh cohort names, launcher-outage readout, per-catalog
  replay digests, provisional vs wide readiness; submission `7b189c41d53b` on
  `rp-pro6000-s4` failed CUDA warm-printing critic parity (GRU 0.00251 after
  Adam, Transformer 0.00210 before), ≈USD 0.14, no writer opened.
- Pass 2h `012b023fa`..`261359d36`: one forward per distinct printing
  (`ScenePolicy._printing_programs`, `SceneInference.printings`), so a
  printing's packed shape is independent of the cache. Probe `6ccc9a430e57`
  (≈USD 0.09, deleted 17:00:09 UTC) stopped on two fixture artifacts, not
  model bugs: reversed gradient-accumulation order (GRU number-projection grad
  6.10e-5) and a cold call in inference mode vs warm no-grad (Transformer
  token encoding 0.00586, critic 0.00145). `261359d36` separates ordering,
  matches gradient order and runs every collection call in the sampler's
  no-grad mode; both encoders pass on CPU and MPS BF16 before and after Adam.
  Verifier 260 passed / 8 CUDA skips; public API and boundaries clean. No
  post-Adam CUDA pass, no four-writer pace, no priced u300.

Study spend so far ≈USD 2.0 of USD 24 (frozen trial ≈1.31, bench ≈0.80 earlier
within its own cap, probes 0.27 + 0.14 + 0.09).

### Decisions taken headless 2026-12-04 (for `ship-review`)

- **Equal-update strength is the primary encoder endpoint (Review 8 Q1).**
  Wave direction packs training onto shared multi-slot templates, so strict
  four-writer occupancy is not reserved. Equal time is reported only when the
  recorded occupancy is exactly the four writers. Passed over: reserving
  four-writer occupancy (overrides a person's placement direction).
- **A completed deal with incomplete execution evidence keeps its raw result
  and waits for CPU replay before it counts; the cohort keeps its 2,000-step
  schedule (Review 8).**
- **The frozen result is read and resumed at its scoring revision `e7b6dc71b`
  (Review 9 Q1).** Strict identity checks stay. Passed over: relaxing
  `training_roots` for main's `card_frames` field, or rescoring on main.
- **Paid scaling closes at the failed 11 GiB guard; GRU stays default
  (Review 9 Q2).** Done-when 4 (`w384l8` + contrast arm) is answered "not run:
  frozen VRAM guard failed" (GRU 40902 13.48 GiB, first over 11 GiB at u166).
  This narrows the brief; surface it prominently. Passed over: raising the
  memory limit after seeing results.
- **Recovery covers the whole declared schedule, including both early
  `native-v4` panels (Review 10 Q1, recommended).** Passed over: closing them
  as abandoned.
- **Historical recovery stays on the verified engine binary (Review 10 Q2,
  recommended).** A host needing a different build is a separate grid unless
  a person names equivalence evidence first.

### Finished passes

- Pass 2i `9a01641f0`, `c8e1da94f`: CUDA BF16 probe `c8a567c61719` passed both
  encoders through Adam (peak 4.77e-7); pace 62.15 / 82.81 s/update;
  submission `3d82fb618dae` on one `rp-pro6000-s8`.
- Pass 2j `43ae6465b`, `f39a0b976e`, `e7b6dc71b`: all four writers reached
  u300 (seven-writer occupancy, equal time ineligible). Primary grid 256/256
  pairings, 1,024 Command-replayed games: Transformer 52.25% (50.00–54.49%),
  packed GRU kept. native-v4 u300 grid complete: every writer trails
  (GRU 41.02 / 41.80%, Transformer 36.33 / 40.23%). Study spend USD 16.56 of 24.
- Pass 2k `e0a11914c9`..`3dbd7fd601`: synced main (`7bd946a171`); Scene
  flashback / exile-payment reads ported to MTG-726 `PlayTerms`/`LeaveStack`
  with directed fixtures; main's endpoint DB reader; frozen read command at
  `e7b6dc71b` reproduces the primary score; cutoff table (GRU 40902 dropped
  2,368,929 alternatives over 8,639 of 15,434,303 decisions); recovery script
  delivered one u100 pairing (`f093d3540df8…`) on the original extension
  `5470f623411d…`. Of 26 historic prefixes, 18 reach the exact frame on the
  synced engine, 8 diverge; all 26 replay at `e7b6dc71b` (digest
  `25db46c52086…`). `verify_plan.py` stopped at 270 s in the full card build;
  remainder deferred to CI. No CPU host available (mini-r2 queued,
  mini-heart busy, shared launcher's frozen quote failed on `train_paired`
  importability).

### Review 10 (`scratch/concept-review.html` at `d2007a05b`, reviewing `1de0c0169d`)

Targets 1–3 met. Target 4 unmet: the recovery script's `FAMILIES` allowlist
(`experiments/recover_scene_scale_deals.py:25–33`) omits `native-v4-u100` and
`native-v4-u200`, and its 2,432-pairing size assertion passes only because of
the omission, so the report's 1,868 + 157 remaining count misses 153 pairings.
True outstanding at this read: **2,178 of 3,200** (encoder H2H u100 54, u200
103; native-v4 u100 94, u200 59; archive 1,868). Three `Fix here` findings,
all in Pass 2l:

1. Recovery and remaining-work counts derive from the frozen scorer's
   declared `grid.matchups`, not a family list.
2. Before any write run, compare `process_fingerprints()` against the
   recorded runtime (extension `5470f623411d…`, source `e1ba4a9169f0…`);
   `admitted_score` alone accepts a receipt with the extension digest zeroed.
3. The Iroh fixture (`managym/src/scene/tests.rs:124–137`) checks each
   offer's encoded price: {8}{R} printed, {4}{R} granted.

### Pass 2l complete

- `3fe2dd19fc` derives recovery from the full frozen grid, gates writes on both engine digests, checks both encoded Iroh prices, and reports every panel's pending count.

`scene-cpu-recovery-pass2l-01` delivered three u100 pairings (`af12e3e27cf1`,
`6e3a5dc532d5`, `4ca2b0405a31`) in 40.02 s with one laptop worker at USD 0.
All 12 Command replays passed. Etude's stored receipts name the pinned engine
and Torch CPU float32. The frozen `endpoint_scores` and recovery listing
agreed on all 2,175 remaining keys of 3,200, including
`native-v4-u100-gru@40901` deal 0 (`310ad715fc8d`). Both u300 panels remain
complete. The u300 encoder result remains 52.25% (50.00–54.49%), packed GRU
retained. Mini-r2 was occupied. The report lists the remaining work by panel.

Pass start `e827faadc0`. The directed Iroh nextest passed (0.182 s, 113.54 s
including build), three focused Scene scoring and gate tests passed (18.66 s,
with both digest rejection cases rerun in 7.09 s),
the public API snapshot matched (2.98 s), and all 52 package-boundary checks
passed (28.32 s). Ruff and Rust workspace formatting passed. The pass-scoped
`scripts/verify_plan.py` run passed three conformance and 351 rules tests and
reached the 270 s local window while compiling all card test targets. The
remaining verifier checks go to CI.

### Ship-review handoff

Done-when 4 stays "not run". GRU 40902 breached the frozen 11 GiB VRAM guard.
The report records the incomplete CPU panels and archive receipts. Review
the outcome before publication and keep the usual cleanup in the delivery
step.

## Review targets

The next concept review passes when:

1. The recovery listing and the report's remaining counts come from the
   frozen scorer's declared schedule: a missing early `native-v4` key appears,
   a complete u300 key does not, and the total matches per-key admission
   (2,178 at Review 10's read, less any recovered).
2. A recovery write run refuses a runtime whose `process_fingerprints()`
   differ from extension `5470f623411d…` / source `e1ba4a9169f0…`; read-only
   inspection still works.
3. The Iroh fixture asserts the encoded {8}{R} and {4}{R} prices per offer.
4. The archive and progress panels are complete on the original scorer, or
   the report names the missing CPU host and the exact per-panel remaining
   counts, with those panels marked incomplete.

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
- **Card-identity transfer split (File Task, Review 10):** claiming an
  advantage on unseen cards needs a held-out split by card identity; this
  study's deals hold out pools, not cards.

## Loop note

Review 10 is the third consecutive review to settle earlier targets and add
recovery-path findings. Pass 2l is scoped to those three fixes plus an honest
count; if Review 11 still finds target 1–4 unmet, block for a person rather
than iterate again.
