# MTG-788 Buildable Plan: Targeted State Re-Injection & De-Noised Value Calibration

**Settled design provenance:** Round 4 design after Fable + Astra reviews ([feedback-fable.md](feedback-fable.md), [feedback-astra.md](feedback-astra.md)) · Prior evidence: [tla_frontier_snapshots.md](../../experiments/reports/tla_frontier_snapshots.md) · `1a9d996c4` (`experiments/value_calibration.py`, `experiments/reports/value_calibration.md`)
**Scope boundary:** Matchup / card-file / cross-set curriculum lives in `MTG-787`. This task owns **state-level re-injection and value/tactical diagnostics** inside the fixed 50/50 TLA+FDN `w384l8` deck population.

---

## 1. Outcome & Demo

### User-visible outcome
1. **Lean Real-Game Value Lens (`manabot/eval/value_lens.py` + `scripts/run_value_lens.py`):** A backend-agnostic, Torch-free evaluation module and CLI that captures one independent root per held-out game stratified across `0–100%` progress deciles, runs independent pilot draws (`N_pilot = 16`) to define the contested slice (`15% <= p_pilot <= 85%`) separately from independent split-half scoring rollouts (`N_half = 16 + 16` independent `RestoreOptions.shuffle_libraries` + policy seeds), caches the parent root pack on disk, and re-scores any candidate checkpoint's critic on identical roots (with optional `--self-rollouts`).
2. **Redesigned Lever A (`manabot/training/`):** Zero-Rust-change state re-injection with:
   - Observable zero-lookahead `BoardFilter` on `CapturePolicy` backed by `vector.slot_metadata(mask)` with full turns `(turn + 1) // 2`.
   - Independent per-sibling library shuffles (`sibling_branch_mode="independent_shuffle"`) and unbiased uniform bank sampling + FIFO eviction (`draw_mode="uniform"`).
   - Unbiased critic training on restarted trajectories (`snapshot_critic_scope="all"` / `"roots"`) with full terminal outcome targets (`restart_value_lambda=1.0`) while leaving fresh rows (`filter_scope="actor_critic"`, `value_lambda=0.8`) and actor selection (`top-25% |A|` per source) identical to fresh self-play.
   - Online per-update telemetry: game-weighted progress-aligned `fresh_critic_brier` (`overall`, `early`, `mid`, `late`, `decile_0..9`) and `snapshot_accounting` (`unique_roots`, `root_groups`, `root_rows`, `roots_reaching_critic_loss`, `unanimous_groups`, `fresh_learner_rows`, `snapshot_learner_rows`, `snapshot_critic_rows`).
3. **Runnable Experiment & Pre-Registered Report (`experiments/state_reinjection.py`, `experiments/reports/state_reinjection.md`):**
   - Stage 0 (`parent-u400`): one fresh current-`main` 50/50 TLA+FDN `w384l8` u400 parent saving `policies/00000400-learner.safetensors` (`checkpoint_learner=True`, already default for v11).
   - Step 0 (`$0` on `mini-r2`): Value Lens read on `parent-u400` before launching Wave 1.
   - Stage 1 (Wave 1, unlocked once `parent-u400` finishes): 4-arm 200u warm-Adam screen (`control-a`, `control-b`, `late-restarts`, `midgame-restarts`) with pinned u401 LR/`tau`, raw checkpoints, 512-game held-out H2H (64 TLA + 64 FDN deals × 4 crossed legs) primary eval, and `native-v4` secondary eval.

### Concrete headless acceptance checks (demo)
All three run locally in the foreground without GPU rental:
```sh
# 1. Unit, boundary, and contract tests
uv run --extra dev pytest \
  tests/eval/test_value_lens.py \
  tests/training/test_snapshot_rollouts.py \
  tests/training/test_state_reinjection_updates.py \
  tests/eval/test_state_reinjection_experiment.py \
  tests/test_package_boundaries.py \
  tests/test_public_api_contract.py -q

# 2. Public API contract unchanged (exploratory additions stay off PUBLIC_MODULES)
uv run python scripts/public_api.py check

# 3. End-to-end local CPU smoke: train 2 updates of midgame-restarts, verify snapshot
#    accounting + fresh_critic_brier metrics, then run Value Lens capture + re-score
ETUDE_TRACK_DIR=.runs/mtg788-smoke uv run --extra artifacts etude train \
  experiments/state_reinjection.py --job midgame-restarts --smoke
uv run python scripts/run_value_lens.py capture \
  --checkpoint .runs/mtg788-smoke/state_reinjection/midgame-restarts@*/out/policies/00000002-raw.safetensors \
  --match gray-ogre --games 4 --roots 4 --pilot 2 --half 2 --streams 4 \
  --out-dir .runs/mtg788-smoke/lens
uv run python scripts/run_value_lens.py score \
  --cache .runs/mtg788-smoke/lens \
  --checkpoint .runs/mtg788-smoke/state_reinjection/midgame-restarts@*/out/policies/00000002-raw.safetensors
```

---

## 2. Settled Probe Facts & Design Decisions

Probes run during `kickoff` resolved every open technical unknown:
1. **`RestoreOptions.determinize` is engine-disallowed on closed decklists:** Confirmed in `managym/src/flow/search.rs:561` (`sampling_viewer`) and live against `RecordedSnapshotVector` (`PyAgentError: decklist closed: player 0 cannot sample the opponent's hidden cards`). **Committed choice:** `RestoreOptions.shuffle_libraries(seed_i)` with distinct per-sibling seeds drawn from `BatchPlan.rng`, paired with uniform bank sampling over observable board filters.
2. **`RecordedSnapshotVector.slot_metadata(mask)` works via `_VECTOR_READS` delegation:** Verified live (`12.09 ms` over 400 steps = `1.2%` of bare random stepping, `<0.3%` when gated behind `board_filter` + `max_captures_per_batch`). **Crucial constraint:** Python 3.12+ `@runtime_checkable class SnapshotVector(Protocol)` uses static lookup and misses `__getattr__`-delegated native reads (`manabot/training/AGENTS.md:79-81`), so `slot_metadata` is NOT added to `SnapshotVector` and is invoked only when `board_filter is not None` or `predicate is not None` and `hasattr(env, "slot_metadata")`.
3. **Existing `actor_critic` snapshot-root test contract:** `tests/training/test_snapshot_rollouts.py:1152-1165` explicitly asserts that default `filter_scope="actor_critic"` drops a zero-actor-weight root (`empty advantage filter`). **Committed choice:** keep default `snapshot_critic_scope="filtered"` so all existing tests and frozen runs keep exact semantics, and opt into `snapshot_critic_scope="all"` (also supporting `"roots"`) on Wave 1 restart arms.
4. **Why `snapshot_critic_scope="all"` over `"roots"` for Wave 1:** Under `"roots"`, non-root restart rows carrying `restart_value_lambda=1.0` would still pass through the top-25% `|A|` filter, discarding 75% of quiet-win restart rows and reintroducing upset-selection bias. `"all"` keeps 100% of positive-weight restart rows in critic loss while keeping fresh rows on `filter_scope="actor_critic"` (`value_lambda=0.8`) and actor selection untouched (`top-25% |A|` per source). Reversible 1-line config toggle in `experiments/state_reinjection.py` (noted in `questions.md`).
5. **FIFO eviction under `draw_mode="uniform"`:** `SnapshotBank.prepare_commit` currently evicts by `entry.priority` (`critic_residual`). Under `draw_mode="uniform"`, eviction must NOT sort by `critic_residual` (which would retain extreme hidden-hand-bomb roots forever). **Committed choice:** when `draw_mode == "uniform"`, set `score = 0.0`, keep `score_generation` fixed at insertion generation, and evict by `(entry.score_generation, entry.snapshot_id)` (unbiased FIFO sliding window, zero `SnapshotEntry` schema change).
6. **`checkpoint_learner=True` is already the v11 default** (`manabot/training/loops/self_play.py:243`), and `resume_learning` (`self_play.py:733-740`) validates saved dicts through `DampedPolicyLearning` before comparing `model_dump(mode="json")`, so new optional fields with backwards-compatible defaults serialize explicitly (no `exclude_if`) and remain resume-compatible with older saves.
7. **Observable midgame filter bounds:** Live probe confirmed `mid_nonblow` (`2 <= full_turn <= 7`, `min(life) >= 6`, `|life[0] - life[1]| <= 10`) passes ~26% of `legal>=3` decisions cleanly (plenty to fill `max_captures_per_batch=64` at `probability=0.05` across ~16k fresh decisions/update). `late-restarts` uses `full_turn >= 6 or min(life) <= 10` (`combine="any"`). `late-restarts` is retained in Wave 1 even if Step 0 shows low late-decile `GapRMSE`, serving as the explicit negative/contrast arm against `midgame-restarts`.

---

## 3. Source of Truth & Affected Surfaces

| Surface | Role & Changes | Public API / Compatibility |
| --- | --- | --- |
| `manabot/training/rollout/snapshots.py` | Add `BoardFilter` (Pydantic `Strict`: `min_full_turn`, `max_full_turn`, `min_life_at_least`, `min_life_at_most`, `max_life_diff`, `min_total_permanents`, `combine: Literal["all", "any"] = "all"`), `CapturePolicy.board_filter: BoardFilter | None = None`, optional metadata fields on `CaptureDecision` (`full_turn`, `life`, `board_counts`, `phase`, `action_kind`), `SnapshotConfig.sibling_branch_mode: Literal["none", "independent_shuffle"] = "none"`, `SnapshotConfig.draw_mode: Literal["prioritized", "uniform"] = "prioritized"`. Update `BatchPlan._draw()`, `next_episode()`, `wants_capture()`, `capture()` (early return at `max_captures_per_batch`), and `SnapshotBank.prepare_commit()` (uniform FIFO eviction, skip signal requirement when `draw_mode == "uniform"`). | Off `PUBLIC_MODULES`. Explicit serialization (included in `config_digest`). Existing defaults preserve all behavior. |
| `manabot/training/rollout/collection.py` | Internal `_capture_decisions` reads `vector.slot_metadata(mask)` only when `board_filter is not None or predicate is not None` and `capture_count < max_captures_per_batch`, passing only cheap-eligible slots in `mask`. Raises `ValueError` if `board_filter is not None` and vector lacks `slot_metadata`. | Module is in `PUBLIC_MODULES`; **zero changes** to `__all__` or exported signatures. |
| `manabot/training/learning.py` | Add `restart_value_lambda: float | None = Field(default=None, ge=0, le=1)` and `snapshot_critic_scope: Literal["filtered", "roots", "all"] = "filtered"` to `DampedPolicyLearning`. | Off `PUBLIC_MODULES`. Explicit serialization; `resume_learning` fills defaults on older saves. |
| `manabot/training/updates/targets.py` | When `isinstance(learning, DampedPolicyLearning)` and `learning.restart_value_lambda is not None` and `batch.episode_source is not None` and `(batch.episode_source == 1).any()`, compute snapshot-row targets with `restart_value_lambda` (both scalar and categorical WDL) and splice via `np.where` before `replace_root_targets`. | Internal. Fresh rows untouched; `replace_root_targets` still owns grouped roots. |
| `manabot/training/updates/damped_policy.py` | Expand `trained` under `filter_scope="actor_critic"` according to `learning.snapshot_critic_scope` (`"roots"` adds `positive & snap & is_root_decision`; `"all"` adds `positive & snap`). Update `actor_teacher_only` guard to treat `trained` superset cleanly. Record `diagnostics["snapshot_accounting"]` (when `batch.episode_source is not None`) and `diagnostics["fresh_critic_brier"]` (when completed fresh spans exist). | Internal. Default `"filtered"` preserves `test_snapshot_rollouts.py` byte-for-byte. |
| `manabot/training/updates/selection.py` | Add `SnapshotAccounting`, `FreshCriticBrier` TypedDicts and pure functions `snapshot_accounting(...)` and `fresh_critic_brier(...)` (game-weighted normalized-progress `0–100%` Brier on fresh completed trajectories only, excluding censored/cut tails and snapshot trajectories). Add optional keys to `UpdateDiagnostics`. | Internal. Zero extra forwards or games. |
| `manabot/eval/value_lens.py` | New backend-agnostic, Torch-free module: `ValueLensRoot`, `RootRolloutResult`, `SliceMetrics`, `ValueLensReport`, `capture_stratified_roots(...)` (1 root/game across progress deciles 0..9 via `play_policy_games`), `run_split_half_rollouts(...)` (`N_pilot + 2*N_half` independent `shuffle_libraries` + policy seeds), `score_critic_on_roots(...)`, `summarize_value_lens(...)`, cache `save_root_pack` / `load_root_pack`. | Off `PUBLIC_MODULES`. No `manabot.backends.*` imports (enforced by `tests/test_package_boundaries.py`). |
| `scripts/run_value_lens.py` | Thin CLI composition root (`capture` and `score` subcommands; supports `--population tla|fdn|tla-fdn` or `--match gray-ogre` for local smoke, `--backend`, `--precision`, `--self-rollouts`). Distinct basename from `manabot/eval/value_lens.py`. | Composition root in `scripts/`. |
| `experiments/state_reinjection.py` | Etude experiment declaring `parent-u400` + Wave 1 4-arm warm-Adam screen (`control-a`, `control-b`, `late-restarts`, `midgame-restarts`), primary 512g H2H (64 TLA + 64 FDN deals × 4 legs) vs `control-a` and `control-b` at `u100`/`u150`/`u200`, secondary 256g `native-v4`, and `report()` placing `fresh_critic_brier` (early/mid/late) and `snapshot_accounting` overview panels before `*MODULE_NORMS`. | Exercised via `read_experiment` and `read_training_jobs`. |
| `experiments/reports/state_reinjection.md` | Pre-registered opening paragraph (question, numeric predictions, refuting results, cost cap ~$6.50) committed before any GPU run. | Follows `experiments/AGENTS.md`. |

### Absent / error state semantics
- `board_filter=None`: `slot_metadata` is never called; `CaptureDecision` metadata fields remain `None`.
- `board_filter` with contradictory bounds (`min > max`) or empty filter: rejected at `BoardFilter` validation time.
- `board_filter` set on a custom vector lacking `slot_metadata`: raises `ValueError` at capture time.
- `ValueLens` rollout hitting `ObservationCapacity` / `truncated` / `step_limit`: recorded as `np.nan`, excluded via `np.nanmean`; slices with `n == 0` emit `n=0` and `NaN` metrics; `corr` requires `n >= 3` and nonzero variance.
- `fresh_critic_brier` with zero completed fresh trajectories (e.g. exact-quota mid-game batch or 100%-snapshot test batch): omitted (`None` / absent key in `metric_row`) rather than zero.

---

## 4. Boundaries & Security

- **Host memory & compute limits:**
  - Local tests and CPU smokes stay tiny (`streams=2..8`, `hidden_dim=8` or `w64`, `updates=2`, `4–8` roots, `N_pilot=2..4`, `N_half=2..4`; expected peak RSS `< 1 GiB`, leaving >99% of 128 GiB M4 Max free).
  - Full `w384l8` training (`parent-u400` + Wave 1 4 arms) runs on rented CUDA GPUs via Etude (`max_usd`: `$1.50` parent + `4 × $1.25 = $5.00` Wave 1 = `$6.50` total cap, well under the `$25` autonomous launch cap).
  - Step 0 & Wave 1 Value Lens (`64–128` roots × `48` rollouts = `3,072–6,144` continuations, `streams=32..64`, MLX `bf16`) and 512g H2H evals run at `$0` on `mini-r2` / local Apple Silicon (`expected peak RSS ~4–6 GiB`).
- **Security:** Pure offline/local RL training and evaluation code with no auth, secrets, outbound network protocols, or untrusted external inputs. `lf security-review` is not required.
- **Public API & Engine:** Zero Rust edits under `managym/`; zero additions or modifications to `PUBLIC_MODULES` (`uv run python scripts/public_api.py check` must pass untouched).

---

## 5. What Goes (and Explicit Exclusions)

- **Deleted in this change:** None (existing PLR/Vine-RLOO `SnapshotConfig` paths stay intact for frozen `experiments/tla_frontier_snapshots.py` and existing tests).
- **Explicitly excluded (deferred until Wave 1 reads out):**
  - Lever B (`branch_credit` pairwise-CE sidecar and whole-declaration lethal attacker forcing).
  - 120-board sharp-combat policy-dependent bank (Piece 1B).
  - Online CRN split-half `GapMSE` (Piece 1C — biased under shared draw luck).
  - Combined 2×2 arm and backward replay schedule (Piece 4).
  - `critic_residual` PLR heuristics on fixed hidden hands.
  - Global `value_lambda=1.0` + `filter_scope="actor"` (`MTG-566`, separate Wave 2 stacking question).

---

## 6. Passes

### Pass 1 — Lever A Collection & Bank Mechanics (`snapshots.py`, `collection.py`)
*Proves the riskiest runtime integration first: zero-lookahead native metadata filtering, independent shuffle seeds across resume, and unbiased uniform bank sampling/eviction without breaking existing snapshot tests or `PUBLIC_MODULES`.*
1. Add `BoardFilter`, `CapturePolicy.board_filter`, optional metadata fields on `CaptureDecision`, `SnapshotConfig.sibling_branch_mode`, and `SnapshotConfig.draw_mode` in `manabot/training/rollout/snapshots.py`.
2. Implement:
   - `BoardFilter.matches(decision)` using `(turn + 1) // 2` full turns and grouped range clauses under `combine="all"|"any"`.
   - `BatchPlan.next_episode()` attaching deterministic per-sibling `RestoreOptions.shuffle_libraries(self.rng.getrandbits(63))` when `sibling_branch_mode == "independent_shuffle"`.
   - `BatchPlan._draw()` uniform draw via `self.rng.choice(sorted(self.entries))` and `SnapshotBank.prepare_commit()` zero-signal + FIFO eviction when `draw_mode == "uniform"`.
   - Early exit in `BatchPlan.capture()` when `capture_count >= max_captures_per_batch`.
3. Update `manabot/training/rollout/collection.py::_capture_decisions` to fetch `slot_metadata` lazily only when `board_filter is not None or predicate is not None` and `capture_count < max_captures_per_batch`.
4. Add unit & resume tests in `tests/training/test_snapshot_rollouts.py` covering `BoardFilter` serialization/validation/half-turn conversion, `slot_metadata` zero-lookahead filtering, distinct deterministic sibling shuffle seeds across save/resume, uniform draw + FIFO eviction, and `public_api.py check`.

### Pass 2 — Lever A Learning Rule & Online Telemetry (`learning.py`, `targets.py`, `damped_policy.py`, `selection.py`)
*Proves unanimous `K=4` roots reach critic loss unbiasedly, `restart_value_lambda=1.0` applies exclusively to snapshot trajectories, and online progress-aligned Brier + snapshot accounting log cleanly.*
1. Add `restart_value_lambda` and `snapshot_critic_scope` to `DampedPolicyLearning` in `manabot/training/learning.py`.
2. Splice per-source `restart_value_lambda` targets in `manabot/training/updates/targets.py` (scalar and categorical WDL) before `replace_root_targets`.
3. Expand `trained` in `manabot/training/updates/damped_policy.py` per `snapshot_critic_scope` (`"filtered"`, `"roots"`, `"all"`), update `actor_teacher_only` guard, and attach `snapshot_accounting` + `fresh_critic_brier` to `diagnostics`.
4. Implement `snapshot_accounting` and game-weighted normalized-progress `fresh_critic_brier` in `manabot/training/updates/selection.py`.
5. Add focused tests in `tests/training/test_state_reinjection_updates.py` proving:
   - Unanimous `K=4` group (`[1, 1, 1, 1]`, RLOO `A=0`) is excluded from actor loss (`actor_exposures == 0`) yet included in critic loss (`roots_reaching_critic_loss == 4`, `unanimous_groups == 1`) under `filter_scope="actor_critic"` with `snapshot_critic_scope` in `{"roots", "all"}`.
   - `restart_value_lambda=1.0` sets exact terminal targets on non-root snapshot rows while fresh rows retain `value_lambda=0.8` (both scalar and categorical WDL).
   - `fresh_critic_brier` weights each completed fresh game equally regardless of decision count and ignores snapshot trajectories and cut tails.
   - `tests/training/test_warm_fork.py` and `tests/training/test_snapshot_rollouts.py` stay green.

### Pass 3 — Piece 1 Offline Real-Game Value Lens (`manabot/eval/value_lens.py`, `scripts/run_value_lens.py`)
*Proves unbiased split-half `GapMSE` decomposition, independent pilot-vs-scoring separation, progress-decile stratification, root-pack caching, and Torch-free evaluation boundaries.*
1. Implement `manabot/eval/value_lens.py` (Torch-free, using `BackendPolicy` and `play_policy_games`):
   - `capture_stratified_roots`: plays held-out games, records lightweight per-turn candidate snapshots, and upon game completion selects exactly 1 root per game targeting round-robin progress deciles `0..9` (with board/hand features extracted cleanly from `Observation`).
   - `run_split_half_rollouts`: runs `N_pilot + 2 * N_half` independent `RestoreOptions.shuffle_libraries` + policy-seed continuations per root.
   - `summarize_value_lens`: computes unbiased `gap_mse = E[(pred - p_a)(pred - p_b)]`, `gap_rmse_pp`, `irreducible_var`, `bias_pp`, `corr`, `miss20_pct`, `sign_flip_pct` across overall, pilot-selected contested slices (`15% <= p_pilot <= 85%`), T0–1/T2–4/T5–7/T8+, all 10 progress deciles, and `1a9d996c4` conditional slices (hellbent opponent, behind-board + ahead-hand).
   - `save_root_pack` / `load_root_pack` and `score_critic_on_roots` for fast multi-checkpoint comparison on identical roots.
2. Implement `scripts/run_value_lens.py` CLI (`capture` and `score` subcommands, supporting TLA/FDN held-out deals and `gray-ogre` local smoke).
3. Add `tests/eval/test_value_lens.py` verifying zero-bias synthetic `GapMSE` invariance, independent pilot vs scoring selection (confirming naive same-sample selection bias is eliminated), real-engine capture + cache round-trip + critic re-score, and `tests/test_package_boundaries.py`.

### Pass 4 — Experiment Declaration, Report Skeleton & End-to-End Smoke (`experiments/state_reinjection.py`, `experiments/reports/state_reinjection.md`)
*Ties all pieces into a verified Etude experiment ready for Step 0 (`$0` parent lens read) and Wave 1 GPU launch.*
1. Write `experiments/state_reinjection.py`:
   - 50/50 balanced TLA+FDN `UniformDecks`, `tla_trophy.stabilized_w384l8()`, `complete-games`, `checkpoint_weights="raw"`, `checkpoint_learner=True`.
   - `training_jobs(state=None, revision=None)`: declares `parent-u400` (`updates=400`, seed `78801`) plus Wave 1 4 arms (`control-a` seed `78801`, `control-b` seed `78802`, `late-restarts` seed `78801`, `midgame-restarts` seed `78801`, `updates=200`, pinned u401 LR/`tau`) unlocked once `parent-u400`'s `policies/00000400-learner.safetensors` is present in `state`.
   - `eval_jobs(state)`: primary 512g H2H (64 TLA + 64 FDN deals × 4 legs) vs `control-a` and `control-b` at `u100`/`u150`/`u200` declared first, secondary 256g `native-v4`.
   - `report()`: H2H & heuristic curves, `PERF`, and `ML` with `Fresh critic Brier (early / mid / late)` and `Snapshot accounting` placed in the overview before `*MODULE_NORMS`.
2. Commit pre-registered opening paragraph of `experiments/reports/state_reinjection.md` (question, numeric predictions, refuting criteria, ~$6.50 cost cap).
3. Add `tests/eval/test_state_reinjection_experiment.py` verifying `read_experiment`, `read_training_jobs`, Stage 0 → Stage 1 warm-Adam unlocking, pinned u401 LR/`tau`, and Wave 1 snapshot/learning configs.
4. Run the full headless acceptance demo (unit suite + `public_api.py check` + local CPU `etude train --smoke` + `scripts/run_value_lens.py capture`/`score` smoke).
