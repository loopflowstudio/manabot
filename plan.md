# MTG-788 Buildable Plan: Targeted State Re-Injection & De-Noised Value Calibration

**Settled design provenance:** Round 4 design after Fable + Astra reviews ([feedback-fable.md](feedback-fable.md), [feedback-astra.md](feedback-astra.md)) · Prior evidence: [tla_frontier_snapshots.md](../../experiments/reports/tla_frontier_snapshots.md) · `1a9d996c4` (`experiments/value_calibration.py`, `experiments/reports/value_calibration.md`)
**Scope boundary:** Matchup / card-file / cross-set curriculum lives in `MTG-787`. This task owns **state-level re-injection and value/tactical diagnostics** inside the fixed 50/50 TLA+FDN `w384l8` deck population.

---

## 1. Outcome & Demo

### User-visible outcome
1. **Lean Real-Game Value Lens (`manabot/eval/value_lens.py` + `scripts/run_value_lens.py`):** A backend-agnostic, Torch-free evaluation module and CLI that captures one independent root per held-out game stratified across `0–100%` progress deciles, runs independent pilot draws (`N_pilot = 16`) to define the contested slice (`15% <= p_pilot <= 85%`) separately from independent split-half scoring rollouts (`N_half = 16 + 16` independent `RestoreOptions.shuffle_libraries` + policy seeds), caches the parent root pack on disk, and re-scores any candidate checkpoint's critic on identical roots (with optional `--self-rollouts`).
2. **Redesigned Lever A (`manabot/training/`):** Zero-Rust-change state re-injection with:
   - Observable zero-lookahead `BoardFilter` on `CapturePolicy` backed by `vector.slot_metadata(mask)` with full turns `(turn + 1) // 2`.
   - One restart per drawn root (`group_size=1`), each with its own library shuffle (`SnapshotConfig.shuffle_libraries=True`), and uniform bank draws with content-blind eviction (`signal="uniform"`).
   - Unbiased critic training on restarted trajectories: every positive-weight snapshot row reaches critic loss (`snapshot_critic_scope="all"`) with full terminal outcome targets (`snapshot_value_lambda=1.0`). Fresh rows (`filter_scope="actor_critic"`, `value_lambda=0.8`) are untouched, and with `group_size=1` the actor treats snapshot rows exactly like fresh ones (critic-baseline advantage, top-25% `|A|` per source).
   - Online per-update telemetry: game-weighted progress-aligned `fresh_critic_brier` (`overall`, `decile_0..9`; early/mid/late are report-side means of deciles) and a `critic_rows` count per source on the existing `source_selection` record, read beside the existing `snapshot/*` collection stats.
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
1. **`RestoreOptions.determinize` is engine-disallowed on closed decklists:** Confirmed in `managym/src/flow/search.rs:561` (`sampling_viewer`) and live against `RecordedSnapshotVector` (`PyAgentError: decklist closed: player 0 cannot sample the opponent's hidden cards`). **Committed choice:** each restart gets `RestoreOptions.shuffle_libraries(seed)` with a seed drawn from `BatchPlan.rng`, paired with uniform bank sampling over observable board filters. The opponent's hand stays fixed, so a root's outcome distribution is conditioned on a hand the critic cannot see.
2. **`RecordedSnapshotVector.slot_metadata(mask)` works via `_VECTOR_READS` delegation:** Verified live (`12.09 ms` over 400 steps = `1.2%` of bare random stepping, `<0.3%` when gated behind `board_filter` + `max_captures_per_batch`). **Crucial constraint:** Python 3.12+ `@runtime_checkable class SnapshotVector(Protocol)` uses static lookup and misses `__getattr__`-delegated native reads (`manabot/training/AGENTS.md:79-81`), so `slot_metadata` is NOT added to `SnapshotVector` and is invoked only when `board_filter is not None` or `predicate is not None` and `hasattr(env, "slot_metadata")`.
3. **Existing `actor_critic` snapshot-root test contract:** `tests/training/test_snapshot_rollouts.py:1152-1165` asserts that default `filter_scope="actor_critic"` drops a zero-actor-weight root (`empty advantage filter`). **Committed choice:** keep default `snapshot_critic_scope="filtered"` so existing tests and the frozen `tla_frontier_snapshots` recipe keep exact semantics; Wave 1 restart arms opt into `"all"`.
4. **`snapshot_critic_scope` has two values, `"filtered"` and `"all"`:** a roots-only scope would send non-root restart rows carrying terminal targets through the top-25% `|A|` filter, keeping the upsets and dropping the quiet wins. `"all"` keeps every positive-weight snapshot row in critic loss and leaves actor selection alone. It also covers a later `group_size>1` arm, unanimous groups included, with no further code.
5. **Uniform sampling is a value of `signal`, not a second axis:** `SnapshotConfig.signal` already owns how roots are prioritised and already has one score-free value (`"staleness"`). Add `"uniform"`: `_draw` returns `rng.choice(sorted(entries))`, `score_entry` returns `0.0`, `prepare_commit` needs no signal column, and eviction takes the existing staleness branch of `eviction_order` (`(0.0, last_visit_generation, snapshot_id)`), which evicts the root least recently inserted or drawn. Draws are content-blind, so survival is too; `critic_residual` never decides which hidden hands stay. No `SnapshotEntry` field changes meaning.
6. **`checkpoint_learner=True` is already the v11 default** (`manabot/training/loops/self_play.py:243`), and `resume_learning` (`self_play.py:733-740`) validates saved dicts through `DampedPolicyLearning` before comparing `model_dump(mode="json")`, so new optional fields with backwards-compatible defaults serialize explicitly (no `exclude_if`) and remain resume-compatible with older saves.
7. **Observable midgame filter bounds:** Live probe confirmed `mid_nonblow` (`2 <= full_turn <= 7`, `min(life) >= 6`, `|life[0] - life[1]| <= 10`) passes ~26% of `legal>=3` decisions cleanly (plenty to fill `max_captures_per_batch=64` at `probability=0.05` across ~16k fresh decisions/update). `late-restarts` uses `full_turn >= 6` and `|life[0] - life[1]| <= 10`: late boards that are not blowouts, the same observable non-blowout clause the midgame arm uses. Both filters are plain conjunctions, so `BoardFilter` has no `combine` mode. The late filter's pass rate is unprobed: filling 32 captures from ~16k decisions at `probability=0.05` needs about 4% of `legal>=3` decisions to pass, which Pass 1 checks with the kickoff probe before the dose is frozen.
7a. **`late-restarts` is a hypothesis arm, not a contrast arm.** Its question: does pushing late-game V from good to excellent on contested late boards unlock sharper midgame V through bootstrapping on the 80% fresh games? `midgame-restarts` tests direct midgame supervision against it. A low pooled late-game Brier in Step 0 does not remove the arm. Step 0 reports contested late-game `GapRMSE` and `r` (`full_turn >= 6`, `15% <= p_pilot <= 85%`) beside contested midgame (T2–7) and the progress deciles, and the report's prediction for `late-restarts` names the fresh-game mid-decile `fresh_critic_brier` it expects to move.
8. **One restart per root (`group_size=1`).** With independent shuffles a sibling group buys nothing the critic can use: the summed gradient of K rows toward the sibling mean equals that of K rows toward their own outcomes (MSE and WDL cross-entropy are both linear in the target). What a group does add is the root's leave-one-out advantage (`replace_root_targets`, `targets.py:143`), and under independent shuffles that is outcome minus three other draws: `|A| >= 0.67` whenever siblings disagree, so it always clears the snapshot source's top-25% filter and pushes the actor on a label that is mostly draw luck. `group_size=1` removes that push, makes the actor's treatment of snapshot rows identical to fresh rows, and visits four times as many roots for the same games. Flipping back is config only: `group_size=4` with `root_actor_weight=0`.
9. **Wave 1 dose (both restart arms):** `SnapshotConfig(capacity=512, replay_fraction=0.20, fresh_floor=0.80, group_size=1, horizon=None, signal="uniform", shuffle_libraries=True, snapshot_weight=1.0, capture=CapturePolicy(probability=0.05, min_legal_actions=3, max_captures_per_batch=32, board_filter=...))`. At roughly 90 games per update that is about 18 restarts drawn and 32 roots captured per update, so a root lives about 16 updates in the bank. 20% of episode starts is not 20% of rows; read the row share from `source_selection/snapshot/eligible`.

---

## 3. Source of Truth & Affected Surfaces

| Surface | Role & Changes | Public API / Compatibility |
| --- | --- | --- |
| `manabot/training/rollout/snapshots.py` | Add `BoardFilter` (Pydantic `Strict`: `min_full_turn`, `max_full_turn`, `min_lowest_life`, `max_life_diff`; a conjunction of the bounds an arm uses), `CapturePolicy.board_filter: BoardFilter | None = None`, two optional fields on `CaptureDecision` (`full_turn: int | None`, `life: tuple[int, int] | None`), `SnapshotConfig.shuffle_libraries: bool = False`, and `"uniform"` in `SnapshotConfig.signal`. Update `BatchPlan._draw()`, `next_episode()` (attach the shuffle seed), `wants_capture()`, `score_entry()` and the two `signal == "staleness"` conditions in `SnapshotBank.prepare_commit()`. | Off `PUBLIC_MODULES`. Explicit serialization (included in `config_digest`). Existing defaults preserve all behavior. |
| `manabot/training/rollout/collection.py` | Internal `_capture_decisions` reads `vector.slot_metadata(mask)` only when `board_filter is not None` and `capture_count < max_captures_per_batch`, passing only cheap-eligible slots in `mask`. The opaque `capture_predicate` hook keeps its current inputs. A collector opened with a `board_filter` on a vector lacking `slot_metadata` raises `ValueError` at open, before any update. | Module is in `PUBLIC_MODULES`; **zero changes** to `__all__` or exported signatures. |
| `manabot/training/learning.py` | Add `snapshot_value_lambda: float | None = Field(default=None, ge=0, le=1)` and `snapshot_critic_scope: Literal["filtered", "all"] = "filtered"` to `DampedPolicyLearning`. Both say "snapshot", the word `episode_source`, `snapshot_weight` and `source_selection/snapshot` already use for these rows. | Off `PUBLIC_MODULES`. Explicit serialization; `resume_learning` fills defaults on older saves. |
| `manabot/training/updates/targets.py` | When `learning.snapshot_value_lambda is not None` and the batch has snapshot rows, compute value targets a second time with that lambda (scalar and categorical WDL) and splice them onto `episode_source == 1` rows via `np.where` before `replace_root_targets`. | Internal. Fresh rows untouched; `replace_root_targets` still owns grouped roots. |
| `manabot/training/updates/damped_policy.py` | Under `filter_scope="actor_critic"` with `snapshot_critic_scope="all"`, `trained = actor_rows | (positive & snapshot)`. Update the `actor_teacher_only` guard for a `trained` superset. Record per-source `critic_rows` and `diagnostics["fresh_critic_brier"]` (when completed fresh spans exist). | Internal. Default `"filtered"` preserves `test_snapshot_rollouts.py` byte-for-byte. |
| `manabot/training/updates/selection.py` | Add `critic_rows` to `SourceDiagnostics` (rows of that source reaching critic loss). Add the `FreshCriticBrier` TypedDict and pure `fresh_critic_brier(...)` (game-weighted normalized-progress `0–100%` Brier on fresh completed trajectories only, excluding censored/cut tails and snapshot trajectories; keys `overall`, `decile_0..9`). No separate snapshot-accounting record: starts, rows, captures and terminals are already `SnapshotStats`, and eligible/retained are already `source_selection`. | Internal. Zero extra forwards or games. |
| `manabot/eval/value_lens.py` | New backend-agnostic, Torch-free module: `ValueLensRoot`, `RootRolloutResult`, `SliceMetrics`, `ValueLensReport`, `capture_stratified_roots(...)` (1 root/game across progress deciles 0..9 via `play_policy_games`), `run_split_half_rollouts(...)` (`N_pilot + 2*N_half` independent `shuffle_libraries` + policy seeds), `score_critic_on_roots(...)`, `summarize_value_lens(...)`, cache `save_root_pack` / `load_root_pack`. A cached root is its native replay (`GameSnapshot.to_replay_json()`), its seat, progress and slice features, and the parent's rollout outcomes; scoring restores it with `GameSnapshot.from_replay_json` and observes through the candidate's own observation space. Continuations run through `play_policy_games(..., branches=[SlotLoad.snapshot(...)])`, the path `credit_assignment_probe.branch_credit` already uses; no second rollout loop. Ports `run_root_rollouts` and `rollout_decomposition` from open PR #675 (`experiments/value_calibration.py`). | Off `PUBLIC_MODULES`. No `manabot.backends.*` or `manabot.training.*` imports (enforced by `tests/test_package_boundaries.py`). |
| `scripts/run_value_lens.py` | Thin CLI composition root (`capture` and `score` subcommands; supports `--population tla|fdn|tla-fdn` or `--match gray-ogre` for local smoke, `--backend`, `--precision`, `--self-rollouts`). Distinct basename from `manabot/eval/value_lens.py`. | Composition root in `scripts/`. |
| `experiments/state_reinjection.py` | Etude experiment declaring `parent-u400` + Wave 1 4-arm warm-Adam screen (`control-a`, `control-b`, `late-restarts`, `midgame-restarts`), primary 512g H2H (64 TLA + 64 FDN deals × 4 legs) vs `control-a` and `control-b` at `u100`/`u150`/`u200`, secondary 256g `native-v4`, and `report()` placing `fresh_critic_brier` (early/mid/late as means of deciles) and per-source row panels (`snapshot/starts`, `snapshot/captures`, `source_selection/*/eligible|retained|critic_rows`) before `*MODULE_NORMS`. | Exercised via `read_experiment` and `read_training_jobs`. |
| `experiments/reports/state_reinjection.md` | Pre-registered opening paragraph (question, numeric predictions, refuting results, cost cap ~$6.50) committed before any GPU run. | Follows `experiments/AGENTS.md`. |

### Absent / error state semantics
- `board_filter=None`: `slot_metadata` is never called; `CaptureDecision` metadata fields remain `None`.
- `board_filter` with contradictory bounds (`min > max`) or empty filter: rejected at `BoardFilter` validation time.
- `board_filter` set on a custom vector lacking `slot_metadata`: raises `ValueError` when the collector opens.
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
*Proves the riskiest runtime integration first: zero-lookahead native metadata filtering, per-restart shuffle seeds across resume, and unbiased uniform bank sampling/eviction without breaking existing snapshot tests or `PUBLIC_MODULES`.*
1. Add `BoardFilter`, `CapturePolicy.board_filter`, `CaptureDecision.full_turn` / `.life`, `SnapshotConfig.shuffle_libraries`, and `signal="uniform"` in `manabot/training/rollout/snapshots.py`.
2. Implement:
   - `BoardFilter.matches(decision)` using `(turn + 1) // 2` full turns; every set bound must hold.
   - `BatchPlan.next_episode()` attaching `RestoreOptions.shuffle_libraries(self.rng.getrandbits(63))` to each branch when `shuffle_libraries` is set (a retried branch keeps its seed).
   - `signal="uniform"`: `BatchPlan._draw()` returns `self.rng.choice(sorted(self.entries))`; `score_entry` returns `0.0`; `prepare_commit` skips the signal column and evicts through the existing staleness ordering.
   - Early exit in `BatchPlan.capture()` when `capture_count >= max_captures_per_batch`.
3. Update `manabot/training/rollout/collection.py::_capture_decisions` to fetch `slot_metadata` only when `board_filter is not None` and `capture_count < max_captures_per_batch`; reject a `board_filter` on a vector without `slot_metadata` when the collector opens.
4. Add unit & resume tests in `tests/training/test_snapshot_rollouts.py` covering `BoardFilter` serialization/validation/half-turn conversion, `slot_metadata` zero-lookahead filtering, distinct deterministic shuffle seeds across save/resume (two draws of one root see different libraries), uniform draw with a root's survival independent of its residual, and `public_api.py check`.

### Pass 2 — Lever A Learning Rule & Online Telemetry (`learning.py`, `targets.py`, `damped_policy.py`, `selection.py`)
*Proves every positive-weight snapshot row reaches critic loss whatever its advantage, `snapshot_value_lambda=1.0` applies exclusively to snapshot trajectories, and online progress-aligned Brier and per-source critic rows log cleanly.*
1. Add `snapshot_value_lambda` and `snapshot_critic_scope` to `DampedPolicyLearning` in `manabot/training/learning.py`.
2. Splice `snapshot_value_lambda` targets onto snapshot rows in `manabot/training/updates/targets.py` (scalar and categorical WDL) before `replace_root_targets`.
3. Expand `trained` in `manabot/training/updates/damped_policy.py` under `snapshot_critic_scope="all"`, update the `actor_teacher_only` guard, and attach per-source `critic_rows` + `fresh_critic_brier` to `diagnostics`.
4. Implement `SourceDiagnostics.critic_rows` and game-weighted normalized-progress `fresh_critic_brier` in `manabot/training/updates/selection.py`.
5. Add focused tests in `tests/training/test_state_reinjection_updates.py` proving:
   - A snapshot trajectory whose rows all fall below the advantage filter (`actor_exposures == 0` for it) still contributes every positive-weight row to critic loss under `snapshot_critic_scope="all"` (`source_selection["snapshot"]["critic_rows"] == eligible`), and contributes none under `"filtered"`. One case uses a unanimous `group_size=4` group to show the same scope covers grouped roots.
   - `snapshot_value_lambda=1.0` sets exact terminal targets on snapshot rows while fresh rows retain `value_lambda=0.8` (both scalar and categorical WDL).
   - `fresh_critic_brier` weights each completed fresh game equally regardless of decision count and ignores snapshot trajectories and cut tails.
   - `tests/training/test_warm_fork.py` and `tests/training/test_snapshot_rollouts.py` stay green.

### Pass 3 — Piece 1 Offline Real-Game Value Lens (`manabot/eval/value_lens.py`, `scripts/run_value_lens.py`)
*Proves unbiased split-half `GapMSE` decomposition, independent pilot-vs-scoring separation, progress-decile stratification, root-pack caching, and Torch-free evaluation boundaries.*
1. Implement `manabot/eval/value_lens.py` (Torch-free, using `BackendPolicy` and `play_policy_games`):
   - `capture_stratified_roots`: plays held-out games, records lightweight per-turn candidate snapshots, and upon game completion selects exactly 1 root per game targeting round-robin progress deciles `0..9` (with board/hand features extracted cleanly from `Observation`).
   - `run_split_half_rollouts`: runs `N_pilot + 2 * N_half` independent `RestoreOptions.shuffle_libraries` + policy-seed continuations per root.
   - `summarize_value_lens`: computes unbiased `gap_mse = E[(pred - p_a)(pred - p_b)]`, `gap_rmse_pp`, `irreducible_var`, `bias_pp`, `corr`, `miss20_pct`, `sign_flip_pct` across overall, pilot-selected contested slices (`15% <= p_pilot <= 85%`), contested midgame (T2–7) and contested late game (`full_turn >= 6`) reported side by side, T0–1/T2–4/T5–7/T8+, all 10 progress deciles, and `1a9d996c4` conditional slices (hellbent opponent, behind-board + ahead-hand).
   - `save_root_pack` / `load_root_pack` and `score_critic_on_roots` for fast multi-checkpoint comparison on identical roots.
2. Implement `scripts/run_value_lens.py` CLI (`capture` and `score` subcommands, supporting TLA/FDN held-out deals and `gray-ogre` local smoke).
3. Add `tests/eval/test_value_lens.py` verifying zero-bias synthetic `GapMSE` invariance, independent pilot vs scoring selection (confirming naive same-sample selection bias is eliminated), real-engine capture + cache round-trip + critic re-score, and `tests/test_package_boundaries.py`.

### Pass 4 — Experiment Declaration, Report Skeleton & End-to-End Smoke (`experiments/state_reinjection.py`, `experiments/reports/state_reinjection.md`)
*Ties all pieces into a verified Etude experiment ready for Step 0 (`$0` parent lens read) and Wave 1 GPU launch.*
1. Write `experiments/state_reinjection.py`:
   - 50/50 balanced TLA+FDN `UniformDecks`, `tla_trophy.stabilized_w384l8()`, `complete-games`, `checkpoint_weights="raw"`, `checkpoint_learner=True`.
   - `training_jobs(state=None, revision=None)`: declares `parent-u400` (`updates=400`, seed `78801`) plus Wave 1 4 arms (`control-a` seed `78811`, `control-b` seed `78812`, `late-restarts` seed `78811`, `midgame-restarts` seed `78811`, `updates=200`, pinned u401 LR/`tau`, the section 2 item 9 dose on the restart arms) unlocked once `parent-u400`'s `policies/00000400-learner.safetensors` is present in `state`. Fork seeds differ from the parent's so a fork whose clocks restart cannot replay the parent's first 200 updates of deals. Follow the warm-fork shape in `experiments/credit_assignment_forks.py` (`run.input(...)`, `checkpoint_inputs_for`).
   - `eval_jobs(state)`: primary 512g H2H (64 TLA + 64 FDN deals × 4 legs) vs `control-a` and `control-b` at `u100`/`u150`/`u200` declared first, secondary 256g `native-v4`.
   - `report()`: H2H & heuristic curves, `PERF`, and `ML` with `Fresh critic Brier (early / mid / late)` and `Snapshot accounting` placed in the overview before `*MODULE_NORMS`.
2. Commit pre-registered opening paragraph of `experiments/reports/state_reinjection.md` (question, numeric predictions, refuting criteria, ~$6.50 cost cap). State the limits there: a restart arm changes three things at once (where games start, which snapshot rows train the critic, and their value horizon), so a win does not isolate re-injection from the `MTG-566` critic-filter question; u100/u150/u200 of one run are correlated, so pooled H2H is bootstrapped by deal and counts as one training seed; the lens's floor includes the opponent's fixed hidden hand; and a parent-rollout lens read on a Wave 1 arm measures agreement with parent play, so arm-versus-arm calibration claims need `--self-rollouts`.
3. Add `tests/eval/test_state_reinjection_experiment.py` verifying `read_experiment`, `read_training_jobs`, Stage 0 → Stage 1 warm-Adam unlocking, pinned u401 LR/`tau`, and Wave 1 snapshot/learning configs.
4. Run the full headless acceptance demo (unit suite + `public_api.py check` + local CPU `etude train --smoke` + `scripts/run_value_lens.py capture`/`score` smoke).

---

## 7. Shipping Docs (Written Before Implementation)

Edited in place before Pass 1:
- `docs/training-loop.md` — `BoardFilter`, `CaptureDecision.full_turn`/`.life`, `SnapshotConfig.shuffle_libraries`, `SnapshotConfig.signal="uniform"`, `DampedPolicyLearning.snapshot_value_lambda` / `snapshot_critic_scope`, and `source_selection/*/critic_rows`.
- `docs/learning.md` — `snapshot_critic_scope` / `snapshot_value_lambda` references under Filter and Fidelity, plus `fresh_critic_brier` and `value_lens` in Where the code lives.
- `docs/evaluation.md` — `## Real-game value lens` (`scripts/run_value_lens.py` `capture`/`score` examples, split-half estimator, `--self-rollouts`, limits) plus Beyond win rate and Ownership entries.
- `docs/experiment-metrics.md` — `source_selection/<source>/critic_rows` under Sampling and `## Fresh critic Brier` (`fresh_critic_brier/overall`, `decile_0..9`, win-probability units, game weighting, omission rules).

### Design details settled/surfaced by writing docs
- **`score --self-rollouts` slice membership (open choice, default taken):** Documented as re-running the `2 * N_half` scoring rollouts under the candidate's own policy while keeping the cached parent `p_pilot` slice membership fixed so arms compare on identical contested roots. If you instead want `--self-rollouts` to re-run `N_pilot` as well (re-defining each arm's own contested set), flag before Pass 3.
- **`fresh_critic_brier` units:** Documented in win-probability units `(clip((V + 1) / 2, 0, 1) - (r + 1) / 2)^2` (matching `1a9d996c4` and Value Lens), weighting each completed fresh trajectory equally in `overall` and in every progress decile `0..9` it populates.
