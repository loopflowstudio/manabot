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

# 3. Follow the Local handoff smoke commands in
#    experiments/reports/state_reinjection.md (this Etude has no train --smoke).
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
7. **Observable filter bounds:** `midgame-restarts` requires `2 <= full_turn <= 7`, `min(life) >= 6`, and `|life[0] - life[1]| <= 10`. `late-restarts` requires `full_turn >= 6` and `|life[0] - life[1]| <= 10`. In the Pass 1 bounded uniform-action probe on 16 training-pool games (8 per set, same-set pairings), 24.1% (363/1,504) of `legal>=3` decisions passed midgame and 67.1% (1,009/1,504) passed late. That supports keeping both filters, not assuming trained-policy capture volume. At `probability=0.05`, 32 expected captures requires ~640 filter-passing decisions per update. Check realized counts in Wave 1.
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
**Done in `348d00b4e2`.** Verified from `0a197bfafc` using `uv run --no-sync python scripts/verify_plan.py run --base 0a197bfafcd48246987be4dad30450e16cb86ac5` (292 passed, 119.299 s), plus the public API check and package boundaries (51 passed). Native tests cover pre-step capture, cap, restore/retry/resume and uniform eviction. The bounded late-filter probe supports keeping both arms (see §2.7), with trained-policy capture volume still to measure.

### Pass 2 — Lever A Learning Rule & Online Telemetry (`learning.py`, `targets.py`, `damped_policy.py`, `selection.py`)
**Done in `5d84a1307c`.** Snapshot-only scalar/WDL targets, critic-only coverage, policy-teacher row isolation and fresh Brier/row metrics verified from `348d00b4e2` with `uv run --no-sync python scripts/verify_plan.py run --base 348d00b4e2d743f0c132d64db8aa27b084f20da6` (399 passed, 94.260 s), plus 22 focused tests (2 CUDA cases deferred) and the unchanged public API check. Next: the offline Value Lens.

### Pass 3 — Piece 1 Offline Real-Game Value Lens (`manabot/eval/value_lens.py`, `scripts/run_value_lens.py`)
**Done in `64643569f2`.** The Torch-free lens captures exact held-out roots, runs independent pilot and scoring halves, caches parent outcomes, and scores candidates on identical roots with optional self-rollouts. Verified from `5d84a1307c` using `uv run --no-sync python scripts/verify_plan.py run --base 5d84a1307c7f247a520fd86d5a40e2f995bdf359` (291 passed, 32.767 s) and the unchanged public API check. The CPU CLI smoke captured 4/4 Gray Ogre roots and scored all 8 pilot plus 16 split-half continuations; the same checkpoint produced identical tables on cache re-score. Capture took 11.59 s and peaked at 377 MiB RSS. This tiny fixture supplied no contested roots; exact synthetic enumeration verifies those slices. MLX execution and trained-policy capture volume remain unmeasured. Next: wire the experiment and the two-update training-to-lens smoke.


### Pass 4 — Experiment Declaration, Report & End-to-End Smoke
**Done in `d5b3dd95b7`.** `experiments/state_reinjection.py` gates the warm-Adam forks on the delivered u400 learner and compares the raw checkpoints at +100/+150/+200 on 512 games per opponent, with a 256-game native-v4 check. The committed report freezes the predictions and cap. Verified from `64643569f2` with `uv run --no-sync python scripts/verify_plan.py run --base 64643569f2f546d88f63a7dd579ce1f376ad61e5` (300 passed, 79.601 s, with the locked evaluation extra), plus 136 acceptance tests and the unchanged public API check. The terminal CPU smoke captured 32 roots per update, sent all 51 restart rows to the critic (13 to the actor), logged fresh Brier at both updates, and exported a raw checkpoint that captured 4/4 lens roots and 24/24 continuations with identical cache re-score. Training peaked at 460 MiB RSS and lens capture at 382 MiB. The smoke does not measure production dose, contested calibration, MLX, or playing strength. Next: review the declaration and quote the parent within the $1.50 cap, then use its raw u400 checkpoint for Step 0 before launching the forks.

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

---

## Review targets

From the built concept review at `d5b3dd95b7` (page: `.lf/scratch/concept-review.html`). Both edit the pre-registered readout before any scored run.

1. **Read the late-restarts bootstrapping prediction before full turn 6.** `fresh_critic_brier` deciles 3–6 count one seat's collected decisions, so deciles 5–6 mostly fall at full turn 6+, inside the region the arm supervises directly; the measure moves with or without bootstrapping.
   - `summarize_value_lens` emits a slice `contested before late (T2-5)` (`contested & 2 <= full_turn <= 5`); `tests/eval/test_value_lens.py` asserts a turn-6 contested root is excluded from it.
   - `experiments/reports/state_reinjection.md`: the late-restarts bootstrapping prediction names that lens slice. The decile 3–6 Brier stays as a secondary online series, described as overlapping the restart region.
   - `docs/evaluation.md` lens slice list includes the new slice.
2. **Give lens GapMSE an uncertainty and state the critic predictions against it.** A 20-root contested slice resolves GapRMSE to roughly ±20% (estimate from the estimator's form); the predictions are 10% ratios of a quantity with a hidden-hand floor.
   - `SliceMetrics` carries a root-level standard error of `gap_mse` (std of per-root `(pred - a) * (pred - b)` over `sqrt(n)`, NaN below `n=2`); `_print_report` prints it; a synthetic test checks it against a known variance.
   - The report states critic predictions as GapMSE differences versus the same-seed control, calls a difference inside two combined standard errors unresolved (not refuted), and captures 128 roots.

## Deferred findings

- Lens turn slices repeat the arms' turn bounds from `FILTERS`, and `ValueLensRoot` stores no life totals, so the lens cannot slice on an arm's exact `BoardFilter`. Reason deferred: the pilot-contested slice is the intended definition; close only if the lens becomes a standing evaluation.
- Lens numbers are produced by a hand-run CLI and live only in the report, not in Etude. Reason deferred: belongs with converting PR #675's experiment onto the library (questions.md item 14).
- `_capture_decisions` reads `slot_metadata` before the 5% probability draw. Measured 1.2% of bare stepping; reordering changes the capture RNG stream.
- `signal="uniform"` with a custom `SnapshotScorer` falls through to the scored path. No caller combines them.
- Three progress clocks exist (full turn; decision index over both seats in the lens; same-seat collected decision index in `fresh_critic_brier`). Docs name each; no unification proposed.
