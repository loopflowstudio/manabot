# MTG-679: Credit-assignment offline probe, de-confounder knobs, and `655@u400` fork experiment

Stacked on `MTG-572` (PR #708, branch `jack/mtg-572-test-turn-based-lambda-decay-higher`). Implements the Phase 0 offline probe and Phase 1 warm-start fork experiment from `fable-credit-assignment-plan.md`, including Jack Heart's steer promoting low own-turn lambda values (`0.0` and `0.10`) to first-class candidates alongside `0.30`/`0.50` and `phase-segment 0.70`.

**Scope boundary:** Code, experiment declarations, and tests only. Do **not** launch cloud training or evaluation jobs in this Task.

---

## User-visible outcome ("Done when")

1. **De-confounded training knobs work end-to-end off the published API**: `DampedPolicyLearning` supports separate actor-selection clock/lambda overrides, scalar `advantage_scale` on the policy surrogate, action-type stratified actor filtering, and a decision-count-invariant `phase-segment` clock (`Main 1 -> Combat -> Main 2 -> Opponent Turn`) collected natively alongside `_acting_player_rounds`, while `uv run python scripts/public_api.py check` passes with `tests/public_api.json` untouched and pre-MTG-679 saves resume cleanly.
2. **Habit-inertia telemetry is visible in training metrics and Etude ML reports**: each damped update logs `main1_pass_with_cast` (rows, retained, retention rate, mean signed advantage, mean retained advantage for sampled Main-1 `pass_priority` decisions where a castable spell was legal), surfaced in an overview ML panel ahead of per-module norm charts.
3. **Phase 0 offline probe runs locally / on `mini-r2` at zero GPU spend**: `scripts/credit_assignment_probe.py` runs (a) `branch-probe` over cast-vs-pass roots across Main 1, Main 2, and Opponent Turn outputting paired true `Q(cast) - Q(pass)` by phase and unbiased per-clock bias/variance/MSE across `decision 0.50/0.85`, `own-turn 0.00/0.10/0.30/0.50`, `phase-segment 0.50/0.70`, `game-turn 0.50/0.70`, and `non-pass 0.50`; and (b) `filter-replay` over a collected batch reporting retention by action type, terminal distance, and position in round, empirical round size `n`, `bootstrapped_tail_fraction`, and `advantage_std` ratios across clocks and filter variants.
4. **Phase 1 warm-start fork experiment validates offline via `etude check`**: `experiments/credit_assignment_forks.py` declares Waves 1–3 (including first-class `fork-round-000` and `fork-round-010`) warm-starting from `tla_fdn_champion/w384l8@65501` u400 on 50/50 per-seat TLA+FDN with zero kickstarting, fresh Adam, parent-matched `(lr, tau)`, checkpoints at `+25/+50/+100` (extendable via `etude continue`), and `bf16` `mini-r2` evaluations over 128 deals (512 games) per set (TLA & FDN) against `fork-control-a` and `native-v4`, cast timing curves, and a parent-vs-fork KL readout on fixed Main 1, Main 2, and Opponent-Turn timing rows.

---

## Acceptance check & demo

All commands below must succeed headlessly from the repository root with zero cloud launches:

```bash
# 1. Public API contract untouched
uv run python scripts/public_api.py check

# 2. Rust unit tests for TurnState phase-segment monotonicity (extra turns, extra combats, cleanup)
cargo test --manifest-path managym/Cargo.toml phase_segment

# 3. Targeted Python unit + contract tests (returns, selection, targets, collection, config, resume, probe, boundaries, experiments)
uv run pytest \
  tests/training/test_returns.py \
  tests/training/test_credit_assignment.py \
  tests/training/test_two_seat_learning.py \
  tests/training/test_training_run_record.py \
  tests/training/test_self_play_loop.py \
  tests/eval/test_credit_assignment_probe.py \
  tests/eval/test_experiment_files.py \
  tests/test_public_api_contract.py \
  tests/test_package_boundaries.py

# 4. Offline Etude declaration check
uv run etude check experiments/credit_assignment_forks.py
```

**Demo:** Running the Phase 0 CLI locally against a small test checkpoint (or `655@u400` on `mini-r2`) prints a formatted Markdown table and writes `summary.json`:

```bash
# Offline filter replay on a locally collected batch
uv run python scripts/credit_assignment_probe.py filter-replay \
  --checkpoint <path/to/checkpoint.safetensors> \
  --backend torch --device cpu --streams 4 --transitions 16 --out-dir /tmp/probe-demo

# Branched-rollout bias/variance probe
uv run python scripts/credit_assignment_probe.py branch-probe \
  --checkpoint <path/to/checkpoint.safetensors> \
  --backend torch --device cpu --roots 12 --rollouts 4 --out-dir /tmp/probe-demo
```

---

## Source of truth & de-risked technical design

### 1. Phase-segment clock in Rust (`managym/src/flow/turn.rs`) and private transport on `RolloutBatch`

- **Finding (`managym/src/flow/turn.rs:671-701`, `setup.rs:196`, `opening.rs:239`)**:
  - `TurnState` has `PhaseKind::{Beginning=0, PrecombatMain=1, Combat=2, PostcombatMain=3, Ending=4}`.
  - Opening/mulligans set `turn_number = 0`; Turn 1 sets `turn_number = 1`.
  - Additional combat phases (CR 500.8) keep `current_phase == Combat` while popping `additional_combats`, and `start_cleanup()` can jump straight to `Ending`. A naive formula `4 * round + phase` would **decrease** across additional combats and fail `round_decay`'s monotonicity check.
- **Design**:
  - Add `#[serde(skip)] pub phase_segments_completed: [u32; 2]` to `TurnState` (initialized `[0; 2]`), with `pub fn phase_segment(&self, seat: usize) -> u32`: returns `0` while `turn_number == 0`, else `1 + self.phase_segments_completed[seat]`.
  - Increment `phase_segments_completed[active_player]` on:
    1. `PrecombatMain -> Combat` (leaving Main 1 into Combat),
    2. popping an `additional_combats` entry (entering another Combat phase),
    3. `Combat -> PostcombatMain` (leaving Combat into Main 2),
    4. `start_cleanup()` when `current_phase < PhaseKind::PostcombatMain as usize` (end-the-turn skip).
  - Increment **both** `phase_segments_completed[0]` and `phase_segments_completed[1]` when a turn ends (`turn_number += 1`): the new active player enters Own Pre-Combat and the non-active player enters Opponent Turn (so opponent extra turns also tick `+1`).
  - Result: strictly nondecreasing per seat under every rule (play, draw, mulligans, extra turns, additional combats, end-the-turn); exactly **4 segment boundaries per normal round** (`Beginning+Main 1` -> `Combat` -> `Main 2+Ending` -> `Opponent Turn`, matching `0.70^4 = 0.2401` in `fable-credit-assignment-plan.md` §4.2).
  - Update exhaustive `TurnState` destructuring in `managym/src/flow/interchangeable.rs:443` and `managym/cards/tests/cards/observability.rs:659`.
  - Expose `Env::acting_player_phase_segment`, `VectorEnv::acting_player_phase_segments`, `PyVectorEnv::_acting_player_phase_segments` (not in `managym/__init__.pyi`), and add `"_acting_player_phase_segments"` to `_VECTOR_READS` in `managym/recording.py:1351`.
- **Public API constraint (`scripts/public_api.py:44, 191-199`, `tests/public_api.json:856`)**:
  - **Finding**: `manabot.training.rollout.collection` IS in `PUBLIC_MODULES`, and `RolloutBatch` IS in `__all__`. Adding any public field or `__init__` parameter to `RolloutBatch` breaks `scripts/public_api.py check`.
  - **Design**: Store `_phase_segments: np.ndarray | None = field(default=None, init=False, repr=False)` on `RolloutBatch` (leading underscore + `init=False` keeps `RolloutBatch.__init__` and `tests/public_api.json` 100% unchanged). Propagate `_phase_segments` explicitly in `_build_batch`, `RolloutBatch.as_trajectories`, `RolloutBatch.concatenate`, and validate shape/dtype (`np.int64`, matching `actions.shape`) in `validate_rollout_metadata`. Provide an internal helper `attach_phase_segments(batch, segments)` (not in `__all__`) for tests and collection.
  - Update mock envs implementing `_acting_player_rounds` (`manabot/env/target_practice.py`, `tests/training/test_credit_assignment.py`, `tests/training/test_two_seat_learning.py`, `tests/training/test_game_errors.py`) to also implement `_acting_player_phase_segments`.

### 2. Internal de-confounder knobs (`manabot/training/learning.py`, `targets.py`, `selection.py`, `objective.py`, `damped_policy.py`)

- **Finding (`scripts/public_api.py:31-47`)**: `manabot.training.learning`, `manabot.training.updates.*`, and `manabot.training.loops.self_play` are all **off** the public API (`PUBLIC_MODULES`).
- **Explicit config fields on `DampedPolicyLearning`** (no `exclude_if`, per `AGENTS.md`):
  - `LambdaClock = Literal["decision", "own-turn", "phase-segment"]`
  - `selection_lambda: float | None = Field(default=None, ge=0, le=1)`
  - `selection_lambda_clock: LambdaClock | None = None`
  - `advantage_scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)`
  - `filter_stratify: Literal["none", "action_type"] = "none"`
- **Legacy save resume compatibility (`manabot/training/loops/self_play.py:662, 1169, 1200`)**:
  - **Finding**: `resume_learning(saved, current)` currently compares raw dicts (`saved != current`). Pre-MTG-679 saves omit the four new fields, so raw dict comparison would reject resuming existing `MTG-655`/`MTG-572` runs even with identical defaults.
  - **Design**: Validate `saved` through `TypeAdapter(Learning | DampedPolicyLearning).validate_python(saved).model_dump(mode="json")` inside `resume_learning` (tagged `# compatibility: remove in 0.4.0 (implicit training saves)`). Pre-MTG-679 saves fill the four new defaults (`None`, `None`, `1.0`, `"none"`) and resume cleanly when current settings also keep defaults; any changed setting (old or new) or invalid/missing `counts.learning` is still rejected with `"resumed learning settings differ"`.
- **Target & selection flow (`manabot/training/updates/targets.py`, `selection.py`)**:
  - Helper `_clock_counter(batch, clock)` maps `"decision" -> None`, `"own-turn" -> batch.own_turn_rounds` (raising `ValueError` if missing), `"phase-segment" -> batch._phase_segments` (raising `ValueError` if missing). Pass through existing `rl.transition_gae` / `rl.categorical_lambda_returns` -> `returns.round_decay`.
  - When `selection_lambda is not None or selection_lambda_clock is not None`, compute a second `selection_advantages` tensor via `rl.transition_gae` using `sel_lam = selection_lambda ?? policy_lambda` and `sel_clock = selection_lambda_clock ?? policy_lambda_clock` (mirroring any `grouped_roots` RLOO root replacements onto `selection_advantages` too). When both are `None`, reuse `advantages` directly (zero extra work on the default path).
  - Pass `selection_advantages` and optional `action_types` (when `filter_stratify == "action_type"`, computed once via `batch.selected_action_types(ACTION_TYPE_DIM)`) into `select_sources(...)`.
  - In `select_sources`: when `action_types is not None`, stratify eligible rows within each `(source, action_type)` subgroup, run `backend.rl.selected_magnitudes` per subgroup, merge kept indexes in stable pre-shuffle order (descending `|A|` for `top_count`), and set `threshold=None, floor_binds=None` on `SourceSelection`. Update `SourceSelection.diagnostics()` to emit `retention_rate = retained / eligible` whenever `eligible > 0` even when `threshold is None`.
- **Policy surrogate scaling (`manabot/training/updates/objective.py`, `damped_policy.py`)**:
  - **Choice made for review** (logged in `scratch/questions.md`): Fixed positive scalar `advantage_scale` rather than per-batch target-std normalization, preserving `DampedPolicyLearning`'s "no per-batch advantage normalization" contract (if critic accuracy improves and `|A|` shrinks naturally, the surrogate still damps naturally like control; Phase 0d measures the exact `std(dec 0.50) / std(clock)` ratio to configure Wave 2/3 arms).
  - Apply `advantage_scale` inside `damped_policy_loss(..., advantage_scale: float = 1.0)` by scaling `surrogate` (`surrogate = advantage_scale * surrogate` when `advantage_scale != 1.0`, mathematically identical to scaling `advantages` since `advantage_scale > 0` preserves sign and `min`, and bit-for-bit identical when `1.0`). Keep `targets.advantages`, `value_scale.advantage_std`, and `selection_groups` unscaled so telemetry reflects true GAE scale; log `advantage_scale` in `UpdateDiagnostics`.

### 3. Main-1 pass-with-castable-spell telemetry (`selection.py`, `damped_policy.py`, `panels.py`)

- Add `Main1PassWithCast(TypedDict)` (`rows`, `retained`, `NotRequired[retention_rate]`, `NotRequired[advantage_mean]`, `NotRequired[retained_advantage_mean]`) and compute `main1_pass_with_cast_diagnostics(batch, advantages, selected, selected_action_types)` in `manabot/training/updates/selection.py`:
  1. Filter flat rows to `selected_action_types == ActionEnum.PRIORITY_PASS_PRIORITY`.
  2. Project `agent_player` only on those pass rows (`is_active > 0.5` and `phase_precombat_main > 0.5`) to isolate own Main-1 passes.
  3. Among Main-1 pass rows, inspect `batch.action_data` legal offers (`batch.action_columns(positions, [int(ActionEnum.PRIORITY_CAST_SPELL)]) > 0.5`, reduced per row) to keep only rows where at least one `PRIORITY_CAST_SPELL` offer was legal.
  4. Report total `rows`, `retained`, `retention_rate = retained / rows`, `advantage_mean` (mean signed learning advantage over all matching rows), and `retained_advantage_mean` (over retained matching rows).
- Attach `"main1_pass_with_cast"` in `update_damped_iteration` (`UpdateDiagnostics`), automatically flattened by `metric_row` into `main1_pass_with_cast/*`.
- Add an overview `Series` panel `"Main-1 pass with castable spell"` (`main1_pass_with_cast/advantage_mean`, `main1_pass_with_cast/retention_rate`) to `manabot/training/panels.py`'s `ML` tuple after `"Retained rows"` and before `*MODULE_NORMS` (so the problem-flagging signal sits in the overview and per-module norms remain grouped afterward).

### 4. Phase 0 offline probe (`manabot/eval/credit_assignment_probe.py` + `scripts/credit_assignment_probe.py`)

- **Package boundary finding (`tests/test_package_boundaries.py:244-283`)**: `manabot.eval.*` modules imported by experiments must stay Torch-free, MLX-free, and `manabot.training`-free.
- **Architecture**:
  - `manabot/eval/credit_assignment_probe.py` (internal, no `__all__`, framework-free NumPy + `managym` + `manabot.policy.returns` + `manabot.eval.agents`):
    - **Clock bank (`PROBE_CLOCKS`)**:
      - `decision-0.50`, `decision-0.85`
      - `own-turn-0.00`, `own-turn-0.10`, `own-turn-0.30`, `own-turn-0.50` (low own-turn lambdas `0.00` and `0.10` included as first-class candidates per steer!)
      - `phase-segment-0.50`, `phase-segment-0.70`
      - `game-turn-0.50`, `game-turn-0.70`
      - `non-pass-0.50` (counter increments by 1 after each non-`PRIORITY_PASS_PRIORITY` decision, 0 after passes so passes are transparent)
    - **`branch-probe` engine**:
      - Plays self-play games on held-out TLA/FDN deals using `managym.VectorEnv` + `managym.GameSnapshot`, sampling cast-and-pass roots stratified across `main1`, `main2`, and `opponent_turn`.
      - At each root, pairs the unique `PRIORITY_PASS_PRIORITY` slot against the policy's modal (highest-probability) `PRIORITY_CAST_SPELL` slot (**choice made for review**).
      - Runs `K` continuations per branch (default `K=16`) using **paired** `RestoreOptions.shuffle_libraries(seed=...)` seeds across cast and pass for common-random-numbers variance reduction, recording every acting-seat decision's `V(s_t)`, chosen action type, `own_turn_round`, `phase_segment`, and `game_turn`.
      - Runs `transition_gae(..., gamma=1.0, lam=lam, own_turn_rounds=counter)` on each rollout to get root advantage $A^{(c)}_{r,a,k}$.
      - Computes:
        1. True `Q(cast) - Q(pass)` by phase (signed outcome and win-prob pp, paired SE across roots).
        2. Per-clock **unbiased** squared bias, variance, and MSE using $d_k = A^{(c)}_{r,a,k} - (z_{r,a,k} - V(s_r))$:
           - $\widehat{\text{Bias}}_{r,a} = \bar{d}$
           - $\widehat{\text{Bias}^2}_{r,a} = \bar{d}^2 - s_d^2 / K$ (exact unbiased finite-$K$ estimator for $K \ge 2$)
           - $\widehat{\text{Var}}_{r,a} = \frac{1}{K-1} \sum_k (A^{(c)}_{r,a,k} - \bar{A}^{(c)}_{r,a})^2$
           - $\widehat{\text{MSE}}_{r,a} = \widehat{\text{Bias}^2}_{r,a} + \widehat{\text{Var}}_{r,a}$
           reported overall, by phase, and split by cast vs pass, plus sign agreement on `Q(cast) - Q(pass)`.
    - **`filter-replay` engine**:
      - Operates on one collected batch's host arrays (`rewards`, `values`, `dones`, `bootstrap_values`, `own_turn_rounds`, `phase_segments`, `game_turns`, `action_types`, `main1_pass_with_cast_mask`).
      - Evaluates every clock in `PROBE_CLOCKS` under four filter variants: (1) global top-25% `|A|` on the clock's own `|A|`, (2) decoupled `decision 0.50` selection + clock's `A`, (3) action-type stratified top-25% `|A|`, and (4) within-round stratified top-25% `|A|`.
      - Reports `advantage_std` + ratio vs `decision-0.50` (empirical `advantage_scale`), empirical round size `n` (plain and row-weighted), `bootstrapped_tail_fraction`, retention by action type, terminal distance (`terminal`, `1-4`, `5+`, `censored`), within-round position (`first`, `early`, `mid`, `late`, `last`), and the Main-1 pass-with-castable-spell slice.
    - **`timing-kl` engine** (shared by CLI and `experiments/credit_assignment_forks.py`):
      - Deterministic fixed timing row generator: plays `deals` held-out deals (default 16 deals = 64 games per set) under the frozen `parent` checkpoint with fixed seeds, retaining all observations where both `PRIORITY_CAST_SPELL` and `PRIORITY_PASS_PRIORITY` are legal, tagged `main1`, `main2`, or `opponent_turn`.
      - Evaluates `parent` and `fork` logits on those exact rows (in `bf16` or configured precision via `PolicyCache`) and returns pooled `KL(pi_fork || pi_parent)`, `KL(pi_parent || pi_fork)`, and `p_fork(cast) - p_parent(cast)` sums and row counts per timing bucket.
  - `scripts/credit_assignment_probe.py` (CLI composition root resolving `"mlx"` or `"torch"` backend): subcommands `branch-probe`, `filter-replay`, and `timing-kl`, writing JSON + Markdown tables.

### 5. Phase 1 warm-start fork experiment (`experiments/credit_assignment_forks.py`)

- **Verified parent checkpoint (queried from Etude `tla_fdn_champion/evals-0d844869daac`)**:
  - `tla_fdn_champion/w384l8@65501`, `file="out/policies/00000400-raw.safetensors"`, `ordinal=5`, `at={"updates": 400}`, `uri="r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000400-raw.safetensors"`, `sha256="d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f"`, `size_bytes=106746778`.
- **Warm-start schedule fix (critical finding)**:
  - `tla_fdn_champion` uses `IterationSchedule(steps=2000, reference_steps=10000)` with `tau_scale=0.1, tau_power=0.3`. At `u400`, `lr = 1e-4` and `tau = 0.01023`. Starting a fresh `IterationSchedule` at `iteration=1` would spike `tau` 10× back to `0.10`!
  - **Design**: Derive `(parent_lr, parent_tau)` from the champion schedule at `config.parent_update` (default `400`: `lr=1e-4`, `tau=0.01023`; at `1000`: `lr=4.3e-5`, `tau=0.00778`) and hold them constant via `learning_rate_scale=parent_lr, learning_rate_power=0.0, tau_scale=parent_tau, tau_power=0.0` (no schema change to `IterationSchedule`, smooth continuation past `+100` via `etude continue`, and matches §6/§8).
- **Training recipe**:
  - 50/50 per-seat TLA+FDN `UniformDecks(group_sizes=...)` (same helper pattern as `tla_fdn_champion.py`), stabilized `w384l8` (`attention_qk_norm=True, focus_film=True, stream_norm=True`), `ObservationConfig(max_facts=2048, ...)`, zero kickstarting (`kickstart=None, teacher=None`), fresh Adam via `SelfPlay.pretrained`, `filter_scope="actor"`, `logit_z_loss=1e-4`, `epochs=1`, `minibatch_rows=256`, `bf16` on CUDA (`float32` on CPU smoke), `updates=100`, `checkpoint_every=25` (publishing `+25/+50/+75/+100`), `max_hours=10`, `max_usd=Decimal("1.80")`, `max_attempts=3`.
- **Declared Waves & Arms (9 first-class arms, selectable via `--wave all|wave1|wave2|wave3`)**:
  - **Wave 1**:
    - `fork-control-a` (seed `67901`): decision `0.50` / `0.80` (reference control)
    - `fork-control-b` (seed `67902`): decision `0.50` / `0.80` (A/A noise floor)
    - `fork-round-raw` (seed `67901`): policy `own-turn 0.50`, unscaled, global filter (plasticity & teacher-free survival check)
  - **Wave 2**:
    - `fork-round-fixed` (seed `67901`): policy `own-turn 0.50`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.35` (configurable via CLI)
    - `fork-round-000` (seed `67901`): policy `own-turn 0.00`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.45` (first-class low-λ candidate per steer)
    - `fork-round-010` (seed `67901`): policy `own-turn 0.10`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.45` (first-class low-λ candidate per steer)
    - `fork-strat` (seed `67901`): control `decision 0.50` / `0.80`, `filter_stratify="action_type"`
    - `fork-v095` (seed `67901`): decision `value_lambda=0.95` (`MTG-566` late-stage retest)
  - **Wave 3**:
    - `fork-clock-best` (seed `67901`): configurable clock/lambda/selection/scale, defaulting to `phase-segment 0.70`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.55`
- **Evaluations (`eval_jobs`) on `mini-r2` (`precision="bf16"`)**:
  - Milestones: `+25`, `+50`, `+100` (plus `+200` if continued, or `run.final` if positive).
  - For both `tla` and `fdn` populations on `range(128)` (128 deals = 512 games per set):
    1. Every arm vs `native-v4` (emits `plays` + `behaviour` with cast timing and combat metrics).
    2. Every arm except `fork-control-a` (including `fork-control-b` for A/A) H2H vs `fork-control-a` at matched updates.
    3. Parent-vs-fork KL readout `EvalJob` on fixed timing rows (`Main 1`, `Main 2`, `Opponent Turn`) generated deterministically by `PARENT` on 16 held-out deals per set (`range(16)`), emitting `"timing_kl"` table rows (`main1_kl_sum/main1_rows`, `main2_kl_sum/main2_rows`, `opponent_turn_kl_sum/opponent_turn_rows`).
- **Report (`report()`)**: TLA & FDN vs `native-v4`, TLA & FDN H2H vs `fork-control-a`, TLA & FDN cast-timing curves, parent-vs-fork KL curves by timing bucket, `ML` (with the new Main-1 pass-with-cast panel), and `PERF`.
- Register `credit_assignment_forks` in `tests/eval/test_experiment_files.py` (`DECLARED` and `test_etude_finds_each_current_experiment_and_nothing_else`).

---

## Absent and error states

- **Missing clock counter**: `compute_batch_targets` raises `ValueError` if `phase-segment` is requested (for policy, value, or selection) when `batch._phase_segments is None`, mirroring `own-turn`'s `ValueError` when `batch.own_turn_rounds is None`.
- **Non-monotonic counters**: `round_decay` already raises `ValueError` if any counter decreases within a trajectory; Rust `TurnState::phase_segments_completed` is strictly additive so valid games never trigger it.
- **Invalid config values**: `advantage_scale <= 0` or non-finite rejected by Pydantic `Field(gt=0, allow_inf_nan=False)`; `selection_lambda` outside `[0, 1]` rejected; invalid `LambdaClock` or `filter_stratify` rejected.
- **Empty Main-1 pass-with-cast slice**: returns `{"rows": 0, "retained": 0}` (omitting `retention_rate`, `advantage_mean`, `retained_advantage_mean` rather than logging `NaN` or `0.0`).
- **Empty/truncated branch rollouts**: rollouts hitting `ObservationCapacity` or `MAX_GAME_STEPS` are recorded as `NaN` and excluded; roots with `< 2` valid replicates on either branch are excluded from unbiased variance/MSE calculations (with skipped counts reported).
- **Smoke / local training without pretrained**: `smoke_config` sets `use_pretrained=False` so local CPU smoke runs without fetching the 106 MB R2 checkpoint; real training jobs always bind `checkpoint_inputs_for(PARENT, "pretrained")`.

---

## Operational boundary

- **Collection overhead**: `_acting_player_phase_segments` is one `Vec<u32>` read per active batch alongside `_acting_player_rounds` (< 5 µs/step).
- **Learning overhead**: when `selection_lambda is None and selection_lambda_clock is None and filter_stratify == "none" and advantage_scale == 1.0`, `compute_batch_targets` and `damped_policy_loss` execute zero extra GAE passes or tensor ops (bit-for-bit identical to baseline).
- **Telemetry overhead**: `main1_pass_with_cast_diagnostics` projects `agent_player` only on `pass_priority` rows and inspects `actions` only on own Main-1 pass rows (< 2 ms per 50k-row batch).
- **Offline probe memory/runtime**: vectorized `managym.VectorEnv` with configurable `--streams` and `--precision bf16` on `mini-r2` MLX (~16k half-games overnight for 500 roots × 16 rollouts × 2 branches; small `--roots 12 --rollouts 4` completes in seconds on CPU for tests/demos).

---

## Exclusions & What goes

- **Exclusions**: No cloud Etude job launches (`etude launch` / `etude queue` / `etude eval`), no changes to `tests/public_api.json` or `managym/__init__.pyi`, no WDL value head changes (`MTG-669`), no changes to `experiments/tla_turn_lambda.py` or `MTG-572`'s active queue.
- **What goes**: Stale MTG-572 scratch notes in `scratch/plan.md` and `scratch/questions.md` (already replaced by this MTG-679 plan).

---

## Passes

### Pass 1: Engine phase-segment clock + internal de-confounder knobs + resume compatibility
- Implement `TurnState::phase_segments_completed` / `phase_segment` + Rust unit tests (`extra_turns`, `additional_combats`, `start_cleanup`, opening/mulligans) and `PyVectorEnv::_acting_player_phase_segments` + `managym/recording.py` + mock envs.
- Add private `_phase_segments` transport on `RolloutBatch` (keeping `tests/public_api.json` untouched).
- Add `LambdaClock` `"phase-segment"`, `selection_lambda`, `selection_lambda_clock`, `advantage_scale`, and `filter_stratify` to `DampedPolicyLearning`; wire through `targets.py`, `selection.py`, `objective.py`, `damped_policy.py`, and `resume_learning` legacy compatibility.
- **Proves**: `scripts/public_api.py check` passes untouched, hand-calculated unit tests verify decoupled selection, `advantage_scale` gradient scaling, action-type stratified filtering, phase-segment GAE, and pre-MTG-679 save resume compatibility.

### Pass 2: Main-1 pass-with-castable-spell telemetry & ML panel
- Implement `main1_pass_with_cast_diagnostics` in `manabot/training/updates/selection.py`, attach in `damped_policy.py`, and add the overview `Series` panel in `manabot/training/panels.py` ahead of `MODULE_NORMS`.
- **Proves**: synthetic and real-game batch tests verify exact row counts, retention rate, and mean signed advantage (including empty-slice omission) and `test_report_helpers.py` / `test_experiment_files.py` pass.

### Pass 3: Phase 0 offline probe (`credit_assignment_probe.py` + CLI)
- Implement `manabot/eval/credit_assignment_probe.py` (all clocks including `own-turn 0.00` and `0.10`, `branch-probe` with paired library shuffles and unbiased finite-$K$ bias²/variance/MSE, `filter-replay`, and fixed-row `timing-kl`) and `scripts/credit_assignment_probe.py` CLI.
- **Proves**: unit tests verify exact unbiased bias/variance/MSE recovery on synthetic rollouts, non-pass and phase-segment clock counters, filter-replay invariants, timing-KL zero-for-identical / positive-for-perturbed policy, `test_package_boundaries.py` stays clean, and CLI demo runs end-to-end on CPU.

### Pass 4: Phase 1 warm-start fork experiment (`experiments/credit_assignment_forks.py`) & full verification
- Implement `experiments/credit_assignment_forks.py` with verified `655@u400` `CheckpointRecord`, 50/50 per-seat TLA+FDN, parent-matched `(lr, tau)`, Waves 1–3 (including `fork-round-000` and `fork-round-010`), `bf16` 128-deal TLA+FDN `native-v4` & H2H evals, fixed timing-row parent-vs-fork KL `EvalJob`, and full `report()`.
- Register in `tests/eval/test_experiment_files.py` and run the complete acceptance check suite (`public_api.py check`, `cargo test`, `pytest`, `etude check`).
