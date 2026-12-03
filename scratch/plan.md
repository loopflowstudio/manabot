# MTG-679: Credit-assignment offline probe, de-confounder knobs, and `655@u400` fork experiment

Stacked on `MTG-572` (PR #708, branch `jack/mtg-572-test-turn-based-lambda-decay-higher`). Implements the Phase 0 offline probe and Phase 1 warm-start fork experiment from `fable-credit-assignment-plan.md`, including Jack Heart's steer promoting low own-turn lambda values (`0.0` and `0.10`) to first-class candidates alongside `0.30`/`0.50` and `phase-segment 0.70`.

**Scope boundary:** Code, experiment declarations, and tests only. Do **not** launch cloud training or evaluation jobs in this Task.

---

## User-visible outcome ("Done when")

1. **De-confounded training knobs work end-to-end off the published API**: `DampedPolicyLearning` supports separate actor-selection clock/lambda overrides, scalar `advantage_scale` on the policy surrogate, action-type stratified actor filtering, and every clock in one table (`decision`, `own-turn`, `phase-segment`, `game-turn`, `non-pass`), with the engine reporting per-decision clock readings through one native read; `uv run python scripts/public_api.py check` passes (the `RolloutBatch.clock_readings` rename recorded as described under Decisions) and pre-MTG-679 saves resume cleanly.
2. **Habit-inertia telemetry is visible in training metrics and Etude ML reports**: each damped update logs cast-timing slices (`main1`, `main2`, `opponent_turn`; rows, retained, retention rate, mean signed advantage, mean retained advantage for sampled passes where a spell was castable), classified by the same `cast_timing` rule the eval reducer uses; the Main-1 pass slice is surfaced in an overview ML panel ahead of per-module norm charts.
3. **Phase 0 offline probe runs locally / on `mini-r2` at zero GPU spend**: `scripts/credit_assignment_probe.py` runs (a) `branch-probe` over cast-vs-pass roots across Main 1, Main 2, and Opponent Turn outputting paired true `Q(cast) - Q(pass)` by phase and unbiased per-clock bias/variance/MSE across `decision 0.50/0.85`, `own-turn 0.00/0.10/0.30/0.50`, `phase-segment 0.50/0.70`, `game-turn 0.50/0.70`, and `non-pass 0.50`; and (b) `filter-replay` over a collected batch reporting retention by action type, terminal distance, and position in round, empirical round size `n`, `bootstrapped_tail_fraction`, and `advantage_std` ratios across clocks and filter variants.
4. **Phase 1 warm-start fork experiment validates offline via `etude check`**: `experiments/credit_assignment_forks.py` declares Waves 1–3 (including first-class `fork-round-000` and `fork-round-010`, and Wave 3 as the named arm `fork-segment-070`) warm-starting from `tla_fdn_champion/w384l8@65501` u400 on 50/50 per-seat TLA+FDN with zero kickstarting, fresh Adam, parent-matched `(lr, tau)`, checkpoints at `+25/+50/+100` (extendable via `etude continue`), and `bf16` `mini-r2` evaluations over 128 deals (512 games) per set (TLA & FDN) against `fork-control-a` and `native-v4`, cast timing curves, and a parent-vs-fork KL readout on fixed Main 1, Main 2, and Opponent-Turn timing rows (from its own `manabot/eval/timing_drift.py`, not the probe).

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
  tests/eval/test_play_counts.py \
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

# Branched-rollout bias/variance probe (the CLI has two verbs; timing-KL lives with the experiment)
uv run python scripts/credit_assignment_probe.py branch-probe \
  --checkpoint <path/to/checkpoint.safetensors> \
  --backend torch --device cpu --roots 12 --rollouts 4 --out-dir /tmp/probe-demo
```

---

## Decisions (made headless from the concept review; reverse at ship-review)

Source: `scratch/concept-review.html` (commit 409c53b33). Its verdict: the experiment design holds; the code plan gave the clock a new representation at every layer and the cast-timing decision five definitions. Fixing both shrinks Pass 1.

1. **Rename `RolloutBatch.own_turn_rounds` → `clock_readings` (review Q1) — irreversible once shipped; needs a person.** PR #708 (MTG-572, open, unmerged as of 2026-12-03) publishes `own_turn_rounds`. Recommended: (a) rename in #708 before it merges. This headless run cannot change another Task's PR, so MTG-679 builds the rename on this branch (the code is the same under (a) and (b)) and records it with plain `public_api.py record` (the field is new on `main`, so the rename is non-breaking against `main`). **Before #708 merges, a person chooses:** (a) move the rename commit into #708, (b) hold #708 to merge together with this PR, or (c) let #708 merge as is and add a `DeprecationWarning` property `own_turn_rounds` on `RolloutBatch` tagged `# compatibility: remove in 0.4.0 (own-turn rounds field)`. If #708 has merged by the time Pass 1 lands, do (c). Passed over: (d) per-clock fields (the plan's private `_phase_segments`), which grows the surface once per clock and needs hand-copied paths.
2. **Wave 3 and advantage scales are fixed in the file at the launching commit (review Q2, took (a)).** Wave 3 is `fork-segment-070` (phase-segment 0.70, decision-0.50 selection). Scales are module constants from the noise model now (0.35 / 0.45 / 0.55) and get replaced by the `filter-replay` std ratios in the commit that launches Waves 2–3. No `winner_*`/scale launch arguments. Alternative passed over: launch arguments as in `tla_turn_lambda`, because then run name, config and report disagree without the launch command.
3. **All five clocks train (review Q3, took (a)).** One `Clock` literal and `clock_counter` serve training and the probe, so whichever clock Phase 0 favours can be an arm without another engine pass.

## Review targets

The next concept review passes when:

1. **One clock representation per layer.** `grep -rn "own_turn_rounds\|_phase_segments\|_acting_player_rounds\|PROBE_CLOCKS\|_clock_counter" manabot managym tests scripts experiments` finds nothing outside a compatibility wrapper (if (c) above). The engine exposes one read `_acting_player_clocks(slots) -> [N, 3]` (own-turn, phase-segment, game-turn); each fake env implements that one method; `RolloutBatch.clock_readings` rides `OPTIONAL_DECISION_FIELDS` with no bespoke copy code; `Clock` and `clock_counter(clock, readings, action_types)` live in `manabot/policy/returns.py` and `transition_gae`/`categorical_lambda_returns` take `counter=` in `returns.py`, both backends and the RL protocol.
2. **Phase segments are exact.** Rust tests show the per-seat phase-segment and own-turn counters never decrease and advance as planned under extra turns, additional combats and end-the-turn; tests assert differences, not absolute offsets.
3. **One cast-timing rule.** `cast_timing(is_active, phase, offers_cast, offers_pass) -> "main1" | "main2" | "opponent_turn" | None` lives in one Torch-free module; the eval reducer, training telemetry, branch-probe root sampler, filter-replay mask and timing-drift row generator all call it, and a test feeds the same position to the reducer path and the tensor path and gets the same bucket.
4. **Selection trace is set whole.** `DampedPolicyLearning` rejects `selection_lambda` without `selection_lambda_clock` and vice versa; no per-field fallback to the policy trace.
5. **Resume compares by content, untagged.** `resume_learning` validates the saved settings through the model before comparing, with no removal tag; a pre-MTG-679 save resumes and a changed setting is refused.
6. **Probe and drift readout are separate.** `scripts/credit_assignment_probe.py` has exactly `branch-probe` and `filter-replay`; timing-KL lives in `manabot/eval/timing_drift.py` with an importable top-level callback used by the experiment.
7. **Arms say what trains.** `experiments/credit_assignment_forks.py` declares `fork-segment-070` and fixed scale constants; no configurable placeholder arm.

## Source of truth & technical design

### 1. Clock readings: engine counters, one native read, one batch field, one table

- **Engine (`managym/src/flow/turn.rs`)**: `TurnState` keeps `turns_completed: [u32; 2]` (from #708) and adds `#[serde(skip)] phase_segments_completed: [u32; 2]`. Additional combats (CR 500.8) keep `current_phase == Combat` and `start_cleanup()` can jump to `Ending`, so a `4 * round + phase` formula would decrease; counters are required. Increment `phase_segments_completed[active]` on `PrecombatMain -> Combat`, on popping an `additional_combats` entry, on `Combat -> PostcombatMain`, and in `start_cleanup()` when `current_phase < PostcombatMain`; increment both seats when a turn ends. That gives 4 boundaries per normal round (`0.70^4 = 0.2401`). Game-turn is the existing `turn_number`. Update the exhaustive destructurings in `managym/src/flow/interchangeable.rs:443` and `managym/cards/tests/cards/observability.rs:659`. `GameSnapshot` clones `TrackedState`, so the counters survive restores in the branch probe.
- **Native read**: replace `_acting_player_rounds` with `_acting_player_clocks(slots) -> int64 [N, 3]` (columns own-turn, phase-segment, game-turn) on `Env`/`VectorEnv`/`PyVectorEnv` (private, registered with `setattr`, not in `managym/__init__.pyi`), and in `_VECTOR_READS` (`managym/recording.py:1351`). Fakes implementing it: `manabot/env/target_practice.py`, `tests/training/test_credit_assignment.py`, `tests/training/test_two_seat_learning.py`, `tests/training/test_game_errors.py`.
- **Batch**: `RolloutBatch.clock_readings: np.ndarray | None = None` (`[T, E, 3]` int64) replaces `own_turn_rounds` in `OPTIONAL_DECISION_FIELDS` (`collection.py:253`) and the dtype table (`:624`); `_Pending` holds one array. Record with `uv run python scripts/public_api.py record` (see Decision 1).
- **Table (`manabot/policy/returns.py`, framework-free)**: `Clock = Literal["decision", "own-turn", "phase-segment", "game-turn", "non-pass"]`; `clock_counter(clock, readings, action_types) -> np.ndarray | None` returns `None` for `decision` (default path bit-identical), a column for the three engine clocks, and for `non-pass` a cumulative count of non-`PRIORITY_PASS_PRIORITY` decisions. Raises `ValueError` naming the clock when readings are missing. Rename the `own_turn_rounds` parameter to `counter` and the "own-turn rounds" error messages through `returns.py`, both backends and the RL protocol. `LambdaClock` in `learning.py` becomes this `Clock`; MTG-572 saved values (`"decision"`, `"own-turn"`) keep their spelling.

### 2. De-confounder knobs (`learning.py`, `targets.py`, `selection.py`, `objective.py`, `damped_policy.py`)

- Off the published API (`manabot.training.learning`, `updates.*`, `loops.self_play` are not in `PUBLIC_MODULES`). Explicit fields on `DampedPolicyLearning`, no `exclude_if`: `selection_lambda: float | None = Field(None, ge=0, le=1)`, `selection_lambda_clock: Clock | None = None` (validator: both or neither), `advantage_scale: float = Field(1.0, gt=0, allow_inf_nan=False)`, `filter_stratify: Literal["none", "action_type"] = "none"`.
- **Resume**: `resume_learning` (`loops/self_play.py:662, 1169, 1200`) validates the saved dict through `TypeAdapter(Learning | DampedPolicyLearning)` and compares `model_dump(mode="json")`. Permanent rule, no compatibility tag. Missing/invalid `counts.learning` still refused with `"resumed learning settings differ"`.
- **Targets**: `targets.py` calls `clock_counter` for policy, value and (when set) selection traces. With a selection trace, compute `selection_advantages` via `rl.transition_gae` (mirroring `grouped_roots` RLOO replacements); otherwise reuse `advantages`. With `filter_stratify == "action_type"`, pass `batch.selected_action_types(ACTION_TYPE_DIM)` to `select_sources`.
- **Stratified selection**: per `(source, action_type)` subgroup run `backend.rl.selected_magnitudes`, merge kept indexes in stable order, set `threshold=None, floor_binds=None`; `SourceSelection.diagnostics()` emits `retention_rate` whenever `eligible > 0`.
- **Advantage scale**: `damped_policy_loss(..., advantage_scale=1.0)` scales the surrogate (identical to scaling advantages since scale > 0; skipped at 1.0). Targets and `value_scale.advantage_std` stay unscaled; `advantage_scale` logged in `UpdateDiagnostics`. Chosen over per-batch std normalization to keep the "no per-batch advantage normalization" contract.

### 3. Cast timing: one rule, used everywhere

- Extract `cast_timing(is_active, phase, offers_cast, offers_pass) -> Literal["main1", "main2", "opponent_turn"] | None` from the inline rule in `manabot/eval/behaviour.py` (`CastTiming`, line 19) into a Torch-free module both eval and training import (e.g. `manabot/policy/cast_timing.py`). The reducer calls it from the `Observation`.
- **Training telemetry**: `cast_timing_diagnostics(batch, advantages, selected, action_types)` in `updates/selection.py` projects `is_active`, phase and legal cast/pass offers on sampled pass rows, buckets them with `cast_timing`, and reports per bucket `rows`, `retained`, `NotRequired` `retention_rate`, `advantage_mean`, `retained_advantage_mean` (empty bucket omits the means). Attached in `update_damped_iteration`; flattened by `metric_row` to `cast_timing/<bucket>/*`.
- **Panel**: overview `Series` "Main-1 pass with castable spell" (`cast_timing/main1/advantage_mean`, `cast_timing/main1/retention_rate`) in `manabot/training/panels.py` `ML` after "Retained rows", before `*MODULE_NORMS`.

### 4. Phase 0 offline probe (`manabot/eval/credit_assignment_probe.py` + `scripts/credit_assignment_probe.py`) and timing drift (`manabot/eval/timing_drift.py`)

- **Package boundary finding (`tests/test_package_boundaries.py:244-283`)**: `manabot.eval.*` modules imported by experiments must stay Torch-free, MLX-free, and `manabot.training`-free.
- **Architecture**:
  - `manabot/eval/credit_assignment_probe.py` (internal, no `__all__`, framework-free NumPy + `managym` + `manabot.policy.returns` + `manabot.eval.agents`). It owns only the list of `(Clock, lambda)` pairs to compare; clock definitions come from `clock_counter`:
    - **Compared traces**:
      - `decision-0.50`, `decision-0.85`
      - `own-turn-0.00`, `own-turn-0.10`, `own-turn-0.30`, `own-turn-0.50` (low own-turn lambdas `0.00` and `0.10` included as first-class candidates per steer!)
      - `phase-segment-0.50`, `phase-segment-0.70`
      - `game-turn-0.50`, `game-turn-0.70`
      - `non-pass-0.50` (counter increments by 1 after each non-`PRIORITY_PASS_PRIORITY` decision, 0 after passes so passes are transparent)
    - **`branch-probe` engine**:
      - Plays self-play games on held-out TLA/FDN deals using `managym.VectorEnv` + `managym.GameSnapshot`, sampling cast-and-pass roots stratified across `main1`, `main2`, and `opponent_turn`.
      - At each root, pairs the unique `PRIORITY_PASS_PRIORITY` slot against the policy's modal (highest-probability) `PRIORITY_CAST_SPELL` slot (**choice made for review**).
      - Runs `K` continuations per branch (default `K=16`) using **paired** `RestoreOptions.shuffle_libraries(seed=...)` seeds across cast and pass for common-random-numbers variance reduction, recording every acting-seat decision's `V(s_t)`, chosen action type and clock readings. Roots are classified with `cast_timing`.
      - Runs `transition_gae(..., gamma=1.0, lam=lam, counter=clock_counter(...))` on each rollout to get root advantage $A^{(c)}_{r,a,k}$.
      - Computes:
        1. True `Q(cast) - Q(pass)` by phase (signed outcome and win-prob pp, paired SE across roots).
        2. Per-clock **unbiased** squared bias, variance, and MSE using $d_k = A^{(c)}_{r,a,k} - (z_{r,a,k} - V(s_r))$:
           - $\widehat{\text{Bias}}_{r,a} = \bar{d}$
           - $\widehat{\text{Bias}^2}_{r,a} = \bar{d}^2 - s_d^2 / K$ (exact unbiased finite-$K$ estimator for $K \ge 2$)
           - $\widehat{\text{Var}}_{r,a} = \frac{1}{K-1} \sum_k (A^{(c)}_{r,a,k} - \bar{A}^{(c)}_{r,a})^2$
           - $\widehat{\text{MSE}}_{r,a} = \widehat{\text{Bias}^2}_{r,a} + \widehat{\text{Var}}_{r,a}$
           reported overall, by phase, and split by cast vs pass, plus sign agreement on `Q(cast) - Q(pass)`.
    - **`filter-replay` engine**:
      - Operates on one collected batch's host arrays (`rewards`, `values`, `dones`, `bootstrap_values`, `clock_readings`, `action_types`, cast-timing buckets).
      - Evaluates every compared trace under four filter variants: (1) global top-25% `|A|` on the clock's own `|A|`, (2) decoupled `decision 0.50` selection + clock's `A`, (3) action-type stratified top-25% `|A|`, and (4) within-round stratified top-25% `|A|`.
      - Reports `advantage_std` + ratio vs `decision-0.50` (empirical `advantage_scale`), empirical round size `n` (plain and row-weighted), `bootstrapped_tail_fraction`, retention by action type, terminal distance (`terminal`, `1-4`, `5+`, `censored`), within-round position (`first`, `early`, `mid`, `late`, `last`), and the cast-timing slices. The `advantage_std` ratios are the values written into the experiment's scale constants.
  - `manabot/eval/timing_drift.py` (separate module; the fork experiment's drift readout, importable top-level callback):
      - Deterministic fixed timing row generator: plays `deals` held-out deals (default 16 deals = 64 games per set) under the frozen `parent` checkpoint with fixed seeds, retaining observations that `cast_timing` places in a bucket.
      - Evaluates `parent` and `fork` logits on those exact rows (in `bf16` or configured precision via `PolicyCache`) and returns pooled `KL(pi_fork || pi_parent)`, `KL(pi_parent || pi_fork)`, and `p_fork(cast) - p_parent(cast)` sums and row counts per timing bucket.
  - `scripts/credit_assignment_probe.py` (CLI composition root resolving `"mlx"` or `"torch"` backend): subcommands `branch-probe` and `filter-replay`, writing JSON + Markdown tables.

### 5. Phase 1 warm-start fork experiment (`experiments/credit_assignment_forks.py`)

- **Verified parent checkpoint (queried from Etude `tla_fdn_champion/evals-0d844869daac`)**:
  - `tla_fdn_champion/w384l8@65501`, `file="out/policies/00000400-raw.safetensors"`, `ordinal=5`, `at={"updates": 400}`, `uri="r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000400-raw.safetensors"`, `sha256="d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f"`, `size_bytes=106746778`.
- **Warm-start schedule fix (critical finding)**:
  - `tla_fdn_champion` uses `IterationSchedule(steps=2000, reference_steps=10000)` with `tau_scale=0.1, tau_power=0.3`. At `u400`, `lr = 1e-4` and `tau = 0.01023`. Starting a fresh `IterationSchedule` at `iteration=1` would spike `tau` 10× back to `0.10`!
  - **Design**: Derive `(parent_lr, parent_tau)` from the champion schedule at `config.parent_update` (default `400`: `lr=1e-4`, `tau=0.01023`; at `1000`: `lr=4.3e-5`, `tau=0.00778`) and hold them constant via `learning_rate_scale=parent_lr, learning_rate_power=0.0, tau_scale=parent_tau, tau_power=0.0` (no schema change to `IterationSchedule`, smooth continuation past `+100` via `etude continue`, and matches §6/§8).
- **Training recipe**:
  - 50/50 per-seat TLA+FDN `UniformDecks(group_sizes=...)` (same helper pattern as `tla_fdn_champion.py`), stabilized `w384l8` (`attention_qk_norm=True, focus_film=True, stream_norm=True`), `ObservationConfig(max_facts=2048, ...)`, zero kickstarting (`kickstart=None, teacher=None`), fresh Adam via `SelfPlay.pretrained`, `filter_scope="actor"`, `logit_z_loss=1e-4`, `epochs=1`, `minibatch_rows=256`, `bf16` on CUDA (`float32` on CPU smoke), `updates=100`, `checkpoint_every=25` (publishing `+25/+50/+75/+100`), `max_hours=10`, `max_usd=Decimal("1.80")`, `max_attempts=3`.
- **Declared Waves & Arms (9 arms; waves selectable via `--wave all|wave1|wave2|wave3`)**:
  - **Wave 1**:
    - `fork-control-a` (seed `67901`): decision `0.50` / `0.80` (reference control)
    - `fork-control-b` (seed `67902`): decision `0.50` / `0.80` (A/A noise floor)
    - `fork-round-raw` (seed `67901`): policy `own-turn 0.50`, unscaled, global filter (plasticity & teacher-free survival check)
  - **Wave 2**:
    - `fork-round-fixed` (seed `67901`): policy `own-turn 0.50`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.35` (module constant)
    - `fork-round-000` (seed `67901`): policy `own-turn 0.00`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.45` (first-class low-λ candidate per steer)
    - `fork-round-010` (seed `67901`): policy `own-turn 0.10`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.45` (first-class low-λ candidate per steer)
    - `fork-strat` (seed `67901`): control `decision 0.50` / `0.80`, `filter_stratify="action_type"`
    - `fork-v095` (seed `67901`): decision `value_lambda=0.95` (`MTG-566` late-stage retest)
  - **Wave 3**:
    - `fork-segment-070` (seed `67901`): `phase-segment 0.70`, `selection_lambda_clock="decision"`, `selection_lambda=0.50`, `advantage_scale=0.55` (module constant; Decision 2)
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

- **Missing clock readings**: `clock_counter` raises `ValueError` naming the clock when a non-decision clock is requested and `batch.clock_readings is None`.
- **Non-monotonic counters**: `round_decay` raises `ValueError` if a counter decreases within a trajectory; engine counters are additive.
- **Invalid config**: `advantage_scale <= 0` or non-finite, `selection_lambda` outside `[0, 1]`, unknown clock or `filter_stratify`, or a selection trace set by halves are rejected at construction.
- **Empty or zero-retained cast-timing bucket**: `rows == 0` emits `{"rows": 0, "retained": 0}` omitting `retention_rate`, `advantage_mean`, and `retained_advantage_mean`; `rows > 0` with `retained == 0` emits `retention_rate = 0.0` and `advantage_mean`, omitting `retained_advantage_mean`.
- **Empty/truncated branch rollouts**: `ObservationCapacity` or `MAX_GAME_STEPS` rollouts excluded; roots with `< 2` valid replicates per branch excluded from variance/MSE, skipped counts reported.
- **Smoke without pretrained**: `smoke_config` sets `use_pretrained=False`; real jobs bind `checkpoint_inputs_for(PARENT, "pretrained")`.

## Operational boundary

- Collection: one native clock read per active batch, replacing the own-turn read.
- Learning: default settings run no extra GAE pass or tensor op (bit-identical to baseline).
- Probe: `--roots 12 --rollouts 4` runs in seconds on CPU; full 500 roots × 16 rollouts × 2 branches on `mini-r2` MLX overnight.

## Exclusions

No cloud launches (`etude launch`/`queue`/`eval`), no `managym/__init__.pyi` change, no WDL value head (MTG-669), no change to `experiments/tla_turn_lambda.py` or MTG-572's queue beyond the clock rename it needs to keep running.

## Docs written (read before implementing)

- `docs/learning.md` — five credit-assignment clocks (`decision`, `own-turn`, `phase-segment`, `game-turn`, `non-pass`), offline probe CLI (`scripts/credit_assignment_probe.py`: `filter-replay` and `branch-probe`, with `--population tla-fdn|tla|fdn|elemental` defaulting to `tla-fdn`), decoupled selection trace (`selection_lambda_clock` + `selection_lambda`), `filter_stratify="action_type"`, and `advantage_scale`.
- `docs/experiment-metrics.md` — `cast_timing/<bucket>/*` telemetry (`main1`, `main2`, `opponent_turn`), omission rules, **Main-1 pass with castable spell** `ML` panel, and `advantage_scale` sampling note.
- `docs/training-loop.md` — `RolloutBatch.clock_readings` (`[T, E, 3]` int64) in `### Play`.
- `docs/training.md` — `Counts.learning` schema validation on resume.

## Passes

Nothing is implemented yet (HEAD 409c53b33 is plan + review only).

1. **Clock table + knobs + resume.** Engine phase-segment counter and Rust tests; `_acting_player_clocks` replacing `_acting_player_rounds` (native, recording, fakes); `RolloutBatch.clock_readings` + `public_api.py record`; `Clock`/`clock_counter`/`counter=` through `returns.py`, backends, RL protocol; `DampedPolicyLearning` fields with the both-or-neither validator; targets/selection/stratify/advantage-scale; content-compared resume. Update `experiments/tla_turn_lambda.py` callers only as the rename requires. *Teaches:* whether five clocks fit one read cleanly. Targets 1, 2, 4, 5.
2. **Cast timing everywhere it is defined now.** Extract `cast_timing`, call it from `behaviour.py`, add training telemetry + panel, with the reducer-vs-tensor agreement test. Target 3.
3. **Probe + drift.** `credit_assignment_probe.py` (`branch-probe`, `filter-replay`), `timing_drift.py`, CLI demo on a test checkpoint on CPU. Target 6.
4. **Fork experiment + acceptance.** `experiments/credit_assignment_forks.py` with `fork-segment-070` and scale constants, registration in `tests/eval/test_experiment_files.py`, then the full acceptance check. Target 7.

## Deferred findings

- **Group engine counters in one struct** (review note) — Drop until a third counter is wanted.
- **Per-stratum selection record** (`threshold=None` under stratification) — Drop until a stratified arm wins.
- **`fable-credit-assignment-plan.md` absent from this checkout** — the 4-segments-per-round and scale figures come from this plan as written; no action.
