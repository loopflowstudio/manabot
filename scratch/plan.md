# MTG-679: Credit-assignment offline probe, de-confounder knobs, and `655@u400` fork experiment

Stacked on `MTG-572` (PR #708, branch `jack/mtg-572-test-turn-based-lambda-decay-higher`). Implements the Phase 0 offline probe and Phase 1 warm-start fork experiment from `fable-credit-assignment-plan.md`, including Jack Heart's steer promoting low own-turn lambda values (`0.0` and `0.10`) to first-class candidates alongside `0.30`/`0.50` and `phase-segment 0.70`.

**Scope boundary:** Code, experiment declarations, tests, and the Phase 0 probe on owned `mini-r2`. Do **not** launch cloud training or evaluation jobs in this Task.

## Before review

Jack Heart directed on 2026-12-03, “Run the probe at full scale before any review.” Use the digest-pinned `tla_fdn_champion/w384l8@65501` raw u400 checkpoint on `mini-r2`, with about 500 roots and 16 paired rollouts per action, plus a full-batch filter replay. Record cast-minus-pass by phase with paired errors, each trace's bias, variance and MSE, and pass versus cast retention for each filter in `scratch/credit-assignment-probe.md`. Say what the results distinguish. The reported 120-root run is preliminary. Its raw outputs were absent from this checkout. Keep PR #722 out of review until the full run is read. If it distinguishes the clocks, cut the PR to the probe and changes the evidence supports. Otherwise record the result and stop that work.

The staged branch probe was still active at 18 hours and 4 minutes. `mini-r2` became unreachable at 06:03 PST on December 4, before any branch summary was recovered. Resume from the staged receipt or rerun after confirming the original process has exited. The filter replay is complete.

The 2026-12-03 fork direction also asks for a main sync after #728, warm Adam from the original u400 learner, the parent's `actor_critic` filter scope, the specified Phase 0d scales, and default evaluations at +50/+100/+200. Main is synced at `3471313be`. Warm Adam still requires the original u400 learner artifact. The retained raw and EMA policies are available, and both the learner milestone and rolling save were absent at the parent's R2 location. See `scratch/questions.md`.

The pass-retention telemetry is open in [PR #727](https://github.com/loopflowstudio/manabot/pull/727), stacked on #708 at `2a1026137`. It carries the `97557f799` behavior, the final shared classifier, and the **Cast-timing telemetry** docs. The extra clocks, learner knobs, probe and fork declaration remain on the evidence-gated branch. PR #722 is in draft.

---

## User-visible outcome ("Done when")

1. **De-confounded training knobs work end-to-end off the published API**: `DampedPolicyLearning` supports separate actor-selection clock/lambda overrides, scalar `advantage_scale` on the policy surrogate, action-type stratified actor filtering, and every clock in one table (`decision`, `own-turn`, `phase-segment`, `game-turn`, `non-pass`), with the engine reporting per-decision clock readings through one native read; `uv run python scripts/public_api.py check` passes (the `RolloutBatch.clock_readings` rename recorded as described under Decisions) and pre-MTG-679 saves resume cleanly.
2. **Habit-inertia telemetry is visible in training metrics and Etude ML reports**: each damped update logs cast-timing slices (`main1`, `main2`, `opponent_turn`; rows, retained, retention rate, mean signed advantage, mean retained advantage for sampled passes where a spell was castable), classified by the same `cast_timing` rule the eval reducer uses; the Main-1 pass slice is surfaced in an overview ML panel ahead of per-module norm charts.
3. **Phase 0 offline probe runs locally / on `mini-r2` at zero GPU spend**: `scripts/credit_assignment_probe.py` runs (a) `branch-probe` over cast-vs-pass roots across Main 1, Main 2, and Opponent Turn outputting paired true `Q(cast) - Q(pass)` by phase and unbiased per-clock bias/variance/MSE across `decision 0.50/0.85`, `own-turn 0.00/0.10/0.30/0.50`, `phase-segment 0.50/0.70`, `game-turn 0.50/0.70`, and `non-pass 0.50`; and (b) `filter-replay` over a collected batch reporting retention by action type, terminal distance, and position in round, empirical round size `n`, `bootstrapped_tail_fraction`, whole-batch `advantage_std`, and the retained-row `advantage_scale` for each trace.
4. **Phase 1 warm-start fork experiment validates offline via `etude check`**: `experiments/credit_assignment_forks.py` declares Waves 1–3 (including first-class `fork-round-000` and `fork-round-010`, and Wave 3 as the named arm `fork-segment-070`) for `tla_fdn_champion/w384l8@65501` u400 on 50/50 per-seat TLA+FDN with zero kickstarting, warm Adam pending the original learner file, parent-matched `(lr, tau)` and `actor_critic` filtering, and `bf16` `mini-r2` evaluations at `+50/+100/+200` over 128 deals (512 games) per set (TLA & FDN) against `fork-control-a` and `native-v4`, cast timing curves, and a parent-vs-fork KL readout on fixed Main 1, Main 2, and Opponent-Turn timing rows (from `manabot/eval/timing_drift.py`).

---

## Acceptance check & demo

All commands below must succeed headlessly from the repository root with zero cloud launches:

```bash
# 1. Public API contract untouched
uv run python scripts/public_api.py check

# 2. Rust unit tests for TurnState phase-segment monotonicity (extra turns, extra combats, cleanup)
cargo test --manifest-path managym/Cargo.toml -p managym-engine --lib phase_segment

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
2. **Wave 3 and advantage scales are fixed in the file at the launching commit (review Q2, took (a)).** Wave 3 is `fork-segment-070` (phase-segment 0.70, decision-0.50 selection). The five entries in `ADVANTAGE_SCALES` follow the 2026-12-03 fork direction. The reported calibration's raw output is unavailable. The reproduced full-batch ratios are recorded in `scratch/credit-assignment-probe.md`.
3. **Advantage scale is measured on the kept rows and keyed by trace (second review finding 1, took (a)).** Scaled arms select by decision-0.50 and train on that quarter, so the scale is the mean-|A| ratio on those rows. Passed over: (b) keep the whole-batch std ratio (the Task's 2.9x figure described the unfiltered confound) and per-batch normalization in the learner (excluded by the objective's contract). Reversible until Waves 2–3 launch.
4. **All five clocks train (review Q3, took (a)).** One `Clock` literal and `clock_counter` serve training and the probe, so whichever clock Phase 0 favours can be an arm without another engine pass.

## Review targets

The earlier concept review (`scratch/concept-review.html`, commit 6385cc360) confirmed the read-back targets (`actor_advantage_abs_mean` logged in `update_damped_iteration`, charted in `ML`, defined in `docs/experiment-metrics.md`). Decision 1 (where the `clock_readings` rename lands against PR #708) still applies if the evidence-gated PR retains the new clocks.

## Source of truth & technical design

### 1. Clock and learner contracts

`RolloutBatch.clock_readings` follows the sampled actions in `[T,E,3]` order:
own-turn, phase-segment and game-turn. Use `clock_counter` in
`manabot/policy/credit_clock.py` to select a counter, then pass it as
`counter=` to the returns estimators. The scalar native Env method
`_acting_player_clocks()` reads the same three values for snapshot branches
and target practice. Exact, shuffled and replay restoration preserve all
three readings. Non-pass counts sampled non-priority-pass decisions of the
same viewer before the current row.

`DampedPolicyLearning` has an optional selection trace (clock and lambda
together), action-type stratification within source, and a positive
`advantage_scale` on the policy surrogate. The optional trace uses the same
leave-one-out baseline at grouped roots as the policy trace. The saved
learning model supplies defaults for fields an earlier writer omitted,
while preservation of the original counts payload keeps digest checks intact.

### 2. Cast timing: one rule, used everywhere

- Extract `cast_timing(is_active, phase, offers_cast, offers_pass) -> Literal["main1", "main2", "opponent_turn"] | None` from the inline rule in `manabot/eval/behaviour.py` (`CastTiming`, line 19) into a Torch-free module both eval and training import (e.g. `manabot/policy/cast_timing.py`). The reducer calls it from the `Observation`.
- **Training telemetry**: `cast_timing_diagnostics(batch, advantages, selected, action_types)` in `updates/selection.py` projects `is_active`, phase and legal cast/pass offers on sampled pass rows, buckets them with `cast_timing`, and reports per bucket `rows`, `retained`, `NotRequired` `retention_rate`, `advantage_mean`, `retained_advantage_mean` (empty bucket omits the means). Attached in `update_damped_iteration`; flattened by `metric_row` to `cast_timing/<bucket>/*`.
- **Panel**: overview `Series` "Main-1 pass with castable spell" (`cast_timing/main1/advantage_mean`, `cast_timing/main1/retention_rate`) in `manabot/training/panels.py` `ML` after "Retained rows", before `*MODULE_NORMS`.

### 3. Phase 0 offline probe (`manabot/eval/credit_assignment_probe.py` + `scripts/credit_assignment_probe.py`) and timing drift (`manabot/eval/timing_drift.py`)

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
      - Reports whole-batch `advantage_std` and empirical `advantage_scale` on the shared decoupled mask, empirical round size `n` (plain and row-weighted), `bootstrapped_tail_fraction`, retention by action type, terminal distance (`terminal`, `1-4`, `5+`, `censored`), within-round position (`first`, `early`, `mid`, `late`, `last`), and the cast-timing slices. Copy each measured `advantage_scale` into the experiment under its trace name.
  - `manabot/eval/timing_drift.py` (separate module; the fork experiment's drift readout, importable top-level callback):
      - Deterministic fixed timing row generator: plays `deals` held-out deals (default 16 deals = 64 games per set) under the frozen `parent` checkpoint with fixed seeds, retaining observations that `cast_timing` places in a bucket.
      - Evaluates `parent` and `fork` logits on those exact rows (in `bf16` or configured precision via `PolicyCache`) and returns pooled `KL(pi_fork || pi_parent)`, `KL(pi_parent || pi_fork)`, and `p_fork(cast) - p_parent(cast)` sums and row counts per timing bucket.
  - `scripts/credit_assignment_probe.py` (CLI composition root resolving `"mlx"` or `"torch"` backend): subcommands `branch-probe` and `filter-replay`, writing JSON + Markdown tables.

### 4. Phase 1 warm-start fork experiment (`experiments/credit_assignment_forks.py`)

- **Verified parent checkpoint (queried from Etude `tla_fdn_champion/evals-0d844869daac`)**:
  - `tla_fdn_champion/w384l8@65501`, `file="out/policies/00000400-raw.safetensors"`, `ordinal=5`, `at={"updates": 400}`, `uri="r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000400-raw.safetensors"`, `sha256="d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f"`, `size_bytes=106746778`.
- **Warm-start schedule fix (critical finding)**:
  - `tla_fdn_champion` uses `IterationSchedule(steps=2000, reference_steps=10000)` with `tau_scale=0.1, tau_power=0.3`. At `u400`, `lr = 1e-4` and `tau = 0.01023`. Starting a fresh `IterationSchedule` at `iteration=1` would spike `tau` 10× back to `0.10`!
  - **Design**: Derive `(parent_lr, parent_tau)` from the champion schedule at `config.parent_update` (default `400`: `lr=1e-4`, `tau=0.01023`; at `1000`: `lr=4.3e-5`, `tau=0.00778`) and hold them constant via `learning_rate_scale=parent_lr, learning_rate_power=0.0, tau_scale=parent_tau, tau_power=0.0` (no schema change to `IterationSchedule`, smooth continuation past `+100` via `etude continue`, and matches §6/§8).
- **Training recipe**:
  - 50/50 per-seat TLA+FDN `UniformDecks(group_sizes=...)` (same helper pattern as `tla_fdn_champion.py`), stabilized `w384l8` (`attention_qk_norm=True, focus_film=True, stream_norm=True`), `ObservationConfig(max_facts=2048, ...)`, zero kickstarting (`kickstart=None, teacher=None`), warm Adam via a learner milestone in `SelfPlay.pretrained` (u400 artifact pending), `filter_scope="actor_critic"`, `logit_z_loss=1e-4`, `epochs=1`, `minibatch_rows=256`, `bf16` on CUDA (`float32` on CPU smoke), `updates=100`, `checkpoint_every=25` (publishing `+25/+50/+75/+100`), `max_hours=10`, `max_usd=Decimal("1.80")`, `max_attempts=3`.
- **Declared Waves & Arms (9 arms; waves selectable via `--wave all|wave1|wave2|wave3`)**:
  - **Wave 1**:
    - `fork-control-a` (seed `67901`): decision `0.50` / `0.80` (reference control)
    - `fork-control-b` (seed `67902`): decision `0.50` / `0.80` (A/A noise floor)
    - `fork-round-raw` (seed `67901`): policy `own-turn 0.50`, unscaled, global filter (plasticity & teacher-free survival check)
  - **Wave 2**:
    - `fork-round-fixed` (seed `67901`): policy `own-turn 0.50`, decision 0.50 selection, `advantage_scale=0.6122`
    - `fork-round-000` (seed `67901`): policy `own-turn 0.00`, decision 0.50 selection, `advantage_scale=0.7478`
    - `fork-round-010` (seed `67901`): policy `own-turn 0.10`, decision 0.50 selection, `advantage_scale=0.7291`
    - `fork-strat` (seed `67901`): control `decision 0.50` / `0.80`, `filter_stratify="action_type"`
    - `fork-v095` (seed `67901`): decision `value_lambda=0.95` (`MTG-566` late-stage retest)
  - **Wave 3**:
    - `fork-segment-070` (seed `67901`): `phase-segment 0.70`, decision 0.50 selection, `advantage_scale=0.7166`
- **Evaluations (`eval_jobs`) on `mini-r2` (`precision="bf16"`)**:
  - Milestones: `+50`, `+100`, `+200` if continued, and `run.final` if positive.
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

1. **Done in `b6110e6ab`.** Native clock readings, learner controls, and legacy-save resume. Probe code imports the clock table from `manabot/policy/credit_clock.py`.
2. **Done in `97557f799`.** Shared cast timing, per-update pass diagnostics and the Main-1 Etude panel. Filter replay can reuse `cast_timing_rows` on sampled pass indices. Native priority puts spell casts before pass, preserving all casts on these rows under first-legal truncation.
3. **Done in `7adde23ac`.** Paired snapshot and filter probes, plus the fixed parent timing callback `manabot.eval.timing_drift.play`. Target 6.
4. **Done in `e27782bf2`.** Nine warm-start arms, balanced training and held-out filter replay, matched-update evaluation and timing KL. The sampler came from `3c10b45b0` and Torch warm-start admission from `81987a823`.
5. **Done in `09ef8a01a`.** Filter replay reports the scale on retained decision-0.50 rows, and each scaled arm looks up its own trace name. Review targets 1–3.
6. **Done in `65bb842f5`.** Damped updates report scaled advantage magnitude on retained actor rows, and the ML overview charts it near retention.
7. **Done in `8dd738dab` and `72034f24f`.** QA exercised the real u400 checkpoint on short filter and branch probes, knob-enabled training, legacy resume, and the Wave 3 warm start. The CLI and docs reflect the verified commands.
8. **Done in `e274480f0`.** Replayed all four filters and 11 traces on 16,384 held-out u400 rows on `mini-r2`. The global decision-0.50 filter retained 11.9% of passes and 38.4% of casts, and action-type stratification retained 25.0% of each.
9. **Paired branch evidence.** The staged `scripts/credit_assignment_probe.py branch-probe` started on `mini-r2` with 500 roots × 16 paired rollouts. Once the mini is reachable, recover `evidence/branch-probe/summary.json` from the staged directory or rerun if the process exited without a summary. Append the phase and trace results and what they distinguish to `scratch/credit-assignment-probe.md` before returning to review.

The independent telemetry split in `2a1026137` passed `verify_plan.py run --base 061d013d9` in 292.625 seconds with 285 tests passing and 3 skips. The package-boundary check passed 51 tests with one skip in 28.24 seconds. The public API and scoped Ruff checks passed. [PR #727 CI](https://github.com/loopflowstudio/manabot/actions/runs/47190792601/job/144555529354) failed the known focus-scoring assertion `301 < 0.9 * 333`. Its #708 base lacks the merged test fix `bcc0fba89`; the telemetry diff is scoped to the metrics.

### Pass 1 verification

- `scripts/verify_plan.py run --base 5d4413fc3` passed at `973c4dd3e` in 171.842 seconds. The scoped run passed 2,049 Rust tests and 520 Python tests. The Python suite skipped seven tests.
- The two directed engine phase-segment tests passed after a 40.05-second test build. The public API and package-boundary checks passed. The native snapshot smoke preserved clock readings under exact, shuffled-library and replay restoration.
- The existing `tla_turn_lambda` experiment passed offline `etude check` in 1.12 seconds. The new fork declaration and its offline check belong to Pass 4.

### Pass 2 verification

- `uv run --no-sync python scripts/verify_plan.py run --base 2bee42d21` passed in 55.452 seconds, with a dev extension build, 296 passing Python tests and three skips.
- Replay counts, the matched rollout fixture, the real Etude update metrics, the ML panel and package boundaries passed in the directed run (57 passing tests and one skip in 15.82 seconds). The public API snapshot and scoped Ruff check passed.

### Pass 3 verification

- `uv run --no-sync python scripts/verify_plan.py run --base d7849b2a6` passed in 26.557 seconds with 276 passing tests and one skip. The public API snapshot and scoped Ruff check passed.
- On CPU, the Elemental filter demo collected 64 rows and measured all 11 traces in 1.43 seconds. TLA+FDN filter replay on the same fixture collected 64 rows in 1.96 seconds using both verified held-out corpora from the local cache. The Elemental branch demo finished in 24.06 seconds with four roots per timing bucket and 48 complete pairs. The Etude callback test held row counts fixed across forks and returned zero KL for parent against itself.
- MLX and bf16 execution on mini-r2 remain unverified. These demos used a small test checkpoint. Its measured ratios do not set the fork scales.

### Pass 4 verification

- `uv run --no-sync python scripts/verify_plan.py run --base 3a8120f91` passed in 61.949 seconds, with 303 Rust tests and 339 Python tests. The public API and package-boundary fixtures added 67 passes and one skip. The API snapshot and scoped Ruff checks passed.
- `etude check experiments/credit_assignment_forks.py` accepted all nine arms and the Wave 3-only declaration. Etude lowered a synthetic u25 A/A fixture into six tournaments, with 256 heuristic, 128 matched-control and 32 timing matches per set. A timing row belongs to the fork in seat 0 so Etude can plot it on the fork's learning curve.
- The digest-verified `655@u400` artifact exposed a 5,025-row rebound token embedding against Torch's fresh 5,011-row table. Preserving the admitted program table shapes let the CPU learner initialize fresh Adam and export a policy that reloaded with 5,025 rows. The recipe's groups contained 14,899 FDN and 7,859 TLA training pools.
- CPU filter replay on that parent used the balanced native sampler over 873 TLA and 1,655 FDN held-out pools. It measured 11 traces on 64 retained rows in 4.04 seconds. The scale constants remain provisional pending calibration on a full probe. MLX/bf16 execution on `mini-r2` is deferred to experiment execution. No cloud jobs were launched.

### Pass 5 verification

- `uv run --no-sync python scripts/verify_plan.py run --base 70c6cdea1` passed in 23.477 seconds. All 278 tests passed, including the probe and experiment files. The hand-computed regression gives a kept-row scale of `2 / 2.25` and a different whole-batch standard deviation ratio.
- The public API check passed in 0.90 seconds. Offline `etude check experiments/credit_assignment_forks.py` accepted all nine arms in 0.65 seconds. Scoped Ruff lint and format checks passed.
- The CPU `filter-replay` CLI wrote `advantage_scale` for all 11 traces on a 64-row Elemental fixture. The `0.01` floor kept two decision-0.50 rows. The docs show those example values. The four fork entries remain provisional pending a full parent probe at launch.

### Pass 6 verification

- `uv run --no-sync python scripts/verify_plan.py run --base 02957adcb` passed in 53.985 seconds with 316 passing tests and three skips. The known selection mask produces a scaled magnitude of `0.55`. The critic-only update omits the metric, and the local CPU self-play run saves it at both updates on Etude's `updates` clock.
- The public API check (0.74 seconds), offline Etude declaration check for all nine arms (0.49 seconds), and scoped Ruff lint and format checks passed.

### Compress verification

On a seeded Elemental CPU checkpoint, both probe commands produced the same
JSON values and Markdown as `7767fc5a1`. The branch comparison used three
roots and two paired rollouts per action. Filter replay used two streams and
eight transitions per stream. The focused credit-assignment, timing callback,
framework-free import, trophy recipe and fork declaration tests passed.
Offline Etude validation accepted all nine arms.

### Full-batch filter verification

The eight directed probe tests passed in 14.25 seconds. The public API snapshot and offline fork declaration checks passed, and `verify_plan.py` selected no CI jobs for scratch-only edits. The real filter replay took 234.36 seconds on `mini-r2` and recorded a pass/cast rate for every trace and filter. The branch command and exact source, checkpoint and results are in `scratch/credit-assignment-probe.md`.

### Fork settings after the main sync

`verify_plan.py run --base 3471313be` passed 270 tests in 51.426 seconds. Offline Etude validation accepted all nine arms, and the public API and scoped Ruff checks passed. The fork declaration uses `actor_critic`, the specified calibration, and default evaluations at +50, +100 and +200. The u400 learner input is still required for warm Adam.

The merged clock and turn-history paths passed seven Rust schedule tests in 435.92 seconds including compilation. The focused Python clock, legacy resume, learner-fork fixture, probe CLI and focus-scoring checks passed 16 tests with two MLX skips in 100.92 seconds.

The first draft [CI run after sync](https://github.com/loopflowstudio/manabot/actions/runs/47204965491/job/144606615215) passed model integration and failed two evaluation fixtures. Restored the pre-sync cast-timing assertions and historical play-count reader. `verify_plan.py run --base 67d08f623` passed 243 tests in 295.841 seconds.

Draft #722 passed all 27 checks at `ef3848ba9` after [the failed-job retry](https://github.com/loopflowstudio/manabot/actions/runs/47210912728/attempts/2). GitHub reported losing communication with the simulation runner on the first attempt.

## Deferred findings

- **Drift seating reads as a fork-vs-parent match** (second review note A) — Drop: Etude attaches rows to a seat; docstring and report explain it.
- **Second vector game loop in eval** (`policy_games.py` vs `batch_play.play_deals`, note B) — Drop until a third reader of decision waves appears.
- **Experiments importing experiments** (note C) — Drop: existing pattern; moving helpers is a separate outcome.
- **MLX/bf16 on mini-r2 unverified** (note E) — deferred to experiment execution.

- **Group engine counters in one struct** (review note) — Drop until a third counter is wanted.
- **Per-stratum selection record** (`threshold=None` under stratification) — Drop until a stratified arm wins.
- **Probe filter constants duplicate the arm's** (third review note F) — Drop: `FILTER_FRACTION`/`FILTER_FLOOR` equal every arm's `1 - advantage_quantile`/`min_advantage`; pass the arm's learning settings to `filter_replay` only if an arm changes them.
- **Provisional scales could launch unreplaced** (note G) — Drop: comment and report require replacement at the launching commit; measured kept-row values above 1 are expected, not errors. No guard for one researcher.
- **`trace_name` rounds lambda to two decimals** (note H) — Drop: no compared traces collide.
- **`fable-credit-assignment-plan.md` absent from this checkout** — the 4-segments-per-round and scale figures come from this plan as written; no action.
