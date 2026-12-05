# MTG-732: Plan TLA checkpoint comparisons once for scheduling and reporting

Direction: Replace the mode-specific roster/job builder, duplicate endpoint picker (`seed_endpoint`), and `assemble().resolve()` + `by_pair` reverse join in [tla_control.py](file:///Users/jack/src/manabot.mtg-732-plan-tla-checkpoint/manabot/eval/tla_control.py) with one pure comparison plan (`plan_comparisons`) over the declared seed roster, lineage, available saves, and control pins. Project that single plan into Etude `EvalJob`s (`control_evaluations`) and endpoint readouts (`endpoint_results`, supporting both latest live deliveries and named sealed runs via PR #743's `read_endpoint_deals` contract), with a smaller net production diff and zero drift in match keys, family labels, or Etude first-claim ordering.

## Outcome & demo

- **User-visible outcome:**
  1. `plan_comparisons(state, *, training, preset, version) -> ComparisonPlan` computes every TLA comparison once from the declared seed roster, admitted single-root lineages, saved checkpoints, and frozen control pins — recording pair (`candidate`, `opponent`), `family`, `deals` range, `endpoint` status, `control`, `missing` reason, and `competing_lines` in one place.
  2. Longer candidate horizons resolve their three distinct boundaries in one plan: the last candidate save (`preset.updates`, for `heuristic-endpoint` and `anchors`), the last shared update (`equal_update_target(preset, control)`, for `equal-updates`), and the comparable active-time boundary (`time_comparisons`, for `equal-time`).
  3. `control_evaluations` projects `ComparisonPlan` into the exact existing Etude `EvalJob`s (preserving tournament names, family tags, seating names, `CheckpointSlot` game quotas, budget caps, and `equal-time` before `equal-updates` first-claim ordering so one physical match still satisfies both families).
  4. `endpoint_results` projects `ComparisonPlan` directly into `Match` objects (verified by probe to be field-for-field identical to Etude's `assemble().resolve().schedule()`, ordered cleanly by deal index) and queries `read_endpoint_deals(..., db=db, environment=environment, run=run)` once — supporting both latest live deliveries (`run=None`) and named sealed deliveries (`run=<name>`), with zero `EvalJob` assembly or checkpoint-key reverse join.
  5. Net production lines in `manabot/eval/tla_control.py` decrease (from 743 lines to ~690–710 lines), while every existing report, evidence blob contract, and offline fixture test stays intact.

- **Concrete headless acceptance check (demo):**
  ```sh
  uv run --no-sync python scripts/public_api.py check && \
  uv run --no-sync python -m pytest \
    tests/eval/test_tla_control.py \
    tests/eval/test_tla_endpoints.py \
    tests/eval/test_tla_report.py \
    tests/eval/test_tla_trophy_deals.py \
    tests/eval/test_tla_scene_throughput.py \
    tests/eval/test_teacher_actor_rows.py \
    tests/training/test_tla_trophy_cohort.py \
    tests/test_package_boundaries.py \
    tests/infra/test_module_hygiene.py -q
  ```
  Plus `git diff --stat -- manabot/eval/tla_control.py` confirming a net reduction in production lines.

## Source of truth & affected surfaces

- **Canonical planning types & entry point (`manabot/eval/tla_control.py`):**
  - `PlannedComparison` (frozen dataclass): `family: Family`, `seed: int`, `candidate: CheckpointRecord | None`, `opponent: Code | CheckpointPlayer | None`, `deals: range`, `endpoint: bool = False`, `control: ControlRun | None = None`, `missing: EndpointMissing | None = None`, `competing_lines: tuple[str, ...] = ()`.
  - `ComparisonPlan` (frozen dataclass): `name: str`, `preset: Preset`, `selected: Cohort`, `games: int`, `comparisons: tuple[PlannedComparison, ...]`.
  - `plan_comparisons(state, *, training, preset, version) -> ComparisonPlan`: pure function (no disk/git/DuckDB I/O). Validates `cohort(version).controls(preset)` upfront; resolves admitted single roots vs `competing_lines` via `training_roots`; enforces single `(job, role)` scope across admitted lines with saves (raising `ValueError(f"{training.name}: select candidate checkpoints from one job and role")`); computes `games = sum((line.job, line.role) == scope for line in state.lines)` (including queued/unselected lines in the same `(job, role)` so Etude's `CheckpointSlot` share math stays exact); computes `time_comparisons` once per admitted seed; and records all four families (`heuristic`, `equal-time`, `equal-updates`, `anchors`) in deterministic order:
    - `heuristic`: progress saves (`updates >= 0` and `updates % preset.checkpoint_every == 0`) on `range(DEALS)` (`endpoint=False`), plus last save at `preset.updates` on `range(DEALS, ENDPOINT_DEALS)` (`endpoint=True`).
    - `equal-time`: for each `seed in training.seeds` and `(index, control)` in `enumerate(controls)`:
      - stride non-endpoint pairs (`not pair.endpoint and pair.candidate.at["updates"] % stride == 0`) on `range(DEALS)` (`endpoint=False`);
      - the endpoint pair (`pair.endpoint`) once on `range(ENDPOINT_DEALS)` (`endpoint=True`), or if absent a missing endpoint entry (`candidate=None, opponent=None, deals=range(0), endpoint=True`) with exact `missing` reason (`"ambiguous-training-line"`, `"no-training-line"`, `"no-saved-checkpoint"`, `"no-comparable-time"`, or `"training-in-progress"`) and `competing_lines`.
    - `equal-updates`: for each `seed in training.seeds` and `control in controls`:
      - non-target stride pins (`pin.updates != target and pin.updates % stride == 0`) for every save at `pin.updates` on `range(DEALS)` (`endpoint=False`);
      - the target endpoint (`target = equal_update_target(preset, control)`, last save at `target`) on `range(ENDPOINT_DEALS)` (`endpoint=True`), or if `target is None` / no save / seed missing, a missing endpoint entry with exact `missing` reason (`"ambiguous-training-line"`, `"no-training-line"`, `"no-saved-checkpoint"`, or `"no-final-update"`) and `competing_lines`.
    - `anchors`: last save at `preset.updates` against each `anchor in selected.anchors` on `range(ENDPOINT_DEALS, ENDPOINT_DEALS + DEALS)` (`endpoint=True`).
  - `planned_matches(comparison: PlannedComparison) -> tuple[Match, ...]`: pure projection to `Match(players=(checkpoint_player(comparison.candidate.ref), comparison.opponent), config=as_config(held_out_deal(index)), index=0)` for `index in comparison.deals`. Probed against `etude.eval.records.Seating.matches` / `assemble().resolve().schedule()`: field-for-field equal and identical `Match.key` digests.

- **Consumers & projections:**
  - `control_evaluations(state, *, training, preset, version) -> list[EvalJob]`: drops the unused `endpoint` mode parameter; calls `comparison_jobs(plan_comparisons(...))`.
  - `comparison_jobs(plan: ComparisonPlan) -> list[EvalJob]`: returns `[]` immediately when `plan.games == 0` (preserving zero-I/O empty trials). Projects scheduled (`candidate is not None and opponent is not None`) comparisons in exact family order:
    1. `heuristic`: `range(DEALS)` then `range(DEALS, ENDPOINT_DEALS)`.
    2. `equal-time` (before `equal-updates`, preserving Etude first-claim on shared physical matches): per `control`, grouped by pin `opponent` in encounter order; every scheduled item joins the `range(DEALS)` base tournament (keeping running tournament definitions stable), and `endpoint=True` items additionally join the `range(DEALS, ENDPOINT_DEALS)` `-endpoint` tournament.
    3. `equal-updates`: per `control`, per `pin in control.checkpoints` in chronological order, using the planned `deals` (`range(ENDPOINT_DEALS)` at `target`, `range(DEALS)` otherwise).
    4. `anchors`: per `anchor in plan.selected.anchors`, on `range(ENDPOINT_DEALS, ENDPOINT_DEALS + DEALS)`.
  - `endpoint_results(state, *, training, preset, version, family="equal-time", source=None, run=None) -> list[EndpointResult]`: calls `plan_comparisons(...)`, filters `[c for c in plan.comparisons if c.family == family and c.endpoint]` (already in `(seed in training.seeds, control in controls)` order), builds `planned_matches` for each, runs one `read_endpoint_deals(flat, db=db, environment=environment, run=run)` query inside `statsdb(state.experiment, source)` when `flat` is non-empty, and slices deliveries back per endpoint via `itertools.islice`.
  - `read_endpoint_deals` (unchanged contract from PR #743): continues serving `endpoint_results` and `experiments/tla_scene_throughput.py`.
  - `control_report` & `heuristic_panel` (unchanged): static report declarations sharing `family_tag`, `deal_name`, `endpoint_tournament`, and `ENDPOINT_DEALS`; `cohort` remains resolved via module global for test monkeypatching.
  - External callers preserved unchanged: `experiments/tla_trial_template.py`, `experiments/tla_scene_throughput.py`, `experiments/tla_fdn_epoch_bracket.py`, `experiments/tla_turn_lambda.py`, `experiments/tla_teacher_actor_rows.py` (keeps top-level `DEALS`, `comparable_time`, `held_out_deal`, `play_batch`, `trophy_heuristic`, `EndpointDeal`, `read_endpoint_deals`, `control_evaluations`, `control_report`, `endpoint_results`, `time_comparisons`, `equal_update_target`), and `docs/experiments.md`.

- **Absent / error states:**
  - Unsupported `version` or preset without controls (`SMALL`): raises `ValueError` inside `plan_comparisons` before empty-state early return.
  - Mixed checkpoint `(job, role)` across admitted saves: raises `ValueError(f"{training.name}: select candidate checkpoints from one job and role")` consistently in both `control_evaluations` and `endpoint_results`.
  - Ambiguous seed (`len(roots) > 1`): excluded from `EvalJob` scheduling; reported in `endpoint_results` with `missing="ambiguous-training-line"`, `competing_lines=tuple(sorted(roots))`, `candidate=None`, `control_pin=None`, `deals=()`.
  - Absent seed / checkpointless seed / missing target update / running or non-comparable time: reported with exact `EndpointMissing` literal (`"no-training-line"`, `"no-saved-checkpoint"`, `"no-final-update"`, `"training-in-progress"`, `"no-comparable-time"`).
  - Incomplete result legs (`< 4` valid scored legs in `plays`) or wrong environment: `read_endpoint_deals` keeps `deal.run` populated with `score=None, execution=None` (incomplete) or `run=None` (wrong environment / undelivered).

## Boundaries & security

- **Performance & scale:** Eliminates per-call `EvalJob` synthesis and `assemble().resolve()` from `endpoint_results`; `plan_comparisons` performs zero filesystem/git/DuckDB I/O. All verification uses bounded offline fixtures (no full-size runs on the development host).
- **Package & API boundaries:**
  - `manabot.eval.tla_control` stays Torch-free (`tests/test_package_boundaries.py`).
  - `manabot.eval.tla_control` is internal (not in `PUBLIC_MODULES`); `scripts/public_api.py check` passes with zero snapshot edits.
  - `manabot/eval/tla_control.py` is excluded from `tla_trophy_deals.scoring_sources()` (`tests/eval/test_tla_trophy_deals.py`), so editing it never changes `Environment.identity` or stored evidence digests.
- **Security:** Pure offline planning and DuckDB read projection over local/Etude metadata; no auth, secrets, outbound network requests, or new untrusted inputs (`lf security-review` is not required).

## What goes

- **Removed symbols in `manabot/eval/tla_control.py`:**
  - `CandidateCheckpoints`
  - `CandidateRoster`
  - `candidate_roster` (including its `endpoint: EndpointFamily | None` mode branch)
  - `endpoint: EndpointFamily | None = None` parameter on `control_evaluations` and `comparison_jobs`
  - `seed_endpoint` (duplicate endpoint picker)
  - `assemble` import and `assemble([job.recorded()]).resolve(...)` + `by_pair[learner.checkpoint.key, opponent.key]` reverse join in `endpoint_results`
- **Exclusions (out of scope):**
  - `manabot/recipes/tla_trophy_cohort.py`, `manabot/eval/tla_trophy_deals.py`, `experiments/tla_scene_throughput.py`, and `control_report` / `heuristic_panel` panel titles and Etude `Include` rules remain unchanged.
  - No changes to evidence wire schemas, `CARD_ROLLUPS`, or frozen experiment data.

## Passes

1. **Replace duplicated planning & reverse join with `plan_comparisons` (risk-proving pass):**
   - Implement `PlannedComparison`, `ComparisonPlan`, `plan_comparisons`, and `planned_matches` in [tla_control.py](file:///Users/jack/src/manabot.mtg-732-plan-tla-checkpoint/manabot/eval/tla_control.py).
   - Rewrite `comparison_jobs`, `control_evaluations`, and `endpoint_results` (adding optional `run: str | None = None`) as projections over `ComparisonPlan`; delete `CandidateCheckpoints`, `CandidateRoster`, `candidate_roster`, `seed_endpoint`, mode-specific `endpoint=` branching, and `assemble`/`by_pair` reverse join.
   - Verify all 77 existing TLA tests, package boundary tests, module hygiene tests, `public_api.py check`, `ruff check`, and a net reduction in lines in `manabot/eval/tla_control.py`.

2. **Add contract tests for unified planning and sealed-vs-latest endpoint reads:**
   - Extend [test_tla_endpoints.py](file:///Users/jack/src/manabot.mtg-732-plan-tla-checkpoint/tests/eval/test_tla_endpoints.py) with offline tests covering:
     - `plan_comparisons` directly across short (`tla-v1`, `tla-v2`) and `full-grid` cohorts (both `MEDIUM` and `LARGE`), asserting identical `Match` keys between `endpoint_results` and `control_evaluations` -> `assemble().resolve().schedule()`, preserved `equal-time` first-claim ordering on shared matches, and all three distinct boundaries (last candidate save, last shared update, comparable active time) in one plan;
     - `endpoint_results(..., run=<sealed>)` reproducing a named sealed run even after a later delivery supersedes a deal in the latest live view (`run=None`);
     - `endpoint_results` / `plan_comparisons` rejecting mixed checkpoint roles consistently.
   - Run the full acceptance check command and confirm clean `ruff check` / `ruff format --check`.
