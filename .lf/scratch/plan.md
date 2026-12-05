# MTG-732: Plan TLA checkpoint comparisons once for scheduling and reporting

Direction: Replace the mode-specific roster/job builder, duplicate endpoint picker (`seed_endpoint`), and `assemble().resolve()` + `by_pair` reverse join in [tla_control.py](file:///Users/jack/src/manabot.mtg-732-plan-tla-checkpoint/manabot/eval/tla_control.py) with one pure comparison plan (`plan_comparisons`) over the declared seed roster, lineage, available saves, and control pins. Project that single plan into Etude `EvalJob`s (`control_evaluations`) and endpoint readouts (`endpoint_results`; named sealed runs stay on PR #743's `read_endpoint_deals`, the result query), with a smaller net production diff and zero drift in match keys, family labels, or Etude first-claim ordering.

## Outcome & demo

- **User-visible outcome:**
  1. `plan_comparisons(state, *, training, preset, version) -> ComparisonPlan` computes every TLA comparison once from the declared seed roster, admitted single-root lineages, saved checkpoints, and frozen control pins. A `Comparison` is one playable pair on its whole deal set (`family`, `candidate`, `opponent`, `deals`); an `Endpoint` is one row per declared seed and control run that either names its `Comparison` or says why there is none (`missing`, `competing_lines`).
  2. Longer candidate horizons resolve their three distinct boundaries in one plan: the last candidate save (`preset.updates`, for `heuristic` and `anchors`), the last shared update (`equal_update_target(preset, control)`, for `equal-updates`), and the comparable active-time boundary (`time_comparisons`, for `equal-time`).
  3. `control_evaluations` projects `plan.comparisons` into the exact existing Etude `EvalJob`s (preserving tournament names, family tags, seating names, held-checkpoint order, `CheckpointSlot` game quotas, budget caps, and `equal-time` before `equal-updates` first-claim ordering so one physical match still satisfies both families).
  4. `endpoint_results` projects `plan.endpoints` directly into `Match` objects (verified by probe to be field-for-field identical to Etude's `assemble().resolve().schedule()`, ordered by deal index) and queries `read_endpoint_deals(..., db=db, environment=environment)` once for the latest live delivery of every deal, with zero `EvalJob` assembly or checkpoint-key reverse join. It takes no `run`: an endpoint's deals are supplied by several tournament runs (the base tournament, its `-endpoint` top-up, a shared `equal-updates` tournament, a local replay), so no single run name reproduces one. A sealed report keeps assembling its stored `TournamentRun` and calling `read_endpoint_deals(..., run=<name>)`, as `experiments/tla_scene_throughput.py` does.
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
  - `Comparison` (frozen dataclass, every field real): `family: Family`, `candidate: CheckpointRecord`, `opponent: Code | CheckpointPlayer`, `deals: range`. `deals` is always the whole deal set this pair plays in this family, never a tournament's slice of it. Splitting a set across Etude tournaments belongs to `comparison_jobs`.
  - `Endpoint` (frozen dataclass): `family: EndpointFamily`, `seed: int`, `control: ControlRun`, `comparison: Comparison | None`, `missing: EndpointMissing | None = None`, `competing_lines: tuple[str, ...] = ()`. Exactly one of `comparison` and `missing` is set; `comparison` is the same object held in `ComparisonPlan.comparisons`.
  - `ComparisonPlan` (frozen dataclass): `name: str`, `preset: Preset`, `selected: Cohort`, `games: int`, `comparisons: tuple[Comparison, ...]`, `endpoints: tuple[Endpoint, ...]`.
  - `plan_comparisons(state, *, training, preset, version) -> ComparisonPlan`: pure function (no disk/git/DuckDB I/O). Validates `cohort(version).controls(preset)` upfront; resolves admitted single roots vs `competing_lines` via `training_roots`; enforces single `(job, role)` scope across admitted lines with saves (raising `ValueError(f"{training.name}: select candidate checkpoints from one job and role")`); computes `games = sum((line.job, line.role) == scope for line in state.lines)` (including queued/unselected lines in the same `(job, role)` so Etude's `CheckpointSlot` share math stays exact); computes `time_comparisons` once per admitted line.
  - **Two orders, one per consumer.** `comparisons` follows the schedule: family order `heuristic`, `equal-time`, `equal-updates`, `anchors`, and within a family the admitted lines in `state.lines` order, because that is the held-checkpoint order of today's `EvalJob`s and `EvalJob` equality includes it. `endpoints` follows the declaration: `equal-time` then `equal-updates`, each `(seed in training.seeds, control in controls)`. Iterating comparisons by `training.seeds` would reorder held checkpoints whenever Etude lists lines in another order.
  - `comparisons`, by family:
    - `heuristic`: each progress save (`updates >= 0` and `updates % preset.checkpoint_every == 0`) against `trophy_heuristic(HEURISTIC_VERSION)`, on `range(ENDPOINT_DEALS)` when it is its line's last save at `preset.updates` and `range(DEALS)` otherwise. Every preset's `updates` is on its checkpoint grid (`SMALL`, `MEDIUM`, `LARGE`, and the bracket's 400/100), so the last save is always a progress save and no existing job changes.
    - `equal-time`: per control (index order), each stride pair (`pair.candidate.at["updates"] % stride == 0`) or endpoint pair against `control.player(pair.pins[index].updates)`, on `range(ENDPOINT_DEALS)` for the endpoint pair and `range(DEALS)` otherwise.
    - `equal-updates`: per control, per pin in chronological order: at `target = equal_update_target(preset, control)` each line's last save at `target` on `range(ENDPOINT_DEALS)`; at other stride pins (`pin.updates % stride == 0`) every save at `pin.updates` on `range(DEALS)`.
    - `anchors`: each line's last save at `preset.updates` against each `anchor in selected.anchors` on `range(ENDPOINT_DEALS, ENDPOINT_DEALS + DEALS)`.
  - `endpoints`: for each endpoint family, seed and control, the `equal-time` endpoint pair's comparison or the `equal-updates` target comparison; otherwise `missing` is `"ambiguous-training-line"` (with `competing_lines`), `"no-training-line"`, `"no-saved-checkpoint"`, then `"no-final-update"` for `equal-updates`, or `"no-comparable-time"` / `"training-in-progress"` for `equal-time` by `line.ended`.
  - `planned_matches(comparison: Comparison) -> tuple[Match, ...]`: pure projection to `Match(players=(checkpoint_player(comparison.candidate.ref), comparison.opponent), config=as_config(held_out_deal(index)), index=0)` for `index in comparison.deals`. Probed against `etude.eval.records.Seating.matches` / `assemble().resolve().schedule()`: field-for-field equal and identical `Match.key` digests.

- **Consumers & projections:**
  - `control_evaluations(state, *, training, preset, version) -> list[EvalJob]`: drops the unused `endpoint` mode parameter; calls `comparison_jobs(plan_comparisons(...))`.
  - `comparison_jobs(plan: ComparisonPlan) -> list[EvalJob]`: returns `[]` immediately when `plan.games == 0` (preserving zero-I/O empty trials). One tournament per family, opponent and deal slice, holding that group's candidates in plan order. The only family-specific rule is where a deal set is cut:
    1. `heuristic` and `equal-time` cut at `DEALS`: every comparison joins the `range(DEALS)` base tournament (so a finished run extends a running tournament without redefining it), and a comparison whose `deals` run past `DEALS` also joins the `range(DEALS, ENDPOINT_DEALS)` `-endpoint` tournament. `equal-time` groups by pin opponent in encounter order within each control, base tournament then its `-endpoint`.
    2. `equal-updates` and `anchors` are not cut: one tournament per opponent on the comparisons' own `deals` (`range(ENDPOINT_DEALS)` at the target pin, `range(DEALS)` at other pins, the anchor range for anchors).
    `equal-time` jobs precede `equal-updates` jobs, preserving Etude's first claim on shared physical matches.
  - `endpoint_results(state, *, training, preset, version, family="equal-time", source=None) -> list[EndpointResult]`: calls `plan_comparisons(...)`, takes `[e for e in plan.endpoints if e.family == family]`, builds `planned_matches(e.comparison)` for each present endpoint, runs one `read_endpoint_deals(flat, db=db, environment=environment)` query inside `statsdb(state.experiment, source)` when `flat` is non-empty, and slices deliveries back per endpoint via `itertools.islice`.
  - `read_endpoint_deals` (unchanged contract from PR #743): continues serving `endpoint_results` and `experiments/tla_scene_throughput.py`.
  - `control_report` & `heuristic_panel` (unchanged): static report declarations sharing `family_tag`, `deal_name`, `endpoint_tournament`, and `ENDPOINT_DEALS`; `cohort` remains resolved via module global for test monkeypatching.
  - External callers preserved unchanged: `experiments/tla_trial_template.py`, `experiments/tla_scene_throughput.py`, `experiments/tla_fdn_epoch_bracket.py`, `experiments/tla_turn_lambda.py`, `experiments/tla_teacher_actor_rows.py` (keeps top-level `DEALS`, `comparable_time`, `held_out_deal`, `play_batch`, `trophy_heuristic`, `EndpointDeal`, `read_endpoint_deals`, `control_evaluations`, `control_report`, `endpoint_results`, `time_comparisons`, `equal_update_target`), and `docs/experiments.md`.

- **Absent / error states:**
  - Unsupported `version` or preset without controls (`SMALL`): raises `ValueError` inside `plan_comparisons` before empty-state early return.
  - Mixed checkpoint `(job, role)` across admitted saves: raises `ValueError(f"{training.name}: select candidate checkpoints from one job and role")` consistently in both `control_evaluations` and `endpoint_results`.
  - Ambiguous seed (`len(roots) > 1`): contributes no `Comparison`; its `Endpoint`s carry `missing="ambiguous-training-line"` and `competing_lines=tuple(sorted(roots))`, read out as `candidate=None`, `control_pin=None`, `deals=()`.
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
   - Implement `Comparison`, `Endpoint`, `ComparisonPlan`, `plan_comparisons`, and `planned_matches` in [tla_control.py](file:///Users/jack/src/manabot.mtg-732-plan-tla-checkpoint/manabot/eval/tla_control.py).
   - Rewrite `comparison_jobs`, `control_evaluations`, and `endpoint_results` as projections over `ComparisonPlan`; delete `CandidateCheckpoints`, `CandidateRoster`, `candidate_roster`, `seed_endpoint`, mode-specific `endpoint=` branching, and `assemble`/`by_pair` reverse join.
   - Verify all 77 existing TLA tests, package boundary tests, module hygiene tests, `public_api.py check`, `ruff check`, and a net reduction in lines in `manabot/eval/tla_control.py`.

2. **Add contract tests for unified planning:**
   - Extend [test_tla_endpoints.py](file:///Users/jack/src/manabot.mtg-732-plan-tla-checkpoint/tests/eval/test_tla_endpoints.py) with offline tests covering:
     - `plan_comparisons` directly across short (`tla-v1`, `tla-v2`) and `full-grid` cohorts (both `MEDIUM` and `LARGE`), asserting identical `Match` keys between `endpoint_results` and `control_evaluations` -> `assemble().resolve().schedule()`, preserved `equal-time` first-claim ordering on shared matches, and all three distinct boundaries (last candidate save, last shared update, comparable active time) in one plan;
     - held-checkpoint order in every job following `state.lines` when it differs from `training.seeds` order, while endpoint rows follow `training.seeds`;
     - `endpoint_results` / `plan_comparisons` rejecting mixed checkpoint roles consistently.
   - The existing `read_endpoint_deals(..., run=...)` tests already pin sealed-versus-latest reads at the result query; add none through `endpoint_results`.
   - Run the full acceptance check command and confirm clean `ruff check` / `ruff format --check`.

## Review targets

Plan review at `b715a926ad` (no code yet). The next pass builds these; a built review checks them.

- `Comparison` has no nullable field and no `endpoint` flag; a missing endpoint exists only as an `Endpoint` with `missing` set.
- Each pair's deal set appears once in the plan: no two `Comparison`s share `(family, candidate, opponent)`, and the heuristic last save is one comparison on `range(ENDPOINT_DEALS)`.
- `control_evaluations` returns jobs equal to those at the base commit for a state whose `state.lines` order differs from `training.seeds`.
- `endpoint_results` has no `run` parameter and never imports `assemble`.
