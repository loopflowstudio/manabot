# MTG-732: Plan TLA checkpoint comparisons once for scheduling and reporting

One pure `plan_comparisons` selects the playable pairs and endpoint rows from the declared training job, admitted learner lines, saved checkpoints, preset and cohort. The scheduler projects its comparisons into Etude jobs. The readout projects its endpoint rows directly into match keys and reads the latest deliveries in one query. `read_endpoint_deals(..., run=...)` remains the separate query for reproducing a named sealed run.

## Passes

1. Built both projections in `96cc0c2463`, removing the mode-specific roster, duplicate endpoint picker and Etude reverse join. `tla_control.py` shrank from 743 to 716 lines.
2. Added contract coverage in `96cc0c2463` for frozen short and full-grid cohorts, opposite roster and line orders, first claim, all three boundaries and mixed-role rejection.
3. Compressed the scheduler to build jobs directly from the plan and its existing declaration arguments. One index of saves by update serves both progress and endpoint selection. Endpoint rows use their planned deal counts to partition deliveries.

## Review targets

- A playable `Comparison` has a candidate, opponent and whole deal range. It has no endpoint flag or nullable fields. An `Endpoint` is a declared seed/control row that points to that same comparison or records why it is missing. Compare the final candidate save, last shared update and comparable active-time boundary separately.
- The heuristic choice stays symbolic until the Etude job projection because `trophy_heuristic` hashes source files. That projection alone splits heuristic and equal-time top-ups. Off-grid final saves keep the heuristic top-up only. The two projections do not need to agree on row ordering. Jobs hold checkpoints in `state.lines` order and endpoints follow `training.seeds`.
- Full ordered `EvalJob` equality against the pass base was verified for 13 offline states and 268 jobs, including both presets, three cohorts, running/finished candidates in reversed seed order and an off-grid final save. This covers budget caps, labels, tags, checkpoint order and game quotas. Equal-time keeps first claim on shared matches.
- Endpoint matches equal the jobs' resolved matches by key and contents. The endpoint view orders its deals by deal index, and keeps the supplying run and four-leg score rule. `endpoint_results` does not build jobs, import `assemble` or accept a run name.
- Public API, scoring environment identity, report declarations, evidence schemas and user docs are unchanged. Implementation and parity checks ran offline. QA later ran a one-update trial smoke with no campaign or rentals.

## Verification

- Pass start was `1bf486baab3308139a3095cc8ea01b8a97184c2a`.
- `uv run --no-sync python scripts/public_api.py check`, changed-file Ruff check and format check, and `git diff --check` passed.
- Scoped TLA acceptance passed 143 tests in 42.29 s. This covered `test_tla_control.py`, `test_tla_endpoints.py`, `test_tla_report.py`, `test_tla_trophy_deals.py`, `test_tla_scene_throughput.py`, `test_teacher_actor_rows.py`, `test_tla_trophy_cohort.py`, `test_package_boundaries.py` and `test_module_hygiene.py`.
- `uv run --no-sync python scripts/verify_plan.py run --base 1bf486baab3308139a3095cc8ea01b8a97184c2a` passed 285 tests. Final receipt at `.cache/verify-plan.json` records 22.856 s after a cold run at 71.016 s. The checkout was missing Maturin, so the locked 1.14.1 wheel was installed from the local uv cache before running the verifier.
- Concept review at `2a5bb0d6a7` reproduced the job parity independently: the `1bf486baab` module loaded beside HEAD gave equal ordered `EvalJob` lists for 36 fixture states and 385 jobs. All review targets hold.
- After compression, the two focused scheduler and endpoint test modules passed all 50 tests in 11.69 s.
- After `lf sync --manual` onto `89052b7c38`, the scoped TLA acceptance passed all 143 tests in 41.85 s. Ruff and the public API snapshot check passed.
- Full CI is deferred to the PR.

## Deferred findings

Notes for `ship-review`. None blocks the outcome.

- An off-grid final save's heuristic `Comparison` records `range(DEALS, ENDPOINT_DEALS)`, a tournament slice, where every other comparison records the pair's whole deal set. No preset in use ends off its grid. Recording the whole set would change that preset's schedule.
- `Endpoint.comparison` and `Endpoint.missing` are both optional and exactly one is set. `EndpointResult` has the same shape and is read by experiments and `docs/experiments.md`, so a union belongs with a reshaping of that record (about 20 lines plus its readers).
- `ComparisonPlan.games` is Etude's per-slot quota and only `control_evaluations` reads it. It stays in the plan because it comes from the same admitted lines and scope check.
- `TimeComparison.endpoint` remains inside `time_comparisons`, where it means only the save nearest the time overlap.
