# MTG-732 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep `plan_comparisons` pure (no filesystem/git/DuckDB I/O).**
   - `trophy_environment(corpus_input().sha256)` takes ~60 ms and hashes tracked source files. The scheduler resolves it only for a nonempty comparison plan. Endpoint results carry the environment even when every row is missing.
   - Alternative passed over: embedding `Environment` inside `ComparisonPlan`.

2. **A `Comparison` records its whole deal set. The scheduler cuts it into tournaments.**
   - An `equal-time` endpoint is one `(candidate, pin, range(ENDPOINT_DEALS))` comparison, used directly by `endpoint_results`. Etude's projection cuts it at `DEALS` into the running base tournament and the `-endpoint` top-up so finished runs extend running tournaments without redefining them (`test_terminal_time_pairs_extend_the_running_tournaments`). The heuristic last save follows the same rule: one comparison on `range(ENDPOINT_DEALS)`, cut by the projection.
   - The preset's final save joins the base heuristic tournament only when it is on the progress grid. On an off-grid final save the plan records just the top-up range, preserving the old schedule without assuming every preset is on-grid. Verified exact job equality for an off-grid fixture.
   - Alternative passed over: recording tournament slices (two entries per endpoint) and merging them back in `endpoint_results`.

3. **Build `EndpointResult` `Match` objects directly via `Match(players=(checkpoint_player(candidate.ref), opponent), config=as_config(held_out_deal(index)), index=0)` in natural deal order (`0..ENDPOINT_DEALS - 1`).**
   - Probed against `etude.eval.records.Seating.matches` and `assemble([job.recorded()]).resolve(state.lines, experiment=state.experiment)[0].schedule()`: every `Match` is field-for-field identical with the exact same `Match.key`, without `assemble()`'s lexicographic seating-name shuffle (`deal-1, deal-10, deal-100, ...`) or checkpoint-key reverse join.
   - `EndpointResult.deals` therefore changes order from seating-name order to deal order. Position 0 is deal 1 in both orders; position 1 becomes deal 2 (was deal 10). `test_endpoint_readout_counts_complete_deals_after_same_target_continuation` reads `deals[1]` and must still pass unedited or have its index justified. No experiment reads positions.
   - Alternative passed over: retaining `assemble().resolve()` inside `endpoint_results`.

4. **`endpoint_results` stays latest-only; no `run` parameter.** (Concept review reversed the kickoff choice.)
   - One endpoint's deals come from several tournament runs: the base tournament, its `-endpoint` top-up, a shared `equal-updates` tournament holding the first claim, or a local replay (`test_endpoint_readout_uses_deliveries_from_each_target_and_tournament`). A single run name would report most of an endpoint as undelivered.
   - Sealed reproduction stays where it works: assemble the stored `TournamentRun` and call `read_endpoint_deals(..., run=<name>)`, as `experiments/tla_scene_throughput.py` does.

5. **Scheduled comparisons and endpoint rows are two types in two orders.** (Concept review.)
   - `Comparison` is always playable; `Endpoint` is the per-(seed, control) row that names one or gives `missing`. Comparisons follow `state.lines` (the held-checkpoint order `EvalJob` equality includes); endpoints follow `training.seeds`.
   - Alternative passed over: one `PlannedComparison` with nullable `candidate`/`opponent`, an `endpoint` flag meaning three different things across families, and a `deals=range(0)` placeholder for missing rows.

6. **Resolve the heuristic's recorded provenance only when projecting Etude jobs.**
   - The plan originally called for a `Code` opponent, but `trophy_heuristic` calls Etude's source versioning, which hashes files and reads git. Use the literal `"heuristic"` for that single opponent in the pure plan. The scheduler materializes the existing `Code`; endpoints only point to comparisons with frozen checkpoint players.

7. **Use the scheduler's declaration arguments to name tournaments.** Cohorts are registered under their version. Both scheduler and report can use the declared version, preset and training name directly.

MTG-756 uses two split plies, a four-of-sixteen-world probe, the MTG-720 full tree's 114-Command confirmation allocation, and 24 fresh four-leg deals. The preregistration freezes the contrasts and cost matching before scoring.

MTG-756 uses Etude 0.5.3 for admission and the repository lock for execution. For the first width-64 submission, the scoped R2 prefix and the shared launcher's full run list were both empty. The client used an empty local records directory for that verified state, avoiding the unrelated experiments in the named bucket.

MTG-756 resume (2026-12-05 14:30 UTC): calibration `evals-7a3e01cc60e2` and the seed-40931 mirror-backup retry `evals-e865289d38c8-2` are queued behind other experiments on shared mini-r2. When calibration finishes, run `.cache/mtg756/timing.py` on it, pick the S2 world count whose mean-time ratio to loose is inside [0.90, 1.10] (closest, less work on ties), then queue `JACE_PHASE=confirmation JACE_OPPONENT=loose JACE_WORLDS=<n>` from a committed revision. Queue with `--source .cache/mtg756/retry-source` because the full records dir triggers `tournament_conflict` against the failed screen. The local .venv was emptied at 14:10 UTC and rebuilt with `uv sync --locked --extra artifacts --extra evaluation --extra mlx --extra dev`.

MTG-756 review-and-publish treats the timings and four-deal screens as a reviewable report, not a finished strength comparison. Calibration and the diagnostic retry were still queued at review. Leave the decision to iterate at experiment-review and preserve the frozen study settings.

MTG-756 L4 placement (2026-12-05 16:21 UTC). Use the frozen loose-flat opponent for the champion replication as well as width 64. Treat the request for open slots as permission to share existing Colab L4s within the USD 20 ceiling. At `a95282eee5`, Etude 0.5.3 quoted a new rental for each width, with no price until assignment. The third listed Colab machine, `3ae718653764`, was still starting with an unobserved CU rate. Resume with a fresh quote and the live experiment run list. CUDA calibration must supply each width's match before fresh confirmation on the same L4 hardware.

MTG-756 publication review preserves the frozen runs and publishes the incomplete strength report for experiment-review. `etude status --experiment jace_vs_manabot_search` still showed width-64 calibration and the diagnostic retry queued, with no CUDA calibration admitted. No new run was started for publication.
