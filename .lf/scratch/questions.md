# MTG-732 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep `plan_comparisons` pure (no filesystem/git/DuckDB I/O).**
   - `trophy_environment(corpus_input().sha256)` takes ~60 ms and hashes tracked source files; keeping it in `comparison_jobs` (after the `if not plan.games: return []` fast path) and `endpoint_results` preserves zero-I/O empty trials and makes `plan_comparisons` pure and directly unit-testable.
   - Alternative passed over: embedding `Environment` inside `ComparisonPlan`.

2. **A `Comparison` records its whole deal set; only `comparison_jobs` cuts it into tournaments.**
   - An `equal-time` endpoint is one `(candidate, pin, range(ENDPOINT_DEALS))` comparison, used directly by `endpoint_results`. Etude's projection cuts it at `DEALS` into the running base tournament and the `-endpoint` top-up so finished runs extend running tournaments without redefining them (`test_terminal_time_pairs_extend_the_running_tournaments`). The heuristic last save follows the same rule: one comparison on `range(ENDPOINT_DEALS)`, cut by the projection.
   - Assumption: `preset.updates` is on the preset's checkpoint grid, true of `SMALL`, `MEDIUM`, `LARGE` and the bracket preset. A preset off its grid would have its last save join the heuristic base tournament too, where today it plays only the top-up deals.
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
