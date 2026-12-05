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

## MTG-740 design choices

Use a three-ply tree, an eight-Command tail, normalized entropy 0.5 and four direct duels. Use the retained opponent policy prior as the likelihood of an observed action so forward belief weights are defined before bottom-up mirror backups. Restrict strength conclusions to the tested frozen checkpoint. The MTG-720 filter and calibrated widths require upstream evidence.

## MTG-740 calibration placement

Keep calibration in the registered owned mini-r2 pool when the worker is occupied. Etude 0.5.3 enforces the USD 15 ceiling with its stored experiment limit. The server requires an explicit records source. The first submission used an empty local records directory after both the server and the experiment’s R2 prefix showed zero runs.

Use the available second slot on the shared L4 for the registered paired CUDA timing. The Mac worker finished the first four-leg block before Etude rejected its table, and the Mac retry is queued behind other studies. Bound the CUDA timing job to one hour. The Etude quote for that window was USD 0.34 under the cumulative USD 15 ceiling. Choose the confirmation placement using admitted timing rows before scoring fresh deals.

Set the shared L4 calibration's per-run maximum to USD 0.50 for the quoted USD 0.34 window. Requesting the entire balance let a rounding change in the launcher's prior cost block admission.

## 2026-12-05 confirmation capacity

Three of 128 confirmation blocks failed on the w64 checkpoint's 512-fact observation capacity. Raising capacity has no supported evaluator path and would change the frozen input contract, so the panel was reported as incomplete and descriptive, with no relaunch (about USD 2.3 and 3.5 hours). If a capacity override is accepted (Task 89f710), rerunning confirmation on a new source would complete the panel.

## MTG-740 publication sync

Keep both sets of notes in the shared scratch log. Publish the incomplete
confirmation as descriptive evidence without rerunning the frozen study.

Keep the mirror-study tour for this branch. Use main's scratch log as
the base and append only the MTG-740 entries so main's pruning of
older notes stays intact. The TLA tour remains in main at `64e7b6478a`.
