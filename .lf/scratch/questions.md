# MTG-732 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep `plan_comparisons` pure (no filesystem/git/DuckDB I/O).**
   - `trophy_environment(corpus_input().sha256)` takes ~60 ms and hashes tracked source files; keeping it in `comparison_jobs` (after the `if not plan.games: return []` fast path) and `endpoint_results` preserves zero-I/O empty trials and makes `plan_comparisons` pure and directly unit-testable.
   - Alternative passed over: embedding `Environment` inside `ComparisonPlan`.

2. **Record each `equal-time` endpoint once in `ComparisonPlan` with `deals=range(ENDPOINT_DEALS)` and `endpoint=True`, splitting into `base_deals` (`0..DEALS`) + `extra_deals` (`DEALS..ENDPOINT_DEALS`) only in `comparison_jobs`.**
   - Scientifically an `equal-time` endpoint is one `(seed, control, candidate, pin, range(ENDPOINT_DEALS))` comparison (used directly by `endpoint_results`), while Etude's tournament projection splits the running base tournament from the `-endpoint` top-up so finished runs extend running tournaments without mutating tournament definitions (`test_terminal_time_pairs_extend_the_running_tournaments`).
   - Alternative passed over: storing two separate `PlannedComparison` entries per `equal-time` endpoint and merging them back in `endpoint_results`.

3. **Build `EndpointResult` `Match` objects directly via `Match(players=(checkpoint_player(candidate.ref), opponent), config=as_config(held_out_deal(index)), index=0)` in natural deal order (`0..ENDPOINT_DEALS - 1`).**
   - Probed against `etude.eval.records.Seating.matches` and `assemble([job.recorded()]).resolve(state.lines, experiment=state.experiment)[0].schedule()`: every `Match` is field-for-field identical with the exact same `Match.key`, without `assemble()`'s lexicographic seating-name shuffle (`deal-1, deal-10, deal-100, ...`) or checkpoint-key reverse join.
   - Alternative passed over: retaining `assemble().resolve()` inside `endpoint_results`.

4. **Expose optional `run: str | None = None` on `endpoint_results` forwarding to `read_endpoint_deals`.**
   - Builds directly on PR #743's named-run query contract in `read_endpoint_deals`, defaulting to `None` (latest live delivery, `m.newest = 1`) so all existing callers are unchanged while sealed-run reproduction works through `endpoint_results` as well.
   - Alternative passed over: leaving `endpoint_results` latest-only.
