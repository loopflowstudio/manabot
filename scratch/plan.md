# MTG-514: overlap vector stepping with GPU forwards and tune steady-state evaluation batching

## Completed

- Managed benchmark, worker-sized vectors, and game-counted replay backpressure landed in `ed9c9f017`. CPU and MPS smoke runs passed replay and float32 parity in `711c2189c1`.
- The 128-deal L4 batching and storage comparisons, MPS reference, replay verification, rental closeout, and measured workflow are in `fdaff12c2`. See [Managed batching](../experiments/reports/eval_throughput.md#managed-batching-mtg-514).

## Decisions

Use 64 vector slots, a 32-row Etude merge limit, two replay threads, and
gzip level 9. The warm comparisons fell below the 2% default-change
threshold. L4 queue wait peaked at 4.5%, below the 15% threshold for
two-wave stepping. The panel covered throughput and replay on one seeded
checkpoint. Playing strength remains outside the experiment.

## Next pass: concept-review fixes (no GPU run)

From `scratch/concept-review.page.html` (2026-11-28, on `eea57c5557`).
Headless choices took the review's recommendations (1a, 2a, 3a); review at ship.

1. **Batch metric.** `batching_summary` (`experiments/eval_throughput.py:238-285`)
   reports `steady_state` from the first-to-last `max(rows)` window: opening
   burst on reference/batch128, mid-drain on batch64, `None` on slots8 (the
   only backfilling arm). Replace it with `row_weighted_mean_rows`
   (`sum(r*r)/sum(r)`), `p50_rows` and `p90_rows`; update its unit test in
   `tests/eval/test_eval_throughput.py` (a single-spike case must still give
   a value). Recompute the report table in
   `experiments/reports/eval_throughput.md` from the retained
   `.runs/eval-throughput/mtg514/results/*/batches.json`. Review's values:
   reference 33.72 (28/44), batch64 44.34 (40/56), batch128 103.53 (17/128),
   slots8 45.75 (40/56), MPS 28.99 (27/36). Note that 128 deals on 12 workers
   (40–44 legs ≤ 64 slots) is fill-and-drain on the 64-slot arms and only
   slots8 exercises backfill. Alternative passed over: a peak-relative
   threshold, which still moves with a single spike.
2. **Docs.** `docs/evaluation.md:429-454,560-565` and `docs/experiments.md:59-63`
   teach `agents_for("bf16", max_batch=128)` as the EvalJob pattern; the
   measured default is 32 (`experiments/tla_trophies.py:286`). Show
   `agents_for("bf16")` and describe `max_batch=` as an optional sweep
   override. Keep the parameter (alternative: remove it; passed over because
   the Apple panel needs the sweep surface).
3. **Runner boundaries** in `experiments/eval_throughput.py`:
   - `trophy_deals(..., managed=True)` builds `arena="eval-throughput"` specs
     that `run_managed` discards for `tla_trophies.pairing_spec`. Split deal
     building from local spec building so managed builds none. Keep separate
     arenas (alternative: unify on `tla-trophies` for cross-runner parity;
     passed over to keep historical local parity receipts comparable).
   - Rename managed `stage_seconds["other_arena"]` (line ~298) to
     `outside_agent_loop`; it is startup, sealing and tail, not host stepping.
   - `run_managed` sets `SLOTS_ENV`/`REPLAY_WORKERS_ENV` (lines 219-220)
     without restoring; restore in `try/finally`. `play_sweep` (193-194)
     falls back to the defaults with `os.environ.get`.
4. **MatchSource contract.** `manabot/eval/vector.py:564` reads
   `getattr(matches, "target_matches", None)`. Declare
   `target_matches -> int | None` on `MatchSource` (line 86) and
   `LocalMatches`, read it directly.

Checks: `tests/eval/test_eval_throughput.py`, `tests/eval/test_vector_eval.py`,
`tests/eval/test_etude_agents.py`; `uv run python scripts/public_api.py check`.

## Deferred findings

- Quiet M4 Max MPS and MLX panel: `eval_throughput --runner managed --deals 128`
  on the retained checkpoint in `.runs/eval-throughput/mtg514/`, with a
  `max_batch` sweep (MPS per-row forward fell from 22.6 ms at 1–8 rows to
  8.88 ms at 25–48), replay verified, table appended to the report. The
  earlier MPS reference overlapped other builds and GPU work. Does not block
  landing.
- Explicit local `--slots 4` pauses backfill after each four-game deal
  (replay backpressure counts games == slots). Minor; not observed in
  default runs.
