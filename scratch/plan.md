# MTG-514: overlap vector stepping with GPU forwards and tune steady-state evaluation batching

## Completed

- Managed benchmark, worker-sized vectors, and game-counted replay backpressure landed in `ed9c9f017`. CPU and MPS smoke runs passed replay and float32 parity in `711c2189c1`.
- The 128-deal L4 batching and storage comparisons, MPS reference, replay verification, rental closeout, and measured workflow are in `fdaff12c2`. See [Managed batching](../experiments/reports/eval_throughput.md#managed-batching-mtg-514).
- Concept review fixes landed in `979675ba1`. The batch metrics and report use the whole run, the docs show the measured merge default, and the managed runner scopes its sweep settings and uses the typed match-source contract.

## Decisions

Use 64 vector slots, a 32-row Etude merge limit, two replay threads, and
gzip level 9. The warm comparisons fell below the 2% default-change
threshold. L4 queue wait peaked at 4.5%, below the 15% threshold for
two-wave stepping. The panel covered throughput and replay on one seeded
checkpoint. Playing strength remains outside the experiment.

## Verification

48 focused tests and the public API snapshot passed. The managed CPU smoke
run with eight slots and one replay worker replayed all four legs and 179
checkpoint decisions. Its summary is in
`.runs/eval-throughput/mtg514/concept-review-cpu/summary.json`.
The managed panel table was recomputed from retained batch and worker traces.

The compress pass passed 12 focused tests. Its one-deal managed CPU run
reproduced the earlier match key, all 179 actions and pre-decision digests,
and all four endings. Local vector play replayed four legs and 202 decisions.
The receipts are under `.runs/eval-throughput/mtg514/compress-managed/` and
`compress-local/`. The timing summary also reproduced the stage durations
from the retained 128-deal MPS run.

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
