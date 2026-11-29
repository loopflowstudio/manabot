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

## Deferred

The M4 Max completed the MPS reference and verified replay across all 512
games. Other builds and GPU work overlapped the timed run. The quiet-host
MPS and MLX comparison can use the exact checkpoint retained alongside the
summaries in `.runs/eval-throughput/mtg514/`.
