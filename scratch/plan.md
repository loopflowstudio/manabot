# MTG-568: Log per-update peak VRAM in self-play and plot it in training panels

Self-play records `coordinates/vram_peak_bytes` on Torch CUDA and MLX GPU.
The shared Perf panels show **Peak VRAM** immediately after **Process memory**.

Pass 1 completed in `043109d54`. The backend counters reset after each
completed step's metric read, covering startup and work between updates
through the last completed update. CPU and Torch MPS omit the metric. Fresh
CUDA rows use the new coordinate for reserved bytes and retain the allocated
peak under its existing key. The docs pass was `b8334b592`.

## Verification

- Five focused cases cover backend values and omissions, read/reset order,
  Etude rows and chart data. Four related backend contract and TLA report
  cases passed. The public API check and scoped Ruff lint passed.
- The local Etude recipe recorded 348,999,174 and 358,256,382 bytes for MLX
  `mps` updates 1 and 2. The rendered Perf page showed **Process memory**
  followed by **Peak VRAM**. The CPU smoke omitted the metric and card.
- CUDA hardware and broader acceptance suites are deferred.

## Review (concept review at HEAD, 2026-12-01)

All four pre-build fixes are built. One in-scope finding remained: the MLX
value is the live-array peak and excludes MLX's buffer cache (measured: a
freed 256 MB array stays in `mx.get_cache_memory()` after reset). Fixed in
realign in `docs/training.md` (MLX bullet) and the `resource_metrics`
docstring. Adding cache to the MLX value was passed over: no cache peak
counter exists and peak-active plus cache double-counts freed arrays.

CUDA per-window peaks may fall when PyTorch reclaims cache; the guard reads the
maximum of update rows (Etude 0.5.1 charts bucket means averaged over seeds).
The window of an update that kills the process is in no row; the docs say
"through the last logged update". Three runtime memory methods stay separate
(shared key vs backend diagnostics).

Publication review carried MLX's live allocation at reset into the next
window, including when those buffers are freed before another allocation.
After syncing with the `tla-v2` promotion, the recipe ledger documents the
reserved-memory guard under the current cohort and preserves the historical
live tensor measurements. A fresh MLX smoke recorded 348,999,174 and
358,256,580 bytes through update 2, then 358,275,758 bytes after resuming to
update 3. The compiled Perf panels placed Peak VRAM after Process memory.
The report test pre-reads its recipe so Etude does not evict the test process's
imports. After that fix, all 55 selected training and report tests and 68
package-boundary and public API contract tests passed.

## Deferred findings

- **Trial guards owned by one reader** (MTG-534 scope): a memory ceiling
  record on `Cohort` beside `CombatSaturationCeiling`, one function reading a
  run's update rows into each guard's reading and pass/"not measured", a table
  in the trial report, and removal of the duplicated 24 GiB / 11 GiB limits
  in `docs/experiments.md` and `manabot/recipes/tla_trophy.md`. Recommended: file as its own Task.
- **Etude missing-metric footer** lists `coordinates/vram_peak_bytes` on CPU
  and Torch MPS reports though the card is skipped. Small Etude change: skip
  keys no included run logged, plus one page test.
- **Open:** keep the 11 GiB guard against allocator-reserved bytes as logged,
  or lower it for the per-process CUDA context.
- **Open:** confirm the CUDA series on a Colab L4 two-update run (< USD 3),
  before or after landing. CUDA hardware and broad acceptance suites remain
  unrun here; leave to CI and that run.
- Pin the CUDA meaning change in `docs/training.md` to the merge commit once
  it exists.
