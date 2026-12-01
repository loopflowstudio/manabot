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

## Review

PyTorch can reclaim cached memory during allocation retries, so CUDA
per-window peaks may fall. Etude 0.5.1 plots bucket means and averages seeds
within a job. The report exposes memory trends, while the exact 24 GiB RSS and
11 GiB allocator-reserved VRAM guards read the maximum update-row value for
each run. A chart-only exact guard would need Etude support for per-run
extrema. The current 11 GiB guard excludes the per-process CUDA context.

Etude skips absent metric cards. Its browser renderer still lists unlogged
keys in the generic missing-metric footer. `Page.notes` is empty on the
CPU-only fixture.
