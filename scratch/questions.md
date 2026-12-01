# MTG-568 reversible assumptions

1. **Separate `Peak VRAM` panel vs multi-key `Process memory` panel:** Chose a dedicated single-key `Series(title="Peak VRAM", keys=("coordinates/vram_peak_bytes",), unit="bytes")` immediately after `Process memory` in `manabot/training/panels.py` so Etude renders both cards side by side in the 2-column Perf grid with per-job latest-value `.srow` readouts (`etude/page.html:454-469`). Easily reversible to a two-key panel if preferred.
2. **CUDA `coordinates/vram_peak_bytes` = `max_memory_reserved()` (not `max_memory_allocated()`):** Matches the 2-slot Colab L4 VRAM guard and `experiments/protocols/training-throughput-b015d5-v1.md:431,812`; `memory/peak_allocated_cuda_bytes` stays logged alongside it.
3. **Reset after read (concept review f3):** `step()` resets peak stats right after `resource_metrics` so windows tile the process lifetime. CUDA reserved peaks can fall when the allocator releases cached blocks.
4. **Honest absence on Torch MPS:** `torch.mps` exposes no peak counter (`driver_allocated_memory()` drops on `empty_cache()` and allocates in 1 GiB slabs), so `vram_peak_bytes("mps")` on Torch returns `None` and omits `coordinates/vram_peak_bytes` instead of reporting a non-peak proxy.
5. **Drop fresh `memory/peak_reserved_cuda_bytes`** (concept review f2): duplicate of `coordinates/vram_peak_bytes`; names on fresh rows freeze once logged. Alternative: keep for ad hoc queries.
6. **Open: 11 GiB guard vs CUDA context** — logged reserved bytes exclude the per-process CUDA context. Keep 11 GiB as logged, or lower it?
7. **Open: confirm the CUDA series on a Colab L4** two-update run (< USD 3) before or after landing?

8. **Use the series maximum on CUDA.** PyTorch documents that allocation
   retries can flush cached blocks, including when training never calls
   `empty_cache()`. Keep per-window readings and use the maximum for the guard.
   [PyTorch allocator statistics](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory_stats.html)
9. **Use raw update rows for exact guard readings.** Etude 0.5.1 plots bucket
   means and averages across seeds. Keep the shared Perf chart and document
   the per-run row lookup. A chart-only guard needs per-run extrema from Etude.
10. **Read the guard with Etude’s single-metric API.** Checked `RunData.points` on two local records. A falling series of 456 and 123 bytes returned a maximum of 456; an absent coordinate returned `None` with `max(..., default=None)`.
11. **Keep the existing 11 GiB reserved-byte limit for delivery.** The CUDA context needs a representative two-process measurement before changing the limit. Defer the two-update CUDA smoke to MTG-574, which tracks the trial guard reader and report.
12. **Leave the Etude footer wording as-is.** The CPU and Torch MPS pages already omit the card. The footer alone did not warrant a separate Task.
