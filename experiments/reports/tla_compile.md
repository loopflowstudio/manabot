# CUDA self-play forward compilation

This timing experiment compares eager Torch with Inductor (`dynamic=True`) on the tensor body of `forward_distribution`. Both arms use 256-row optimizer minibatches, Rust host preparation and one otherwise idle L4. The engine, recipe and lockfile are pinned to the workload at `7b115505fe9ac5df36d0b4a000f2e2976557e2d2`. The experiment commit adds the driver. The approved rental ceiling is USD 10.

The first pass runs solo `tla-v3` (w384l8, 6×64) before `tla-v2` (w160l8, 5×32), with seeds 40901 and 40902. Each seed runs eager, compiled, compiled, eager in fresh processes with cold caches. It records eight updates per cell, including startup and the u3–8 window. The driver samples finished games at 0.2% and uses two Inductor compilation workers. Each cell retains its settings, original Etude rows, saved state, sampled games, process logs and host memory samples. The host receipt identifies the GPU, CPU, dependency versions and engine and lockfile digests.

The primary reading is one seed's active seconds per update. Report paired differences, games per active hour, end-to-end elapsed time and the first cumulative crossover. Read compile and recompile logs alongside the measured window. Behavior parity on identical Prepared rows and packed memory headroom remain separate gates before promotion. Eight updates cannot establish playing strength.

## Admission

The full 7,859-deck corpus exceeds Etude's 1 MiB run-config field when expanded. The driver passes the verified corpus as an input and records the expanded settings inside the cell. A CPU smoke completed one exact-quota update in 32.36 active seconds (225.46 seconds elapsed), saved 771 tensor digests and recorded zero rejected or skipped steps. The scoped verifier passed 227 tests in 853.568 seconds including the extension build.

Etude run `tla_compile/solo@0` used driver commit `2659ed47abc9a3353bdb951398f5a681f56dcc7c` on dedicated Colab L4 `colab-l4-b2ec484ff3f9`. Launcher setup installed Torch `2.15.0+cu132`. The launcher enforced a USD 10 stored experiment ceiling and the job declared the same cap.

## First CUDA attempt

Etude completed the first v3 eager cell (seed 40901) on December 3. The cell took 170.10 active seconds through u2, averaged 82.45 active seconds/update over u3–8 and produced 11,214 games per active hour in that window. All eight updates took 664.81 active seconds and 698.16 elapsed seconds. Peak allocated and reserved CUDA memory were 6.28 and 6.60 GiB. Sampled training-process RSS peaked at 3.40 GiB. The cell recorded zero rejected or skipped steps. The raw rows, host receipt and memory samples are retained under `r2://manabot/jobs/tla_compile/solo@0/out/`.

The active second cell appeared under `benchmark-cells/` in the bucket before it finished. Etude's courier scans the whole run directory, including siblings of `out/`. This exposed training files to background uploads during timing and would also expose Inductor's live compiler cache. The run was canceled during the second eager cell. Etude confirmed deletion of the L4 at 23:08 UTC and reported approximately 1.06 CU (USD 0.11) for the rental. No compiled cell ran.

The corrected driver stages cells outside the run directory, under a hidden directory that Etude skips during run discovery. It publishes the receipts after all timed work or when a cell raises an error. The regression test exercises Etude's own discovery and publication logic. The staged CPU smoke passed. The scoped verifier passed 228 tests in 54.737 seconds including the cached extension build. The corrected `solo-timing` job has a USD 9 cap within the existing USD 10 cumulative experiment ceiling. A fresh same-host comparison, same-row parity and packed headroom are pending.

See the [comparison plan](../../scratch/plan.md) and the [historical timing receipts](tla_aligned_bf16.md).
