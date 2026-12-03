# CUDA self-play forward compilation

This timing experiment compares eager Torch with Inductor (`dynamic=True`) on the tensor body of `forward_distribution`. Both arms use 256-row optimizer minibatches, Rust host preparation and one otherwise idle L4. The engine, recipe and lockfile are pinned to the workload at `7b115505fe9ac5df36d0b4a000f2e2976557e2d2`. The experiment commit adds the driver. The approved rental ceiling is USD 10.

The first pass runs solo `tla-v3` (w384l8, 6×64) before `tla-v2` (w160l8, 5×32), with seeds 40901 and 40902. Each seed runs eager, compiled, compiled, eager in fresh processes with cold caches. It records eight updates per cell, including startup and the u3–8 window. The driver samples finished games at 0.2% and uses two Inductor compilation workers. Each cell retains its settings, original Etude rows, saved state, sampled games, process logs and host memory samples. The host receipt identifies the GPU, CPU, dependency versions and engine and lockfile digests.

The primary reading is one seed's active seconds per update. Report paired differences, games per active hour, end-to-end elapsed time and the first cumulative crossover. Read compile and recompile logs alongside the measured window. Behavior parity on identical Prepared rows and packed memory headroom remain separate gates before promotion. Eight updates cannot establish playing strength.

See the [comparison plan](../../scratch/plan.md) and the [historical timing receipts](tla_aligned_bf16.md).
