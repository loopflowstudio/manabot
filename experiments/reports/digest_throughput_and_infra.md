# Training, Evaluation & GPU Packing Throughput Digest

Every experiment we run is bounded by two clocks: **games per dollar** during training and **replay-verified games per hour** during evaluation. Between mid-November and early December 2026, nine systems studies overhauled Manabot's training loop, GPU fleet defaults, evaluation runner, and native heuristic baseline—turning multi-day experiments into 2-to-8-hour `$5` screens.

## What this batch settled

| Area | Winner (Promoted) | Rejected / Kept opt-in |
| --- | --- | --- |
| **GPU fleet & packing** (`gpu_packing_bench`) | **RunPod L40S (4–6 packed runs):** `49.5k games/$` (`53.9k g/h`, `2.26×` faster and `1.43×` cheaper/game than L4). **RunPod RTX PRO 6000 Blackwell (6–8 packed runs):** `118.8k g/h` and `44.2k g/$` (`+54% g/$` vs A100-80GB). | **Modal burst containers (kept):** instant startup (`67.4k–104.9k g/h`) but `1.7–2.2×` more expensive per game due to per-second CPU/RAM billing. |
| **Training kernels & host prep** (`tla_compile`, `collection_overlap`, `tla_teacher_actor_rows`) | **`torch.compile` (Inductor)** on v11 forward: `1.30–1.75×` steady-state speedup (pays back in 11–41 updates). **Rust observation prep** (`3.79 → 1.92 s/update`, `+12.2%` collection rate), **aligned observation slabs** (`10.60 → 7.65 ms`), **deferred readbacks** (5 syncs → 1), and **teacher forward only on selected actor rows** (`32.8–40.5%` faster kickstart to u40). | **Double-buffering** (removed twice; after Rust prep only ~3% upside remained), **persistent rayon pool** (`-7.9%` at w160l8), **exact-quota collection** (kept opt-in, `+17–38%` collection speed). |
| **Evaluation throughput & precision** (`eval_throughput`, `eval_precision_profile`, `native_heuristic_v4`) | **Vectorized native eval + managed batching + BF16 on aligned heads** (`w384l8` forward `44.63 → 18.12 ms`; `~28k` replay-verified games/hr on L4; `27.2k` games/hr on 2-worker M4 Max), **Etude synchronous worker pool** (checkpoint locality & retries), and **`native-v4` heuristic** (`82.0%` vs `v3` at `4.37 µs`/decision). | **MLX compiled attention** (0.2% / −1.1% delta + stale weight bug), **128-row merge limit** (no wall-time gain over 32 rows), **BF16 on unaligned `8×20` heads** (regressed `39.1 → 66.3 ms`). |
| **Execution & local backends** (`etude_execution`, `mini_baseline_backends`) | **`etude train` durable stop-and-resume** at zero throughput penalty (`954` vs `945` decisions/s on A6000, exact replay parity). | **Moving local M1 self-play from Torch CPU to MLX/MPS** (Torch CPU led at `90.2 / 39.5 / 25.3` decisions/s; MLX collection gains vanished in learning). |

## Why these wins compounded

The biggest theme across all nine reports is **eliminating small-host-overhead bottlenecks and packing multiple runs per GPU**. A single `tla-v3` run can't keep a 48–96 GiB GPU saturated while Rust steps games; packing 6–8 independent runs onto one L40S or RTX PRO 6000 Blackwell—combined with Rust prep, deferred readbacks, aligned BF16, and Inductor—drove the cost of an 8-run, 300-update Blackwell architecture grid (`tla_scene_encoder_2x2`) down to **`$5.31` total**.

## Recommendations going forward

1. **Default all multi-run training to packed RunPod L40S (cost-optimal) or RTX PRO 6000 Blackwell (wall-time-optimal)** with `torch.compile`, Rust prep, and aligned BF16 heads.
2. **Always pair speedups with Command replay & parity checks** (this caught MLX compiled-attention stale weights and unaligned BF16 regressions immediately).
3. **Keep `native-v4` as the standing fast heuristic opponent** (`4.37 µs`) for every evaluation ladder.
