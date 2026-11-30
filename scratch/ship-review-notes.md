# Ship review notes (2026-11-30)

## What Jack Heart said (word for word)

> so why are thte second two columns not relevant for mac

> MTG-526 explicitly excluded MLX forward changes
>
> Why

> • But Metal forward dominates M4 Max collection (~90% of collection time: 2.67 s policy vs 0.27 s all host work at w160l8; 7.91 s vs 0.51 s at w384l8).
>   • All host work combined (prepare + Rust stepping + encoding + bookkeeping) is only 10.6% of collection at w160l8 and 7.1% at w384l8. Even 100% perfect overlap with zero batch-
>   halving penalty caps out at +12% / +8% — below the +15% keep gate (unlike the L4, where a faster GPU makes host work ~35–45% of collection).}
>
> are you saying we think it makes it slower, or just not much faster

> • Send MTG-526 back to build to fold the MLX collection require syncs (~40 lines in manabot/backends/mlx/collection.py:120-151) and measure the M4 Max delta before landing.
>
> lets at least try it

## Reading and next step

- Outcome for this ship-review pass: **go back to `build`** (Pass 7 in `scratch/plan.md`) to fold the mid-chunk `require` syncs and per-chunk `to_numpy(outcomes)` readback in `manabot/backends/mlx/collection.py` into the single final `mx.eval(...)`, matching Torch Pass 2's deferred-health and cold-diagnostic-retry pattern, and measure the M4 Max collection/training delta at `w160l8` and `w384l8` in `experiments/reports/collection_overlap.md`.
- Ship-review questions 1–3 (`collection_pipeline` keep/strip, Findings F1–F3, irreversible contract choices) remain open for Jack Heart's final call when `build` returns to `ship-review`.
