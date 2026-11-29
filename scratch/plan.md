# MTG-513 · Stacked evaluation defaults

The throughput CLI selects the available accelerator, vector-64, and the
recommended precision for the checkpoint. Managed tournaments declare precision
and heuristic version as literals in the experiment, because both enter the
tournament identity and checkpoint registration.

## Passes

1. Compiled MLX attention and cache invalidation in `73854661e`. Capture replays: float32 −1.5% (w160l8) / +3.1% (w384l8), sign swapped between repeats; bf16 +0.2% / −1.1% and changed greedy choices, so bf16 stayed eager. Whole-forward bucketing is MTG-516.
2. Automatic device, vector runner, precision and up-front validation in `455518515`. Twenty-four focused tests; seeded and trained default CLI smokes selected MLX / bf16 / vector-64 and replayed four games each.
3. M4 Max, L4 and shared Etude full-game panel at `e8abd4db9f`/`fee5415c93`: 4,608 replays verified; results in `experiments/reports/eval_throughput.md`. Versioned heuristic seat for fresh managed jobs in `e37ba4f6b4`.
4. Concept-review fixes in `9a0ff4262`. Removed compiled MLX attention after the stale-weight reproduction and inconsistent timings. Froze tournament declaration literals, required a heuristic version for non-float32 jobs, and shared precision validation across the loaders. All 138 focused tests and the public API check passed. The explicit MLX float32 vector-64 smoke replayed four games with zero command or trace mismatches (`.runs/eval-throughput/mtg513/pass-4.vitY3e/explicit-mlx-float32/`).

## Ship review

Removing compiled attention departs from Outcome 1's wording ("compile MLX
inference forward blocks"). The capture measurements remain in
`experiments/reports/eval_throughput.md` and MTG-516 owns the whole-forward
trial. The concept review kept the unconditional MLX bf16 recommendation.
The measured TLA models were w160 and wider.

Publication check at `894d0984a`: 139 targeted tests, the public API check,
and Ruff lint and format checks passed. Automatic precision applies to the
throughput probe. Managed trophy experiments continue to declare precision
and heuristic version as literals. On the M4 Max, the MLX bf16 run-time
range was below the float32 range for each model. The MPS ranges overlapped.

Concept review at `6432bb9cf2` (2026-11-28): no concept mismatches remain;
all three earlier findings resolved in `9a0ff4262`; origin/main has not moved
in this area and the public API matches `tests/public_api.json`.

## Deferred findings

All three earlier deferred findings were dropped in ship review (2026-11-28):
- Cloned trophy jobs (`tla_trophies_colab.py`, `tla_trophies_floor.py`) bare `trophies.Deal(...)` binding — dropped.
- Separate MLX training stability campaign for `BF16_MIN_HIDDEN_DIM` — dropped.
- Pre-existing Etude warning that `experiments.tla_trophies` imports Torch — dropped.

## Next pass (from ship-review, 2026-11-28)

Jack Heart's words (see `scratch/ship-review-notes.md`):
- `"lets just make sure we are picking 8-aligned head widths going forward. i would prefer an assertion to just convention"`
- `"ok, so thi goes into again that the \"unified rule would be basicaly hidden_dim >=160 implies bf16; always do head_widht % 8"`
- Selected `"B"` (return to `build` before `deliver`).

Scope for the next `build` pass:
1. **Unified bf16 threshold (`hidden_dim >= 160`)**: apply the `hidden_dim >= 160` floor on MLX evaluation as well as CUDA (`recommended_eval_precision`), keeping MPS and CPU in `float32` and keeping the `head_width % 8 == 0` guard on CUDA for legacy checkpoints. Check `BF16_MIN_HIDDEN_DIM` (`manabot/infra/config.py`) / `default_precision` (`manabot/backends/mlx/arrays.py`) and docs (`docs/evaluation.md`, `manabot/backends/mlx.md`, `docs/training.md`) so the `>= 160` rule and its scope are unified and consistent without breaking stored checkpoints or frozen experiments.
2. **Assertion for 8-aligned head widths going forward**: enforce `head_width % 8 == 0` with an explicit assertion/validation where fresh models / training runs are configured (for example `SelfPlay` or new preset construction with `attention_on`), while preserving:
   - loading and evaluating stored legacy checkpoints (such as `w160l8` with 8×20 heads),
   - existing frozen experiment definitions and stored R2 tournament identities, and
   - tiny CPU test models (`hidden_dim` 4/8/16) in `tests/` (or explicitly distinguishing legacy/tiny test shapes cleanly without weakening the guard for real runs).
3. Keep MLX attention eager here (whole-forward compilation remains in `MTG-516`) and keep `tests/public_api.json` patch-clean.
