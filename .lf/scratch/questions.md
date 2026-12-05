# MTG-731 decisions and assumptions

Choices made during headless kickoff (marked for review in `.lf/scratch/plan.md`):

1. **Keep `AdmittedRows.boundaries` as a plain instance attribute** (matching `self.agent` and `self.batch`) rather than a public `@property`/method on `AdmittedRollout`, so `tests/public_api.json` stays unchanged on the `0.3.x` patch line.
2. **Remove `bootstrap_indexes=` from internal `transition_gae` / `categorical_lambda_returns` and `segment_ends=` from `terminal_distances` / `selection_diagnostics`**, accepting `ends: ArrayLike | TrajectoryBoundaries` (and `Tensor | TrajectoryBoundaries` in `manabot.backends.torch.rl`). Simple rectangular callers (`minimal.py`, docs, unit tests) keep their existing signatures; all cut-aware callers pass `TrajectoryBoundaries`.
3. **Use `(1 - trace_lambda) * prediction + trace_lambda * prediction` uniformly on every cut in `categorical_lambda_returns`** so rectangular batches stay bit-identical to the row-by-row recursion (a 1-ULP `2.98e-8` float32 difference for `trace_lambda = 0.8`) and rectangular vs packed representations produce bit-identical targets without branching.
4. **Skip `bootstrap_predictions` when `not admitted.boundaries.cuts.any()`, without compacting rectangular `next_obs` when cuts exist**: eliminates the unused critic pass on complete-game batches while keeping one `next_obs` coordinate space and preserving `tests/training/test_memory_execution_rows.py`'s chunked `bootstrap_rows=2` coverage.
5. **Torch is the sole training backend** (MTG-733 merged at `8dff6fcdab`); MLX stays inference-only and untouched.
