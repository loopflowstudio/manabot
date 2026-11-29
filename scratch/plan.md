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

Concept review at `6432bb9cf2` (2026-11-28): no concept mismatches remain;
all three earlier findings resolved in `9a0ff4262`; origin/main has not moved
in this area and the public API matches `tests/public_api.json`.

## Deferred findings

- Cloned trophy jobs (`tla_trophies_colab.py`, `tla_trophies_floor.py`) build bare `trophies.Deal(...)` with no check tying loader precision to `Deal.precision`. Separate Task: bind declared agents and deal precision together; frozen experiments keep their definitions.
- `tla_trophies.benchmark_name("float32", "")` yields `tla-trophies-held-out-32-` instead of rejecting an empty heuristic version (runtime `require_heuristic_version` still rejects it). One-line guard if the file is touched again.
- Evaluate training stability before changing the unconfigured MLX training width rule.
