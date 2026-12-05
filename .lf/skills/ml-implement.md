---
extends: implement
---
## ML research

- **Match the spec in `.lf/scratch/plan.md`.** Don't carry over prototype stubs (linear critic heads, default `gain=1.0` policy heads, single-linear column maps) or unrelated defaults (`identity_dropout` from a supervised probe) into self-play recipes.
- **Prove local invariants before any GPU launch.** Run focused tests checking:
  1. Identical log-probs and values between collection and learner forward passes in `.train()` on the same inputs (no unrecorded dropout noise).
  2. Permutation, stacking (`stacked == unstacked`), blanked-span, and viewer-safety invariants where touched.
  3. `uv run python scripts/public_api.py check` and `tests/test_package_boundaries.py`.
- **Smoke on CPU before spending GPU budget.** Never launch paid rentals with unresolved `ml-review` parity findings. Run a narrow CPU smoke (collection, learning, checkpoint save/reopen, replay) first.
- **Track spend and receipts.** Commit the opening question, prediction, and cap before scoring; record profiler timings, replayed game counts, and checkpoint digests; confirm rental deletion. While billing settles, proceed only if settled spend, max outstanding charges, and the next launch cap together fit the approved budgets, then record the final settled launcher cost.
