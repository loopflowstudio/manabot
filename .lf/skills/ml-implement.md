---
extends: implement
---
## ML research

- **Build the real architecture, not prototype stubs.** Match the spec in `.lf/scratch/plan.md` — never leak linear critic stubs, default `gain=1.0` policy heads, single-linear column maps, or probe-only defaults (`identity_dropout`) into self-play recipes.
- **Prove local invariants before spending GPU money.** Run focused tests checking collection-vs-learner `.train()` parity on identical inputs (no unrecorded dropout noise), permutation / `stacked == unstacked` / blanked-span / viewer-safety invariants where touched, `uv run python scripts/public_api.py check`, and `tests/test_package_boundaries.py`. Never launch paid rentals with unresolved `ml-review` parity findings; run a narrow CPU smoke (collect, learn, save/reopen, replay) first.
- **Keep budgets and receipts honest.** Commit question, comparisons, strongest confound, and cap before scoring (expectations are optional), and leave the recommendation until after reading the full results together ([from a result to a decision](../../docs/experiments.md#from-a-result-to-a-decision)). Record profiler timings, replayed game counts, checkpoint digests, and settled launcher cost; confirm rental deletion and verify settled + outstanding + next cap fit approved budgets.
