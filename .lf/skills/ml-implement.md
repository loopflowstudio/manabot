---
extends: implement
---
## ML research implementation

- **Follow the exact ML spec in `scratch/plan.md`.** Do not silently carry over
  prototype stubs (linear critic heads, default `gain=1.0` policy heads,
  single-linear column maps) or unrelated defaults (such as `identity_dropout`
  from a supervised probe) into self-play recipes.
- **Verify on-policy and structural invariants locally before any GPU launch.**
  Add or run focused tests confirming:
  1. Identical log-probs and values between collection and learner forward
     passes in `.train()` on the same inputs (no unrecorded dropout noise).
  2. Exact permutation, stacking (`stacked == unstacked`), blanked-span, and
     viewer-safety invariants where touched.
  3. `uv run python scripts/public_api.py check` and
     `tests/test_package_boundaries.py`.
- **Do not launch paid rentals with unresolved `ml-review` parity findings.**
  Run a narrow CPU smoke first to verify end-to-end collection, learning,
  checkpoint save/reopen, and replay before spending GPU budget.
- Commit the opening question, comparisons, strongest confound, and cap before
  scoring (expectations are optional). Never write a frozen switch rule,
  pre-set promotion threshold, or automated verdict gate in the report or
  experiment script—scripts report measurements, and decisions are made after
  reading all evidence together. Record profiler timings, replayed game counts
  and checkpoint digests. Confirm rental deletion. While billing settles,
  proceed if settled spend, the maximum outstanding charges and the next launch
  cap together fit the approved budgets. Record the launcher's final cost once
  it settles.
