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
- **Record complete experiment evidence and clean up rentals.** Commit the
  opening question/prediction/cap before scoring, record profiler timings,
  replayed game counts, checkpoint digests, and launcher spend once, and confirm
  rental deletion when runs finish or stop.
