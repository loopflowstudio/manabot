MTG-711 — the plan, review targets and deferred findings live in [`scratch/plan.md`](../../scratch/plan.md).
The concept review for this Task is `.lf/scratch/concept-review.page.html` (commit `f800a750e0`).

Slice 12 (`ac7d593615`) preserves all six FIN payment witnesses and cuts full-recipe instructions 14–22%. See the size-by-size results in `scratch/plan.md` for performance review.

Slice 13 (`5f2e7f6d0d`) ends the optimistic source scan early. The size-16 Blitzball recipe retired 7.5% fewer instructions with exact witness and trace parity. The next step is performance review against `ac7d593615`.
