MTG-711 — the plan, review targets and deferred findings live in [`scratch/plan.md`](../../scratch/plan.md).
The concept review for this Task is `.lf/scratch/concept-review.page.html` (commit `f800a750e0`).

Slice 16 (`2aaaee4031`) stops the whole-payment scan when both gross usable mana and net new mana cover the debt. Size-16 Blitzball retired 17% fewer instructions than slice 15. Both layouts preserved all 420 ordered transitions against the synced start. See `scratch/plan.md` for source visits and comparisons.

The diff verifier passed in 906.603 s. MTG-783 owns further payment search scaling. Compress handoff at `941ba3f14d` passed 226 Rust and 66 Python checks. The [reading order](tour.yaml) points to the payment search, its witnesses and the current receipts.
