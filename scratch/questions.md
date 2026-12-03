# Questions (MTG-692)

Reversible choices taken in headless realign (2026-12-03), following the concept review's recommendations; surfaced for ship-review:

1. Dropped the 32,768 B ancestor-chain budget; guides move verbatim (review Q1 → 1a). Alternative: keep the cap and rewrite engine/card rules ~40–50% smaller.
2. Dropped the `commit` column the brief listed for the ledger (Q2 → 2a); reports carry commits.
3. Delete `experiments/README.md#index` once converted to the ledger (Q3 → 3a). Nothing links to the anchor.
4. Open: is there a session that starts inside a subdirectory (e.g. Codex in `managym/cards/`) often enough to budget for? Assumed no.
5. Unverified: Codex/Antigravity discovery at the root was not run here; design relies on Codex reading root-down to cwd only (its docs).
6. Kept documentation verification independent of a native build. The diff verifier skips the build when its selected tests are limited to the four infrastructure files checked in Pass 1.
