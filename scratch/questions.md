# Questions (MTG-692)

Reversible choices taken in headless realign (2026-12-03), following the concept review's recommendations; surfaced for ship-review:

1. Dropped the 32,768 B ancestor-chain budget; guides move verbatim (review Q1 → 1a). Alternative: keep the cap and rewrite engine/card rules ~40–50% smaller.
2. Dropped the `commit` column the brief listed for the ledger (Q2 → 2a); reports carry commits.
3. Delete `experiments/README.md#index` once converted to the ledger (Q3 → 3a). Nothing links to the anchor.
4. Open: is there a session that starts inside a subdirectory (e.g. Codex in `managym/cards/`) often enough to budget for? Assumed no.
5. Root-start QA verified Codex and Claude Code routing. Antigravity discovery remains unchecked because its CLI was unavailable.
6. Kept documentation verification independent of a native build. The diff verifier skips the build when its selected tests are limited to the four infrastructure files checked in Pass 1.
7. Seeded the ledger from scored and measured work, including bounded observations from the old index. Used the report's result date when available and the source history to date undated entries. The G4 epoch screen uses the four-slot Colab G4 regime from PR #692.
8. Exact quota is `kept` because the switch shipped and its learning comparison against complete games is open. CI checks the shape of PR and pinned references and checks that live report files exist in the checkout.
9. Used the earlier TLA cohort and the FDN comparison as dated cost baselines. New trials use a quote for their own workload and packing.
10. Concept review 2 (2026-12-03), recommended answers taken: 1a restore the engine guide verbatim and raise the scoped limit to 23,000 B (alternatives: keep 18,000 B and hand-restore qualifiers; keep as built); 2a drop ~12 measurement/milestone ledger rows (alternative: a `measured` verdict); 3a leave the two July `deferred` rows.
11. Pass 4 removed 14 rows, including the standalone full-clone baseline and Teacher-1 plumbing smoke. The compact-undo and learned-prior rows still carry the actual comparisons. Moved Etude execution to `training` and Etude evaluation workers to `perf`. The TLA cost baseline now cites the cohort report directly.
12. The TLA Colab width row had used the 5.4-point comparison against the heuristic as the head-to-head margin. Replaced it with the report's direct equal-update and equal-time scores.
13. Concept review 3 (2026-12-03, after pass 4): took 1a (accept Claude Code loading a followed guide twice; no harness-specific root line; alternative 1b names Claude Code's on-read loading) and 2a (two promoted effect cells lead with what the adoption bought, plus the docs clause; alternative 2b leaves the reports to explain).
14. Kept the ledger query and schema together in `docs/experiments.md`. The experiment README keeps its ledger heading and links authors to that example.
15. Local `main` includes seven unrelated ML research workflow changes absent from GitHub's `main`. Restored those paths to the GitHub base on this branch so the PR only carries MTG-692. Kept branch history and local `main` intact.
- Slice 8 measures a cold fork before the final priority pass, including exile and search acceptance. The separate land-pick totals follow the earlier profile’s measurement boundary.
- Compress keeps Last Light’s library-first choice order and the existing card program serialization. The installed pre-pass catalog supplies the comparison for the rebuilt extension.
