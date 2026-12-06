---
requires: completed runs and their results
produces: updated `experiments/reports/<name>.md` and `experiments/ledger.tsv`
action_style: procedural
---
Read `experiments/AGENTS.md` first. Turn completed runs into a reader-first `experiments/reports/<name>.md`, update [experiments/ledger.tsv](../../experiments/ledger.tsv), and promote verified wins into defaults. Start no new run.

1. **Answer in plain words first.** Order: question, method, results, what they support, recommendation, caveats, provenance appendix (ledgers, hashes, receipts — never in the opening). Lead each section with plain numbers (effect, interval, cost) before tables, and read the rendered report.
2. **Be honest and bring a best guess.** Label exploratory runs "Exploratory" (learned, numbers, next step). For findings, report whole-deal paired effects with uncertainty, independent seeds, missing games in the denominator, strongest confound, and refutations, separating skill from deck, rules, exposure, and search. Recommend the best guess from full context (score, memory/speed, ceiling, theory) — do not default to an equally tentative control just because a high bar was missed.
3. **Close the loop.** Update one [ledger.tsv](../../experiments/ledger.tsv) row per tested lever (tested regime for rejected/inconclusive rows, `deferred` for unpromoted wins, report path instead of `PR #n`) and publish raw data to the artifact store.
