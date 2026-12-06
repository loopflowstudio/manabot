---
requires: completed runs and their results
produces: updated `experiments/reports/<name>.md` and `experiments/ledger.tsv`
action_style: procedural
---
Read `experiments/AGENTS.md` first. Turn completed runs into a clear reader-first conclusion in `experiments/reports/<name>.md`, update [experiments/ledger.tsv](../../experiments/ledger.tsv), and wire verified wins into the code default, recipe, or template. Start no new run here.

1. **Answer in plain words first.** Follow: question, method, results, what they support, recommendation, caveats, closing provenance appendix (run ledgers, admission checks, hashes, receipts — never in the opening). Lead every section with plain-language answers (effect in points + interval, cost beside strength) before tables, and read the rendered report.
2. **Synthesize the full picture into a best-guess recommendation.** Label exploratory runs "Exploratory" (what was learned, numbers, next step). For findings, bring a concrete **best-guess recommendation** for human approval using measurements, uncertainty, practical trade-offs, intuition, and theory rather than leaning on a pre-set bar ([examples](../../docs/experiments.md#from-a-result-to-a-decision)); state your confidence and what would change the call. Report whole-deal paired differences with uncertainty, independent seeds as replication unit, missing games kept in the denominator, strongest confound, refutations, and skill separated from deck strength, rules changes, exposure, and search compute.
3. **Close the loop.** Update one [ledger.tsv](../../experiments/ledger.tsv) row per tested lever (tested regime for rejected/inconclusive rows, `deferred` for unpromoted wins, report path instead of `PR #n`) and publish raw data to the artifact store.
