---
requires: completed runs and their results
produces: updated `experiments/reports/<name>.md` and `experiments/ledger.tsv`
action_style: procedural
---
Read `experiments/AGENTS.md` first. Write `experiments/reports/<name>.md` for a human reader, update [experiments/ledger.tsv](../../experiments/ledger.tsv), and wire verified wins into the code default, recipe, or launch template. Start no new run here.

1. **Section order:** question, method, results, what they support, recommendation, caveats, closing provenance appendix (run ledgers, admission checks, hashes, receipts — never in the opening).
2. **Exploratory:** label "Exploratory"; state what was learned, the numbers, and the next step.
3. **Finding:** decide from the numbers against the incumbent (not a fixed threshold). Report whole-deal paired differences with uncertainty, independent training seeds as the replication unit, missing games kept in the denominator as missing, strongest confound, and refutations. Separate skill from deck strength, rules changes, exposure, and search compute.
4. **Lead with plain words.** Answer each question before tables (effect in points + interval, plain labels, cost in plain units beside strength) and read the rendered report.
5. **Update [ledger.tsv](../../experiments/ledger.tsv) and publish data.** Keep one row per tested lever (naming the tested regime for rejected/inconclusive rows, `deferred` for unpromoted wins, replacing `PR #n` with the report path) and publish raw data to the artifact store.
