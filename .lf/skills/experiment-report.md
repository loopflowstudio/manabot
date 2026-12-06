---
requires: completed runs and their results
produces: updated `experiments/reports/<name>.md` and `experiments/ledger.tsv`
action_style: procedural
---
Read `experiments/AGENTS.md` before starting. Write `experiments/reports/<name>.md` as a reader-first report and update [experiments/ledger.tsv](../../experiments/ledger.tsv). Integrate verified wins into the applicable code default, recipe, or launch template.

1. Section order: question, method, results, what they support, recommendation, caveats, closing provenance appendix (run ledgers, admission checks, hashes, receipts — never in the opening).
2. **Exploratory:** label "Exploratory"; state what was learned, numbers, and next step.
3. **Finding:** decide from the numbers against the incumbent (not a fixed threshold). Report whole-deal paired differences with uncertainty, independent training seeds as replication unit, missing games kept in the denominator as missing, strongest confound, and refutations. Separate skill from deck strength, rules changes, exposure, and search compute.
4. Answer each question in plain words before tables (effect in points + interval, plain labels, cost in plain units beside strength). Read the rendered report.
5. Update one [ledger.tsv](../../experiments/ledger.tsv) row per tested lever (naming tested regime for rejected/inconclusive, `deferred` for unpromoted wins, replacing `PR #n` with report path). Publish raw data to the artifact store; start no new run here.
