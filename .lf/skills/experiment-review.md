---
requires: an updated experiment report and its run results
produces: a recorded conclusion, or the specific missing portion to run
action_style: conversational
---
Read `experiments/AGENTS.md` first. Walk through `experiments/reports/<name>.md` with a person as a reader.

1. Check that plain-words answers precede tables, claims match numbers, exploratory runs are never cited as findings, and findings answer their pre-committed question against the incumbent.
2. Record the person's decision in their own words. Update [experiments/ledger.tsv](../../experiments/ledger.tsv) with final verdict, regime, and report path; wire verified wins into defaults/templates (mark unpromoted wins `deferred`); and update research docs in the same delivery if direction changes. Stop if a needed judgment is unavailable.

**Advance** when the question is answered and the report is ready; **Iterate** only for a specific missing or fixable piece of the same question within the approved budget.
