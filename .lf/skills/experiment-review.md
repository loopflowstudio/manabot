---
requires: an updated experiment report and its run results
produces: a recorded conclusion, or the specific missing portion to run
action_style: conversational
---
Read `experiments/AGENTS.md` before starting. Review `experiments/reports/<name>.md` with a person as a reader.

1. Verify plain-words answers precede tables, claims match numbers, exploratory results are not cited as findings, and findings answer their pre-committed question against the incumbent.
2. Record the person's decision in their own words. Update [experiments/ledger.tsv](../../experiments/ledger.tsv) with final verdict/regime/report, integrate verified wins into defaults/templates (mark unpromoted wins `deferred`), and update research docs in the same delivery if direction changes. Stop if a needed judgment is unavailable.

**Decision:**
- **Advance** when the question is answered and the report is ready.
- **Iterate** only for a specific missing/fixable piece of the same question within approved budget.
