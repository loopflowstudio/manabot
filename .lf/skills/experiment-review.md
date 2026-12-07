---
requires: an updated experiment report and its run results
produces: a recorded conclusion, or the specific missing portion to run
action_style: conversational
---
Read `experiments/AGENTS.md` first. Walk a person through `experiments/reports/<name>.md` so they can make an informed adopt, reject, or iterate call, then record their decision.

1. **Audit as a reader.** Plain-words answers precede tables, claims match numbers, exploratory runs aren't cited as findings, and findings answer their pre-committed question against the incumbent.
2. **Record the decision and update defaults.** Capture the person's decision in their own words, update [experiments/ledger.tsv](../../experiments/ledger.tsv) (verdict, regime, report), wire verified wins into defaults/templates (`deferred` if unpromoted), and update research docs in the same PR if direction changes. Stop if a needed judgment is unavailable.

**Advance** when answered and ready; **Iterate** only for a specific missing or fixable piece of the same question within approved budget.
