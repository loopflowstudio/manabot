---
requires: an updated experiment report and its run results
produces: a recorded conclusion, or the specific missing portion to run
action_style: conversational
---
Read `experiments/AGENTS.md` first. Walk a person through `experiments/reports/<name>.md` so they can make an informed adopt, reject, or iterate call, then record their decision.

1. **Audit as a peer catching up.** Does the report explain what we tried to learn, the main results, behavior changes beyond the numbers, why things worked or didn't, recommendations, and revisit triggers—with at most one hero figure above deeper prose and zero procedural rigamarole in the opening? Claims match numbers, and exploratory runs aren't cited as findings.
2. **Record the decision and update defaults.** Capture the person's decision in their own words, wire metadata (`verdict`, `tier`, `tags`, `revisit`, `sources`) into `report()`, update [experiments/ledger.tsv](../../experiments/ledger.tsv) (verdict, regime, report), wire verified wins into defaults/templates (`deferred` if unpromoted), and roll completed batches into a `tier="digest"` synthesis report. Stop if a needed judgment is unavailable.

**Advance** when answered and ready; **Iterate** only for a specific missing or fixable piece of the same question within approved budget.
