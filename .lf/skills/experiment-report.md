---
requires: completed runs and their results
produces: updated `experiments/reports/<name>.md` and `experiments/ledger.tsv`
action_style: procedural
---
Read `experiments/AGENTS.md` first. Turn completed runs into a reader-first `experiments/reports/<name>.md`, wire it into `report()` via `markdown_file(...)`, update [experiments/ledger.tsv](../../experiments/ledger.tsv), and promote verified wins into defaults. Start no new run.

1. **Write for a peer catching up, not a process audit.** Roughly answer: what the experiment tried to learn, the main results, how gameplay or model behavior changed beyond the numbers, why things worked or failed, what to change going forward, and what would make us revisit. Put up to one hero figure (`Report.lead`) with a plain caption at the top before deeper prose. Keep commit hashes, run IDs, and pre-registration receipts out of the opening (in an appendix or collapsed `Snippet`), and read the rendered report.
2. **Be honest and bring a best guess.** Label exploratory runs "Exploratory" (learned, numbers, next step). For findings, report whole-deal paired effects with uncertainty, independent seeds, missing games in the denominator, strongest confound, and refutations, separating skill from deck, rules, exposure, and search. Recommend the best guess from full context (score, memory/speed, ceiling, theory) — do not default to an equally tentative control just because a high bar was missed.
3. **Close the loop and roll up batches.** Populate `title`, `summary`, `tier` (`experiment`, `digest`, or `milestone`), `verdict`, `tags`, `revisit`, and `sources` (on digests/milestones) in `report()`, update one [ledger.tsv](../../experiments/ledger.tsv) row per tested lever (tested regime for rejected/inconclusive rows, `deferred` for unpromoted wins, report path instead of `PR #n`), and update or add a `tier="digest"` report when a batch of related experiments settles an area.
