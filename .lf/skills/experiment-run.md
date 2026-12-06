---
requires: an experiment module at a committed revision
produces: completed Etude runs recorded in `experiments/reports/<name>.md` by commit, run ID and cost
action_style: procedural
---
Read `experiments/AGENTS.md` first. Run the committed experiment cleanly within budget, collect complete evaluation coverage, and leave no orphan rentals or unrecorded runs.

1. **Stay reproducible and inside cap.** Launch from a committed revision, record commit, Etude run ID, and launcher cost in `experiments/reports/<name>.md`, and stop before exceeding `--max-usd` (`<=USD25` or pre-approved cap).
2. **Finish evaluation before reporting.** Check Etude for admitted runs after an interruption, monitor them, and launch only missing runs. Run `etude eval` once checkpoints are stored (`eval_jobs` alone queues no evaluation). Confirm checkpoint and deal coverage.
3. **Keep protocol changes honest.** Operational fixes keeping the same question (capacity, crash, device, retry) get one dated line in the report; changing a finding's question or metric starts a new dated opening paragraph and reclassifies earlier runs as exploratory.
4. **Leave clean state.** Confirm rentals ended, publish artifacts via `manabot.data` before committing manifests, keep failed seeds and `Command`s (link or file defect Tasks), and never use artificial load, fallback policies, or cherry-picked reruns.
