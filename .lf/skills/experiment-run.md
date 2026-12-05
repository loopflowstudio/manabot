---
requires: an experiment module at a committed revision
produces: completed Etude runs recorded in `experiments/reports/<name>.md` by commit, run ID and cost
action_style: procedural
---
Read `experiments/AGENTS.md` first. Run the experiment from a committed revision and keep the report current with commits, run IDs, and costs.

1. Launch from a committed revision and record commit, Etude run ID, and launcher cost in `experiments/reports/<name>.md`. Stay within `--max-usd` (`<=USD25` or pre-approved cap); stop before exceeding authority.
2. Inspect existing runs and resume unfinished work. Run `etude eval` once checkpoints are stored — declaring `eval_jobs` alone queues no evaluation. Confirm checkpoint and deal coverage before reporting.
3. For operational fixes keeping the same question (capacity, crash, device, retry), relaunch and add one dated line in the report. If a finding's question or metric changes, add a new dated opening paragraph and reclassify earlier runs as exploratory.
4. Confirm rentals ended. Publish artifacts through `manabot.data` before committing manifests. Keep failed game seeds and `Command`s, link or file defect Tasks, and never use artificial load, fallback policies, or cherry-picked reruns.
