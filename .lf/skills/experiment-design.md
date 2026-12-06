---
requires: a question and the current integrated source
produces: the experiment module (`experiments/<name>.py`) and the opening of its report
action_style: exploratory
---
Read `experiments/AGENTS.md` and check [experiments/ledger.tsv](../../experiments/ledger.tsv) first. Design the smallest experiment that answers the question against the current default incumbent. Vary the choice within the proven method. Give a different algorithm its own arm and prediction a result that could refute it.

1. Classify as **exploratory** or **finding** (when unsure, exploratory).
   - **Exploratory:** write `experiments/<name>.py` and a one-line purpose at the top of `experiments/reports/<name>.md`.
   - **Finding:** commit the opening paragraph of `experiments/reports/<name>.md` before scoring — question, control, matching clock (decisions/hours/dollars), independent seeds, paired deals, strongest confound, cost cap, decision criteria, and prediction. Pre-define rare tactical positions when testing signal there; use game outcomes for win-rate claims.
2. Implement `training_jobs()`, `eval_jobs(state)`, and `report()` in `experiments/<name>.py` using `manabot.recipes.builders`. For joint multi-set training, sample each seat's set equally (50/50) by default and plot each set's holdout separately.
3. Land any reusable `manabot/` software prerequisite as an ordinary PR first. If existing evidence already justifies promotion, update the standing recipe now ([promotion guide](../../docs/experiments.md#promotion-top-up-and-pruning)).

Use standing `tla-v3` presets ([preset guide](../../docs/experiments.md#presets)). For a late-stage screen, warm-Adam fork both arms from the same mature champion policy using `SelfPlay.pretrained`. The fork clock restarts at zero. Preserve parent LR and `tau` via `base.learning.rates(fork_update + 1)` ([policy reuse](../../docs/training.md#reuse-a-published-policy)).

Ask about a judgment that changes what the result means; otherwise choose and record it as an assumption.
