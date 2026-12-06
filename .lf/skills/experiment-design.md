---
requires: a question and the current integrated source
produces: the experiment module (`experiments/<name>.py`) and the opening of its report
action_style: exploratory
---
Read `experiments/AGENTS.md` and check [experiments/ledger.tsv](../../experiments/ledger.tsv) first. Design the smallest experiment that honestly answers the question against the current default incumbent.

1. **Match rigor to the claim.** Default to **exploratory** (`experiments/<name>.py` + one-line purpose at the top of `experiments/reports/<name>.md`). For a **finding**, commit the opening paragraph before scoring: question, control, matching clock (decisions/hours/dollars), independent seeds, paired deals, strongest confound, and cost cap (write expectations separately and keep the script focused on reporting measurements — the call happens after reading the full evidence together, see [from a result to a decision](../../docs/experiments.md#from-a-result-to-a-decision); pre-define rare tactical positions when testing signal there and use game outcomes for win-rate claims).
2. **Build on `manabot.recipes.builders`.** Implement `training_jobs()`, `eval_jobs(state)`, and `report()` in `experiments/<name>.py`. For joint multi-set training, sample each seat 50/50 by default and plot each set's holdout separately.
3. **Promote what's already proved; keep software separate.** Land reusable `manabot/` prerequisites as an ordinary PR first; if existing results already justify promotion, update the standing recipe now ([promotion guide](../../docs/experiments.md#promotion-top-up-and-pruning)). Ask when a judgment changes what the result means; otherwise choose and record it as an assumption.
