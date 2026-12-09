---
requires: a question and the current integrated source
produces: the experiment module (`experiments/<name>.py`) and the opening of its report
action_style: exploratory
---
Read `experiments/AGENTS.md` and check [experiments/ledger.tsv](../../experiments/ledger.tsv) (plus `etude reports --revisit ...`) first. Design the smallest experiment that honestly answers the question against the current default incumbent.

1. **Match rigor to the claim.** Default to **exploratory** (`experiments/<name>.py` + one-line purpose at the top of `experiments/reports/<name>.md`). For a **finding**, record the question, control, matching clock (decisions/hours/dollars), independent seeds, paired deals, strongest confound, and cost cap in git before scoring—without turning the finished report's opening into pre-registration boilerplate ("Frozen u400 prediction"). Make the recommendation from the full evidence without a pre-set switch bar. Predefine rare tactical positions when testing for signal there, and avoid synthetic probes disconnected from real training. Use paired game outcomes for win-rate claims and the [Real-Game Value Lens](../../docs/evaluation.md#real-game-value-lens) (split-half GapMSE on contested held-out roots) for critic accuracy.
2. **Build on `manabot.recipes.builders`.** Implement `training_jobs()`, `eval_jobs(state)`, and `report()` in `experiments/<name>.py`. For joint multi-set training, sample each seat 50/50 by default and plot each set's holdout separately.
3. **Promote what's already proved; keep software separate.** Land reusable `manabot/` prerequisites as an ordinary PR first; if existing results already justify promotion, update the standing recipe now ([promotion guide](../../docs/experiments.md#promotion-top-up-and-pruning)). Ask when a judgment changes what the result means; otherwise choose and record it as an assumption.
