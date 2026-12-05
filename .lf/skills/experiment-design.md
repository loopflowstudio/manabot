---
requires: a question and the current integrated source
produces: the experiment module (`experiments/<name>.py`) and the opening of its report
action_style: exploratory
---
Read `experiments/AGENTS.md` before starting.

Design the smallest experiment that answers the question.

Search the [experiment ledger](../../experiments/ledger.tsv) for the lever and
read its report before proposing a comparison. Match the regime to the new
question and use the current default as the incumbent. Experiments produce
knowledge for later work in the report and ledger, and move the standing
recipe forward by integrating verified wins into its defaults.

Start with the method prior runs support. When studying one choice, such as
where to filter moves, vary it within that method. If a different search
algorithm might help, compare it in its own arm. State what would teach us the
candidate failed or where its trade-offs sit, without locking in a pre-set
promotion threshold.

1. Classify the run as a **finding** or **exploratory**. A finding will be
   cited as a claim about a method or playing strength. When unsure, treat
   the run as exploratory. A finding that grows out of it gets its own run.
2. **Exploratory:** write `experiments/<name>.py` and one line at the top of
   `experiments/reports/<name>.md` saying what the run is for. No prediction
   needed.
3. **Finding:** open `experiments/reports/<name>.md` with one paragraph—the
   question, what is measured against what, the strongest confound and a cost
   cap—and commit it before any scored run. Name the control, the matching
   clock (learner decisions, hours or dollars), independent training seeds
   and paired evaluation deals. State the open decision and any expectation
   separately, and leave the verdict until after scoring. Never write a frozen
   switch rule, pre-set promotion bar (such as `>= 55%` or Bonferroni-widened
   cutoffs), or automated decision logic in code—scripts report measurements
   (point estimates, intervals, per-seed splits, speed, memory, guards), not
   verdicts. Often the control is no more established than the trial, so do
   not build incumbent-favoring gates into the design.
   If a signal matters at rare tactical decisions, define those positions
   before scoring and report performance there alongside the overall metric.
   Use game outcomes for claims about win rate.
4. Keep the experiment to its Python module at a commit: `training_jobs()`,
   `eval_jobs(state)` and `report()`, using recipes from
   `manabot.recipes.builders` launched through Etude. For joint training,
   sample each seat's set with equal probability by default (50/50 for two
   sets), then draw a deck from that set. State any other weighting in the
   design. Give each set's holdout its own evaluation plot. Existing checkpoints
   need no placeholder training. Write no protocol doc, serialized regime,
   digest check or test suite for one experiment's schedule; reusable
   machinery belongs in `manabot/` or Etude, tested once there.
5. If the experiment needs software beyond its module, land that as an
   ordinary PR from this checkout first.

Standing `tla-v3` trials use a 4,000-update schedule with one epoch and
256-row minibatches. Use `MEDIUM` (800 updates) for screens and `LARGE`
(4,000 updates) for champion training. Against frozen `tla-v2`, the last
shared updates are 400 and 2,000 respectively. [Presets and endpoint selection](../../docs/experiments.md#presets)

For a short late-stage screen, warm-Adam fork both arms from the same mature
champion milestone (`out/policies/NNNNNNNN-learner.safetensors`) with
`SelfPlay.pretrained`. The fork clock restarts at zero. Hold the parent's LR
and `tau` with `base.learning.rates(fork_update + 1)` to test at its rates.
[Reuse a published policy](../../docs/training.md#reuse-a-published-policy)

When existing evidence has already led to a decision to promote, update the
standing recipe now and cite the previous recipe's commit. Treat outstanding
comparisons as follow-up measurements. [Recipe promotion](../../docs/experiments.md#promotion-top-up-and-pruning)

Ask about a judgment that changes what the result would mean; otherwise
choose and record the choice in the report as an assumption.
