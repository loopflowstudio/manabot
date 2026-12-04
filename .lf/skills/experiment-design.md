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
   and paired evaluation deals. State the open decision and which results
   would favor each option, including what would justify the candidate's
   cost. Write your prediction separately and leave the verdict until scoring.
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

For standing `tla-v3` trials (`w384l8`, 1 epoch, `minibatch_rows=256`,
`IterationSchedule(steps=4000, reference_steps=10_000)`), `MEDIUM` runs 800
updates (`checkpoint_every=100`, 44 h / $6.00 / 8 attempts per seed) and `LARGE`
runs 4,000 updates (`checkpoint_every=200`, 140 h / $18.00 / 16 attempts).
Against frozen `tla-v2` controls (`u400` / `u2000`), equal-time endpoints are
released once a save beyond the controls' mean final active time cannot
improve the pairing, or the candidate line ends, and
equal-update endpoints score at the highest shared grid update (`u400` /
`u2000`), while heuristic top-ups and anchors score at `preset.updates`. When a
question does not require training from scratch, a shorter screen can warm-Adam
fork from a mature champion's `out/policies/NNNNNNNN-learner.safetensors`
milestone via `SelfPlay.pretrained` alongside a matched control arm from the
same milestone; a fork restarts its update count (and therefore its LR and
`tau` schedule) at zero, so hold the parent's rates with
`base.learning.rates(fork_update + 1)` when testing late-stage behavior
([presets](../../docs/experiments.md#presets) ·
[reuse a published policy](../../docs/training.md#reuse-a-published-policy)).

When existing evidence has already led to a decision to promote, update the
standing recipe now and cite the previous recipe's commit. Treat outstanding
comparisons as follow-up measurements. [Recipe promotion](../../docs/experiments.md#promotion-top-up-and-pruning)

Ask about a judgment that changes what the result would mean; otherwise
choose and record the choice in the report as an assumption.
