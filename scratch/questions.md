# Open questions (MTG-534)

- Irreversible once a trial evaluates (review 5, taken headless as 1a/2a):
  equal time in `CheckpointSlot()` tournaments per (control, pin), base 1–32 +
  endpoint 33–160, at the 2× checkpoint stride; candidate-anchored cohort
  pairing with one overlap endpoint. Confirm before MTG-509's first trial
  evaluates.
- Time ties choose the earlier checkpoint. A 128-deal endpoint job keeps
  the USD 1.30 cap used for 160 deals.
- Should routine 3-seed RC / LARGE evaluations get standing cap approval?
  The control-speed fixtures total USD 26.55 and USD 28.20 with training
  under the current Etude caps. Different paces can use more distinct pins.
- Review 6 (irreversible once a trial evaluates), taken headless: split
  `tla_trophy_pools.py` (hashed) from version/presets (in the cohort module)
  and emit equal-time first (passed over: distinct base seeds per family,
  doubling 1.0× games); stop equal-time past the control end (passed over:
  drop tails only when ended, not prefix-monotone); preset name in tags
  (passed over: drop the in-place continuation claim).
- Review 7 (reversible), taken headless as 1a/2a: extend MEDIUM → LARGE in
  place via `training_job(..., budget=LARGE)` and `--resume --seed`
  (passed over 1b: drop continuation, run LARGE fresh, ~USD 1 more); move
  heuristic tournaments onto `ControlRun`; size eval caps by total deals.
- Review 8 (reversible), taken headless as 1a: `control_evaluations(state,
  …, seeds=None)` with `games` from all job lines, honest LARGE membership
  (failed and fresh LARGE runs evaluated), heuristic bounded by preset
  (passed over 1c: drop continuation, run LARGE fresh).
- Review 9 (reversible), taken headless as 1a: `control_evaluations` groups
  learner lines once, slices every family at `<= preset.updates`, and counts
  games over Etude's `(job, role)` scope (passed over 1b: drop in-place
  MEDIUM → LARGE continuation; preferred if review 10 finds another leak).
- Review 10 (reversible), taken headless as 1a: drop in-place continuation
  (`budget=`, `large_line()`, `seeds=`, horizon slicing); a LARGE follow-up
  trains fresh in its own file or job (passed over 1b: patch the pre-`u450`
  gap via live `--until` or new running-endpoint semantics).
- Review 10 F1 (reversible, doc-only), taken headless as 1a: one experiment
  file per preset; `LARGE` follow-ups and rc verification in separate files
  (passed over 1b: multi-preset `control_report`).
- Compress used the runnable trial template as the single worked example.
  The guide links to it and keeps the commands, budgets and promotion rules.
