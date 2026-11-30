# MTG-534 — Standing TLA trophy recipe, control cohort, promotion ledger

## Outcome

A TLA trophy trial is one short file naming the standing recipe (`tla-v1`), a
preset (`small` / `medium` / `large`) and one change. It trains only the
candidate; `eval_jobs(state)` seats it against the frozen `tla-v1` controls in
R2 at equal updates and equal active time, plus anchors. Promotion rules and a
ledger are written once. No GPU spend. MTG-509 is the first consumer.

Docs are the current contract: `docs/experiments.md` ("The standing TLA
recipe"), `manabot/recipes/tla_trophy.md`, `docs/training.md`,
`experiments/README.md`. Pass 1–3 design: `808483148^:scratch/plan.md`.

## Acceptance check

```bash
uv run etude check experiments/tla_trial_template.py
uv run etude check manabot/recipes/tla_trophy.py
uv run python -m pytest tests/training/test_tla_trophy_recipe.py \
  tests/training/test_tla_trophy_cohort.py tests/eval/test_tla_control.py \
  tests/eval/test_experiment_files.py tests/test_package_boundaries.py -q
uv run python scripts/public_api.py check
```

## Done

- Passes 1–3 (`19ab8e0b3`, `e5c46c30e`, `808483148`): spec, presets, pools, 36
  pins, recipe, unplaced controls, template, ledger.
- Pass 4 (`088c87a0a`): training-free evaluator, symmetric mutual-nearest
  equal-time pairs, per-job caps. Acceptance passed (106 pass, 1 MLX skip).
- Realign 5: `docs/experiments.md` launch block uses `etude limit set` +
  `etude launch` (`--max-usd` is not a launch option; `etude eval` is local),
  and notes the pooled interval is read from records until Etude draws it.
- Pass 5 (`c273d15a1`): shared slot tournaments per control pin, one cohort endpoint per seed, and updated trial docs.

  Acceptance 109 pass, 1 MLX skip. Two-seed MEDIUM: 21 jobs, USD 22.90
  (1.0×) / 23.55 (1.5×) with training; 3-seed MEDIUM USD 25.90, LARGE USD
  27.55. No GPU jobs launched.

- Pass 6 (`adab250c3`): isolated the pool and deck source hash from cohort
  promotions, declared equal time first, bounded time comparisons at the
  nearest overlap checkpoint, and scoped tournament and report names by preset.
  Both Etude checks and the public API check passed. The acceptance suite had
  113 passes and one MLX skip. The 0.95× MEDIUM fixture stops at `u350` and
  retains its comparisons across running prefixes. No GPU jobs launched.

- Pass 7 (`20b093ff2`): enabled seeded MEDIUM continuation with LARGE caps and
  evaluation, scoped heuristic overlays to the selected runs, and sized eval
  caps by total deals. Both Etude checks and the public API check passed.
  Acceptance had 116 passes and one MLX skip. The two-seed MEDIUM fixtures
  total USD 23.55 at control speed and USD 24.20 at 1.5× with training caps.
  Continuation was checked offline.

## Pass 8 (next) — concept review 8, taken headless as 1a

Review 8 traced Etude's `Seating(CheckpointSlot(), …, seeds="every")`
resolution (`etude/eval/records.py:1107-1188`): it divides `games` across
*every* line of the job in `state.lines`, not the runs passed in.

- **F1 (defect):** `control_evaluations` computes `games = len({run.seed for
  run in runs})` after the LARGE filter (`manabot/eval/tla_control.py:219-271`).
  With 40901 at u400 and 40902 extended to u2000, `games = 1` over two lines;
  Etude gives 40902 zero games: 0 matches across all 24 LARGE jobs.
  `test_large_only_evaluates_the_extended_seed_on_its_heuristic_grid` never
  called `schedule(job, state)`.
- **F2 (defect):** the LARGE filter needs `not run.ended` below u2000, so a
  failed LARGE run at u450–u1999 gets 0 jobs (MEDIUM densifies a failed run's
  overlap endpoint); `updates > MEDIUM.updates` gives a fresh LARGE run
  (incl. `tla-v2-rc` verification) 0 jobs until u450.
- **F3 (defect):** `heuristic_checkpoints` (line ~313) has no
  `<= preset.updates` bound; an extended seed leaks u450–u2000 into
  `tla-v1-medium-*-heuristic`.

Fix (one pass):
1. `control_evaluations(state: ExperimentState, *, name, preset, version,
   seeds=None)`: select `state.runs` with `launch == name`; compute `games`
   from all of that job's lines before any filtering; trial files drop their
   own `runs = [...]` filter (template, `docs/experiments.md:323`, tests).
2. LARGE membership: a run whose last checkpoint is past `MEDIUM.updates`
   (running, ended or failed) or whose config was launched for LARGE
   (`updates >= LARGE.updates`) from u0; explicit `seeds=` overrides.
3. Bound the heuristic grid to `0 <= updates <= preset.updates`.
4. Tests: run real `schedule(job, state)` and `etude.page.build` on the
   2-seed MEDIUM → LARGE continuation fixture (nonzero matches for 40902,
   0 notes); failed LARGE at u1400 keeps its curve and overlap endpoint;
   fresh LARGE at u200 gets jobs; MEDIUM heuristic stops at u400 after
   extension. Re-run the acceptance check and the two-seed cost totals.

Teaches: whether continuation holds up once tested through Etude's scheduler.
If it needs a fourth fix, take 1c (below) instead.

## Choices for ship-review

- Helper in `manabot/eval/tla_control.py` (callback path fixed once a trial runs).
- `tla-v1` restates incumbent values; settings-equality test is the link.
- `large` one seed, caveated at equal time.
- Guard thresholds (saturation ceiling 0.151/0.111, 24 GiB RSS, 11 GiB VRAM) are new numbers.
- rc verification runs become the next cohort.
- Irreversible once a trial evaluates (review 5, taken headless): equal time
  in `CheckpointSlot()` tournaments per (control, pin) with the 2× stride
  (passed over: unstrided 1b at ~USD 27–28, or per-pair jobs needing cap
  approval every trial); candidate-anchored pairing (passed over: per-control
  mutual-nearest, which splits endpoints at 0.95× and 1.50×). Confirm before
  MTG-509's first evaluation.
- Reviews 7–8: support MEDIUM → LARGE continuation with a `budget` preset,
  and pass `ExperimentState` to `control_evaluations` (review 8 1a; passed
  over 1b: keep `runs` and move `games` up, which leaves a caller pre-filter
  trap; and 1c: drop continuation and the LARGE filter and run LARGE fresh
  for ~USD 1 more, the smaller system if continuation keeps breaking).
- Confirm review 6's four defaults in `scratch/questions.md` before
  MTG-509's first evaluation.
- Pooled interval: docs note now, Etude fix later (passed over: a manabot
  readout CLI duplicating Etude's scorer).
- Remove scratch/ in the final pre-land commit.

## Deferred findings

- **F-new (Etude):** `etude/controller/advance.py:256` writes no
  `tournament.json` for an `EvalJob` whose matches are all claimed by another
  tournament; write the lightweight record without a worker so the
  100%-overlapped `equal-updates` family persists in archived views.

- **F4 (Etude):** `etude/page.py` `_points` sets `Point.interval = None` when a
  seated point meets >1 opponent; pool paired plays across opponents instead.
  A loopflowstudio/etude Task; then drop the docs note.
- **F6 (Etude):** `etude/jobs.py:group_evaluations` sums per-job startup-safe
  caps; budget one startup allowance per grouped eval machine. Removes the
  remaining 3-seed RC / LARGE cap inflation.
- **`ModelConfig.world` names three things** (retired label, deck admission,
  card-program toggle). A 0.4.0 Task would replace it with a boolean, keeping
  read aliases.
- **No VRAM series in training panels.** A Task would log
  `coordinates/vram_peak_bytes` per update and plot it beside RSS; the ledger
  marks peak VRAM bench-checked until then.
