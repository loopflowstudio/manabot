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

- Pass 8 (`e041c79e9`): accepted `ExperimentState` and optional seeds, counted
  all candidate job lines for seating, included fresh and failed LARGE runs,
  and bounded the heuristic grid. Etude scheduled every deal in all 24 LARGE
  tournament declarations for 40902 with 40901 still at u400. A report built
  from the resumed run's records with no notes. Fresh LARGE scheduled from
  u0 and a failed run kept its u1400 overlap endpoint. MEDIUM heuristic
  stopped at u400. Both Etude checks and the public API check passed. The
  acceptance suite had 117 passes and one MLX skip. MEDIUM totals with
  training caps were USD 23.55 at control speed and USD 24.20 at 1.5×. No GPU
  jobs launched.

- Pass 9 (`b8262db55`): bounded all families by the preset, selected whole
  learner lines and counted deals by Etude job and role. The MEDIUM fixture
  kept its jobs at 1.5× before resume, while running at `u450`, and after
  `u2000`, with zero unplayed coverage. Fresh LARGE under the shared launch
  name scheduled 96 heuristic matches, and `etude continue` retained
  `u100..u400`. Both Etude checks and the public API check passed. Acceptance
  had 123 passes and one MLX skip. No GPU jobs launched.

## Pass 10 (next): one job, one preset — drop in-place continuation

Concept review 10 (`scratch/concept-review.html`, fifth consecutive
continuation leak): with a real Etude 0.5.1 resumed writer opened before
`u450`, `state_of(read_all(...))` flips the `u400`-finished MEDIUM run back to
`running`, so `len(within) < len(saved)` and `all(run.ended)` are both false
and both `u250` equal-time endpoint jobs vanish (LARGE schedules 0 jobs) until
`u450` saves, or for good if the attempt is cancelled. Patches passed over:
treating `max(updates) >= preset.updates` as ended (breaks
`test_terminal_time_pairs_extend_the_running_tournaments`) and reading live
`--until` targets (couples checkpoint selection to controller state). Taking
the preselected 1b fallback (review 9's rule: "chosen if continuation breaks
a fourth time"):

- `manabot/recipes/tla_trophy.py`: remove `budget=` from `training_job()`;
  caps come from `preset`. Keep `seeds=`.
- `manabot/eval/tla_control.py`: remove `large_line()`, the `seeds=` filter,
  the `within` horizon slicing and now-unused imports; `ended =
  all(run.ended for run in runs)`. Keep `by_line` grouping (`etude continue`
  within a preset) and the `(line.job, line.role)` scope check / `games`.
- `docs/experiments.md:452-473`: replace with "run `LARGE` fresh in its own
  experiment file (`PRESET = LARGE`) or job name, ~USD 1 more, like RC
  verification". Check `manabot/recipes/tla_trophy.md` and
  `experiments/README.md` for continuation mentions.
- Tests: drop continuation fixtures (`test_tla_trophy_recipe.py:75`,
  `test_tla_control.py` `seeds=` at ~378/454, `large_line` test at ~409);
  cover fresh LARGE (running, failed overlap endpoint, finished),
  `etude continue` within one preset, `ValueError` on mixed `(job, role)`.

Teaches: whether the evaluator is stable with no continuation state. Then run
the acceptance check; if green with no new finding, advance to ship-review.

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
- Reviews 7–10: in-place MEDIUM → LARGE continuation was tried for four
  passes and dropped in pass 10 (fresh LARGE, ~USD 1 more). Kept from those
  passes: `ExperimentState` input, learner-line grouping, `(job, role)` games.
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
