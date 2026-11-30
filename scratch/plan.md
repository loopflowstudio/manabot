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

## Pass 7 (next) — concept review 7 fixes, all reversible

Review 7 (on `9350fabf3`) found pass 6 resolved review 6; three smaller
mismatches remain. One pass, then the acceptance check:

1. **MEDIUM → LARGE continuation is unrunnable** (taken headless: support it).
   `tla_trophy.training_job()` ties launch caps to `preset`, so a resumed MEDIUM
   run hits the 22 h / USD 3.00 / 4-attempt cumulative cap; `preset=LARGE`
   raises its own `ValueError` or Etude's run-identity conflict. The
   documented command (`docs/experiments.md:452-457`) also omits `--seed`
   (Etude requires one run for `--resume` on 2-seed MEDIUM), and passing all
   MEDIUM runs to `control_evaluations(..., preset=LARGE)` schedules a
   spurious 160-deal LARGE endpoint for an unextended `u400` seed.
   Fix: optional `budget: Preset | None = None` on `training_job()` (caps
   from `budget or preset`); in `control_evaluations` for LARGE, keep only
   runs that reached LARGE's end (or are still running past MEDIUM's end) and
   keep heuristic checkpoints on `preset.checkpoint_every`; docs give the
   exact command (`--resume --seed <s> --until updates=2000`, `budget=LARGE`).
   Test: a MEDIUM-config run at u400 is excluded from LARGE endpoints.
   *For review:* passed over dropping in-place continuation (run LARGE fresh,
   ~USD 1 extra for u0–u400), which would be smaller; recommended direction kept.
2. **`Cohort.heuristic_tournaments` keyed by experiment** breaks a single-file
   `tla-v2-rc` promotion (MEDIUM and LARGE share `experiment`; the dict in
   `tla_control.py:388-397` overwrites one). Move
   `heuristic_tournaments: tuple[str, ...] = ()` onto `ControlRun`, derive
   includes from `selected.controls(preset)`, delete the `Cohort` field and
   `from etude.report import Include` in `tla_trophy_cohort.py`.
3. **Inverted eval cap** (`tla_control.py:242`): `extended = len(seatings) >
   DEALS` ignores `len(held)`, giving the 576–864-deal `heuristic` job
   0.5 h / USD 0.65. Use total deals (`len(seatings) * len(held) > 4 * DEALS`
   or seatings > DEALS). Expected two-seed MEDIUM totals USD 23.55 / 24.20
   (<25); re-record in docs/experiments.md.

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
- Review 7: support MEDIUM → LARGE continuation with a `budget` preset
  (passed over: drop it and run LARGE fresh).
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
