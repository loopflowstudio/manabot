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

## Pass 6 — review 6 fixes (next)

Review 6 (`scratch/concept-review.html`, on `10a2906e2`) found three
in-scope mismatches, all irreversible once MTG-509 evaluates. Taken headless
as the review's recommendations (1a, 2a, 3a); confirm at ship-review.

1. **Promotion must not change `Environment.files`.** `RECIPE_VERSION` and
   the presets live in `manabot/recipes/tla_trophy_spec.py`, which
   `tla_control.py:224` hashes via `digest_files`; every promotion PR changes
   environment identity for all trials. Move the immutable pool/deck helpers
   (`ROOT`, `POOLS`, `corpus_input`, `corpus_path`, `playable`, `deck`) to
   `manabot/recipes/tla_trophy_pools.py` and hash only that; move
   `RECIPE_VERSION` + `Preset`/`SMALL`/`MEDIUM`/`LARGE` into
   `tla_trophy_cohort.py`; delete `tla_trophy_spec.py`; convert importers
   (`tla_trophy.py`, `tla_control.py`, `experiments/tla_trophies.py`,
   template, tests, package-boundary test, docs). Test: environment digest
   unchanged when the cohort module changes.
2. **Emit `equal-time` before `equal-updates`** in `control_evaluations()`
   (`tla_control.py:312`). At 1.0× Etude's `advance.py` dedupes all matches
   into the first-declared job, so equal-time (the objective) never writes
   `tournament.json`. Test the declaration order.
3. **Stop equal-time past the control end.** In `time_comparisons()`
   (`tla_control.py:147`), break once `seconds > control_end` and the previous
   eligible checkpoint is at least as close to `control_end`. Removes 32-deal
   post-endpoint tails (MEDIUM 0.95×, LARGE 0.40×–0.95×, up to +16.8%). Test
   with a 0.95× lineage: no point after its endpoint; prefix-monotone.
4. **Preset in tags.** `family_tag(version, preset, name, family)` →
   `{version}-{preset}-{name}-{family}` so an in-place MEDIUM→LARGE
   continuation (`--until updates=2000`) never collides with MEDIUM seatings.
   Rewrite `docs/experiments.md` ~line 450 ("Use separate experiment files…")
   to the real contract: a continuation stays in its experiment/job, with
   preset-scoped tags and one-preset `control_report`; RC verification trains
   fresh.

Teaches: whether the split keeps the template at one short file and the
acceptance check green; update offline report fixtures for renamed tags.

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
