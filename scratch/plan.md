# MTG-534 — Standing TLA trophy recipe, control cohort, promotion ledger

## Outcome

A TLA trophy trial is one short file: it names the standing recipe
(`tla-v1`), a preset (`small` / `medium` / `large`) and its single change.
It trains only the candidate. Its `eval_jobs(state)` seats the candidate
against the frozen `tla-v1` controls already in R2, at equal updates and at
equal active training time, plus the fixed anchors. Nobody copies settings from
`tla_trophies_colab.py` or re-runs a baseline. The rules for turning a passed
trial into `tla-v2` are written down once, and a ledger records each bump.

No GPU spend. MTG-509 is the first consumer (`tla-v1 -> tla-v2` candidate).

## Demo / acceptance check

```bash
uv run etude check experiments/tla_trial_template.py
uv run python -m pytest tests/training/test_tla_trophy_recipe.py \
  tests/eval/test_tla_control.py tests/eval/test_experiment_files.py -q
uv run python scripts/public_api.py check
```

`etude check` prints `ok` and two runs (`epochs-2@40901`, `epochs-2@40902`) at
the `medium` caps (22 h, USD 3.00 each) and no control run. The tests show:

- the `medium` and `large` presets build the same `SelfPlay` settings as the
  retained incumbents at HEAD (`tla_learning_utilization` `control`,
  `tla_trophies_colab` `w160l8`), so `tla-v1` is the incumbent and not a
  near copy;
- a candidate run with checkpoints at u100..u400 gets equal-update seatings
  against both pinned `control@40901` and `control@40902` checkpoints, equal-time
  seatings chosen from the pinned `training_seconds`, heuristic and anchor
  seatings, and every opponent is an outside `r2://` reference with digest and
  size;
- `small` schedules no control comparison.

## Findings that shape the design

- **The control pins are readable and complete.** `etude.train.read.read(
  storage_from_uri("r2://manabot/jobs"), experiment, run)` returns each
  checkpoint's `artifact.sha256`, `size_bytes`, `file` and `at` (with
  `updates` and `training_seconds`). Read on 2026-11-30 with R2 keys from
  Doppler `manabot/prd` and `--extra artifacts`; saved as
  `scratch/control-pins.json` (reader: `scratch/read_control_pins.py`).
  `control@40901`: 9 checkpoints, u400 at 37,783 s. `control@40902`: 9, u400 at
  35,883 s. `tla_trophies_colab_500k_v2/w160l8@40902`: 21, u2000 at 206,866 s.
  `w64@40902`: 21 (not in the cohort; kept in the JSON only).
  `etude checkpoints --source r2://...` is not the way: it scans every run in
  the bucket (over 10 minutes) and prints no digest.
- **An outside checkpoint needs its digest.** `CheckpointRef.artifact` is
  required; the working shape is `CheckpointPlayer(name=..., checkpoint=
  CheckpointRef(address=uri, artifact=ArtifactRef(uri, sha256, size_bytes)))`
  (`experiments/tla_frontier_snapshots.py:138`). `Aligned(clock, job)` only
  reaches jobs of the same experiment, so cross-experiment equal-update pairs
  are explicit seatings, as `tla_trophies_kickstart.py` does for `tau-x2`.
- **`manabot` never imports `experiments`.** Today the incumbent is assembled
  from `experiments/tla_trophies.py` (pools, base `SelfPlay`),
  `experiments/tla_frontier.py` (`model`, `learning`) and
  `experiments/mana_taps.py` (`OBSERVATION`). The standing recipe in
  `manabot/recipes/` therefore states those values itself.
- **Control checkpoint sizes differ between the two source commits**
  (27,688,490 bytes at `82c5d1d1b7cf` for the large run; 33,997,178 at
  `c7209b4711a0` for the medium controls) for the same `w160l8`. H2H is
  unaffected (a checkpoint loads by its own recorded contract). The cohort
  records each run's commit, and the settings-equality test above is what ties
  `tla-v1` to the incumbent at HEAD.
- **Guard metrics exist under these keys** (`manabot/training/panels.py`,
  `updates/health.py`): `rejected_steps`, `nonfinite_count`,
  `combat/attack/saturated`, `combat/block/saturated`,
  `coordinates/rss_bytes`. `behavior_log_ratio_abs_max` arrives with MTG-509
  and is named as pending. No VRAM series was found in the panels; the build
  looks once more and otherwise the VRAM guard is read from the L4 bench the
  way `tla_trophies_colab.md` did.
- `uv run etude check experiments/tla_learning_utilization.py` runs offline in
  about 2 s; the template is validated the same way.

## Design

### Source of truth

`manabot/recipes/tla_trophy.py` owns the recipe and its version.
`manabot/recipes/tla_trophy_cohort.py` owns the frozen controls and anchors per
version. Everything else (template, helper, docs, ledger) reads those two.

### `manabot/recipes/tla_trophy.py` — the standing recipe

- `RECIPE_VERSION = "tla-v1"`.
- The incumbent written out as plain values, with the report that justified
  each non-default beside it: observation (policy input v11, 512 facts,
  128 cards, 96 permanents, 64 actions with `first-legal`, 2 focus objects,
  32 events); `w160l8` model with `focus_film=True`, `stream_norm=True`,
  through `validate_training_model`; damped-policy learning with
  `tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, one epoch,
  and `IterationSchedule(steps=2000, reference_steps=10_000)`; `streams=256`,
  `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32, bucketed
  shapes, live tokens, raw checkpoints, closed decklists, both seats.
- The pool population: `POOLS`, `corpus_input`, `corpus_path`, `playable`,
  `deck` move here from `experiments/tla_trophies.py`, which imports them back
  under the same names (one owner for the corpus path; its five importers keep
  using `trophies.*`). The frozen `ENVIRONMENT_FILES` literals stay untouched.
- `Preset` (frozen record): `name`, `updates`, `checkpoint_every`, `seeds`,
  `max_hours`, `max_usd`, `max_attempts`.
  - `SMALL`: 10 updates, checkpoint every 10, seed 40902, 1 h, USD 0.50.
    Throughput and numerics only.
  - `MEDIUM`: 400 updates, every 50, seeds 40901 and 40902, 22 h, USD 3.00,
    4 attempts.
  - `LARGE`: 2,000 updates, every 100, seed 40902, 80 h, USD 10.00, 12 attempts.
  All three keep the 2,000-step schedule, so `small` and `medium` are prefixes
  of `large`'s rate trajectory and a medium winner resumes to u2000.
- `Config(SelfPlayRecipe-style record)`: `updates`, `checkpoint_every`,
  `device`, `streams`, `rows`, `threads`, `workers`. `settings(config) ->
  SelfPlay` (pure). `train(config)`. `report()`.
- `training_job(name, *, preset, train, config, smoke, revision) ->
  TrainingJob`: fills seeds, caps, thread variables, corpus input, setup and
  extras from the preset, so a trial states only its name and change.
  `preset_config(preset)` and `smoke_config()` give the two configs a trial
  copies with its one field changed.
- Not added to `PUBLIC_MODULES`; defines no `__all__`.

### `manabot/recipes/tla_trophy_cohort.py` — frozen controls

- `ControlCheckpoint(updates, training_seconds, sha256, size_bytes)`,
  `ControlRun(experiment, run, seed, commit, machine, checkpoints)` with
  `player(updates) -> CheckpointPlayer` and `uri`.
- `Cohort(version, medium: tuple[ControlRun, ...], large: tuple[ControlRun,
  ...], anchors: tuple[Anchor, ...])`; `COHORTS = {"tla-v1": ...}`;
  `cohort(version=RECIPE_VERSION)`; `controls(preset)` raises a plain
  `ValueError` for `small` ("small has no controls and supports no learning
  claim").
- `tla-v1` seeds: medium = `tla_learning_utilization/control@40901`,
  `control@40902` (commit `c7209b4711a0`); large =
  `tla_trophies_colab_500k_v2/w160l8@40902` (commit `82c5d1d1b7cf`). Pins are
  transcribed from `scratch/control-pins.json`, trained checkpoints only.
- Anchors for `tla-v1`: the heuristic (through the held-out benchmark) and the
  champion `w160l8@40902` u2000. Each later version appends its superseded
  champion; none is ever removed here outside a pruning pass.
- A `__main__` entry prints a run's pin rows from a storage address
  (`uv run --extra artifacts python -m manabot.recipes.tla_trophy_cohort
  r2://manabot/jobs EXPERIMENT RUN`), which is the top-up procedure's one
  mechanical step. It replaces `scratch/read_control_pins.py`.

### `experiments/tla_control.py` — the H2H helper

Not an experiment (defines none of `training_jobs`, `eval_jobs`, `report`).
It composes `experiments/tla_trophies.held_out_jobs`, the stored card
environment (`tla_trophies_floor.final_environment`) and the cohort:

```python
def control_evaluations(
    runs: Sequence[TrainingRunSummary], *, name: str, preset: Preset
) -> list[EvalJob]
def control_curves(name: str, preset: Preset) -> tuple[Curve, ...]
```

For a candidate job `name` it returns, with tournament names prefixed
`{version}-{name}-`:

1. **Heuristic**: the 32 held-out deals for every checkpoint; 160 deals at the
   preset endpoint.
2. **Equal updates**: at each update both sides have (u100..u400 for medium,
   every 200 for large), candidate checkpoint against every control seed's
   checkpoint, 32 deals × 4 crossed legs; 160 deals at the endpoint.
3. **Equal active time** (the objective): for each control milestone, the
   candidate checkpoint of the same seed nearest in `training_seconds`,
   scheduled once the candidate has passed that time or ended; no pair when
   the candidate ended below half the target (no extrapolation). A candidate
   seed with no same-seed control uses the first control seed. 160 deals at the
   last overlapping milestone. Seating tags carry both updates and both times.
4. **Anchors**: candidate endpoint against each anchor checkpoint, 32 deals.

`control_curves` returns the matching report curves. `small` returns only the
heuristic job for its final checkpoint and no curves against controls.
`equal_time_partner` moves here from `tla_learning_utilization.py` only if that
file can import it back unchanged; otherwise the helper has its own and the
frozen file is left alone.

### `experiments/tla_trial_template.py`

About 60 lines: `Config(tla_trophy.Config)` with one field (`epochs: int = 2`,
MTG-509's candidate, so the template is the file that Task copies);
`settings` = `tla_trophy.settings(config)` with that one learning field
replaced; `train`; `training_jobs()` = one `tla_trophy.training_job("epochs-2",
preset=MEDIUM, ...)`; `eval_jobs(state)` = `control_evaluations(...)`;
`report()` from `control_curves`. Its docstring states the three rules a trial
obeys (one factor, recipe untouched, preset untouched). It is a listed
experiment: add it to `DECLARED` and the discovery list in
`tests/eval/test_experiment_files.py`.

### Promotion rules — `docs/experiments.md`, new section "The standing TLA recipe"

- **Objective**: held-out H2H score against the frozen `tla-vN` controls at
  equal active L4 hours, read at the last overlapping control milestone,
  pooled over seeds and deals. Equal updates is reported beside it and never
  substitutes for it. Candidate and controls must have trained on the same
  machine class (2-slot Colab L4); otherwise the time comparison is void and
  the trial says so.
- **Guards** (all must hold; a guard failure rejects regardless of score):
  `rejected_steps == 0` and `nonfinite_count == 0` over the run;
  combat-probe saturation over the final 50 updates no higher than the worst
  control seed's; two such processes fit one Colab L4 (per-process RSS at most
  24 GiB and peak VRAM at most 11 GiB of the 53 GiB / 24 GiB machine);
  `behavior_log_ratio_abs_max` within its declared tolerance once MTG-509
  lands it (pending until then, and listed as pending in the ledger).
- **Screen, then verify**: a `medium` trial whose equal-time interval excludes
  50% in its favour joins `tla-v(N+1)-rc`. The rc is the stack of every joined
  change, trained fresh at `medium` on 3 seeds and once at `large`. It is
  promoted when it clears the same objective and guards against `tla-vN`.
  Those rc runs become the `tla-v(N+1)` cohort, so a bump trains no separate
  baseline; top up to 3–5 medium seeds in the same PR if fewer finished.
- **Never**: edit a preset, guard, tolerance, deal set or the helper while a
  trial against it is running or to make one pass; claim learning from
  `small`; change `tla_trophy.py` outside a promotion PR; drop a seed or
  checkpoint after seeing scores.
- **A promotion PR** changes `tla_trophy.py`, bumps `RECIPE_VERSION`, adds the
  cohort, appends the superseded champion to the anchors and as the default
  kickstart teacher, and adds the ledger row. Nothing else.
- **Pruning**: every 3–5 versions, a leave-one-out pass removes each
  accumulated change in turn from the current recipe at `medium`; a change
  whose removal does not lose is dropped in its own promotion PR.
- The existing exploratory/finding distinction is unchanged: a screen is
  exploratory, a promotion is a finding with its committed paragraph.

### Ledger — `manabot/recipes/tla_trophy.md`

One table: version, date, what changed, equal-update and equal-time delta with
interval, report link, control run IDs, anchors, rejected screens since the
previous version. First row `tla-v1` (incumbent; controls as above; guards
pending: `behavior_log_ratio_abs_max`). Rejected screens against `tla-v1`:
`keep-50`, `keep-all`, `epochs-2` on float32 L4
(`experiments/reports/tla_learning_utilization.md`). The build checks the
kickstart and snapshot reports before listing either; they ran on the earlier
w64 recipe. A test asserts the ledger names `RECIPE_VERSION` and every cohort
run ID, so the table and the pins cannot drift.

## Choices made for review

- **The H2H helper lives in `experiments/`, the pins in `manabot/recipes/`.**
  Passed over: moving the trophy held-out evaluation (`Deal`, `play_batch`,
  `held_out_jobs`) into `manabot/eval/`. That would touch six frozen experiment
  files and the callback module Etude records, for no behavior a trial needs.
- **The recipe restates the incumbent's values** instead of importing them from
  frozen experiment files; the settings-equality test is the link.
- **Guard thresholds** for saturation (relative to the worst control seed) and
  memory (24 GiB RSS, 11 GiB VRAM per process) are new numbers.
- **The rc's verification runs are the next cohort.**
- **The template's example factor is `epochs=2`**, a real pending candidate.
- **Ledger as Markdown beside the recipe**, pins in code.

## Absent and error states

- Candidate has no checkpoints: `[]`. No control checkpoint at an update: that
  pair is skipped, never interpolated. Candidate checkpoint without
  `training_seconds`: no equal-time pair for it.
- `small`, or a version with no cohort: `ValueError` naming the version and
  preset at declaration time, not at evaluation time.
- A pinned object missing or altered in R2 fails Etude's digest check when the
  match is fetched; the cohort does no network read at import.

## Security

No credentials enter the repository: pins are public-shape `r2://` addresses
and digests. Reading pins needs R2 keys from Doppler at the command line only.
No `lf security-review` needed.

## Exclusions

- No launch, no evaluation run, no new control seeds (top-up is documented,
  not executed).
- No change to frozen experiment behavior, stored tournament names,
  `ENVIRONMENT_FILES`, or `tla_frontier.py`.
- The mismatch guard itself (MTG-509), bf16 training, and any `tla-v2` change.
- No published API change; `manabot/recipes/` stays unpublished.

## What goes

- `POOLS`, `corpus_input`, `corpus_path`, `playable`, `deck` bodies in
  `experiments/tla_trophies.py` (replaced by imports of the moved definitions).
- `scratch/read_control_pins.py` and `scratch/control-pins.json` once the
  cohort module holds the pins and the reader.
- Must survive unchanged: every existing TLA experiment's `etude check` output,
  `tests/eval/test_experiment_files.py`, stored tournament and seating names.

## Passes

1. **Recipe and cohort, proven equal to the incumbent.** `tla_trophy.py`,
   `tla_trophy_cohort.py`, pool helpers moved, and
   `tests/training/test_tla_trophy_recipe.py`: settings equality with both
   incumbents (pool reading patched with a small fixture so no corpus file is
   needed), preset values, cohort pins well-formed (`r2://` uri, 64-hex digest,
   increasing `training_seconds`), `small` refuses controls. This is the pass
   that could prove the plan wrong: if the settings cannot be made equal
   without importing experiment files, the recipe's ownership changes.
2. **Helper and template.** `experiments/tla_control.py`,
   `experiments/tla_trial_template.py`, `tests/eval/test_tla_control.py`
   (fixture runs through `_finished_run`-style summaries with
   `training_seconds`), discovery lists updated, `etude check` on the template
   and on each existing `tla_*` experiment.
3. **Rules and ledger.** `docs/experiments.md` section, `tla_trophy.md`,
   ledger-consistency test, a pointer from `manabot/README.md` or
   `docs/training.md` where recipes are listed, wave `MEMORY.md` entry,
   `scripts/public_api.py check`, scratch removed.

## Done when

- A new trial file states a preset and one change and nothing else about the
  recipe, and `etude check` accepts it.
- Its evaluation plan plays the pinned `tla-v1` controls at equal updates and
  equal active time without a control training run.
- The docs say what promotes a change and what may never be edited mid-run,
  and the ledger shows `tla-v1` with its control run IDs.
