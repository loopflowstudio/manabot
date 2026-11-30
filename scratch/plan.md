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
- `control_evaluations(..., preset=SMALL)` raises `ValueError`;
- a 1.8×-faster candidate's equal-time endpoint pairs with the control
  checkpoint nearest its own time, not control u400.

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
  (`experiments/tla_frontier_snapshots.py:138`). Etude's `Aligned`/`Final`
  accept `experiment=` (`etude.eval.records._PolicySeat`) and `Report.include`
  overlays another experiment's curves, but pins are still needed:
  `eval_jobs(state)` sees only the candidate's runs, so equal-time pairing
  must know control `training_seconds` offline; a cohort can span experiments;
  digests freeze it.
- **`ModelConfig(world="world")` is not the retired label.** It is
  `managym.WORLD_SETUP`, the live toggle for card-program tables
  (`fresh_policy_tables`, `manabot/policy/catalog.py:202`), catalog record
  embeddings and deck-source self-play (`self_play.py:276`); fresh recipes write
  it (`manabot/infra/config.py:351`). Only the `"w17"` version label was removed
  (`742656232`). Pass 2's `world=None` assumption was wrong (concept review 3).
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
- **Guard metrics exist under these keys** (`manabot/training/panels.py:57`):
  `numerical/rejected_steps`, `numerical/nonfinite_count`,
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
  32 events); `w160l8` model (8 heads × width 20,
  `world=managym.WORLD_SETUP`) with `focus_film=True`,
  `stream_norm=True`, built as an ordinary `ModelConfig` and **not** passed
  through `validate_training_model` (it gates newly chosen architectures,
  `docs/training.md:559`; the 8×20 incumbent raises there, pass 1); damped-policy learning with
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
    One seed runs alone on a 2-slot L4 (about 20% faster per update than
    packed, `tla_trophies_colab.md`), while the `tla-v1` large control ran
    packed beside w64 through u1643: `large` verifies at equal updates and its
    equal-time reading is caveated until a packed 2-seed large cohort exists.
  All three keep the 2,000-step schedule, so `small` and `medium` are prefixes
  of `large`'s rate trajectory and a medium winner resumes to u2000.
- `Config(builders.SelfPlayRecipe)`; learning built with
  `builders.move_learning(IterationSchedule(steps=2000,
  reference_steps=REFERENCE_UPDATES))` plus the three damped-policy fields.
  `settings(config) -> SelfPlay` (pure).
  `train_settings(settings, config) -> None`: resolves `config.backend`, calls
  `backend.runtime.admit_execution`, opens `track`, runs `self_play` (copy
  `manabot/recipes/elemental.py`); `train(config)` and every trial's `train`
  are one call to it. `report()`.
- `training_job(name, *, preset, train, config, smoke, revision, seeds=None)
  -> TrainingJob`: fills seeds (the preset's unless `seeds` is given — the
  3-seed rc verification), caps, thread variables, corpus input, setup and
  extras from the preset, and raises `ValueError` when `config.updates` or
  `config.checkpoint_every` differ from the preset's.
  `preset_config(preset, config_type=Config, **overrides)` and
  `smoke_config(config_type=Config, **overrides)` build the two configs for
  either `tla_trophy.Config` or a trial's `Config` subclass (with its changed
  field).
- Registered in `_BACKEND_ENTRYPOINTS` (`tests/test_package_boundaries.py:559`)
  if it chooses a backend, and in the combat-probe recipe test in
  `tests/eval/test_experiment_files.py`.
- Not added to `PUBLIC_MODULES`; defines no `__all__`.

### `manabot/recipes/tla_trophy_cohort.py` — frozen controls

- `ControlCheckpoint(updates, training_seconds, sha256, size_bytes)`,
  `ControlRun(experiment, run, seed, commit, machine, slots, checkpoints)`
  (`slots`: runs sharing the machine, 2 for the medium controls; the large
  control is recorded as packed with a note that w64 stopped at u1643) with
  `player(updates) -> CheckpointPlayer` and `uri`. The player is **unplaced**
  (`CheckpointRef(address, artifact)`, no `at`) and named
  `f"{experiment}/{run}-u{updates}"`; there is no `record()`.
- `Cohort(version, medium, large, anchors, teacher, saturation_ceiling,
  heuristic_version, heuristic_tournaments)`: `anchors` are frozen checkpoints
  only (the heuristic is family 1); `teacher` is `anchors[-1]` (default
  kickstart teacher); `saturation_ceiling: CombatSaturationCeiling(attack,
  block)`, for `tla-v1` `0.151` / `0.111` from the published `u351–400` means
  (`experiments/reports/tla_learning_utilization.md:236`), no R2 read;
  `heuristic_version` is what the controls were scored against (`tla-v1`:
  `"native-v3"`).
  `COHORTS = {"tla-v1": ...}`; `cohort(version=RECIPE_VERSION)`;
  `controls(preset)` raises `ValueError` for `small` ("small has no controls
  and supports no learning claim").
- `tla-v1` seeds: medium = `tla_learning_utilization/control@40901`,
  `control@40902` (commit `c7209b4711a0`); large =
  `tla_trophies_colab_500k_v2/w160l8@40902` (commit `82c5d1d1b7cf`). Pins are
  transcribed from `scratch/control-pins.json`, trained checkpoints only.
- Anchors for `tla-v1`: the champion `w160l8@40902` u2000 only. Each later version appends its superseded
  champion; none is ever removed here outside a pruning pass.
- A `__main__` entry prints a run's pin rows from a storage address
  (`uv run --extra artifacts python -m manabot.recipes.tla_trophy_cohort
  r2://manabot/jobs EXPERIMENT RUN`), which is the top-up procedure's one
  mechanical step. It replaces `scratch/read_control_pins.py`.

### `manabot/eval/tla_control.py` — the H2H helper (review choice)

The standing trophy evaluator lives in the library (`docs/experiments.md:28`:
`manabot/` keeps reusable instruments); the template imports only `manabot.*`.
`Deal`, `held_out_deal`, `held_out_pairing`, `HEURISTIC` and `trophy_heuristic`
move here (or to `tla_trophy.py` where they are recipe values) and
`experiments/tla_trophies.py` imports them back under the same names. Its own
`pairing_spec`/`play_batch` stay defined in that file so frozen callback
identities and `ENVIRONMENT_FILES` are unchanged; this module has its own
`play_batch` and a new environment identity (`tla-trophy-standing`, files from
`git ls-files` of this module and pairing, `git add -N` first). Outside
`PUBLIC_MODULES`, no `__all__`, Torch-free import. Callback module path enters
stored eval provenance, so this placement is fixed once a trial runs.

```python
def control_evaluations(
    runs: Sequence[TrainingRunSummary],
    *,
    name: str,
    preset: Preset,
    version: str = RECIPE_VERSION,
) -> list[EvalJob]
def control_report(
    name: str, preset: Preset, *, version: str = RECIPE_VERSION
) -> Report
def equal_time_pairs(
    candidate: Sequence[CheckpointRecord], control: ControlRun, *, ended: bool
) -> list[tuple[CheckpointRecord, ControlCheckpoint]]
```

For a candidate job `name` it returns, with tournament names prefixed
`{version}-{name}-`:

1. **Heuristic**: the 32 held-out deals for every checkpoint; 160 deals at the
   preset endpoint. Uses the current versioned heuristic (v4, `cef3a3206`).
2. **Equal updates**: at each update both sides have (u100..u400 for medium,
   every 200 for large), candidate checkpoint against every control seed's
   checkpoint, 32 deals × 4 crossed legs; 160 deals at the endpoint.
3. **Equal active time** (the objective), symmetric over the overlap
   `T = min(T_candidate_max, T_control_max)`: for each pinned control
   checkpoint (u50..u400) at or below `T`, the nearest candidate checkpoint of
   the same seed; a pair whose two times differ by more than 15% is dropped.
   Endpoint (160 deals): a slower or equal candidate pairs the control's final
   checkpoint with its nearest; a faster candidate (MTG-509 bf16, ~1.8×) pairs
   its final checkpoint with the control's nearest by time. A running
   candidate gets a pair only once it has passed that time. Never
   extrapolated. A candidate seed with no same-seed control uses the first
   control seed. Seating tags carry both updates and both times. Replaces
   `equal_time_partner`'s one-sided half-target floor (written for slower arms
   only; `tla_learning_utilization.py:229` stays frozen). A much faster
   candidate wanting full control time continues with `--until updates=N`.
4. **Anchors**: candidate endpoint against each anchor checkpoint, 32 deals.

**Seatings and report (review 3, fixed once a trial runs).** Equal updates:
one `Benchmark` per `(control, update)`; equal time: one per
`(candidate, control)` pair. Both use fixed per-deal seating names
`f"{family_tag}-deal-{i}"` (1..160), carry only the family tag (no
`*-seconds-*` or update tags), and are drawn with `head_to_head`
(`Matches(seating=...)`). Anchors stay `Curve(matches=Matches(tag=anchor_tag))`
over unplaced anchor players. Each family's hour/USD cap is divided across its
split jobs, since `etude.jobs.group_evaluations` sums them.
`Environment.files` adds `manabot/eval/batch_play.py`. An in-progress run gets
Etude notes for unheld endpoint deals 33..160 (as in `tla_learning_utilization`).

Seatings use `seeds="every"` with `games=len({r.seed for r in runs})`
(`experiments/tla_trophies.py:277`); `seeds="one", games=1` as in
`tla_learning_utilization.py` drops about half the deals per seed (review
verified `Seating.resolve` hashing on Etude). Every family carries one fixed tag
(`{version}-{name}-heuristic|equal-updates|equal-time|anchors`).
Seating/tag shapes enter stored eval records: fixed once a trial runs.

`control_report` returns the trial's report: matching curves plus
`Report.include(experiment=..., jobs=...)` of the control runs' training
panels (combat saturation, RSS, pace, loss). Control heuristic tournaments are
included only when `cohort.heuristic_version == HEURISTIC_VERSION`; `tla-v1`
controls ran against `native-v3` (`w160l8@u2000`: 89.0% vs v3, 66.1% vs v4),
so overlaying them would show a ~15–20 pp false deficit. `small` is refused at declaration (`ValueError`); a small bench
declares no `eval_jobs` and uses `tla_trophy.report()`.

### `experiments/tla_trial_template.py`

About 50 lines: `Config(tla_trophy.Config)` with one example field
(`epochs: int = 2`, a placeholder single factor; it is already a rejected
float32 screen, and MTG-509's own change is aligned heads + bf16);
`VERSION = tla_trophy.RECIPE_VERSION` with a comment that a copied trial
freezes it to a literal; `train` = `tla_trophy.train_settings(settings(config),
config)`;
`settings` = `tla_trophy.settings(config)` with that one learning field
replaced; `train`; `training_jobs()` = one `tla_trophy.training_job("epochs-2",
preset=MEDIUM, ...)`; `eval_jobs(state)` = `control_evaluations(...)`;
`report()` = `control_report(...)`. Imports only `manabot.*`. Its docstring states the three rules a trial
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
  `numerical/rejected_steps == 0` and `numerical/nonfinite_count == 0` over
  the run; combat-probe saturation over the final 50 updates no higher than
  the cohort's `combat_saturation_ceiling`; two such processes fit one Colab
  L4 (per-process `coordinates/rss_bytes` at most 24 GiB; peak VRAM at most
  11 GiB, read from a bench until a VRAM series exists);
  `behavior_log_ratio_abs_max` within its declared tolerance once MTG-509
  lands it (pending until then, and listed as pending in the ledger).
- **Screen, then verify**: a `medium` trial whose pooled equal-time interval
  excludes 50% in its favour and loses on no seed (seeds are the unit of
  evidence) joins `tla-v(N+1)-rc`. The rc is the stack of every joined
  change, trained fresh at `medium` on 3 seeds and once at `large`. It is
  promoted when it clears the same objective and guards against `tla-vN`.
  Those rc runs (`training_job(..., seeds=...)`) become the `tla-v(N+1)`
  cohort, so a bump trains no separate baseline; top up to 3–5 medium seeds in
  the same PR if fewer finished.
- **Never**: edit a preset, guard, tolerance, deal set or the helper while a
  trial against it is running or to make one pass; claim learning from
  `small`; change `tla_trophy.py` outside a promotion PR; drop a seed or
  checkpoint after seeing scores.
- **A promotion PR** changes `tla_trophy.py`, bumps `RECIPE_VERSION`, adds the
  cohort, appends the superseded champion to the anchors, sets it as the
  cohort's `teacher`, and adds the ledger row. Nothing else.
- **Pruning**: every 3–5 versions, a leave-one-out pass removes each
  accumulated change in turn from the current recipe at `medium`; a change
  whose removal does not lose is dropped in its own promotion PR.
- The existing exploratory/finding distinction is unchanged: a screen is
  exploratory, a promotion is a finding with its committed paragraph.

### Ledger — `manabot/recipes/tla_trophy.md`

One table: version, date, what changed, equal-update and equal-time delta with
interval, report link, control run IDs, anchors, rejected screens since the
previous version. First row `tla-v1` (incumbent; controls as above; guards
pending: `behavior_log_ratio_abs_max`; bench-checked: peak VRAM). Rejected screens against `tla-v1`:
`keep-50`, `keep-all`, `epochs-2` on float32 L4
(`experiments/reports/tla_learning_utilization.md`). The build checks the
kickstart and snapshot reports before listing either; they ran on the earlier
w64 recipe. A test asserts the ledger names `RECIPE_VERSION` and every cohort
run ID, so the table and the pins cannot drift.

## Choices made for review

- **The H2H helper lives in `manabot/eval/tla_control.py`** (concept review
  2a). Passed over: `experiments/tla_control.py` importing frozen experiment
  files, which breaks the instruments-in-`manabot/` rule; and migrating the six
  frozen files onto the new helper, which changes stored callback identities.
  Irreversible once a trial runs (callback path in eval provenance).
- **Symmetric equal-time pairing with a 15% tolerance** (review 1a). Passed
  over: training `medium` to a wall-time target (changes what a preset is),
  and keeping fixed updates while skipping fast endpoints (loses MTG-509's
  objective reading).
- **`large` stays one seed**, caveated at equal time (review 3a). Passed over:
  two packed large seeds (~USD 16–20 per trial).
- **`small` is refused by the helper** (review 4a).
- **The recipe restates the incumbent's values** instead of importing them from
  frozen experiment files; the settings-equality test is the link.
- **Guard thresholds** (saturation ceiling from the cohort; 24 GiB RSS, 11 GiB
  VRAM per process) are new numbers.
- **The rc's verification runs are the next cohort.**
- **The template's example factor is `epochs=2`**, a placeholder.
- **Concept review 2 (11:05) recommendations taken, headless:** 1a ordinary
  `ModelConfig` for 8×20 (passed over 1b: 5×32 now breaks control parity);
  2a heuristic overlay only on matching version (passed over 2b: a one-off v4
  pass on the controls, a spend); 3a checkpoint-only anchors; 4a separate
  attack/block ceilings from the published summary (passed over: scalar or
  `None`).
- **Ledger as Markdown beside the recipe**, pins in code.
- **Concept review 3 (11:33) recommendations taken, headless:** 1a
  `world=managym.WORLD_SETUP`, no `ModelConfig` change (passed over 1b:
  redesigning a published field on 0.3.x); 2a unplaced controls + `head_to_head`
  per-deal seatings + split budgets + `etude.page.build` test (passed over 2b:
  waiting on an Etude change); 3a delete `record()`, qualified player names,
  `batch_play.py` in the environment digest.

## Absent and error states

- Candidate has no checkpoints: `[]`. No control checkpoint at an update: that
  pair is skipped, never interpolated. Candidate checkpoint without
  `training_seconds`: no equal-time pair for it.
- `small`, or a version with no cohort: `ValueError` naming the version and
  preset at declaration time, not at evaluation time.
- A config whose `updates`/`checkpoint_every` disagree with its preset:
  `ValueError` in `training_job`.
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

- `POOLS`, `corpus_input`, `corpus_path`, `playable`, `deck`, `Deal`,
  `held_out_deal`, `held_out_pairing`, `trophy_heuristic` bodies in
  `experiments/tla_trophies.py` (replaced by imports of the moved definitions;
  its `pairing_spec`/`play_batch` stay defined there).
- `scratch/read_control_pins.py` and `scratch/control-pins.json` once the
  cohort module holds the pins and the reader.
- Must survive unchanged: every existing TLA experiment's `etude check` output,
  `tests/eval/test_experiment_files.py`, stored tournament and seating names.

## Docs written (read before implementing)

- `docs/experiments.md` ("The standing TLA recipe")
- `manabot/recipes/tla_trophy.md` (promotion ledger for `tla-v1`)
- `docs/training.md` (maintained recipes list)
- `experiments/README.md` (`tla_trial_template` entry)

Design details settled while writing the docs:
- `preset_config(preset, config_type=Config, **overrides)` and
  `smoke_config(config_type=Config, **overrides)` accept a trial's `Config`
  subclass so a trial adding a field does not have to reconstruct the subclass
  from a base `tla_trophy.Config`.
- `control_evaluations` and `control_report` accept `version: str =
  RECIPE_VERSION` so a trial file pins its target cohort (e.g. `VERSION =
  "tla-v1"`) and does not silently retarget when `RECIPE_VERSION` bumps.

## Passes

- Pass 1 (`19ab8e0b3`): no code; 8×20 head conflict settled by review 2.
- Pass 2 (`e5c46c30e`): presets, shared pools, 36 pins, pin reader, helper,
  scheduler test (1.8× fixture pairs u400 with control u250). Recipe training
  entry point and template withheld on the false `world=None` blocker
  (`8a18063f0`). Concept review 3 (`scratch/concept-review.html`) reproduced
  the helper's report through `etude.page.build`: phantom 0.25 control lines,
  anchor at u2000 stretching the medium chart, only u100 visible once controls
  are unplaced under `Matches(tag=...)`, 74 selections from float tags.
  Docs updated in this realign (`docs/experiments.md`: unplaced controls,
  `head_to_head`, family-only tags).

**Pass 3 (next): finish recipe and template, fix the eval contract.**
1. `tla_trophy.py`: `Config(SelfPlayRecipe)`, model with
   `world=managym.WORLD_SETUP`, `settings`, `train_settings`, `train`,
   `training_job`, `preset_config`, `smoke_config`, `report`; boundary
   registration. `tests/training/test_tla_trophy_recipe.py`: settings equal both
   incumbents on every field (no stripping), `SelfPlay` constructs with a
   two-deck fixture, `fresh_policy_tables(...).catalog is not None`,
   `catalog_records()`, preset mismatch `ValueError`.
2. Cohort/helper per review 3 (unplaced players, qualified names, no
   `record()`, per-pair benchmarks with per-deal seatings, split caps, no float
   tags, `batch_play.py` digested, `head_to_head` curves).
   `tests/eval/test_tla_control.py` adds an offline `etude.page.build` test on
   MEDIUM and LARGE: no phantom players, pooled scores, bounded selections.
3. `experiments/tla_trial_template.py`, discovery lists, `etude check` on it
   and each existing `tla_*` experiment (outputs unchanged).
4. Ledger-consistency test, wave `MEMORY.md` entry, `public_api.py check`,
   scratch removed.
Teaches: whether the template constructs real settings and the report compiles
cleanly; that is the acceptance check above.

## Deferred findings

- **`ModelConfig.world` names three things** (retired label, deck admission,
  card-program toggle), which caused Pass 2's stall. A 0.4.0 Task would replace
  it with a boolean (e.g. `card_programs`), keeping `"world"`/`"semantic_pack"`
  as checkpoint read aliases across `ModelConfig`, `SelfPlay`,
  `fresh_policy_tables`, `model_interface`, `validate_policy_input`.

- **No VRAM series in training panels.** A separate Task would log
  `coordinates/vram_peak_bytes` per update from the backend runtime in
  `manabot/training/loops/self_play.py` and plot it in `panels.py` beside
  `coordinates/rss_bytes`. Until then the ledger marks peak VRAM bench-checked.

## Done when

- A new trial file states a preset and one change and nothing else about the
  recipe, and `etude check` accepts it.
- Its evaluation plan plays the pinned `tla-v1` controls at equal updates and
  equal active time without a control training run.
- The docs say what promotes a change and what may never be edited mid-run,
  and the ledger shows `tla-v1` with its control run IDs.
