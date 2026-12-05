# MTG-691 batch closure screen

The [report](../../experiments/reports/tla_batch_closure.md) records the four Etude learner IDs at `089437cc159e` under the shared $25 limit (~$9.26 committed). Both exact-quota learners and the seed 40902 control reached u800. The control's ledger, health, probes, 16 reproduced capacity failures and u800 policy are published. Seed 40902 scored 60.0% head to head at matched time. `tla_batch_closure/evals-d13e35cc0f99` (equal updates and the control's two u800 native-v4 sets, queued from `bc650b2e748b`) is waiting for `mini-r2`. When it finishes, publish its scores and execution receipts and write the equal-update section.

Seed 40901's control is still held on the zombie Colab request `3ae718653764`. Cancel and terminate are refused, and so is `etude queue --job complete-games --seed 40901 --resume --rent colab-l4-4x-s2` while the attempt is allocated. After Etude releases it at the December 6 05:49 UTC deadline, run that resume command, then pair GPU class and occupancy and score both clocks and both sets. Complete all evaluations before publication or a recipe decision. Queue evaluations with `etude queue ... --pool mini-r2`. Plain `etude eval` plays them on this laptop. [Rental safeguards](loopflow://etude/task/1921b4)

---

# MTG-725: Raise `tla-v3` schedule and screen/champion update horizons

## User-visible outcome

Standing `tla-v3` self-play runs (`w384l8`, `epochs=1`, `minibatch_rows=256`,
`lr_max=1e-4`, ~40–45 Adam steps/update) use horizons sized for 1-epoch packed
updates:

- `manabot.recipes.tla_trophy.settings()` uses
  `IterationSchedule(steps=4000, reference_steps=REFERENCE_UPDATES)` (up from
  `steps=2000`), keeping LR at `1e-4` through `u800` (`tau=0.01023`) instead of
  decaying below `1e-4` after `u460`, and reaching the same terminal rate
  (`lr=1.99e-5`, `tau=0.00631`) at `u4000` (~160–180k Adam steps) instead of
  `u2000` (~90k Adam steps).
- `MEDIUM` runs 800 updates (`checkpoint_every=100`, `44 h`, `$6.00`, `8`
  attempts per seed) so a 2-seed screen gets ~32–36k Adam steps and fits
  cleanly on 2-slot Colab L4 (~26 h, ~$3.50/seed) and 4–6-slot RunPod L40S
  (~16–23 h, ~$4.20–$4.50/seed).
- `LARGE` runs 4,000 updates (`checkpoint_every=200`, `140 h`, `$18.00`, `16`
  attempts) for full champion training.
- Trials built from `experiments/tla_trial_template.py` against frozen `tla-v2`
  (or `tla-v1`) cohorts continue to schedule and score both equal-time and
  equal-updates comparisons without breaking archived pins or crashing in
  `endpoint_results`.
- Docs and `.lf/skills/experiment-design.md` document the raised horizons and
  note that short screens can alternatively warm-Adam fork from a mature
  champion's `out/policies/NNNNNNNN-learner.safetensors` milestone.

**Done when** `uv run etude check experiments/tla_trial_template.py` prints two
`u800` / `44 h` / `$6.00` runs, `tla_trophy.settings(Config())` resolves
`IterationSchedule(steps=4000, reference_steps=10_000)`, offline Etude
scheduling, endpoint readout and report page builds pass for both `MEDIUM`
(`u800`) and `LARGE` (`u4000`) against frozen `tla-v2`/`tla-v1` cohorts and
synthetic full-grid cohorts, frozen `tla_frontier` tests stay on their recorded
`u400`/`50` schedule, and `public_api.py check` plus workflow/doc checks pass.

## Demo and acceptance check

Demo command:

```sh
uv run etude check experiments/tla_trial_template.py
```

Expected output:

```text
experiments/tla_trial_template.py: ok, as a first launch sees it (no stored runs)
training  2 runs, up to 88 machine-hours, $12.00
  tla_trial_template/epochs-2@40901  max_hours 44  max_usd 6.00
  tla_trial_template/epochs-2@40902  max_hours 44  max_usd 6.00
next: etude launch experiments/tla_trial_template.py --quote
```

Headless acceptance check covering the recipe, cohorts, cross-horizon
evaluation/endpoints/reports, frozen experiments, docs, workflows, and
patch-clean API:

```sh
uv run --extra dev --extra artifacts --extra evaluation python -m pytest \
  tests/training/test_tla_trophy_recipe.py \
  tests/training/test_tla_trophy_cohort.py \
  tests/eval/test_tla_control.py \
  tests/eval/test_tla_endpoints.py \
  tests/eval/test_tla_report.py \
  tests/eval/test_tla_trophy_deals.py \
  tests/eval/test_experiment_files.py \
  tests/infra/test_context_docs.py -q
uv run python scripts/public_api.py check
uv run python scripts/check_loopflow_workflows.py
```

## Source of truth

- Schedule and standing `tla-v3` hyperparameters: `manabot/recipes/tla_trophy.py`
  (`RECIPE_VERSION = "tla-v3"`, `settings()`).
- Standing launch presets and frozen control cohorts:
  `manabot/recipes/tla_trophy_cohort.py` (`SMALL`, `MEDIUM`, `LARGE`,
  `COHORTS`).
- Cross-horizon checkpoint pairing and endpoint readout:
  `manabot/eval/tla_control.py` (`time_comparisons`, `comparison_jobs`,
  `endpoint_results`).

## De-risked findings and design decisions

### 1. Frozen controls end at `u400` / `u2000` while standing presets run to `u800` / `u4000`

Verified by reading `manabot/eval/tla_control.py` and probing `time_comparisons`
against `tla-v1` and `tla-v2`:

- **Equal active time (`time_comparisons`) already works across horizons.**
  Probed at speeds `0.95×`, `1.0×`, `1.5×`, `2.0×`:
  - `MEDIUM` (`u100..u800`) vs `tla-v2` (`u50..u400`, `control_end = 31,872 s`):
    stops once past `control_end`, pairing `u400` at `1.0×`, `u600` at `1.5×`,
    and `u800` at `2.0×` against `V2_MEDIUM@u400`.
  - `LARGE` (`u200..u4000`) vs `LARGE_40902` (`u100..u2000`, `206,866 s`):
    pairs `u2000` at `1.0×`, `u3000` at `1.5×`, and `u3800` at `2.0×` against
    `LARGE_40902@u2000`.
- **Equal updates (`comparison_jobs` and `endpoint_results`) would break without
  an explicit overlap target.** Currently `tla_control.py` hardcodes
  `by_update[preset.updates] = endpoints` (L390) and
  `updates = (preset.updates,) * len(controls)` followed by
  `control.player(update)` (L595–597). Against frozen `tla-v1`/`tla-v2`
  controls, `control.player(800)` and `control.player(4000)` raise `ValueError`.
- **Chosen mechanism (`equal_update_target`):** Add a pure helper in
  `manabot/eval/tla_control.py`:
  ```python
  def equal_update_target(preset: Preset, control: ControlRun) -> int | None:
      return max(
          (
              pin.updates
              for pin in control.checkpoints
              if 0 < pin.updates <= preset.updates
              and pin.updates % preset.checkpoint_every == 0
          ),
          default=None,
      )
  ```
  - For frozen `tla-v1`/`tla-v2`, `equal_update_target` resolves to `u400`
    (`MEDIUM`) and `u2000` (`LARGE`). For a future `tla-v3` cohort covering the
    full grid, it resolves to `preset.updates` (`u800` / `u4000`).
  - `comparison_jobs` schedules 160 deals (`full_deals`) for the last save at
    `target` against `control.player(target)`, and 32 deals (`base_deals`) at
    other shared updates divisible by `stride = 2 * preset.checkpoint_every`.
  - `endpoint_results(..., family="equal-updates")` resolves each
    `(seed, control)` row against `last_save_at(candidate.saved, target)` and
    `control.player(target)` (returning `missing="no-final-update"` when `target`
    is absent or the candidate has not reached `target` yet).
  - Heuristic endpoint top-up (`deals 33–160`) and anchors (`deals 161–192`)
    continue to use `candidate.final` (the last save at `preset.updates`:
    `u800` / `u4000`).
  - *Passed over (marked for review):* omitting equal-updates endpoints when a
    frozen cohort ends before `preset.updates`. That would leave every `tla-v3`
    trial against `tla-v2` without a 160-deal equal-update endpoint readout and
    break the `tla_trial_template` endpoint contract.

### 2. `MEDIUM` budget and attempt caps (choice made for review)

- **Chosen:** `MEDIUM = Preset("medium", 800, 100, (40901, 40902), 44, Decimal("6.00"), 8)`
  (exact 2× scaling of `(400, 50, 22, $3.00, 4)`).
  - Verified against `experiments/reports/gpu_packing_bench.md` and
    `experiments/ledger.tsv`: 800 updates of `tla-v3` take ~25.9 h / ~$3.50 on
    2-slot Colab L4 (`116.7 s/upd`), ~16.2 h / ~$4.48 on 4-slot RunPod L40S
    (`72.8 s/upd`), and ~23.0 h / ~$4.18 on 6-slot RunPod L40S (`103.3 s/upd`).
  - Verified evaluation fan-out against `tla-v1` (probed directly): 13 eval
    jobs (`$12.35`) at `1.0×` speed (total `$24.35` with 2 seeds, still under
    the `$25` unapproved experiment cap) and 16 eval jobs (`$14.30`) at `1.5×`
    speed (`$26.30` total).
  - `LARGE = Preset("large", 4000, 200, (40902,), 140, Decimal("18.00"), 16)`
    per the task brief (14 eval jobs / `$11.70` at `1.0×` speed vs `tla-v2`,
    `$29.70` total with training).
- *Passed over (marked for review):* `40 h / $5.50 / 6 attempts` (~1.8× scaling
  matching `LARGE`'s 1.75×–1.80× ratio). It leaves tighter margin on slower
  RunPod L40S hosts and fewer preemption retries on Colab L4, while saving only
  `$1.00` in declared cap.

### 3. Frozen `experiments/tla_frontier.py` imported `MEDIUM` from `tla_trophy_cohort.py`

- `experiments/tla_frontier.py` (L102–139) imported `MEDIUM as MEDIUM_PRESET`
  for the frozen MTG-609 `mtg-609-scene-v11-medium` and
  `mtg-609-scene-v11-medium-rerun` declarations, asserted at `updates=400`,
  `checkpoint_every=50` by `tests/eval/test_experiment_files.py` (L752–890).
- **Fix:** Pin `MEDIUM_PRESET = Preset("medium", 400, 50, (40901, 40902), 22, Decimal("3.00"), 4)`
  directly in `experiments/tla_frontier.py` so frozen MTG-609 declarations do
  not drift when standing `tla-v3` presets move.

### 4. `test_tla_trophy_cohort.py` pin-grid invariant

- `assert_cohort_pins` (L41–47) previously required every frozen cohort's
  `control.checkpoints` to equal `range(preset.checkpoint_every, preset.updates + 1, preset.checkpoint_every)`.
- **Fix:** Keep all archived `tla-v1` and `tla-v2` control pins byte-for-byte
  unchanged; assert each control has a regular chronological grid whose overlap
  with the standing preset is non-empty (`equal_update_target(preset, control) is not None`),
  plus explicit assertions preserving the frozen `tla-v1`/`tla-v2` pin grids
  (`50..400` medium, `100..2000` large).

### 5. Scorer identity and public API contract

- `tests/eval/test_tla_trophy_deals.py::test_evaluation_environment_hashes_playing_code`
  confirms `manabot/recipes/tla_trophy_cohort.py` and `manabot/eval/tla_control.py`
  are outside `trophy_environment`, so scorer digests do not move.
- None of the modified modules are in `PUBLIC_MODULES` (`scripts/public_api.py`).
  `uv run python scripts/public_api.py check` already passes and will be
  re-verified after changes.

### 6. Concept review (c80605995): what a longer screen is judged on

Measured by the review with the plan's `u100..u800` grid against the real
`tla-v2` pins (`control_end` 31,286–32,458 s):

| s/update | host | equal-time endpoint |
| --- | --- | --- |
| 116.7 | 2-slot Colab L4 | candidate `u300` vs control `u400` |
| 72.8 | 4-slot RunPod L40S | candidate `u400` vs control `u350` |
| 103.3 | 6-slot RunPod L40S | candidate `u300` vs control `u400` |

So against `tla-v2` a `MEDIUM` screen's readings use: equal time `u300`–`u400`
(the promotion objective, 160 deals), equal updates `u400` (160), heuristic
top-up `u800` (160), anchor `u800` (32). Only the heuristic and the anchor see
updates 400–800 until a `tla-v3` control cohort exists (deferred, below).

Decisions taken from the review (headless; recommended directions):

- **Endpoint released once the comparison ends (review finding 1, question 2a; marked for review).**
  One rule: a comparison ends where the shorter side ends and is read as soon as
  the candidate is past it. In `time_comparisons` (`tla_control.py` L132) mark
  the endpoint when `ended or passed_control_end` (a saved checkpoint lies past
  the control end and is no nearer than the one before it — the existing break);
  in `seed_endpoint` (L509–510) return the marked endpoint pair whenever one
  exists, else `"no-comparable-time"` if the line ended, else
  `"training-in-progress"`. Heuristic top-up and anchors keep run end
  (`candidate.final`). Archived trials are unaffected (their candidates ended at
  or before the control end). *Passed over:* keep waiting for run end and
  document the ~13 h delay; the trial-freeze rule makes this harder to change
  after the first `tla-v3` screen launches.
- **Schedule horizon follows `LARGE` (review finding 4).**
  `IterationSchedule(steps=LARGE.updates, reference_steps=REFERENCE_UPDATES)`;
  `tla_trophy.py` already imports from `tla_trophy_cohort.py`. The recipe test
  still asserts the resolved value `4000`. *Passed over:* two literals tied by a test.
- **One save lookup (review finding 5).** `CandidateCheckpoints.final` (L230) is
  built with the new `last_save_at` helper.
- **`no-final-update` keeps its literal** with a docstring defining it as "has
  not reached the comparison's last update" (review finding 2).
- **Keep `RECIPE_VERSION = "tla-v3"` (review question 1a; marked for review).**
  No `tla-v3` control, cohort or full-run guard reading exists yet; the only
  receipts with the name are per-update timings in `gpu_packing_bench`. The
  ledger row gets a dated amendment (2026-12-04) recording the 2,000→4,000-step
  schedule. *Passed over:* bump to `tla-v4`. This becomes hard to undo once
  `tla-v3` control pins exist.
- `Cohort.controls` matching on `preset.name` (now `medium` = 800/100 candidate
  vs 400/50 controls) is harmless because pins own each control's horizon. No change.

## Affected surfaces and consumers

- `manabot/recipes/tla_trophy.py` — `IterationSchedule(steps=LARGE.updates, reference_steps=REFERENCE_UPDATES)`; `Config` defaults automatically follow `MEDIUM` (`updates=800`, `checkpoint_every=100`). `RECIPE_VERSION` stays `"tla-v3"`.
- `manabot/recipes/tla_trophy_cohort.py` — `MEDIUM` and `LARGE` presets updated; `SMALL` and all frozen `ControlRun` / `ControlCheckpoint` / `Cohort` pins stay intact.
- `manabot/eval/tla_control.py` — `equal_update_target` and `last_save_at` helpers so `comparison_jobs` and `endpoint_results` handle controls ending at `u400`/`u2000` alongside `u800`/`u4000` candidates; equal-time endpoint released once the candidate is past the control end.
- `experiments/tla_frontier.py` — locally pin `MEDIUM_PRESET` to the historical `400/50` preset.
- `experiments/tla_trial_template.py` — no code change needed; inherits `MEDIUM` and `tla_trophy.settings()` directly.
- `manabot/recipes/tla_trophy.md`, `docs/experiments.md`, `.lf/skills/experiment-design.md` — document the raised `tla-v3` horizons (`MEDIUM=800`, `LARGE=4000`, `IterationSchedule(steps=4000)`), cross-horizon equal-updates endpoint behavior, updated eval job/USD figures, and warm-Adam forking from `out/policies/NNNNNNNN-learner.safetensors` (`docs/training.md#reuse-a-published-policy`).
- Tests: `tests/training/test_tla_trophy_recipe.py`, `tests/training/test_tla_trophy_cohort.py`, `tests/eval/tla_trial_fixture.py`, `tests/eval/test_tla_control.py`, `tests/eval/test_tla_endpoints.py`, `tests/eval/test_tla_report.py`.

## Absent and error states

- `tla_trophy.training_job` continues to raise `ValueError` when
  `(config.updates, config.checkpoint_every)` disagrees with the preset (now
  `medium requires updates=800, checkpoint_every=100`,
  `large requires updates=4000, checkpoint_every=200`).
- `endpoint_results(..., family="equal-updates")` returns `missing="no-final-update"`
  when a candidate has not saved a checkpoint at `equal_update_target(preset, control)`
  (or if a synthetic control has no update on the preset grid), instead of
  raising `ValueError` in `ControlRun.player(...)`.
- `SMALL` continues to raise `ValueError("... small has no controls ...")` in
  `Cohort.controls`, `control_evaluations`, and `control_report`.

## Exclusions and what goes

- **Exclusions:** No `RECIPE_VERSION` bump (still `"tla-v3"`), no new control
  cohort pins (the `tla-v3` cohort is deferred) (frozen `tla-v1` and `tla-v2` remain immutable), no GPU training
  runs, no changes to `SMALL`, `TEACHER`, `DampedPolicyLearning` defaults, or
  any published library module.
- **What goes:** The hardcoded assumption in `manabot/eval/tla_control.py` and
  `tests/training/test_tla_trophy_cohort.py` that every frozen cohort's control
  grid equals the current standing preset's `updates`/`checkpoint_every`, and
  `experiments/tla_frontier.py`'s live import of mutable `MEDIUM`.

## Written docs

Drafted ahead of implementation (verify numbers and behavior match when Pass 1 lands):

- `docs/experiments.md`
- `manabot/recipes/tla_trophy.md`
- `.lf/skills/experiment-design.md`

## Completed passes

1. `27ad0c76f` sets the standing recipe, pins the MTG-609 declaration, and verifies cross-horizon Etude scheduling and endpoint readout.
2. `1b212d17c` drafts the docs and ledger amendment. `27ad0c76f` aligns them with the endpoint tests and completes local acceptance.

## Verification

- `uv run --no-sync etude check experiments/tla_trial_template.py` declared seeds
  40901 and 40902 at 44 hours and USD 6.00 each. The recipe test confirms `u800`
  and a 4,000-step schedule with the 10,000-step reference.
- The eight acceptance test files passed 136 tests in 26.05 seconds, including
  offline endpoint scoring and page builds for both horizons against both frozen
  cohorts and a synthetic full-grid cohort. The MTG-609 declarations retain
  their `u400` / 50 grid. A 116.7 s/update live-line fixture reads its `u300`
  equal-time endpoint once the `u400` save arrives.
- `uv run --no-sync python scripts/verify_plan.py run --base 502f355956d9b97a68e5445134c111b99ed55928`
  passed 297 checks in 90.177 seconds, including a dev extension rebuild. The
  receipt at `.cache/verify-plan.json` covers the implementation and docs before
  their commit.
- The public API snapshot, Loopflow workflow checks, Ruff lint and format, and
  `git diff --check` passed.
- The publication check after syncing main at `39e657c92` passed all 136
  acceptance tests, the public API snapshot and the Loopflow workflow check.
  Main's workflow update resolved the `pr-publish` graph compilation error
  recorded in the earlier QA report.

The equal-update family schedules only the latest save at each control's target,
matching the historical last-save rule. The equal-time endpoint can occur past
`u400` or `u2000` if the candidate saves more updates in the same active time.

## Review targets

Concept review `564b349e1` re-ran the acceptance check and found all six
targets met as built: schedule `steps=LARGE.updates` (4000) with frozen
`tla_frontier` at `400/50`; running candidates release the equal-time endpoint
past the control end; equal updates resolve `u400`/`u2000`/full grid;
`last_save_at` shared; docs table and ledger amendment present; acceptance
passes. No `Fix here` findings. Remaining work is `ship-review`.

## Open choices for `ship-review`

1. **Keep `tla-v3` for the 4,000-step schedule** (taken; alternative bump to
   `tla-v4` before MTG-662 pins controls). New fact from review finding 2:
   MTG-655 (active) trained a 2,000-update w384l8 champion titled `tla-v3` on
   its own explicit `IterationSchedule(steps=2000)` and a TLA+FDN deck mix; it
   never calls the standing `settings()`. Its report should name its schedule.
2. **Early equal-time release** (taken; alternative wait for run end, ~13 h later on L4).
3. **Steer MTG-662 to also pin the `tla-v3` `MEDIUM` cohort** (recommended)
   rather than filing a separate cohort Task. Outward action on another Task;
   left for a person.

## Deferred findings

- **File Task → steer MTG-662: `tla-v3` control cohort at `MEDIUM` (review
  finding 1).** Train the standing recipe at `MEDIUM` on seeds 40901/40902
  (~USD 7 on 2-slot L4, USD 12 cap), score it against `tla-v2` through the trial
  path this Task repairs, transcribe its pins as comparison `tla-v3`. Until it
  lands every `tla-v3` screen's promotion objective reads `u300`–`u400`. Needs
  rented GPU runs this Task excludes.
- **Drop: `tla-v3` name already on MTG-655's 2,000-step run (finding 2).**
  Folded into open choice 1.
- **Drop: MTG-643, MTG-532, MTG-538 titled for a 400-update screen (finding 3).**
  Retitle when picked up; MTG-538's noise-floor question belongs at 800.
- **Drop: a control with no pin on the candidate grid reads `no-final-update`
  (finding 4).** Only synthetic cohorts; slower-than-~375 s/update candidates
  wait for run end. Measured 73–117 s/update.
- **Drop: candidates faster than ~1.5× the controls push declared eval past
  USD 25** (USD 26.30 at 1.5×). Measured `tla-v3` speeds are 0.68×–1.1× of
  `tla-v2`, so the common case stays ≤ USD 24.35.
