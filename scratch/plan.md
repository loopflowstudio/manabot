# Plan: Promote stabilized `w384l8` to standing `tla-v3` hero recipe (MTG-628)

## Direction and quotes

Task brief (`MTG-628`):

> Promote w384l8 (hidden_dim=384, attention_layers=8, num_attention_heads=6, attention_feedforward_dim=1536, bf16) with QK-RMSNorm (qk_norm=True) and policy logit z-loss (logit_z_loss=1e-4) to the standing TLA trophy hero recipe (tla-v3) in manabot/recipes/tla_trophy.py.

Steer `099ce259-b692-424d-a110-ea931d4e3f77` (Jack Heart, 2026-12-01):

> Updated direction (Jack Heart, 2026-12-01): we ARE turning attention_qk_norm=True and logit_z_loss=1e-4 on by default directly in ModelConfig and DampedPolicyLearning (with explicit full JSON serialization and legacy from_checkpoint fill for older checkpoints, tracked in a separate fast code Task). Keep MTG-628 focused on promoting w384l8 (6x64, 23.9M, bf16) as the standing tla-v3 hero recipe with its 2-seed MEDIUM control cohort.

Steer `caf239b7-5897-4249-ab8a-3f0f2a028f78` (Jack Heart, 2026-12-02):

> Correction: do NOT wait for a gatekeeping Colab cohort before changing the default. Make w384l8 (hidden_dim=384, attention_layers=8, num_attention_heads=6, attention_feedforward_dim=1536, bf16) with attention_qk_norm=True and logit_z_loss=1e-4 the standing default hero recipe in manabot/recipes/tla_trophy.py NOW (updating tests/training/test_tla_trophy_recipe.py, tla_trophy_cohort.py/tla_trophy.md as needed so all tests pass without requiring new Colab runs first, and removing the 'Hold the trial' placeholder PR copy). Exact old recipes live at their git commits; we want proven wins turned on by default immediately.

Supporting evidence as stated in the Task brief (PR #691 stores only the interim reading; see review finding 2):

- `l4_depth_stabilizers` @ `u200` (Draft PR #691; 256/256 matches, 32 held-out deals, 128 games/cell, 95% deal-clustered `t=2.040`): `w384l8-qk` beat `w384l8-base` by `+9.4 ± 8.8 pp` vs `native-v4` (`51.6%` vs `42.2%`, CI `[+0.6, +18.2]`) and `55.5% ± 7.1` H2H (`71-57`); pooled across 8L+12L `144-112` (`56.3%`) H2H, keeping `logit_z_loss` at `~5-6` vs `44-109` with `0` rejected steps.
- `l4_ceiling_s2` (PR #693) and `g4_kickstart_scale` (PR #692): `w384l8` (`6×64`, `ffn=1536`, `bf16`) was strongest and cheapest per dollar across `w384l8`/`w512l8`/`w512l12`/`w768l8`, reaching `46.1% ± 6.5` vs `w160l8@u2000` in 800 from-scratch updates (`67.2% ± 8.4` vs own `u400`). In `g4_kickstart_scale`, two epochs on `w384l8` halved pre-fade speed (`205.8` vs `101.7 s/update`) and lost strength (`−10.9 ± 6.5 pp` between epoch arms on the same teacher deals, `44.5% ± 5.9` directly against the one-epoch arm).

## User-visible outcome

Anyone launching the standing TLA trophy recipe (`manabot/recipes/tla_trophy.py`) or deriving a new trial from `experiments/tla_trial_template.py` immediately trains the stabilized `tla-v3` hero architecture by default:

- `ModelConfig`: `hidden_dim=384`, `attention_layers=8`, `num_attention_heads=6` (`head_dim=64`, validated by `validate_training_model`), `attention_feedforward_dim=1536` (`4×` width; `24,624,770` / `24.62M` parameters on current `WORLD_SETUP`), `value_aggregation="masked_mean"`, `focus_film=True`, `stream_norm=True`, `attention_qk_norm=True` (default `attention_qk_norm_scale=1.3`).
- `DampedPolicyLearning`: `tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`, `epochs=1`, `logit_z_loss=1e-4`, `IterationSchedule(steps=2000, reference_steps=10_000)`.
- `precision`: `recommended_training_precision(config.device, model, backend=config.backend)` — verified to select `bf16` on Torch CUDA and MLX/MPS, and `float32` on Torch CPU and Torch MPS.
- `RECIPE_VERSION`: `"tla-v3"` in `manabot/recipes/tla_trophy.py`. The template pins `COMPARISON = "tla-v2"` separately, and the ledger records that comparison's retained controls.
- PR #697 replaces the `"Hold the w384l8 TLA promotion trial until Colab capacity clears"` placeholder title and body with the direct `tla-v3` promotion description.

## Choices made for review

1. **`epochs=1`** (passed over: `tla-v2`'s `2`). `g4_kickstart_scale` (PR #692) found `epochs=2` on `w384l8` slower (`205.8` vs `101.7 s/update` pre-fade) and weaker (a `−10.9 ± 6.5 pp` difference between epoch arms on the same teacher deals); PRs #691/#693 ran `w384l8` at `epochs=1`.
2. **`RECIPE_VERSION = "tla-v3"`; trials compare against the retained `tla-v2` comparison by explicit name** (pass 3 replaces the pass-1 `tla-v3` alias cohort). `COHORTS` registers each `Cohort` once keyed by `Cohort.version`; once a report uses a comparison version its pins never change; future `w384l8` controls get a new comparison version (see Deferred).
3. **Delete the superseded gatekeeping trial files** (`experiments/tla_w384l8_promotion.py`, its report, its 3 lines in `tests/eval/test_experiment_files.py`). Its declaration stays at commit `688105579`; the ledger's `tla-v3` notes and the PR body name that commit and the queued Etude runs `tla_w384l8_promotion/w384l8-qk@4090{1,2}` for later recovery.
4. **Template demonstrates the retained-control comparison, not an isolated epoch effect** (passed over: adding a matched one-epoch `w384l8` arm to the template). Keeps the first launch runnable on existing pins; the docstring and docs say what the report actually compares and how to isolate one factor. Mark for `ship-review`.

## Settled reviews

0c1eb438f, b8b58524b, daedd8783 and b5d7cdf38 are settled by passes 1–4: explicit template comparison (`COMPARISON = "tla-v2"`), no `tla-v3` alias, separate recipe and comparison ledger tables, distinct control seeds per checkpoint grid, `Report.include` selects whole jobs, LARGE equal-time reading labeled diagnostic, recovery docs launch from the recorded revision, `etude report --open`.

Passes: 1 `a16ff8458` (promote, retire gatekeeping trial) · 2 `fac64e62d` (pin comparison literal, teacher, ledger citations) · 3 `d1ff3452a` (helpers require a comparison) · 4 `c1b384bbd` (split ledger tables; three-control fixture under `tla-v3`).

Passes 5–16 (`3eb8b9049` … `b33fb2971`) confirmed by review `8bcf86c67`. Pass 17 `10112a79d`: endpoint readout reads seeds from the declared `TrainingJob`; the frozen control run is row identity through continuation.

Pass 18 `d4af90325` resolves review `37f321471`: scheduling and readout share the declared roster (`candidate_roster()`), mark seeds with competing learner roots `ambiguous-training-line`, and preserve match keys and continuation coverage.

Pass 19 `d2897fc71` resolves review `2a177bbcb`. The recorded launch config binds learner roots, and the last save at the preset's final update supplies the equal-update schedule, heuristic top-up, anchors and endpoint readout.

Review `f6d89fc4c` (realign 20): both `Fix here` findings deferred, not scheduled. Nineteen passes have each closed one provenance gap and the next review found another; the promised recipe, template and docs have been done since pass 1, and the plan's rule since pass 15 sends evaluation-infrastructure findings to File Task unless they break promised behavior. Neither does: (1) a same-config root from another source revision can be seated, but fixing it needs the run-address binding design already deferred below; (2) archived trial curves on the report page are unlabeled progress history, while the written endpoint readout (the documented source for a finding) already selects one root. Mark both for ship-review.

## Next: ship-review

Further evaluation infrastructure findings default to File Task unless they break this branch's promised behavior.

## Source of truth

- `manabot/recipes/tla_trophy.py` — `RECIPE_VERSION` and standing settings (`epochs=1`, `logit_z_loss=1e-4`, `w384l8` model with `attention_qk_norm=True`).
- `manabot/recipes/tla_trophy_cohort.py` — `COHORTS`, frozen pins and the `HEURISTIC_ARCHIVE` registry.
- `manabot/eval/tla_control.py` — checkpoint scheduling and report declarations.
- `manabot/eval/tla_trophy_deals.py` — evaluation callback, crossed deals, and scoring source digest.
- `manabot/recipes/tla_trophy.md` — ledger row, `## Guard status (tla-v3)`, `## Notes on tla-v3` (written in `write-docs`).

## User-facing docs written (`write-docs`)

Read these before implementing Pass 1 so code, template docstring, and tests match the published contract:

- `docs/experiments.md` — `#the-standing-tla-recipe`, `#running-a-trial`, `#presets`, `#evaluations-against-the-frozen-cohort`, `#objective-and-guards`, `#promotion-top-up-and-pruning`.
- `manabot/recipes/tla_trophy.md` — `tla-v3` ledger row, `## Guard status (tla-v3)`, `## Notes on tla-v3`.
- `experiments/README.md` — `tla_trial_template` table row.

## Exclusions

- No dataclass default changes (MTG-629 owns them); `tests/public_api.json` and pinned pilot untouched.
- No new Colab runs; don't touch the queued `tla_w384l8_promotion` Etude runs.
- No MTG-566 work, no stride changes.

## Publish

PR #697 title and body describe the promotion and MEDIUM chart. At publication, add the standing equal-time qualification, the single archive registry, the catalog-covering scoring bundle and pass 10–12 verification to the body. Review order is in `scratch/tour.yaml`.

## Acceptance

```sh
uv run python -m pytest tests/training/test_tla_trophy_recipe.py tests/training/test_tla_trophy_cohort.py \
  tests/eval/test_tla_{control,endpoints,report,trophy_deals}.py tests/eval/test_experiment_files.py tests/test_package_boundaries.py \
  tests/model/test_pinned_pilot.py tests/test_public_api_contract.py -q \
&& uv run python scripts/public_api.py check \
&& uv run etude check experiments/tla_trial_template.py \
&& uv run python -c "
from experiments.tla_trial_template import COMPARISON
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import cohort
s = tla_trophy.settings(tla_trophy.Config())
print(tla_trophy.RECIPE_VERSION, s.model.hidden_dim, s.model.attention_layers, s.model.num_attention_heads, s.model.attention_feedforward_dim, s.model.attention_qk_norm, s.learning.logit_z_loss, s.learning.epochs, s.precision, COMPARISON, len(cohort(COMPARISON).medium))
"
```

Results: pass 1 (`a16ff8458`) ran the full acceptance command (153 passed, one MLX-only skip), the settings probe (`tla-v3 384 8 6 1536 True 0.0001 1 bf16 tla-v2 2`, 24,624,770 parameters; bf16 on Torch CUDA and MLX/MPS, float32 on Torch CPU/MPS) and a local one-update smoke through eval and report. Passes 2–14 ran focused suites; their environment digests are recorded in the ledger by revision.

Pass 15 (`152d4f27e`): 62 focused tests passed. A three-leg timeout stays inspectable and contributes no score; replaying the exact key from a fresh run supplies the complete deal; a cross-family fixture uses the latest delivery's receipt. DuckDB selected 640 endpoint deliveries from 12,800 synthetic matches in 45 ms. Standing identity `e56d32a8804110a6d7b3ad048556b053155a24fc438cd6c98c1dc44ac5ee9501`; throughput source digest `449a4a45…3328ce`, identity `e3221faa…705c47`.

Pass 16 (`b33fb2971`): 45 tests passed in `tests/eval/test_tla_control.py`. Ruff lint and format checks, `git diff --check` and `etude check experiments/tla_trial_template.py` passed. The standing environment identity was `e56d32a8…5ee9501`. Full acceptance goes to CI.

Pass 17 (`10112a79d`): eight endpoint readout tests passed, including complete deliveries for seed 40903 in both families, missing and omitted seeds, and equal-time rows that acquire u250 pins after continuation. The recovery listing ran against an empty local store. Ruff, `git diff --check` and `etude check experiments/tla_trial_template.py` passed. The standing environment identity remains `e56d32a8…5ee9501`.

Pass 18 (`d4af90325`): 49 focused tests passed. The roster fixture preserves admitted match keys in all four families. The competing-root fixture retains a stored score and verifies the other seed's linked continuation in both endpoint families. Ruff, `git diff --check` and `etude check experiments/tla_trial_template.py` passed. The populated CLI check listed nine tournaments with one eligible checkpoint each. Standing environment `e56d32a8804110a6d7b3ad048556b053155a24fc438cd6c98c1dc44ac5ee9501`. Full acceptance goes to CI.

Pass 19 (`d2897fc71`): 57 focused tests passed across the evaluator and cohort fixtures. An incompatible same-name root leaves the intended launch's match keys and delivered score readable. Separate fixtures exercise the declared smoke config, compatible retries, a linked continuation with a changed target, and repeated final saves. Ruff lint and format checks, `git diff --check` and `etude check experiments/tla_trial_template.py` passed. A populated CLI check with two configs listed nine tournaments with one eligible checkpoint each. Standing scorer digest `07800e71fea0f57da82c790f124f265acc5d155aae51bd497de66d6a22f3cf2c` and environment identity `e56d32a8804110a6d7b3ad048556b053155a24fc438cd6c98c1dc44ac5ee9501` matched pass 18. Full acceptance goes to CI.

Compress: 58 focused recipe, schedule, endpoint, deal and report tests passed. All 38 evaluator test functions were retained across the split.

## Done when

Recipe defaults to stabilized `w384l8` at `tla-v3`; cohort registered once with retained pins; ledger, template and docs describe the direct promotion and real comparison; gatekeeping files gone; acceptance passes; PR #697 copy replaced.

## Deferred findings

- **Saved-config migration when library defaults change** — owned by MTG-629 (review finding 5); this recipe keeps promoted values explicit.
- **Stored receipt for the completed `l4_depth_stabilizers` eval** (`+9.4 ± 8.8`, `144–112`) — lands with PR #691; then update the ledger citation.

- **Dedicated `w384l8` controls.** When `w384l8` MEDIUM runs exist (e.g. harvested `tla_w384l8_promotion/w384l8-qk@4090{1,2}`), pin them under a new comparison version. Needs Colab runs and a small PR.
- **Direct `tla-v3` vs `tla-v2` score and full-run guards** (RSS, reserved VRAM, saturation at u351–400). Needs the above runs.
- **Long-horizon saturation ceiling** for LARGE verification — needs matching LARGE runs; until then the ledger labels ceilings MEDIUM-derived.
- **Which interrupted-game reasons let standing scoring retry the same four-leg deal** (review 320ffd2a7 question). Pass 15 counts and documents recovery; automatic retry policy is a separate design.
- **Fixed scoring backend per comparison** — open question (Pass 13/14): pool local and rented targets only after a parity check; a comparison that needs one backend declares it before scoring under a fresh environment (passed over: hard-coding a target into `Deal`, which strands pending keys).
- **Etude passes the declared Environment to batch callbacks** (File Task; review 0bfb31aba finding 1). Lets `tla_trophy_deals.play_batch` admit source bundle, loaded catalog, corpus and rules-build provenance before any scorer call; fixture should reject a same-catalog stale-rules worker and accept a corrected one under the same pending key. Keep extension bytes as evidence only (platform builds differ).
- **Deliver Environment to batch workers / experiment-scoped learner identity** — re-confirmed File Task by review `37f321471`.
- **Etude learner identity includes experiment** (File Task; review a9c64ca90 finding 4). Temporary-store probe: candidate and archived control both trained as `screen-ep2@40901`, scored at u100; compiled data held both scores, one training run, zero curve marks. Carry experiment through SDK tournament selections and placement keys; fixture draws both. Unique job names across experiments rejected (leaks an Etude constraint into every trial).
- **Etude learner-line selector** (File Task; review 3c41058d0 finding 5) — `Matches`/`Include` scoped to experiment + tournament + learner line so a comparison's heuristic chart draws only pinned runs. Etude 0.5.1 also keeps the first tournament when two included sources share a name. Scope selections by experiment to preserve both sources, then switch `control_report()` to exact pins.
- **Bind each seed to its submitted Etude root** (reviews `2a177bbcb`, `f6d89fc4c` finding 1). Config JSON equality admits a root from another source revision: `tla_trial_template` derives the model in code, so the same config named `w160l8` on the base revision; `eval_jobs` rebuilds `training_jobs()` without the revision. Temporary-store probe: an older 40902 root with identical config was seated for 160 equal-update deals per control; adding an older 40901 root after one scored deal turned that row `ambiguous-training-line`. Proposed: admit from Etude's frozen submission (source pin) and carry run addresses in the declaration when retries are possible; fixture with two revisions, absent seed, same-seed retry after delivery, linked continuation, all four families. Choices after scores are visible stay exploratory.
- **Label archived trial curves as progress history** (review `f6d89fc4c` finding 2). With an empty current schedule the page still draws an ineligible root's equal-time point. Small title change in `control_report()` (`manabot/eval/tla_control.py:687-707`); exact root selection waits on the Etude learner-line selector.
- **Template with matched baseline arm** if researchers want isolated-factor claims by default (choice 4 alternative).
