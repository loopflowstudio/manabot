# Plan: Promote stabilized `w384l8` to standing `tla-v3` hero recipe (MTG-628)

## Direction and quotes

Task brief (`MTG-628`):

> Promote w384l8 (hidden_dim=384, attention_layers=8, num_attention_heads=6, attention_feedforward_dim=1536, bf16) with QK-RMSNorm (qk_norm=True) and policy logit z-loss (logit_z_loss=1e-4) to the standing TLA trophy hero recipe (tla-v3) in manabot/recipes/tla_trophy.py.

Steer `099ce259-b692-424d-a110-ea931d4e3f77` (Jack Heart, 2026-12-01):

> Updated direction (Jack Heart, 2026-12-01): we ARE turning attention_qk_norm=True and logit_z_loss=1e-4 on by default directly in ModelConfig and DampedPolicyLearning (with explicit full JSON serialization and legacy from_checkpoint fill for older checkpoints, tracked in a separate fast code Task). Keep MTG-628 focused on promoting w384l8 (6x64, 23.9M, bf16) as the standing tla-v3 hero recipe with its 2-seed MEDIUM control cohort.

Steer `caf239b7-5897-4249-ab8a-3f0f2a028f78` (Jack Heart, 2026-12-02):

> Correction: do NOT wait for a gatekeeping Colab cohort before changing the default. Make w384l8 (hidden_dim=384, attention_layers=8, num_attention_heads=6, attention_feedforward_dim=1536, bf16) with attention_qk_norm=True and logit_z_loss=1e-4 the standing default hero recipe in manabot/recipes/tla_trophy.py NOW (updating tests/training/test_tla_trophy_recipe.py, tla_trophy_cohort.py/tla_trophy.md as needed so all tests pass without requiring new Colab runs first, and removing the 'Hold the trial' placeholder PR copy). Exact old recipes live at their git commits; we want proven wins turned on by default immediately.

Supporting evidence motivating immediate promotion:

- `l4_depth_stabilizers` @ `u200` (Draft PR #691; 256/256 matches, 32 held-out deals, 128 games/cell, 95% deal-clustered `t=2.040`): `w384l8-qk` beat `w384l8-base` by `+9.4 ± 8.8 pp` vs `native-v4` (`51.6%` vs `42.2%`, CI `[+0.6, +18.2]`) and `55.5% ± 7.1` H2H (`71-57`); pooled across 8L+12L `144-112` (`56.3%`) H2H, keeping `logit_z_loss` at `~5-6` vs `44-109` with `0` rejected steps.
- `l4_ceiling_s2` (PR #693) and `g4_kickstart_scale` (PR #692): `w384l8` (`6×64`, `ffn=1536`, `bf16`) was strongest and cheapest per dollar across `w384l8`/`w512l8`/`w512l12`/`w768l8`, reaching `46.1% ± 6.5` vs `w160l8@u2000` in 800 from-scratch updates (`67.2% ± 8.4` vs own `u400`). In `g4_kickstart_scale`, two epochs on `w384l8` halved pre-fade speed (`205.8` vs `101.7 s/update`) and lost strength (`-10.9 ± 6.5 pp` vs teacher, `44.5% ± 5.9` H2H).

## User-visible outcome

Anyone launching the standing TLA trophy recipe (`manabot/recipes/tla_trophy.py`) or deriving a new trial from `experiments/tla_trial_template.py` immediately trains the stabilized `tla-v3` hero architecture by default:

- `ModelConfig`: `hidden_dim=384`, `attention_layers=8`, `num_attention_heads=6` (`head_dim=64`, validated by `validate_training_model`), `attention_feedforward_dim=1536` (`4×` width; `24,624,770` / `24.62M` parameters on current `WORLD_SETUP`), `value_aggregation="masked_mean"`, `focus_film=True`, `stream_norm=True`, `attention_qk_norm=True` (default `attention_qk_norm_scale=1.3`).
- `DampedPolicyLearning`: `tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`, `epochs=1`, `logit_z_loss=1e-4`, `IterationSchedule(steps=2000, reference_steps=10_000)`.
- `precision`: `recommended_training_precision(config.device, model, backend=config.backend)` — verified to resolve to `"bf16"` on CUDA and `"float32"` on CPU and MPS.
- `RECIPE_VERSION`: `"tla-v3"` in `manabot/recipes/tla_trophy_cohort.py`, with a `tla-v3` cohort entry and matching ledger row in `manabot/recipes/tla_trophy.md`.
- PR #697 replaces the `"Hold the w384l8 TLA promotion trial until Colab capacity clears"` placeholder title and body with the direct `tla-v3` promotion description.

## Choices made for review

1. **`DEFAULT_EPOCHS = 1` (passed over: keeping `tla-v2`'s `DEFAULT_EPOCHS = 2`).**
   - `g4_kickstart_scale` (PR #692) directly compared `epochs=1` vs `epochs=2` on `w384l8` and found `epochs=2` both slower (`205.8` vs `101.7 s/update` pre-fade) and weaker (`-10.9 ± 6.5 pp` vs teacher, `44.5% ± 5.9` H2H). Both `l4_depth_stabilizers` (PR #691) and `l4_ceiling_s2` (PR #693) ran `w384l8` at `epochs=1`, and the earlier branch note (`scratch/questions.md`) also selected `epochs=1`. `tla-v2`'s `epochs=2` was tuned for the smaller `w160l8` model.
2. **Bump `RECIPE_VERSION = "tla-v3"` with `COHORTS["tla-v3"]` inheriting frozen `tla-v2` MEDIUM controls and `tla-v1` LARGE baseline until fresh `tla-v3` runs are recorded (passed over: keeping `RECIPE_VERSION = "tla-v2"`, or leaving `COHORTS["tla-v3"].medium` empty).**
   - Extending the exact precedent `COHORTS["tla-v2"]` already uses for `large` (`manabot/recipes/tla_trophy_cohort.py:511-514`), `COHORTS["tla-v3"]` retains `(V2_MEDIUM_40901, V2_MEDIUM_40902)` for `medium`, `(replace(LARGE_40902, heuristic_tournaments=()),)` for `large`, `(LARGE_40902.player(2000),)` for `anchors`/`teacher`, `CombatSaturationCeiling(attack=0.093, block=0.046)`, and `heuristic_version="native-v4"`.
   - Keeping `RECIPE_VERSION = "tla-v2"` would mislabel `tla-v3` trials and tournament tags; leaving `medium=()` empty would break `tla_control.control_evaluations`, `tla_control.control_report`, `tla_trial_template.py`, and `tests/training/test_tla_trophy_cohort.py`.
3. **Remove the superseded gatekeeping trial files (`experiments/tla_w384l8_promotion.py` and `experiments/reports/tla_w384l8_promotion.md`) from this PR (passed over: keeping a zero-run "Hold the trial / Keep `tla-v2`" report in the promotion PR).**
   - Both files were produced by the superseded `experiment` graph pass (`0` updates, `0` eval games, `$0.00` spent) and explicitly instruct not to update `tla_trophy.py`. Removing them aligns with `docs/experiments.md#promotion-top-up-and-pruning` and Jack Heart's instruction to remove the placeholder copy. Commit `68810557954e` stays in git history if the two queued Etude runs (`tla_w384l8_promotion/w384l8-qk@4090{1,2}`) are ever harvested or cancelled later.

## Source of truth

- Standing recipe settings: `manabot/recipes/tla_trophy.py` (`DEFAULT_MINIBATCH_ROWS = 256`, `DEFAULT_EPOCHS = 1`, `DEFAULT_LOGIT_Z_LOSS = 1e-4`, `settings()`).
- Standing version, presets, and control cohorts: `manabot/recipes/tla_trophy_cohort.py` (`RECIPE_VERSION = "tla-v3"`, `COHORTS["tla-v3"]`).
- Promotion history and guard status: `manabot/recipes/tla_trophy.md`.

## Affected surfaces and consumers

- `manabot/recipes/tla_trophy.py`: `settings()` constructs `w384l8` (`6×64`, `ffn=1536`, `attention_qk_norm=True`), `epochs=1`, `logit_z_loss=1e-4`, `precision=recommended_training_precision(...)`. `teacher_input()` continues to default to `RECIPE_VERSION` (`"tla-v3"`), resolving the retained `u2000` champion teacher.
- `manabot/recipes/tla_trophy_cohort.py`: `RECIPE_VERSION = "tla-v3"`; adds `COHORTS["tla-v3"]` inheriting `V2_MEDIUM_40901`, `V2_MEDIUM_40902`, `LARGE_40902` (with cleared `heuristic_tournaments`), `LARGE_40902.player(2000)`, `CombatSaturationCeiling(attack=0.093, block=0.046)`, and `heuristic_version="native-v4"`. `COHORTS["tla-v1"]` and `COHORTS["tla-v2"]` stay unchanged.
- `manabot/recipes/tla_trophy.md`: adds the `tla-v3` ledger row (naming all retained control run IDs in column 7 so `test_ledger_names_each_version_and_its_control_runs` holds), `## Guard status (tla-v3)`, and `## Notes on tla-v3` (documenting the direct promotion from `l4_depth_stabilizers`, `l4_ceiling_s2`, and `g4_kickstart_scale`, the retained control cohort pending dedicated `tla-v3` runs, and that larger stack/permanent strides remain deferred).
- `experiments/tla_trial_template.py`: no code change required; automatically inherits `tla-v3` settings and `VERSION = RECIPE_VERSION` (`"tla-v3"`), and its example `epochs=2` factor once again differs from the standing `epochs=1` default.
- `manabot/eval/tla_control.py`: no code change required; `control_evaluations()` and `control_report()` read `cohort(RECIPE_VERSION)` (`"tla-v3"`) and keep the exact evaluation `Environment.files` digest (`tla_trophy_cohort.py` is excluded from the digest).
- Frozen historical experiments (`experiments/tla_aligned_bf16.py`, `experiments/tla_learning_utilization.py`, `experiments/tla_trophies_colab.py`): untouched and verified bit-exact by tests.
- `tests/training/test_tla_trophy_recipe.py`: updated for `tla-v3` assertions, dataclass-default non-mutation checks (`ModelConfig().attention_qk_norm is False`, `DampedPolicyLearning(gradient="damped_policy").logit_z_loss == 0`), and frozen `tla-v2` (`tla_aligned_bf16` `screen-ep2`) + `tla-v1` retention checks.
- `tests/training/test_tla_trophy_cohort.py`: updated to assert `RECIPE_VERSION == "tla-v3"` and verify `tla-v1`, `tla-v2`, and `tla-v3` cohorts.
- `tests/eval/test_tla_control.py`: update stale `tla-v2` comment wording where `cohort()` now returns `tla-v3`; all assertions remain intact.
- `tests/eval/test_experiment_files.py`: remove the 3 `tla_w384l8_promotion` registration entries.
- `tests/test_package_boundaries.py` and `scripts/public_api.py check`: unaffected (verified `manabot/recipes/*` is outside `PUBLIC_MODULES` and no new backend imports are introduced).

## Absent and error states

- Unknown recipe version passed to `cohort(version)` / `control_evaluations(..., version=...)` / `teacher_input(version)`: raises `ValueError("no TLA trophy control cohort for ...")`.
- `SMALL` preset passed to `cohort().controls(SMALL)` / `control_evaluations` / `control_report`: raises `ValueError("tla-v3: small has no controls and supports no learning claim")`.
- Off-preset `updates` or `checkpoint_every` passed to `tla_trophy.training_job`: raises `ValueError`.
- Unaligned attention head width in derived trials calling `validate_training_model`: raises `ValueError`; `w384l8` (`6×64`) passes (`64 % 8 == 0`).
- CPU / MPS devices: `recommended_training_precision` returns `"float32"` (verified by probe); CUDA returns `"bf16"` (`hidden_dim=384 >= 160` and `head_dim=64 % 8 == 0`).
- No dedicated `tla-v3` control checkpoints yet: `COHORTS["tla-v3"]` explicitly serves the frozen `tla-v2` MEDIUM and `tla-v1` LARGE controls so trials still resolve verified `r2://` inputs, equal-time grids, `native-v4` heuristic overlays, and the kickstart teacher without failing.

## Operational boundary

- Two-slot Colab L4 memory & numerical guards (`≤ 24 GiB` RSS, `≤ 11 GiB` peak reserved VRAM, `0` rejected steps / nonfinites): `l4_ceiling_s2` measured `w384l8` at `3.0 GB` peak reserved VRAM (`116.7 s/update` packed two-wide), and `l4_depth_stabilizers` measured `+8–11%` peak CUDA memory (`~3.3 GB`) and `0` rejected steps / nonfinites for `w384l8-qk` (`attention_qk_norm=True`, `logit_z_loss=1e-4`), well inside the `11 GiB` VRAM ceiling.
- Evaluation environment identity: `test_promotion_preserves_the_evaluation_environment` guarantees editing `tla_trophy_cohort.py` does not invalidate stored evaluation match digests.
- Cost boundary: `$0.00` compute required to land this PR.

## Exclusions

- Do **not** change `ModelConfig.attention_qk_norm` or `DampedPolicyLearning.logit_z_loss` dataclass defaults in this PR (tracked in a separate fast code Task per Jack Heart's 2026-12-01 steer; keeps `tests/public_api.json` and `tests/model/test_pinned_pilot.py` untouched).
- Do **not** launch or wait on new Colab training or evaluation runs.
- Do **not** pull in MTG-566 (`value_lambda` / unfiltered critic / categorical WDL) or larger stack/permanent observation strides.
- Do **not** touch or cancel the already-queued Etude runs (`tla_w384l8_promotion/w384l8-qk@4090{1,2}` on commit `68810557954e`); leave them as an independent follow-up for pinning dedicated `tla-v3` MEDIUM controls when Colab capacity clears.

## What goes

- `experiments/tla_w384l8_promotion.py` — removed (superseded gatekeeping trial declaration with `0` completed updates).
- `experiments/reports/tla_w384l8_promotion.md` — removed (superseded "Hold the trial / Keep `tla-v2`" placeholder report).
- The 3 `tla_w384l8_promotion` lines in `tests/eval/test_experiment_files.py` — removed.
- `scratch/questions.md` — removed (reconciled into this plan).
- PR #697's `"Hold the w384l8 TLA promotion trial until Colab capacity clears"` title and body — replaced with the `tla-v3` promotion PR copy during `pr-publish` / `deliver`.
- Surviving data/behavior: `COHORTS["tla-v1"]`, `COHORTS["tla-v2"]`, all frozen experiment modules (`tla_aligned_bf16`, `tla_learning_utilization`, `tla_trophies_colab`), `ModelConfig`/`DampedPolicyLearning` dataclass defaults, `tests/public_api.json`, and `manabot/eval/tla_control.py` environment digests.

## Pass

Single end-to-end pass:

1. Update `manabot/recipes/tla_trophy.py` to `w384l8` (`6×64`, `ffn=1536`, `attention_qk_norm=True`), `DEFAULT_EPOCHS = 1`, and `DEFAULT_LOGIT_Z_LOSS = 1e-4`.
2. Update `manabot/recipes/tla_trophy_cohort.py` (`RECIPE_VERSION = "tla-v3"` and `COHORTS["tla-v3"]`) and `manabot/recipes/tla_trophy.md` (`tla-v3` ledger row, guard status, and notes).
3. Delete `experiments/tla_w384l8_promotion.py`, `experiments/reports/tla_w384l8_promotion.md`, and their entries in `tests/eval/test_experiment_files.py`.
4. Update `tests/training/test_tla_trophy_recipe.py`, `tests/training/test_tla_trophy_cohort.py`, and the stale comment in `tests/eval/test_tla_control.py`.
5. Run the acceptance check and demo below, plus `ruff check` / `ruff format --check` on changed files.
6. During `pr-publish` / `deliver`, replace PR #697's title and body so no `"Hold the trial"` placeholder copy remains.

## Acceptance check and demo

Run headless in the worktree:

```sh
uv run pytest \
  tests/training/test_tla_trophy_recipe.py \
  tests/training/test_tla_trophy_cohort.py \
  tests/eval/test_tla_control.py \
  tests/eval/test_experiment_files.py \
  tests/test_package_boundaries.py \
  tests/model/test_pinned_pilot.py \
  tests/test_public_api_contract.py -q \
&& uv run python scripts/public_api.py check \
&& uv run etude check experiments/tla_trial_template.py \
&& uv run python -c "
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import RECIPE_VERSION, cohort
s = tla_trophy.settings(tla_trophy.Config())
print(RECIPE_VERSION, s.model.hidden_dim, s.model.attention_layers, s.model.num_attention_heads, s.model.attention_feedforward_dim, s.model.attention_qk_norm, s.learning.logit_z_loss, s.learning.epochs, s.precision, len(cohort().medium))
"
```

Expected result:

- All pytest suites pass with zero failures.
- `public API matches tests/public_api.json`.
- `experiments/tla_trial_template.py: ok, as a first launch sees it (no stored runs)` listing both `MEDIUM` seeds (`40901`, `40902`).
- Final line prints: `tla-v3 384 8 6 1536 True 0.0001 1 bf16 2`.

Demo (shows the live recipe running one CPU self-play update end-to-end with the new stabilized `w384l8` model and writing a checkpoint):

```sh
uv run etude smoke experiments/tla_trial_template.py
```

Expected result: trains 1 CPU update of the stabilized `w384l8` (`attention_qk_norm=True`, `logit_z_loss=1e-4`) recipe with zero nonfinites or rejected steps, evaluates heuristic matches, and builds the `tla-v3` Etude report without error.

## Done when

- `manabot/recipes/tla_trophy.py` defaults to `w384l8` (`hidden_dim=384`, `attention_layers=8`, `num_attention_heads=6`, `attention_feedforward_dim=1536`, `bf16` on CUDA) with `attention_qk_norm=True`, `logit_z_loss=1e-4`, and `epochs=1`, while `ModelConfig` and `DampedPolicyLearning` dataclass defaults and frozen `tla-v1`/`tla-v2` experiments stay untouched.
- `RECIPE_VERSION` is `"tla-v3"`, `cohort()` resolves `COHORTS["tla-v3"]` with the retained incumbent controls and teacher, and `manabot/recipes/tla_trophy.md` records the `tla-v3` promotion row and notes.
- Superseded `"Hold the trial"` experiment files are removed and all recipe, cohort, control, experiment-discovery, package-boundary, pinned-pilot, and public-API tests pass without requiring new Colab runs.
- PR #697 carries accurate `tla-v3` promotion copy with no `"Hold the trial"` placeholder text remaining.
