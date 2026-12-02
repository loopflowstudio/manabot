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

1. **`DEFAULT_EPOCHS = 1`** (passed over: `tla-v2`'s `2`). `g4_kickstart_scale` (PR #692) found `epochs=2` on `w384l8` slower (`205.8` vs `101.7 s/update` pre-fade) and weaker (`-10.9 ± 6.5 pp` vs teacher); PRs #691/#693 ran `w384l8` at `epochs=1`.
2. **`RECIPE_VERSION = "tla-v3"` whose comparison cohort reuses the retained `tla-v2` MEDIUM and `tla-v1` LARGE pins** (passed over: staying at `tla-v2`, or `medium=()`, which breaks `tla_control` and the template). Register it once: `COHORTS` built from a tuple of `Cohort`s keyed by `Cohort.version`, with `tla-v3 = replace(tla_v2, version="tla-v3")` sharing the immutable pin data. Once a report uses a comparison version, its pins never change; future `w384l8` controls get a new comparison version (see Deferred).
3. **Delete the superseded gatekeeping trial files** (`experiments/tla_w384l8_promotion.py`, its report, its 3 lines in `tests/eval/test_experiment_files.py`). Its declaration stays at commit `688105579`; the ledger's `tla-v3` notes and the PR body name that commit and the queued Etude runs `tla_w384l8_promotion/w384l8-qk@4090{1,2}` for later recovery.
4. **Template demonstrates the retained-control comparison, not an isolated epoch effect** (passed over: adding a matched one-epoch `w384l8` arm to the template). Keeps the first launch runnable on existing pins; the docstring and docs say what the report actually compares and how to isolate one factor. Mark for `ship-review`.

## Concept review (0c1eb438f) — findings by substance

- **One-change promise is false under `tla-v3`.** Template (`epochs=2` on `w384l8`) vs retained controls (`w160l8`, `ep2`) differ in architecture and stabilizers, not epochs. Fix here: template docstring + `docs/experiments.md#the-standing-tla-recipe` / `#running-a-trial` / `#promotion-top-up-and-pruning` describe the opponents actually seated, that `tla-v3` was promoted directly from exploratory evidence (#691/#692/#693, per Jack's 2026-12-02 steer), and that isolating a factor needs its own matched arm.
- **Version boundary.** Replacing pins under an existing version silently mixes old and new opponents in equal-update curves (offline fixture: 70% → 65%). Fix here via choice 2's single registration; state the rule in docs.
- **Copied trial reruns load the checkout's recipe.** Literal `VERSION` keeps the comparison, not the training settings. Fix here in docs: rerun an old recipe at its recorded revision / Etude run.
- **Guard evidence across workloads.** Don't multiply `l4_ceiling_s2` reserved VRAM (`3.0 GB`) by the depth screen's allocated-memory increase (`+8–11%`). Ledger guard section cites each with its metric and setting; full-run `tla-v3` guards and direct `tla-v3` vs `tla-v2` score stay open (`—` / pending).
- **MTG-629 changes the dataclass defaults.** Keep the promoted values explicit in `settings()`; tests must **not** assert `ModelConfig().attention_qk_norm is False` or `logit_z_loss == 0` defaults — verify frozen experiments by their own settings instead.
- **Precision is backend-dependent.** bf16 on Torch CUDA; float32 on Torch CPU/MPS; bf16 on MLX/MPS. The acceptance probe on this Mac prints `float32`.

## Source of truth

- `manabot/recipes/tla_trophy.py` — standing settings (`DEFAULT_EPOCHS = 1`, `DEFAULT_LOGIT_Z_LOSS = 1e-4`, `w384l8` model with `attention_qk_norm=True`).
- `manabot/recipes/tla_trophy_cohort.py` — `RECIPE_VERSION`, single `COHORTS` registration.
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

## Pass 1 (next; ~40 min) — whole promotion

1. `tla_trophy.py`: `w384l8` (`hidden_dim=384`, `attention_layers=8`, `num_attention_heads=6`, `attention_feedforward_dim=1536`, `attention_qk_norm=True`, `validate_training_model`), `epochs=1`, `logit_z_loss=1e-4`, precision unchanged (`recommended_training_precision`).
2. `tla_trophy_cohort.py`: `RECIPE_VERSION = "tla-v3"`; `COHORTS = {c.version: c for c in (...)}` with `tla-v3` = `replace(tla-v2 cohort, version="tla-v3")`.
3. `tla_trophy.md`: `tla-v3` row (all control run IDs in column 7; deltas pending), guard section citing each measurement with its metric/setting, notes (direct promotion, retained controls, recovery pointer to `688105579`).
4. Template docstring + `docs/experiments.md` sections per the findings above.
5. Delete the gatekeeping trial files and their test entries.
6. Tests: `test_tla_trophy_recipe.py` (tla-v3 values; frozen `tla_aligned_bf16` `screen-ep2` and tla-v1 experiments by their own values; no default assertions), `test_tla_trophy_cohort.py` (`tla-v3`, shared pins, registry keyed by version), stale comment in `tests/eval/test_tla_control.py`.
7. Acceptance below; `ruff check` / `ruff format --check` on changed files.
8. At publish: replace PR #697's "Hold the w384l8 TLA promotion trial…" title/body.

Teaches: whether anything else reads `COHORTS` by literal or the dataclass defaults.

## Acceptance

```sh
uv run pytest tests/training/test_tla_trophy_recipe.py tests/training/test_tla_trophy_cohort.py \
  tests/eval/test_tla_control.py tests/eval/test_experiment_files.py tests/test_package_boundaries.py \
  tests/model/test_pinned_pilot.py tests/test_public_api_contract.py -q \
&& uv run python scripts/public_api.py check \
&& uv run etude check experiments/tla_trial_template.py \
&& uv run python -c "
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import RECIPE_VERSION, cohort
s = tla_trophy.settings(tla_trophy.Config())
print(RECIPE_VERSION, s.model.hidden_dim, s.model.attention_layers, s.model.num_attention_heads, s.model.attention_feedforward_dim, s.model.attention_qk_norm, s.learning.logit_z_loss, s.learning.epochs, s.precision, len(cohort().medium))
"
```

Expected last line on this Mac (Torch CPU): `tla-v3 384 8 6 1536 True 0.0001 1 float32 2` (bf16 on CUDA). Demo: `uv run etude smoke experiments/tla_trial_template.py` — one CPU update, zero nonfinites, `tla-v3` report builds.

## Done when

Recipe defaults to stabilized `w384l8` at `tla-v3`; cohort registered once with retained pins; ledger, template and docs describe the direct promotion and real comparison; gatekeeping files gone; acceptance passes; PR #697 copy replaced.

## Deferred findings

- **Dedicated `tla-v3` controls.** When `w384l8` MEDIUM runs exist (e.g. harvested `tla_w384l8_promotion/w384l8-qk@4090{1,2}`), pin them under a new comparison version rather than replacing `tla-v3`'s pins (open: own version vs next recipe version — recommended: own version on first use). Needs ~USD Colab runs + a small PR.
- **Direct `tla-v3` vs `tla-v2` score and full-run guards** (RSS, reserved VRAM, saturation at u351–400). Needs the above runs.
- **Template with matched baseline arm** if researchers want isolated-factor claims by default (choice 4 alternative).
