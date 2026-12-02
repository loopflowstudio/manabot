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
- `RECIPE_VERSION`: `"tla-v3"` in `manabot/recipes/tla_trophy_cohort.py`. The template pins `COMPARISON = "tla-v2"` separately, and the ledger records that comparison's retained controls.
- PR #697 replaces the `"Hold the w384l8 TLA promotion trial until Colab capacity clears"` placeholder title and body with the direct `tla-v3` promotion description.

## Choices made for review

1. **`DEFAULT_EPOCHS = 1`** (passed over: `tla-v2`'s `2`). `g4_kickstart_scale` (PR #692) found `epochs=2` on `w384l8` slower (`205.8` vs `101.7 s/update` pre-fade) and weaker (a `−10.9 ± 6.5 pp` difference between epoch arms on the same teacher deals); PRs #691/#693 ran `w384l8` at `epochs=1`.
2. **`RECIPE_VERSION = "tla-v3"`; trials compare against the retained `tla-v2` comparison by explicit name** (pass 3 replaces the pass-1 `tla-v3` alias cohort). `COHORTS` registers each `Cohort` once keyed by `Cohort.version`; once a report uses a comparison version its pins never change; future `w384l8` controls get a new comparison version (see Deferred).
3. **Delete the superseded gatekeeping trial files** (`experiments/tla_w384l8_promotion.py`, its report, its 3 lines in `tests/eval/test_experiment_files.py`). Its declaration stays at commit `688105579`; the ledger's `tla-v3` notes and the PR body name that commit and the queued Etude runs `tla_w384l8_promotion/w384l8-qk@4090{1,2}` for later recovery.
4. **Template demonstrates the retained-control comparison, not an isolated epoch effect** (passed over: adding a matched one-epoch `w384l8` arm to the template). Keeps the first launch runnable on existing pins; the docstring and docs say what the report actually compares and how to isolate one factor. Mark for `ship-review`.

## Concept review (0c1eb438f) — settled in pass 1

Template/docs describe the retained-control comparison; one `COHORTS` registration; reruns use recorded revision; guard evidence cited per workload; promoted values explicit in `settings()` (MTG-629 owns dataclass defaults); precision is backend-dependent.

## Concept review (b8b58524b) — settled in pass 2 (`fac64e62d`)

Template pins its comparison literal; teacher bound directly to `LARGE_40902.player(2000)`; ledger cites PR #691's interim reading (`+7.0 ± 8.6`, crosses zero) and attributes G4's `−10.9 ± 6.5 pp` to epoch arms on shared teacher deals; guide no longer promises one-change `tla-v2` trials.

## Concept reviews daedd8783, b5d7cdf38 — findings by substance

Settled by Pass 3 (`d1ff3452a`): comparison is explicit (`COMPARISON = "tla-v2"`), no `tla-v3` alias, direct adoption records pending guards.

Review `b5d7cdf38` (of `2552a02da`):

1. **Recipe and comparison versions still coupled in checks** (Fix here → Pass 4). `tests/training/test_tla_trophy_cohort.py` requires every `COHORTS` key to be a recipe ledger row and every control roster's seeds to equal `preset.seeds`. A new comparison (e.g. three verified `w384l8` seeds) while `tla-v3` stays the recipe fails both; reproduced offline with synthetic entries.
2. **Overlay scope** (docs fixed in this realign) — `Report.include` selects whole jobs (`run.split("@")[0]`); guide now says so and reads guards from pinned runs.
3. **LARGE equal-time claim** (docs fixed) — preset table calls the solo-vs-packed equal-time reading diagnostic.
4. **Recovery instructions** (docs fixed) — LARGE follow-up branches from the launch revision and launches that commit; scored trials evaluate from their recorded checkout. `etude report --serve` (rejected by installed CLI) → `--open` in `docs/experiments.md`, `README.md`, `experiments/README.md`.
5. **PR #697 copy** (Fix at publish) — describe one-epoch standing recipe, retained `tla-v2` comparison, pending scores/guards; link archived declaration `68810557954e` and report `e699c4fc8`; the template's two-epoch example verifies nothing about the promoted default.
6. **Legacy saved settings** — MTG-629; see Deferred.

## Pass 3 — complete (`d1ff3452a`)

Trial helpers require a comparison; template uses `tla-v2`; duplicate `tla-v3` registration removed. Editing `tla_control.py` rolls the evaluator digest; scored trials extend from their recorded revision.

## Pass 4 — next: give each version one owner

Deliver, in one pass:

- `manabot/recipes/tla_trophy.md`: recipe rows keep a "comparison" cell naming a registered comparison; add a separate comparison list/table (one row per `COHORTS` entry: version, pinned MEDIUM/LARGE runs with revisions, anchors, ceilings, heuristic version) so a comparison can exist without a same-named recipe row. Move the control-run columns there rather than duplicating them.
- `tests/training/test_tla_trophy_cohort.py`: check (a) every recipe row's comparison is in `COHORTS`, (b) `RECIPE_VERSION` has a recipe row, (c) every `COHORTS` entry has exactly one comparison row whose runs equal its pins, (d) each control's checkpoint grid matches its preset and seeds are distinct — not equal to `preset.seeds`. Verify nothing in `tla_control.py` scheduling relies on control seeds equalling candidate seeds (if it pairs by seed, keep that and say so in the test name instead).
- Add one offline test registering a synthetic three-seed comparison (monkeypatched `COHORTS`) that passes the checks and schedules via `control_evaluations` while `RECIPE_VERSION` stays `tla-v3`.
- Teaches: whether the ledger/test split is clean enough that pinning harvested `w384l8` controls later is a pins-only PR.

Acceptance: the block below plus the new test.

## Source of truth

- `manabot/recipes/tla_trophy.py` — standing settings (`DEFAULT_EPOCHS = 1`, `DEFAULT_LOGIT_Z_LOSS = 1e-4`, `w384l8` model with `attention_qk_norm=True`).
- `manabot/recipes/tla_trophy_cohort.py` — `RECIPE_VERSION`, single `COHORTS` registration.
- `manabot/eval/tla_control.py` — scheduling/report helpers; hashed into the evaluator environment.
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

## Pass 1 — complete (`a16ff8458`)

Promoted stabilized `w384l8`, registered `tla-v3` on retained pins, retired gatekeeping trial. Review order: `scratch/tour.yaml`.

At publish, replace PR #697's placeholder title and body. Suggested title: “Promote stabilized w384l8 to the standing TLA trophy recipe.” The ledger provides the exploratory evidence, retained controls and anchor, pending comparisons and guards, and the historical trial's recovery pointers.

## Acceptance

```sh
uv run python -m pytest tests/training/test_tla_trophy_recipe.py tests/training/test_tla_trophy_cohort.py \
  tests/eval/test_tla_control.py tests/eval/test_experiment_files.py tests/test_package_boundaries.py \
  tests/model/test_pinned_pilot.py tests/test_public_api_contract.py -q \
&& uv run python scripts/public_api.py check \
&& uv run etude check experiments/tla_trial_template.py \
&& uv run python -c "
from experiments.tla_trial_template import COMPARISON
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import RECIPE_VERSION, cohort
s = tla_trophy.settings(tla_trophy.Config())
print(RECIPE_VERSION, s.model.hidden_dim, s.model.attention_layers, s.model.num_attention_heads, s.model.attention_feedforward_dim, s.model.attention_qk_norm, s.learning.logit_z_loss, s.learning.epochs, s.precision, COMPARISON, len(cohort(COMPARISON).medium))
"
```

Results at `a16ff8458`:

- 153 tests passed. One MLX-only boundary test skipped. Public API and Ruff checks passed.
- Etude accepted both `MEDIUM` seeds. The settings probe selected bf16 on Torch CUDA and MLX/MPS, and float32 on Torch CPU and MPS. The model had 24,624,770 parameters.
- Etude's launcher smoke entered GitHub source freezing before starting the job. The fetch was stopped before publication. The same smoke config through local `etude train` saved raw checkpoints at u0 and u1 with zero nonfinites and rejected steps. Using that temporary store, `etude smoke --step eval --step report` passed 32 heuristic games and built the report. The direct Colab comparison and full-run guards remain open.

Results at `fac64e62d`:

- 154 tests passed and one MLX-only test skipped. Public API, Ruff lint and format, and Etude declaration checks passed.
- The default settings probe returned `tla-v3 384 8 6 1536 True 0.0001 1 bf16 2`. The evaluation environment's hashed source files are byte-identical to the start of Pass 2.

Results at `d1ff3452a`:

- 154 tests passed and one skipped. Public API, Ruff lint and format, and Etude declaration checks passed.
- The default settings probe returned `tla-v3 384 8 6 1536 True 0.0001 1 bf16 tla-v2 2`. Etude accepted both candidate seeds.

## Done when

Recipe defaults to stabilized `w384l8` at `tla-v3`; cohort registered once with retained pins; ledger, template and docs describe the direct promotion and real comparison; gatekeeping files gone; acceptance passes; PR #697 copy replaced.

## Deferred findings

- **Saved-config migration when library defaults change** — owned by MTG-629 (review finding 5); this recipe keeps promoted values explicit.
- **Stored receipt for the completed `l4_depth_stabilizers` eval** (`+9.4 ± 8.8`, `144–112`) — lands with PR #691; then update the ledger citation.

- **Dedicated `w384l8` controls.** When `w384l8` MEDIUM runs exist (e.g. harvested `tla_w384l8_promotion/w384l8-qk@4090{1,2}`), pin them under a new comparison version. Needs Colab runs and a small PR.
- **Direct `tla-v3` vs `tla-v2` score and full-run guards** (RSS, reserved VRAM, saturation at u351–400). Needs the above runs.
- **Template with matched baseline arm** if researchers want isolated-factor claims by default (choice 4 alternative).
