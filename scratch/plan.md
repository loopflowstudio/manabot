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

## Settled reviews

0c1eb438f, b8b58524b, daedd8783 and b5d7cdf38 are settled by passes 1–4: explicit template comparison (`COMPARISON = "tla-v2"`), no `tla-v3` alias, separate recipe and comparison ledger tables, distinct control seeds per checkpoint grid, `Report.include` selects whole jobs, LARGE equal-time reading labeled diagnostic, recovery docs launch from the recorded revision, `etude report --open`.

Passes: 1 `a16ff8458` (promote, retire gatekeeping trial) · 2 `fac64e62d` (pin comparison literal, teacher, ledger citations) · 3 `d1ff3452a` (helpers require a comparison) · 4 `c1b384bbd` (split ledger tables; three-control fixture under `tla-v3`).

## Concept review 910cc864d (of `9e39772e9`) — findings

1. **Heuristic provenance lives on the cohort, not the run** (Fix here → Pass 5). `Cohort.heuristic_version` labels every control's tournaments; `TLA_V2` copies `LARGE_40902` with `heuristic_tournaments=()` so one run carries two accounts. `tla_control.py:349-367` includes all tournaments when the cohort label matches; an offline mixed `tla-v1`/`tla-v2` roster under a `native-v4` label overlaid both.
2. **`RECIPE_VERSION` lives in the comparison registry** (Fix here → Pass 5). The recipe module owns the settings; the label belongs beside `tla_trophy.settings()`. `docs/experiments.md` also says the recipe "uses" a comparison although training has no comparison input.
3. **Report recovery fixture contradicts Etude** (Fix here → Pass 5). `tests/eval/test_tla_control.py:810-831` stores each family's matches separately; with the locked Etude SDK an offline probe stored all 40 shared matches only under equal time and both panels drew all eight points. `docs/experiments.md:395-408` wrongly says the equal-update panel can be empty and asks readers to reconstruct it.
4. **PR #697 copy** (Fix at publish) — still says `tla-v2` is standing and links the removed report. Describe the one-epoch recipe, the retained `tla-v2` comparison, pending scores/guards; link archived declaration `68810557954e` and report `e699c4fc8`; the template's two-epoch example verifies nothing about the promoted default.
5. **Legacy saved defaults** — MTG-629 (Deferred).

Review questions, resolved by recommended direction (marked for `ship-review`):

- Mixed-heuristic comparison: overlay the compatible controls' evaluations and name the omitted runs. Passed over: candidate-only heuristic curve whenever any control lacks one — discards usable evidence.
- LARGE saturation ceiling: keep the comparison's `MEDIUM`-derived ceilings, labeled as such in the ledger; a long-horizon ceiling needs LARGE runs (Deferred).

## Pass 5 — next: per-run heuristic evidence, recipe-owned version, single-delivery report fixture

One 30–50 minute pass:

- `ControlRun` records its heuristic evaluations as (version, tournament names) — e.g. a small `HeuristicEvaluation` record — replacing `heuristic_tournaments` and `Cohort.heuristic_version`. `LARGE_40902` carries its `native-v3` evaluation once; `TLA_V2` reuses it unmodified (drop the `replace(...)`). Preserve every comparison ID, pin, tournament and seating name already in evidence.
- `tla_control.py` builds overlay `Include`s only from evaluations matching `HEURISTIC_VERSION`, keeps every pinned job for head-to-head/guards, and the report text names controls without a compatible evaluation. Record whether the evaluator environment digest moves (it hashes `tla_control.py`).
- Move `RECIPE_VERSION` to `manabot/recipes/tla_trophy.py`; update the template, tests, `.lf/qa/training.md:535`, `docs/experiments.md` (recipe row records the comparison available at promotion; the trial chooses its comparison).
- Ledger: heuristic version per run in the comparison table; ceilings labeled `MEDIUM`-derived.
- Tests: mixed-heuristic offline roster yields the full head-to-head roster and a same-heuristic-only overlay; report fixture stores shared matches once (equal-time first) and asserts both panels draw every candidate checkpoint. Rewrite `docs/experiments.md:395-408`: both panels read shared results; gaps mean unplayed matches.
- Rerun Acceptance and record results.

Teaches: whether per-run evidence removes the cohort-level label without touching frozen identities; whether the evaluator digest moves.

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

## Publish

Replace PR #697's placeholder title and body (finding 4). Suggested title: “Promote stabilized w384l8 to the standing TLA trophy recipe.” Review order: `scratch/tour.yaml`.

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

Results at `c1b384bbd`:

- 155 tests passed and one skipped. Public API, Ruff lint and format, and Etude declaration checks passed. The settings probe returned `tla-v3 384 8 6 1536 True 0.0001 1 bf16 tla-v2 2`.
- The offline fixture scheduled 160 deals for each of six candidate-control pairs in both scoring families. The evaluator pairs by update or active training time, and its source digest is unchanged.

## Done when

Recipe defaults to stabilized `w384l8` at `tla-v3`; cohort registered once with retained pins; ledger, template and docs describe the direct promotion and real comparison; gatekeeping files gone; acceptance passes; PR #697 copy replaced.

## Deferred findings

- **Saved-config migration when library defaults change** — owned by MTG-629 (review finding 5); this recipe keeps promoted values explicit.
- **Stored receipt for the completed `l4_depth_stabilizers` eval** (`+9.4 ± 8.8`, `144–112`) — lands with PR #691; then update the ledger citation.

- **Dedicated `w384l8` controls.** When `w384l8` MEDIUM runs exist (e.g. harvested `tla_w384l8_promotion/w384l8-qk@4090{1,2}`), pin them under a new comparison version. Needs Colab runs and a small PR.
- **Direct `tla-v3` vs `tla-v2` score and full-run guards** (RSS, reserved VRAM, saturation at u351–400). Needs the above runs.
- **Long-horizon saturation ceiling** for LARGE verification — needs matching LARGE runs; until then the ledger labels ceilings MEDIUM-derived.
- **Template with matched baseline arm** if researchers want isolated-factor claims by default (choice 4 alternative).
