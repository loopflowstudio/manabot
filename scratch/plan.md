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

1. **`DEFAULT_EPOCHS = 1`** (passed over: `tla-v2`'s `2`). `g4_kickstart_scale` (PR #692) found `epochs=2` on `w384l8` slower (`205.8` vs `101.7 s/update` pre-fade) and weaker (a `−10.9 ± 6.5 pp` difference between epoch arms on the same teacher deals); PRs #691/#693 ran `w384l8` at `epochs=1`.
2. **`RECIPE_VERSION = "tla-v3"`; trials compare against the retained `tla-v2` comparison by explicit name** (pass 3 replaces the pass-1 `tla-v3` alias cohort). `COHORTS` registers each `Cohort` once keyed by `Cohort.version`; once a report uses a comparison version its pins never change; future `w384l8` controls get a new comparison version (see Deferred).
3. **Delete the superseded gatekeeping trial files** (`experiments/tla_w384l8_promotion.py`, its report, its 3 lines in `tests/eval/test_experiment_files.py`). Its declaration stays at commit `688105579`; the ledger's `tla-v3` notes and the PR body name that commit and the queued Etude runs `tla_w384l8_promotion/w384l8-qk@4090{1,2}` for later recovery.
4. **Template demonstrates the retained-control comparison, not an isolated epoch effect** (passed over: adding a matched one-epoch `w384l8` arm to the template). Keeps the first launch runnable on existing pins; the docstring and docs say what the report actually compares and how to isolate one factor. Mark for `ship-review`.

## Settled reviews

0c1eb438f, b8b58524b, daedd8783 and b5d7cdf38 are settled by passes 1–4: explicit template comparison (`COMPARISON = "tla-v2"`), no `tla-v3` alias, separate recipe and comparison ledger tables, distinct control seeds per checkpoint grid, `Report.include` selects whole jobs, LARGE equal-time reading labeled diagnostic, recovery docs launch from the recorded revision, `etude report --open`.

Passes: 1 `a16ff8458` (promote, retire gatekeeping trial) · 2 `fac64e62d` (pin comparison literal, teacher, ledger citations) · 3 `d1ff3452a` (helpers require a comparison) · 4 `c1b384bbd` (split ledger tables; three-control fixture under `tla-v3`).

## Concept review 320ffd2a7 (of `61c58267e`)

Settled: passes 5–14 (`3eb8b9049` … `19e97a5c0`). Review confirms recipe, comparison, teacher, equal-time qualification, archive registry, shared held-out resolver (standing and throughput) and archived trial recovery.

### Pass 15 (next) — complete-deal endpoint readout, throughput identity, dated digests

Fix here, all three in one pass:

1. **Endpoint readout counts complete crossed deals.** Reproduction (review, temporary store, standing MEDIUM scheduler): one control's deal delivered four candidate losses, the other three wins and a timeout; both had Torch/CPU receipts; Etude reported delivered for both and the equal-time chart plotted 50%, though only one deal had four valid legs. Add one function beside the scheduler in `manabot/eval/tla_control.py` that takes the standing schedule's exact endpoint match keys, follows Etude's delivered match to its supplying run (not whichever run contains the key), and returns per seed × control: scheduled, delivered and complete deals (four valid scored legs, the arena's `EvaluationResult` whole-deal rule), the paired score over complete deals only, and the execution receipts of those same deals. Partial rows stay inspectable and never count. Tests: a same-target continuation with one delivered invalid leg; a pending match delivered from a different target. Replace the hand workflow in `docs/experiments.md#objective-and-guards` ("Scoring receipts") with this function, and document recovering an incomplete deal with original pins and seed. Do not change shared `pairing_result()` (other consumers keep replay-backed diagnostics). Review chart stays as progress diagnostic.
2. **Managed throughput identity covers its callback.** `experiments/eval_throughput.py` builds the pairing and forwards it but borrows `trophy_environment`'s digest, which omits it. Give the throughput environment `scoring_sources()` plus `experiments/eval_throughput.py`; standing identity stays independent of throughput-only edits. Test: editing the throughput file's bytes moves throughput identity and leaves standing identity.
3. **Date ledger digests by revision.** `manabot/recipes/tla_trophy.md` "Extending scored trials" lists `d7134ee6…` unqualified, but `19e97a5c0` changed it (standing now `e56d32a8…`). Label every retained digest with its revision and name the trial's own Etude declaration as authority for resuming; drop any unqualified "current" copy.

Convergence rule for later passes: the promotion itself landed in pass 1; passes 5–15 harden the evaluation it reports with. After pass 15, a review finding on evaluation infrastructure becomes Fix here only if it breaks promised behavior of this branch; otherwise it goes under Deferred.

## Source of truth

- `manabot/recipes/tla_trophy.py` — `RECIPE_VERSION` and standing settings (`DEFAULT_EPOCHS = 1`, `DEFAULT_LOGIT_Z_LOSS = 1e-4`, `w384l8` model with `attention_qk_norm=True`).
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
  tests/eval/test_tla_control.py tests/eval/test_experiment_files.py tests/test_package_boundaries.py \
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

Results at `3eb8b9049`:

- 156 tests passed and one MLX-only test skipped. Public API, Ruff lint and format, and Etude declaration checks passed. The settings probe returned `tla-v3 384 8 6 1536 True 0.0001 1 bf16 tla-v2 2`.
- The mixed-heuristic fixture keeps both controls in equal-update and equal-time scoring. The `LARGE` fixture stores shared matches only under equal time, and both panels draw every scheduled candidate checkpoint. Verified the frozen runs, pins, anchors, tournament names, and ceilings against the previous revision.
- The evaluator environment identity moved from `3d696791e96d56b11aab25d1dd4fb46223ef5ecdb8614c615c980f0fa55b2ade` to `d5085752f460b910faa2036861800f5ceecd8af85be6fa6945490c023e837938` because Etude hashes `tla_control.py`. Extend scored trials from their recorded revision.

Results at `209d2efee`:

- 157 tests passed and one MLX-only test skipped. Public API, Ruff lint and format, and Etude checks passed. The settings probe returned `tla-v3 384 8 6 1536 True 0.0001 1 bf16 tla-v2 2`.
- The synthetic report draws `screen-ep2@40901`, `@40902`, and `@40903` from the selected source tournament. A same-name tournament from an unselected experiment stays out of the chart. Equal updates and equal time seat the frozen `@40901` and `@40902` pins.
- Report-module edits keep the environment identity stable. Worker and pool-helper edits change it. The move gives new evaluations a source digest of `42b4a80e87632d6d8d079c05a0c6e93a31c523373241b16e9eaa5ed80e8eba6e`. Extend scored trials from their recorded revision.
- A one-update CPU training run used a temporary Etude store. `etude check --source` resolved 32 matches, then `etude smoke --step eval --step report` loaded `manabot.eval.tla_trophy_deals:play_batch`, completed all 32 heuristic matches, and built the report.

Results at `b99dd6c46`:

- 32 TLA comparison tests, 12 historical trophy declaration tests, and two package boundary tests passed. Ruff lint and format checks passed. The collision fixture keeps the first source's heuristic curve, names the omitted source, and retains both controls in equal-update and equal-time scheduling.
- Editing vector, scoring or native rules bytes changes the environment and preserves the match key. The checkout and its extracted source archive give the same fingerprint. Fresh scoring uses source digest `78da89e9cf512526f699545a2ee695c71c96de5680ade258884778447e095151` and environment identity `175e83aed4b1666291b5001e6a0b168b218b166068e388a37baafa9ad3b357d0` with this catalog and corpus. Extend scored trials from their recorded revision.
- The local one-update CPU smoke resolved 32 held-out matches. Etude completed all 32 matches in 106 seconds and rendered the report. Full acceptance suites are deferred to CI.

Results at `131d216b8`:

- 89 tests passed across the TLA evaluation, cohort, and package boundary files. One MLX-only test skipped. Ruff lint and format, `git diff --check`, and `etude check experiments/tla_trial_template.py` passed. Broader acceptance checks are deferred to CI.
- Offline fixtures reject a reordered corpus at both input locations before resolving a deal. Restoring the exact bytes recovers the same matchup and Etude match key. The rendered heuristic chart names the archive displaced by the candidate's base and endpoint tournaments. Both control pins still appear in the equal-update and equal-time schedules.
- Editing a Torch policy helper, native rules file or embedded setup changes the environment. Report edits keep it. The 537 scoring files hash identically in the checkout and extracted commit. Fresh source digest is `6783d69c249ba3ade7decfa929c51394a33685bf2ca8516ee06bef5b0bb64274`. Environment identity is `be9eb18e11a803ec386b36b65358e3568b4bb2ce702a2ba62a14840a372c8d8d` for this corpus and catalog. Extend scored trials from their recorded revision.
- An Etude CPU worker played one real held-out pairing with the pinned standing teacher and `native-v4` in 28 seconds. The stored match held four replay blobs and the loaded engine fingerprints. The smoke used a temporary store and measured software behavior.

Results at `c180b7c02`:

- 38 comparison and cohort tests and the evaluation-child import check passed. The report page names `float32 candidate, bf16 archive`. The matching-precision fixture and the candidate-tournament collision fixture omit the precision note. Ruff, `git diff --check`, and `etude check experiments/tla_trial_template.py` passed.
- The environment probe returned `be9eb18e11a803ec386b36b65358e3568b4bb2ce702a2ba62a14840a372c8d8d` before and after the edit.

Results at `872795f22`:

- 43 comparison and cohort tests passed, including conflicting versions and precisions in both control orders, distinct tournament precisions, and the MEDIUM source context and exact pins. Both compiled-page fixtures passed with their final equal-time titles. Ruff, `git diff --check`, and the Etude first-launch declaration check passed.
- The environment probe returned `be9eb18e11a803ec386b36b65358e3568b4bb2ce702a2ba62a14840a372c8d8d` before and after the edit.

Results at `8ef95c2ef`:

- 44 comparison and cohort tests passed. The registry rejects conflicting versions and precisions in either registration order. Two comparison versions sharing the same archive show the same precision label. The compiled MEDIUM and LARGE fixtures and a two-control LARGE declaration carry the same time qualification.
- Etude accepted both candidate seeds. Ruff lint and format and `git diff --check` passed. The environment probe returned `be9eb18e11a803ec386b36b65358e3568b4bb2ce702a2ba62a14840a372c8d8d` before and after the edit. A revision comparison confirmed frozen checkpoint pins, archived scoring settings, anchors, and saturation ceilings.

Results at `72102c221`:

- 49 focused tests passed across TLA comparisons, cohorts, card evidence delivery and replay, evaluation-child imports, and the Elemental declaration. The compiled archive fixture places `scored@40901` and excludes the completed `unrelated@40901` job. Etude accepted both candidate seeds. Ruff lint and format and `git diff --check` passed. The full acceptance suite goes to CI.
- Byte changes in policy catalog admission, the learning schema, and card evidence scoring change the environment while preserving the match key. Report and card scheduling edits keep the identity. The checkout and extracted commit match for all 535 scoring files. Fresh source digest is `bff047de140c73cdd04e471aeaedb0522e7075053651f0de9099184ca9f6144b` and environment identity is `a7cabd3b7ccd43dabcf2b6a8fe3b2601cc01708c48e78e3cfed8f0668481af0b`. The ledger retains the previous values at `8ef95c2ef`.

Results at `608a6229f`:

- 51 focused tests passed. The worker rejected reordered corpus bytes from both checkout and delivery, kept each match's pool positions when a preceding pool was unsupported, and failed an unsupported selected pool without affecting another match. All 192 scheduled deals resolved to the same pools in the pinned 873-pool held-out split. Etude accepted both candidate seeds. Ruff lint and format and `git diff --check` passed. The full acceptance suite goes to CI.
- The receipt fixture stored Torch/CPU and simulated MLX/MPS for the same match key. A real Etude worker played one pinned-teacher match in 29 seconds and persisted the Torch/CPU receipt and engine fingerprint. Source digest is `d74a204f10b90284c31ee9eabc9f24a4b19206824502a7488c1f3e3f16908cc0` and environment identity is `d7134ee670e349ce08d183821156168e53200f1386a54187305cca1cb19489b6` for the pinned corpus and loaded catalog.

Results at `19e97a5c0`:

- 44 focused tests passed. Checkout and delivered fixtures retain the same decks in standing and throughput when an earlier pool is unsupported. Both reject a selected unsupported pool, recover its decks when supported, and reject reordered bytes. The resolver rejects negative and out-of-range positions. All 192 pinned pairings match the historical decks. Ruff lint, format for the changed resolver and consumers apart from pre-existing FDN formatting, `git diff --check`, and the Etude declaration check passed. Full acceptance goes to CI.
- The CPU vector and managed Torch/MPS throughput CLI smokes each completed one deal with generated weights and verified all four replays. Strength parity remains unmeasured.
- Standing scorer source digest is `07800e71fea0f57da82c790f124f265acc5d155aae51bd497de66d6a22f3cf2c` and environment identity is `e56d32a8804110a6d7b3ad048556b053155a24fc438cd6c98c1dc44ac5ee9501`. Fresh managed throughput uses that scorer digest under `eval-throughput`, with float32 environment identity `b51ef0f8b1f12a470dad3ac0ccc4bdfa66722a5bb874d26857b225b93de6dd1c`. Resuming older evidence uses its recorded revision.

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
- **Etude learner identity includes experiment** (File Task; review a9c64ca90 finding 4). Temporary-store probe: candidate and archived control both trained as `screen-ep2@40901`, scored at u100; compiled data held both scores, one training run, zero curve marks. Carry experiment through SDK tournament selections and placement keys; fixture draws both. Unique job names across experiments rejected (leaks an Etude constraint into every trial).
- **Etude learner-line selector** (File Task; review 3c41058d0 finding 5) — `Matches`/`Include` scoped to experiment + tournament + learner line so a comparison's heuristic chart draws only pinned runs. Etude 0.5.1 also keeps the first tournament when two included sources share a name. Scope selections by experiment to preserve both sources, then switch `control_report()` to exact pins.
- **Template with matched baseline arm** if researchers want isolated-factor claims by default (choice 4 alternative).
