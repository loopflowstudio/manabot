# TLA trophy recipe promotion ledger

Version history for the standing TLA trophy recipe
([`manabot/recipes/tla_trophy.py`](tla_trophy.py)) and its frozen control
cohorts ([`manabot/recipes/tla_trophy_cohort.py`](tla_trophy_cohort.py)).
Promotion rules, presets, objective, and guards live in
[The standing TLA recipe](../../docs/experiments.md#the-standing-tla-recipe).

## Recipes

Each recipe row names the frozen comparison available at promotion.

| Recipe | Comparison | Date | What changed | Equal-update delta | Equal-time delta | Report | Rejected screens since previous |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tla-v1` | `tla-v1` | 2026-11-30 | Incumbent baseline: `w160l8` (`focus_film=True`, `stream_norm=True`), policy input v11, 7,859 TLA trophy training pools (closed decklists), damped policy (`tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `epochs=1`), `IterationSchedule(steps=2000, reference_steps=10_000)`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32 CUDA | — (incumbent) | — (incumbent) | [Colab 500k](../../experiments/reports/tla_trophies_colab.md), [Learning utilization](../../experiments/reports/tla_learning_utilization.md) | On float32 Colab L4 ([learning utilization](../../experiments/reports/tla_learning_utilization.md)): `keep-50` (`49.9% ± 2.7` eq-time, `51.4% ± 1.6` eq-upd), `keep-all` (`41.7% ± 3.4` eq-time, `49.8% ± 1.7` eq-upd), `epochs-2` (`48.4% ± 3.2` eq-time, `55.4% ± 1.8` eq-upd) |
| `tla-v2` | `tla-v2` | 2026-12-01 | 8-aligned `bf16` `5x32` (`hidden_dim=160`, `num_attention_heads=5`, `attention_feedforward_dim=1280`, validated by `validate_training_model`), `precision=recommended_training_precision(...)`, packed active `minibatch_rows=256`, `epochs=2`, default fused CUDA/MPS Adam (`manabot/backends/torch/learner.py`), standing `behavior_log_ratio_*` pre-step guard, and `kickstart()`/`teacher_input()` helpers | **`54.69% ± 3.23`** vs `tla-v1` (`u400`, 160d, 640g; seeds `53.7%` / `55.8%`); **`53.01% ± 1.78`** vs `bf16` `ep1` (2,560g) | **`54.69% ± 3.23`** in **`1.38h` less time** (`8.85h` vs `10.23h`; `61.7% ± 7.6` at `c200`, `53.9% ± 7.0` at `c300`); **`53.12% ± 2.87`** vs `bf16` `ep1` | [Aligned BF16 & two-epoch screen](../../experiments/reports/tla_aligned_bf16.md) | On aligned `bf16` Colab L4 ([aligned BF16](../../experiments/reports/tla_aligned_bf16.md)): `bf16-8x20` crashed in `loss.backward()` (unaligned head width), `screen-ep1` lost to `screen-ep2` (`47.0%` eq-upd, `46.9%` eq-time, `16.9%` late attack saturation) |
| `tla-v3` | `tla-v2` | 2026-12-02 | `w384l8` (`hidden_dim=384`, `attention_layers=8`, `num_attention_heads=6`, `attention_feedforward_dim=1536`, 24.62M params, validated by `validate_training_model`), QK-RMSNorm (`attention_qk_norm=True`, default `attention_qk_norm_scale=1.3`), policy logit z-loss (`logit_z_loss=1e-4`), `epochs=1`, `precision=recommended_training_precision(...)` (`bf16` on CUDA; `float32` on CPU and MPS). **2026-12-04 amendment:** `IterationSchedule(steps=LARGE.updates, reference_steps=10_000)` (`steps=4000`, up from `2000`), `MEDIUM` raised to `800` updates (`checkpoint_every=100`, `44 h / $6.00 / 8` attempts), `LARGE` raised to `4,000` updates (`checkpoint_every=200`, `140 h / $18.00 / 16` attempts) for 1-epoch `minibatch_rows=256` updates | — (pending direct `tla-v3` vs `tla-v2` run; promoted directly from exploratory `w384l8` studies) | — (pending direct `tla-v3` vs `tla-v2` run) | Direct promotion from exploratory studies: [`l4_depth_stabilizers` (PR #691)](https://github.com/loopflowstudio/manabot/pull/691), [`g4_kickstart_scale` (PR #692)](https://github.com/loopflowstudio/manabot/pull/692), [`l4_ceiling_s2` (PR #693)](https://github.com/loopflowstudio/manabot/pull/693) | On kickstarted `w384l8` (PR #692), two epochs took `205.8` vs `101.7 s/update` before fade. At `u400`, the difference between epoch arms was `−10.9 ± 6.5 pp` on the same teacher deals (two epochs minus one), with a direct head-to-head score of `44.5% ± 5.9` for two epochs. In `l4_ceiling_s2` (PR #693), each wider arm took more time per update than `w384l8` on a two-slot L4. |
| `tla-v4` | `tla-v2` | 2026-12-10 | Scene `W384L12_P6` default (`SceneConfig(width=384, heads=6, depth=12, encoder="transformer", card_frames=False, program_depth=6, mlp_mult=4, backbone="rmsnorm_swiglu")`, validated by `validate_training_head_width`), smaller `W256L12_P6` preset, `decisions=DecisionSettings(max_actions=64, action_overflow="first-legal")` (`model=None`, `observation=None`), `checkpoint_weights="ema"` (with `DampedPolicyLearning` defaults `ema=0.99`, `ema_warmup=True`), and architecture-aware `training_resources(scene)` (`16 GiB` VRAM for `W384L12_P6`; `10 GiB` for `W256L12_P6` and `scene=None`). Explicit `scene=None` retains the deprecated `tla-v3` v11 path (`stabilized_w384l8()`, raw weights, `complete-games`) for historical `0.3.x` experiments. **2026-12-12 amendment:** Scene runs close each update at an exact quota (`batch_closure="exact-quota"`, `transitions=64`) and keep the standing combat probe (`combat_probe_every=5`), which now scores Scene two-offer gaps | — (pending direct `tla-v4` vs `tla-v2` run; best-guess Scene cutover defaults) | — (pending direct `tla-v4` vs `tla-v2` run) | Best-guess defaults for the Scene cutover; supporting context in [Stabilized ScenePolicy](../../experiments/reports/tla_scene_stabilized.md) and [Scene memory caps](../../docs/training-loop.md#execution-budgets-and-micro-batching) | `card_frames=True` trailed frames-off in both seeds across GRU and Transformer at `w160l8` (`46.68%` / `47.46%` eq-time); separate critic clipping trailed global clipping at `u200` (`−6.25 pp` TLA / `−3.12 pp` FDN, [tla_scene_stabilized.md](../../experiments/reports/tla_scene_stabilized.md)) |

## Comparisons

Each comparison records its control runs and their source revisions, its anchor
checkpoints, and its combat saturation ceilings. Register each archived
tournament once with its evaluated job, heuristic version, and inference precision in
`HEURISTIC_ARCHIVE`. Control runs reference it by experiment and tournament.
Both presets use the `MEDIUM`-derived ceilings. Fresh controls can receive their
own comparison version while the standing recipe uses the same settings.

The `tla-v1` and `tla-v2` `MEDIUM` controls trained on two-slot Colab L4
instances. Their shared `LARGE` control trained alongside `w64` through
`u1643`. Its `u2000` champion checkpoint is also the standing recipe's
kickstart teacher.

| Comparison | MEDIUM controls | LARGE controls | Anchors | MEDIUM-derived attack ceiling | MEDIUM-derived block ceiling |
| --- | --- | --- | --- | --- | --- |
| `tla-v1` | `tla_learning_utilization/control@40901` (`c7209b4711a0`, `native-v3` in `float32`), `tla_learning_utilization/control@40902` (`c7209b4711a0`, `native-v3` in `float32`) | `tla_trophies_colab_500k_v2/w160l8@40902` (`82c5d1d1b7cf`, `native-v3` in `float32`) | `tla_trophies_colab_500k_v2/w160l8@40902-u2000` | 15.1% | 11.1% |
| `tla-v2` | `tla_aligned_bf16/screen-ep2@40901` (`19cf5408d24b`, `native-v4` in `bf16`), `tla_aligned_bf16/screen-ep2@40902` (`19cf5408d24b`, `native-v4` in `bf16`) | `tla_trophies_colab_500k_v2/w160l8@40902` (`82c5d1d1b7cf`, `native-v3` in `float32`) | `tla_trophies_colab_500k_v2/w160l8@40902-u2000` | 9.3% | 4.6% |

## Guard status (`tla-v4`)

Full-run `tla-v4` guard readings on packed RTX PRO 6000 / L40S are pending.

- **Numerics:** Pending full-run `W384L12_P6` readings. The single-seed `u200` SwiGLU probes in [tla_scene_stabilized.md](../../experiments/reports/tla_scene_stabilized.md) recorded zero nonfinite values and zero rejected steps in `u176–200`.
- **Combat saturation:** Scene runs score two-offer declare/decline gaps every 5 updates (`|gap| > 9.2`). The retained `tla-v2` ceilings in [`tla_trophy_cohort.py`](tla_trophy_cohort.py) (attack ≤ 9.3%, block ≤ 4.6%) remain the reference until a Scene control cohort exists. In the `W256L12_P6` batch-closure runs, saturation rose with update count in every arm (exact quota reached 57% attack / 39% block by `u2001–2700`) without a held-out combat regression; read it against an update-matched control, not the `u351–400` v11 ceilings. [Batch closure report](../../experiments/reports/tla_batch_closure.md)
- **Memory (shared GPU):** Under the default Scene execution caps (`execution_nodes=32_768`, `execution_edges=131_072`, SwiGLU, BF16), peak CUDA allocation is `14.4 GiB` for `w384l12` and `8.5 GiB` for `w256l12` ([execution budgets](../../docs/training-loop.md#execution-budgets-and-micro-batching)). `training_resources(scene)` requests `16 GiB` VRAM for `W384L12_P6` and `10 GiB` for `W256L12_P6` (and the `scene=None` v11 path). Host RAM for depth-12 Scene runs is unmeasured; `ram_gb=9` carries over until measured on a rented run.
- **Behavior log-ratio:** Standing pre-step `behavior_log_ratio_*` check stays active; full-run `tla-v4` range is pending.

## Notes on `tla-v4`

- **Best-guess Scene cutover defaults:** `tla-v4` moves `tla_trophy.settings(config)` onto Scene (`W384L12_P6` with `W256L12_P6` as the smaller preset) ahead of the `0.4.0` removal of policy input v11. The modernized Transformer program encoder with `card_frames=False` comes from the `w160l8` encoder comparisons; RMSNorm + SwiGLU, board depth 12, program depth 6, and `checkpoint_weights="ema"` are promoted as best-guess defaults rather than direct equal-time wins (the `tla-scene-rmsnorm-swiglu` single-seed `u200` probe in [tla_scene_stabilized.md](../../experiments/reports/tla_scene_stabilized.md) was inconclusive, and depth 12 / EMA export lack dedicated ledger rows).
- **Decision settings split:** Scene runs bind `decisions=DecisionSettings(max_actions=64, action_overflow="first-legal")` with `model=None` and `observation=None`, recording `"decisions"` in run settings instead of `"observation"` (legacy saved Scene attempts with `"observation"` still convert on resume).
- **2026-12-12 — Exact-quota batch closure.** On `W256L12_P6` with EMA, two seeds at a matched 5.0 active hours on a shared Colab G4, `exact-quota` (`transitions=64`) beat `complete-games` 56.7% [54.6, 58.9] head to head and gained +5.3 pp [+2.6, +7.9] against `native-v4`, with 1.27× the decisions per second and ~2 GiB lower peak VRAM. [Batch closure report](../../experiments/reports/tla_batch_closure.md)
- **Deprecated v11 fallback:** Passing `scene=None` to `tla_trophy.settings(...)` retains the `tla-v3` `stabilized_w384l8()` v11 architecture (`ObservationConfig`, `checkpoint_weights="raw"`, untouched `combat_probe_every`) with a `DeprecationWarning` for historical `0.3.x` experiments.

## Guard status (`tla-v3`)

Full-run `tla-v3` guard readings on a two-slot Colab L4 are pending.

- **Numerics.** The single-seed kickstarted screen recorded zero nonfinite values and rejected steps in both `w384l8` arms. During `u151–200`, mean squared legal-policy log-partition was `5.8` with the stabilizers and `38.3` in the base arm. [Interim stabilizer report (PR #691)](https://github.com/loopflowstudio/manabot/blob/12d3f9acbba47f60d08b1f7e8121e29c85a56fff/experiments/reports/l4_depth_stabilizers.md)
- **Combat saturation:** Retained `tla-v2` ceilings are pinned in [`tla_trophy_cohort.py`](tla_trophy_cohort.py) (attack ≤ 9.3%, block ≤ 4.6%, from the worst `tla-v2` medium control seed's `u351–400` means). `tla-v3` final-50-update (`u751–800`) saturation is pending dedicated `w384l8` `MEDIUM` runs and is checked against those retained `u351–400` ceilings until a `tla-v3` control cohort exists.
- **Memory (2-slot Colab L4).** The per-process limits are 24 GiB RSS (`coordinates/rss_bytes`) and 11 GiB allocator-reserved peak VRAM (`coordinates/vram_peak_bytes`). The from-scratch base `w384l8` arm in `l4_ceiling_s2` (PR #693) recorded `3.0 GB` allocator-reserved VRAM on a two-slot L4. The single-seed kickstarted `l4_depth_stabilizers` screen (PR #691) measured an `8–11%` increase in peak CUDA allocated memory with QK-RMSNorm. [Reading peak VRAM](../../docs/training.md#peak-vram)
- **Behavior log-ratio:** Standing pre-step `behavior_log_ratio_*` check stays active; full-run `tla-v3` range is pending.

## Notes on `tla-v3`

- **Direct promotion from exploratory studies:** `tla-v3` turns on stabilized `w384l8` (`6×64`, `ffn=1536`, `24.62M` params, `attention_qk_norm=True`, `logit_z_loss=1e-4`, `epochs=1`) immediately based on three exploratory studies:
  - At `u200`, the interim `l4_depth_stabilizers` evaluation scored `43.0% ± 6.6` for `w384l8-base` and `50.0% ± 8.9` for `w384l8-qk` against `native-v4` over 32 held-out deals (128 games per arm). The paired difference was `+7.0 ± 8.6` percentage points, with an interval that crosses zero. [Interim stabilizer report (PR #691)](https://github.com/loopflowstudio/manabot/blob/12d3f9acbba47f60d08b1f7e8121e29c85a56fff/experiments/reports/l4_depth_stabilizers.md)
  - The MTG-628 brief reports a completed evaluation with a `+9.4 ± 8.8` percentage-point heuristic difference, `71–57` head-to-head for 8 layers, and `144–112` pooled across 8 and 12 layers. The stored receipt for those figures is pending.
  - In the from-scratch `l4_ceiling_s2` screen, `w384l8` (`6×64`, `ffn=1536`, `bf16`) trained fastest per update and led `w512l12` on the heuristic at comparable active times. At `u800` it scored `46.1% ± 6.5` against `w160l8@u2000` and `67.2% ± 8.4` against its own `u400`. [L4 scaling report (PR #693)](https://github.com/loopflowstudio/manabot/pull/693)
  - In the kickstarted `g4_kickstart_scale` screen, a second epoch on `w384l8` doubled pre-fade time per update (`205.8` vs `101.7 s/update`). At `u400`, the difference between epoch arms on the same teacher deals was `−10.9 ± 6.5` percentage points (two epochs minus one). The two-epoch arm scored `44.5% ± 5.9` directly against the one-epoch arm. [G4 kickstart report (PR #692)](https://github.com/loopflowstudio/manabot/pull/692)
- **Retained controls.** The trial template selects the `tla-v2` comparison available at `tla-v3` promotion. Its `MEDIUM` controls trained `w160l8` with two epochs and were scored against the `native-v4` heuristic. Its `LARGE` baseline comes from `tla-v1` (`w160l8`, `native-v3`). Candidate-only trials compare the full recipe against those pins. A future `w384l8` control set needs its own comparison version. [Running a trial](../../docs/experiments.md#running-a-trial)
- **2026-12-04 — Raised schedule and preset horizons.** At 40–45 Adam steps per update, the previous 2,000-update schedule decayed LR below `1e-4` after `u460` and ended around 90k Adam steps. The 4,000-update schedule holds `1e-4` through the `MEDIUM` screen at `u800` and reaches the same terminal rates at the `LARGE` horizon (160–180k Adam steps). The recipe retains the `tla-v3` name pending its first control cohort and full-run guard readings. A shorter screen can warm-Adam fork both arms from a mature champion's `out/policies/NNNNNNNN-learner.safetensors` milestone. [Presets and rates](../../docs/experiments.md#presets) · [Reuse a published policy](../../docs/training.md#reuse-a-published-policy)
- **Endpoint coverage.** Each declared candidate seed has one row per frozen
  control in each endpoint family. Its root must match the declared launch
  config. A continuation can supply missing checkpoints on the same row.
  Against `tla-v2`, equal updates end at `u400` or `u2000`. Equal time can
  settle during training. The heuristic and anchors read the candidate's
  final update. [Evaluation endpoints](../../docs/experiments.md#evaluations-against-the-frozen-cohort) · [Read and recover endpoint deals](../../docs/experiments.md#read-and-recover-endpoint-deals)
- **Extending scored trials.** Use the trial's own Etude declaration for its
  scoring revision and environment. The table records standing scorer digests
  observed at specific revisions with the pinned corpus and catalog. Each
  delivered match records the loaded engine fingerprint and inference target.

  | Revision | Scorer source digest | Etude environment identity |
  | --- | --- | --- |
  | `19e97a5c0` | `07800e71fea0f57da82c790f124f265acc5d155aae51bd497de66d6a22f3cf2c` | `e56d32a8804110a6d7b3ad048556b053155a24fc438cd6c98c1dc44ac5ee9501` |
  | `608a6229f` | `d74a204f10b90284c31ee9eabc9f24a4b19206824502a7488c1f3e3f16908cc0` | `d7134ee670e349ce08d183821156168e53200f1386a54187305cca1cb19489b6` |
  | `72102c221` | `bff047de140c73cdd04e471aeaedb0522e7075053651f0de9099184ca9f6144b` | `a7cabd3b7ccd43dabcf2b6a8fe3b2601cc01708c48e78e3cfed8f0668481af0b` |
  | `8ef95c2ef` | `6783d69c249ba3ade7decfa929c51394a33685bf2ca8516ee06bef5b0bb64274` | `be9eb18e11a803ec386b36b65358e3568b4bb2ce702a2ba62a14840a372c8d8d` |

- **Previous standing recipe.** The final `tla-v2` training settings are at `5e09a7cc1626b`.
- **Earlier promotion trial.** The two `MEDIUM` runs, `tla_w384l8_promotion/w384l8-qk@40901` and `tla_w384l8_promotion/w384l8-qk@40902`, were declared at `68810557954e`. The report at `e699c4fc8:experiments/reports/tla_w384l8_promotion.md` records the Colab capacity refusal and the queued runs. If they finish, transcribe their pins into a new comparison version using the [control pin command](../../docs/experiments.md#promotion-top-up-and-pruning). Correction (2026-12-01): that report says scheduled evaluations play in bf16, but the declaration at `68810557954e` schedules `held_out_deal(index)`, whose evaluation precision defaults to `float32`; training uses bf16 on CUDA. Scoring those runs with bf16 inference is a changed evaluation configuration.
- **Precision by device:** `recommended_training_precision` selects `bf16` on CUDA and `float32` on CPU and MPS.
- **Observation strides:** `max_facts=2048` carries over from `tla-v2`; larger stack (`32`) and permanent (`96`) strides remain deferred.

## Guard status (`tla-v2`)

- **Numerics:** `numerical/rejected_steps == 0`, `numerical/nonfinite_count == 0` across all 800 updates (`screen-ep2@40901`, `@40902`).
- **Combat saturation:** attack ≤ 9.3%, block ≤ 4.6%, pinned in
  [`tla_trophy_cohort.py`](tla_trophy_cohort.py) from the worst `tla-v2` medium
  control seed's `u351–400` means (`screen-ep2@40901`: 9.3% attack / 4.6% block;
  `screen-ep2@40902`: 6.5% attack / 3.3% block).
- **Memory (2-slot Colab L4)** requires per-process RSS ≤ 24 GiB and
  allocator-reserved peak VRAM ≤ 11 GiB. The `tla-v2` screen recorded peak RSS
  of 3.62–3.75 GB and peak live tensor allocation of 2.22–2.31 GB. For new
  runs, take the maxima of `coordinates/rss_bytes` and
  `coordinates/vram_peak_bytes` over update rows.
  [Reading peak VRAM](../../docs/training.md#peak-vram)
- **Behavior log-ratio:** standing pre-step `behavior_log_ratio_*` active in
  both damped-policy and PPO updates (`current-self`/`random`). Across all 800
  `tla-v2` medium control updates, `behavior_log_ratio_selected_abs_max` stayed
  ≤ `0.177` (strictly below `clip=0.2`), all-action `behavior_log_ratio_abs_max`
  peaked at `0.249–0.375` as policies sharpened, and `behavior_log_ratio_abs_mean`
  remained `0.0028–0.0036`.

## Notes on `tla-v2`

- `tla-v2` was promoted directly from the exploratory two-seed Colab L4 screen
  ([tla_aligned_bf16.md](../../experiments/reports/tla_aligned_bf16.md)). Its
  comparison retains the `tla-v1` `LARGE` pins
  (`tla_trophies_colab_500k_v2/w160l8@40902`). Fresh controls from a `MEDIUM`
  top-up or a 2,000-update `LARGE` verification get a new comparison version.
- `tla-v2` medium controls were scored against `native-v4`, matching
  `HEURISTIC_VERSION`. Trial reports include all scored seeds in their source
  tournaments as heuristic context. The retained controls scored
  `50.55% ± 2.93` at `u400` over 160 deals.
- **2026-12-01** — `tla-v2` raises `max_facts` from 512 to 2,048. This covers
  all 19 fact overflows in the 439,498-game census at `9187912ab`. The peak of
  599 facts fits the 1,024-row bucket (3.36 GB of bf16 saved tensors). Batches
  with at most 512 facts cost the same. Existing controls and the default
  teacher remain compatible for vector evaluation and kickstarting.
  `architecture_identity` includes `max_facts`, so new runs record a distinct
  identity. The cohort's strides of 32 stack objects and 96 permanents per
  player still account for 11 and 65 census stops respectively. Larger strides
  are deferred to `tla-v3`. [Fact memory costs](../../docs/observation-and-model.md#memory-cost-of-fact-rows)

## Guard status (`tla-v1`)

- **Numerics:** `numerical/rejected_steps == 0`, `numerical/nonfinite_count == 0`.
- **Combat saturation:** attack ≤ 15.1%, block ≤ 11.1%, pinned in
  [`tla_trophy_cohort.py`](tla_trophy_cohort.py) from the worst medium control
  seed's `u351–400` means in the
  [learning utilization report](../../experiments/reports/tla_learning_utilization.md).
- **Memory (2-slot Colab L4)** was bench-checked at 15.8 GiB RSS and
  1.46 GiB VRAM per process.
  [Colab bench](../../experiments/reports/tla_trophies_colab.md)
- **Behavior log-ratio:** `behavior_log_ratio_abs_max` **pending** (arrives
  with MTG-509).

## Notes on `tla-v1`

- `w160l8` keeps eight attention heads of width 20, as the controls trained;
  it is not passed through `validate_training_model`, which gates newly chosen
  architectures. Aligned-head bf16 (MTG-509) is a `tla-v2` candidate.
- The controls' stored heuristic tournaments were scored against `native-v3`;
  trials score against `native-v4`, so the trial report does not overlay them.

- The `tla-v1` medium controls (`c7209b4711a0`) and large control
  (`82c5d1d1b7cf`) were recorded on two commits with different checkpoint file
  sizes for the same `w160l8` architecture (33,997,178 vs 27,688,498 bytes at
  their final checkpoints). Head-to-head evaluation loads each checkpoint by
  its own recorded contract.
- Earlier TLA trophy studies on `w64`
  ([snapshot self-play](../../experiments/reports/tla_frontier_snapshots.md))
  and on A40 ([kickstarting](../../experiments/reports/tla_trophies_kickstart.md))
  predate `tla-v1` and are not listed as `tla-v1` screens.
