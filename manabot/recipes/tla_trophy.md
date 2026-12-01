# TLA trophy recipe promotion ledger

Version history for the standing TLA trophy recipe
([`manabot/recipes/tla_trophy.py`](tla_trophy.py)) and its frozen control
cohorts ([`manabot/recipes/tla_trophy_cohort.py`](tla_trophy_cohort.py)).
Promotion rules, presets, objective, and guards live in
[The standing TLA recipe](../../docs/experiments.md#the-standing-tla-recipe).

Every promotion PR appends one row to the table below. A test checks that this
ledger names the current `RECIPE_VERSION` and every control run ID in
`COHORTS`.

| Version | Date | What changed | Equal-update delta | Equal-time delta | Report | Control runs | Anchors | Rejected screens since previous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tla-v1` | 2026-11-30 | Incumbent baseline: `w160l8` (`focus_film=True`, `stream_norm=True`), policy input v11, 7,859 TLA trophy training pools (closed decklists), damped policy (`tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `epochs=1`), `IterationSchedule(steps=2000, reference_steps=10_000)`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32 CUDA | — (incumbent) | — (incumbent) | [Colab 500k](../../experiments/reports/tla_trophies_colab.md), [Learning utilization](../../experiments/reports/tla_learning_utilization.md) | Medium (`c7209b4711a0`, 2-slot Colab L4): `tla_learning_utilization/control@40901`, `tla_learning_utilization/control@40902`. Large (`82c5d1d1b7cf`, packed beside `w64` through `u1643`): `tla_trophies_colab_500k_v2/w160l8@40902` | Champion `tla_trophies_colab_500k_v2/w160l8@40902` (`u2000`, also default kickstart teacher) | On float32 Colab L4 ([learning utilization](../../experiments/reports/tla_learning_utilization.md)): `keep-50` (`49.9% ± 2.7` eq-time, `51.4% ± 1.6` eq-upd), `keep-all` (`41.7% ± 3.4` eq-time, `49.8% ± 1.7` eq-upd), `epochs-2` (`48.4% ± 3.2` eq-time, `55.4% ± 1.8` eq-upd) |
| `tla-v2` | 2026-12-01 | 8-aligned `bf16` `5x32` (`hidden_dim=160`, `num_attention_heads=5`, `attention_feedforward_dim=1280`, validated by `validate_training_model`), `precision=recommended_training_precision(...)`, packed active `minibatch_rows=256`, `epochs=2`, default fused CUDA/MPS Adam (`manabot/backends/torch/learner.py`), standing `behavior_log_ratio_*` pre-step guard, and `kickstart()`/`teacher_input()` helpers | **`54.69% ± 3.23`** vs `tla-v1` (`u400`, 160d, 640g; seeds `53.7%` / `55.8%`); **`53.01% ± 1.78`** vs `bf16` `ep1` (2,560g) | **`54.69% ± 3.23`** in **`1.38h` less time** (`8.85h` vs `10.23h`; `61.7% ± 7.6` at `c200`, `53.9% ± 7.0` at `c300`); **`53.12% ± 2.87`** vs `bf16` `ep1` | [Aligned BF16 & two-epoch screen](../../experiments/reports/tla_aligned_bf16.md) | Medium (`19cf5408d24b`, 2-slot Colab L4): `tla_aligned_bf16/screen-ep2@40901`, `tla_aligned_bf16/screen-ep2@40902`. Large (retained `tla-v1` baseline until a 2,000-update `tla-v2` run completes): `tla_trophies_colab_500k_v2/w160l8@40902` | Champion `tla_trophies_colab_500k_v2/w160l8@40902` (`u2000`, default kickstart teacher) | On aligned `bf16` Colab L4 ([aligned BF16](../../experiments/reports/tla_aligned_bf16.md)): `bf16-8x20` crashed in `loss.backward()` (unaligned head width), `screen-ep1` lost to `screen-ep2` (`47.0%` eq-upd, `46.9%` eq-time, `16.9%` late attack saturation) |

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
  ([tla_aligned_bf16.md](../../experiments/reports/tla_aligned_bf16.md)); top up
  a 3rd `MEDIUM` seed and run the first 2,000-update `LARGE` verification to
  replace the retained `tla-v1` `LARGE` baseline (`tla_trophies_colab_500k_v2/w160l8@40902`).
- `tla-v2` medium controls were scored against `native-v4`, matching
  `HEURISTIC_VERSION`, so `tla-v2` trial reports automatically overlay their
  heuristic curves (`50.55% ± 2.93` at `u400`, 160 deals).
- **2026-12-01 (`max_facts=2048`):** `tla_trophy` sets `max_facts=2048` (up from
  `512`). Because `facts` is a row limit rather than an object stride, this is
  not a cohort promotion: `tla-v2` controls and the default kickstart teacher
  (at `max_facts=512`) remain directly compatible for kickstarting and shared
  vector head-to-head evaluation (`architecture_identity` still hashes
  `max_facts`, so new runs record a distinct identity for the same model). In the
  439,498-game census (`9187912ab`), `max_facts=2048` removes all 19 fact
  `ObservationCapacity` stops (peak 599 facts) at `0` extra bytes in CSR
  `ObservationBatch`, `0 MB` extra on bucketed `live_tokens=True` minibatches
  below `513` facts, `3.36 GB` saved `bf16` tensors at bucket `1,024` (`513–1,024`
  facts, paying `0 MB` for headroom up to `2,048`), and an estimated `4.9 GB`
  of saved tensors at `1,025–2,048` against the `11 GiB` 2-slot L4 VRAM cap.
  Object strides (`max_stack_objects=32`, `max_permanents_per_player=96`) stay unchanged on
  `tla-v2`; stack and permanent `ObservationCapacity` stops (11 and 65 in the
  census) remain until the `tla-v3` cohort cut.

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
