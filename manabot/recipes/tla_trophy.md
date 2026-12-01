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

## Guard status (`tla-v1`)

- **Numerics:** `numerical/rejected_steps == 0`, `numerical/nonfinite_count == 0`.
- **Combat saturation:** attack ≤ 15.1%, block ≤ 11.1%, pinned in
  [`tla_trophy_cohort.py`](tla_trophy_cohort.py) from the worst medium control
  seed's `u351–400` means in the
  [learning utilization report](../../experiments/reports/tla_learning_utilization.md).
- **Memory (2-slot Colab L4):** `coordinates/rss_bytes` ≤ 24 GiB per process
  (15.8 GiB on the Colab L4 bench); allocator-reserved peak VRAM
  (`coordinates/vram_peak_bytes`, excluding the per-process CUDA context)
  ≤ 11 GiB. `tla-v1` itself was **bench-checked** at 1.46 GiB in
  [tla_trophies_colab.md](../../experiments/reports/tla_trophies_colab.md);
  new runs log `coordinates/vram_peak_bytes` per update and plot it on the Perf
  page's **Peak VRAM** card (read the latest value on CUDA, or the series
  maximum on MLX GPU; see [Peak VRAM](../../docs/training.md#peak-vram)).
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
