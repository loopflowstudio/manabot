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
| `tla-v1` | 2026-11-30 | Incumbent baseline: `w160l8` (`focus_film=True`, `stream_norm=True`), policy input v11, 7,859 TLA trophy training pools (closed decklists), damped policy (`tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `epochs=1`), `IterationSchedule(steps=2000, reference_steps=10_000)`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32 CUDA | — (incumbent) | — (incumbent) | [Colab 500k](../../experiments/reports/tla_trophies_colab.md), [Learning utilization](../../experiments/reports/tla_learning_utilization.md) | Medium (`c7209b4711a0`, 2-slot Colab L4): `tla_learning_utilization/control@40901`, `tla_learning_utilization/control@40902`. Large (`82c5d1d1b7cf`, packed beside `w64` through `u1643`): `tla_trophies_colab_500k_v2/w160l8@40902` | Heuristic v4 (`cef3a3206`); champion `tla_trophies_colab_500k_v2/w160l8@40902` (`u2000`, also default kickstart teacher) | On float32 Colab L4 ([learning utilization](../../experiments/reports/tla_learning_utilization.md)): `keep-50` (`49.9% ± 2.7` eq-time, `51.4% ± 1.6` eq-upd), `keep-all` (`41.7% ± 3.4` eq-time, `49.8% ± 1.7` eq-upd), `epochs-2` (`48.4% ± 3.2` eq-time, `55.4% ± 1.8` eq-upd) |

## Guard status (`tla-v1`)

- **Numerics:** `numerical/rejected_steps == 0`, `numerical/nonfinite_count == 0`.
- **Combat saturation:** `combat_saturation_ceiling` pinned from the `tla-v1`
  control cohort in [`tla_trophy_cohort.py`](tla_trophy_cohort.py) (worst
  control seed's mean `combat/attack/saturated` and `combat/block/saturated`
  over its final 50 updates).
- **Memory (2-slot Colab L4):** `coordinates/rss_bytes` ≤ 24 GiB per process
  (15.8 GiB on the Colab L4 bench); peak VRAM ≤ 11 GiB (**bench-checked** at
  1.46 GiB in [tla_trophies_colab.md](../../experiments/reports/tla_trophies_colab.md),
  pending a per-update VRAM training series).
- **Behavior log-ratio:** `behavior_log_ratio_abs_max` **pending** (arrives
  with MTG-509).

## Notes on `tla-v1`

- The `tla-v1` medium controls (`c7209b4711a0`) and large control
  (`82c5d1d1b7cf`) were recorded on two commits with different checkpoint file
  sizes for the same `w160l8` architecture (33,997,178 vs 27,688,498 bytes at
  their final checkpoints). Head-to-head evaluation loads each checkpoint by
  its own recorded contract.
- Earlier TLA trophy studies on `w64`
  ([snapshot self-play](../../experiments/reports/tla_frontier_snapshots.md))
  and on A40 ([kickstarting](../../experiments/reports/tla_trophies_kickstart.md))
  predate `tla-v1` and are not listed as `tla-v1` screens.
