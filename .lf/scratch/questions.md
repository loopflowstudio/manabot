# MTG-731 decisions and assumptions

Headless choices, marked for ship-review in `.lf/scratch/plan.md`:

1. **Boundaries on `BatchTargets`, not `AdmittedRows`.** Reads the direction's "resolve once at learner admission" as "once, before learning, in original row order". Alternative: `AdmittedRows.boundaries` (recomputed per admission, hidden field on a published class).
2. **Sibling credit keeps the split** (spans for snapshot ID/seat, boundaries for endpoint/cut) because the Task direction names sibling credit as a consumer. The concept review recommends leaving it wholly on spans; ship-review should decide whether to drop that clause of the direction.
3. **Exact `p` at every categorical cut.** The packed fixture stayed bit-identical. The rectangular fixture changed by up to one ULP at cuts and two ULPs earlier in the same trajectory. Review that propagation with the choice of exact cut targets.
4. **No live-column compaction of `next_obs`**; skip the bootstrap forward only when no cuts exist.
5. **Torch is the sole training backend** (MTG-733, `8dff6fcdab`); MLX untouched.
