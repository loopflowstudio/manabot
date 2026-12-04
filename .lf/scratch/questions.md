# MTG-725 open questions

- **`MEDIUM` cap sizing (reversible).** Taken: `max_hours=44, max_usd=Decimal("6.00"), max_attempts=8`
  (exact 2× of the prior `400/50` preset's `22 h / $3.00 / 4`). This gives
  comfortable headroom on both 2-slot Colab L4 (~26 h, ~$3.50/seed) and
  4–6-slot RunPod L40S (~16–23 h, ~$4.20–$4.50/seed) while keeping a 2-seed
  control-speed `MEDIUM` trial + evaluations at `$24.35` (< `$25`).
  Alternative: `40 h / $5.50 / 6` (~1.8× matching `LARGE`'s 1.75×–1.80× ratio).
- **Equal-updates endpoint against shorter frozen cohorts (reversible).**
  Taken: `equal_update_target(preset, control)` selects the highest update on
  the standing preset's checkpoint grid that the control holds (`u400` for
  frozen `tla-v1`/`tla-v2` `MEDIUM`, `u2000` for `LARGE`, or `preset.updates`
  when a cohort covers the full grid), so `endpoint_results(..., family="equal-updates")`
  still returns a 160-deal readout instead of raising `ValueError` or dropping
  equal-updates endpoints. Heuristic top-up and anchors still use `preset.updates`
  (`u800` / `u4000`). Alternative: mark equal-updates endpoint missing when the
  frozen control ends before `preset.updates`.
