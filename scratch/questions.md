# Open questions and assumptions (MTG-536)

Assumptions taken in the plan; each is reversible.

- The brief cites Marin issue #8073 for a 7x head-norm collapse that moved the
  total norm 0.24%, and ties the switches to "Mochi/32B findings". Read on
  2026-11-30, #8073 shows the 7x `output_proj` drop but traces it to an XLA
  norm mis-lowering inside MuonH, fixed in the optimizer; the 0.24% figure and
  Mochi/32B were not found there. QK-norm, XSA and z-loss are Grug recipe
  defaults, not that issue's fix. Is there another source for the 0.24% and
  Mochi claims? The report will cite only what was read.
- QK-norm follows Marin's form: non-parametric RMS norm on q and k, multiplier
  1.3 on q only, `1/sqrt(d)` kept. XSA is parameter-free, without Marin's
  learned per-head gate. Wanted otherwise?
- z-loss is `1e-4 · logsumexp(legal logits)²` (PaLM's coefficient; Chameleon
  uses 1e-5).
- The screen is three single-factor arms × 2 seeds, no combined arm, to fit
  USD 10. The brief's "2-seed medium screen" could also mean one stacked arm.
- The screen needs MTG-534's recipe, presets and pinned controls, which have a
  plan and no code as of 2026-11-30. The build syncs MTG-534 for pass 3 and
  otherwise ends after pass 2. `behavior_log_ratio_abs_max` (MTG-509) is on no
  branch; the report reads it only if it exists by then.
- The frozen controls predate the per-module keys, so module norms are
  compared between arms and against one `small` control run, not against the
  u400 controls.
- MLX implements the switches too. That is extra work the brief did not name.
- The `small` gate's 5% seconds-per-update tolerance is a new number.
