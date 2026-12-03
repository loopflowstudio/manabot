# Resolved choices

- Use mean loss after 60 full-batch Adam updates at `lr=3e-4`. The 60-seed
  sweep confirmed the three-seed cutoffs of 0.8 for `focus_film` and 0.65
  for `focus_film` plus `stream_norm`, relative to the additive head.
- Keep `test_a_stat_dependent_attack_rule_fits_sooner`. Lower loss at the
  same update budget measures the learning advantage.
- Construct the 100 boards once in native observation rows so each model
  reads the same inputs through its own preparation path.
- Drop the concept-review suggestion to isolate weight draws from catalog
  changes. The fixed-budget comparison handles the observed variation
  without changing seeded initialization.
