# MTG-628 ship review

The preceding plan, questions, concept review and QA are retained at
`435bd100c:scratch/`. Commit `973d43640` removed them from the delivery diff.
No new response from a person occurred during ship review.

## Recorded direction

Steer `caf239b7-5897-4249-ab8a-3f0f2a028f78`, Jack Heart, 2026-12-02:

> Correction: do NOT wait for a gatekeeping Colab cohort before changing the default. Make w384l8 (hidden_dim=384, attention_layers=8, num_attention_heads=6, attention_feedforward_dim=1536, bf16) with attention_qk_norm=True and logit_z_loss=1e-4 the standing default hero recipe in manabot/recipes/tla_trophy.py NOW (updating tests/training/test_tla_trophy_recipe.py, tla_trophy_cohort.py/tla_trophy.md as needed so all tests pass without requiring new Colab runs first, and removing the 'Hold the trial' placeholder PR copy). Exact old recipes live at their git commits; we want proven wins turned on by default immediately.

## Decisions taken in this pass

- Advance the promotion on the local smoke and fixture-backed schedule. Treat
  direct head-to-head, matched active-time results and full-run Colab guards as
  missing evidence. MTG-662 owns obtaining them and registering any reusable
  controls. It starts with one declared scoring target to avoid mixed-target
  comparisons.
- Label all four score-curve titles as progress history. Endpoint rows remain
  the source for a written result. Precise source and root binding, archive
  selection and batch-worker admission are tracked together under Etude a8921d.
- Keep the review page, tour and this note available in scratch and out of the
  delivered tree, following the prior removal in `973d43640`.

## Questions for later work

1. Exact archive views, frozen roots only or an additional context panel?
2. Interrupted deals, explicit recovery or automatic retry for documented
   infrastructure interruption reasons?
3. Scoring parity, one target or prespecified parity before pooling?
