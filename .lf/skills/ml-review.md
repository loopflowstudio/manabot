---
extends: concept-review
---
## ML architecture and RL

Catch silent confounds and broken RL invariants before GPU budget is spent, and judge candidate strength honestly on held-out deals. Update `## Review targets` in `.lf/scratch/plan.md` directly and return `advance|iterate|blocked`; do not edit production code.

- **Eliminate accidental confounds against the incumbent.** Diff changed policy, belief, or search code line by line against `manabot/backends/torch/policy.py`, `semantic_cards.py`, `managym/src/agent/observation_layout.rs`, and the frontier recipe. Every difference must be an **intentional hypothesis** or a confound to fix before GPU spend — check card encodings (`TokenKind::DefinitionRef` over `self.cards` shortcuts; trace two cards before adding a card-specific offer kind), projections/norm/init (`ProjectionLayer`, per-stream norm, `layer_init(..., gain=0.01)`, critic pooling/MLP capacity), encoder (`gru` vs. `transformer`), depth, and learning rate.
- **Verify on-policy RL and viewer safety.** Collection and learner must compute the exact same policy function in `.train()` (flag unrecorded `nn.Dropout` corrupting ratios, `clip`, or `collection_kl`). Check zero-init residual gradient flow, fan-in degree normalization, `stacked == unstacked` (logits, value, gradients), jagged-SDPA/BF16 shapes, and viewer safety (belief encoders drop `offered` edges and never read action-space size).
- **Judge strength on paired held-out deals.** Compare candidate vs. incumbent head-to-head and against a common heuristic with swapped seats (`>= 50` deals per seed and checkpoint; label smaller panels preliminary). When trailing, audit code, profiles, and checkpoints for confounds before a paid rerun.
- **Keep exploratory code off published contracts.** Verify `uv run python scripts/public_api.py check`, `tests/test_package_boundaries.py`, and clean deletion beside v11 (nothing exploratory in `PUBLIC_MODULES`).
