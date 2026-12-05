---
extends: concept-review
---
## ML architecture and RL

Record each finding with its code site or metric and a concrete fix on the review page, update `## Review targets` in `.lf/scratch/plan.md` directly, and return `advance|iterate|blocked`. Do not edit production code during review.

- **Baseline parity before paid GPU runs:** Diff the changed policy, belief, or search code line by line against `manabot/backends/torch/policy.py`, `semantic_cards.py`, `managym/src/agent/observation_layout.rs`, and the frontier recipe. Classify every difference as an **intentional hypothesis** or an **accidental confound** to fix before spending GPU budget:
  - Before adding a card-specific offer kind, trace the same choice on two cards and show how both encode the instruction and legal targets (or name the player-visible difference).
  - Avoid `self.cards` per-card ID shortcuts unless justified; prefer shared program encodings and check `TokenKind::DefinitionRef` resolution.
  - Check `ProjectionLayer` vs. single linear, per-stream normalization when summing variable program counts, policy head `layer_init(..., gain=0.01)` vs. default uniform init, critic pooling/MLP capacity (count-weighted mean over all nodes vs. a linear stub over 2 nodes), program encoder (`gru` vs. `transformer`), trunk depth, and learning rate.
- **On-policy RL and viewer safety:** Verify rollout collection and learner updates compute the exact same policy function in `.train()` (flag unrecorded stochasticity like `nn.Dropout` that corrupts importance ratios, `clip`, or `collection_kl`). Check gradient flow through zero-init residual/message branches, separate fan-in degree normalization for wide offer sets, `stacked == unstacked` in logits/value/gradients, jagged-SDPA/BF16 shape bounds, and strict viewer safety (belief encoders drop `offered` edges and never read action-space size).
- **Held-out strength:** Judge candidate vs. incumbent head-to-head and against a common heuristic on the same deals with swapped seats (`>= 50` deals per training seed and checkpoint; label smaller panels preliminary). When the candidate trails, audit training/eval code, profiles, and checkpoints for confounds before a paid rerun.
- **Contracts:** Run `uv run python scripts/public_api.py check` and `tests/test_package_boundaries.py`; keep exploratory model/belief code off `PUBLIC_MODULES` and easy to delete beside v11.
