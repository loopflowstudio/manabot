---
extends: concept-review
---
## ML architecture and RL review

Record each finding, its exact code site or metric, and a concrete recommended
fix on the review page; update `## Review targets` in `.lf/scratch/plan.md`
directly and return `advance|iterate|blocked` per `concept-review`. Do not edit
production code during review.

1. **Baseline parity diff before paid GPU runs.** Compare the proposed or
   changed policy/belief/search architecture line by line against the incumbent
   baseline (`manabot/backends/torch/policy.py`, `semantic_cards.py`,
   `managym/src/agent/observation_layout.rs`, and the frontier recipe). Check:
   - Compare visible board facts and legal choices. Before adding a card-specific
     offer kind, trace the same choice on two cards. Show how both encode the
     instruction and its legal targets, or identify the player-visible difference.
   - Card representation: avoid per-card ID shortcuts (`self.cards`) unless
     explicitly justified; prefer shared program encodings and check how
     `TokenKind::DefinitionRef` resolves.
   - Projections, heads, activations, and initialization gains: per-node
     `ProjectionLayer` vs. single linear, per-stream normalization when summing
     variable numbers of programs/streams, policy head `layer_init(...,
     gain=0.01)` vs. default uniform init, critic pooling and MLP capacity
     (e.g., count-weighted mean over all nodes vs. a linear stub over 2 nodes).
   - Program encoder (`gru` vs. `transformer`), trunk depth, and learning rate.
   Every difference from the baseline must be classified as either an
   **intentional hypothesis** or an **accidental/unprincipled confound** to fix
   before spending GPU budget.

2. **On-policy RL and training-loop invariants.**
   - Verify rollout collection and learner updates compute the **exact same
     policy function** on identical inputs and weights. Flag any unrecorded
     stochasticity in `.train()` (such as `nn.Dropout` active across collection
     and learning) that corrupts importance ratios, `clip`, or `collection_kl`.
   - Check gradient flow through zero-initialized residual/message branches,
     separate fan-in degree normalization for wide offer sets, exact stacking
     invariance (`stacked == unstacked` in logits, value, and gradients), and
     jagged-SDPA / BF16 shape bounds.
   - Check strict viewer safety: zero hidden-card or private-legality leakage
     (belief encoders must drop `offered` edges and never read action-space
     size).

3. **Judge strength on held-out deals.** Play candidate and incumbent head to
   head and against a common heuristic. Use the same deals with seats swapped.
   Default to at least 50 deals per training seed and checkpoint. Label smaller
   panels preliminary. When the candidate trails, check training and evaluation
   code, profiles and checkpoints for confounds before a paid rerun.

4. **Shared contracts and boundaries.** Verify `uv run python
   scripts/public_api.py check`, `tests/test_package_boundaries.py`, and that
   exploratory model/belief capabilities stay off `PUBLIC_MODULES` and keep
   clean deletion boundaries beside v11.
