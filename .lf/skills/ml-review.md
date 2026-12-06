---
extends: concept-review
---
## ML architecture and RL review

Record each finding, its exact code site or metric, and a concrete recommended
fix on the review page for `realign`. Do not edit code during review.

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
   - Projections, heads, activations, and init gains: per-node `ProjectionLayer`
     vs. single linear, per-stream normalization over variable stream counts,
     policy head `layer_init(..., gain=0.01)` vs. default uniform init, critic
     pooling and MLP capacity (count-weighted mean over all nodes vs. a linear
     stub).
   - Program encoder (`gru` vs. `transformer`), trunk depth, and learning rate.
   Every difference from the baseline must be classified as either an
   **intentional hypothesis** or an **accidental/unprincipled confound** to fix
   before spending GPU budget.

2. **On-policy RL and training-loop invariants.**
   - Verify rollout collection and learner updates compute the **exact same
     policy function** on identical inputs and weights. Flag any unrecorded
     stochasticity in `.train()` (such as `nn.Dropout` active across collection
     and learning) that corrupts importance ratios, `clip`, or `collection_kl`.
   - Check gradient flow through zero-init residual/message branches, separate
     fan-in degree normalization for wide offers, exact stacking invariance
     (`stacked == unstacked` logits, value, gradients), and jagged-SDPA / BF16
     bounds.
   - Check viewer safety: zero hidden-card or private-legality leakage (belief
     encoders drop `offered` edges and never read action-space size).

3. **Judge strength on held-out deals.** Compare candidate and incumbent head to
   head and against a common heuristic on the same seat-swapped deals (default
   ≥50 deals per seed and checkpoint; mark smaller panels preliminary). For card
   representations, test early checkpoints for learning speed and unseen-card
   sets for transfer. Bring architectural decisions for approval with a
   best-guess recommendation weighing all context—strength intervals, speed,
   VRAM, scaling ceiling, prior runs, and theory—rather than defaulting to an
   incumbent solely for missing a pre-set bar; keep inconclusive features that
   add overhead opt-in with zero cost when off. If the candidate trails, check
   code, profiles, and checkpoints for confounds before a paid rerun.

4. **Shared contracts and boundaries.** Verify `uv run python
   scripts/public_api.py check`, `tests/test_package_boundaries.py`, and that
   exploratory model/belief capabilities stay off `PUBLIC_MODULES` and keep
   clean deletion boundaries beside v11.
