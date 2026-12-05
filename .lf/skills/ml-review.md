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

3. **Judge strength on held-out deals without conservatism bias.** Compare
   candidate and control head to head and against a common heuristic on the
   same seat-swapped deals. Default to 50 or more deals per seed and
   checkpoint; mark smaller panels preliminary. For card representations, use
   saved early checkpoints to test learning speed and a held-out set with
   unseen cards to test transfer. Flag any frozen switch rule, pre-set
   promotion cutoff (such as `>= 55%` or Bonferroni-widened bars), or
   automated verdict logic in code as a defect to remove. Under limited
   statistical power, do not default back to the control just because an
   interval crosses 50%—often the control is no more established than the
   trial. Weigh point estimates, seed consistency, speed, VRAM, stability,
   ceiling, complexity, and theoretical priors together to bring a concrete
   best-guess recommendation for human approval. Reserve extra skepticism for
   features that add ongoing cost or complexity (keep an uncertain,
   overhead-adding feature opt-in with zero cost when disabled). If the
   candidate trails, check training and evaluation code, profiles and
   checkpoints for confounds before a paid rerun.

4. **Shared contracts and boundaries.** Verify `uv run python
   scripts/public_api.py check`, `tests/test_package_boundaries.py`, and that
   exploratory model/belief capabilities stay off `PUBLIC_MODULES` and keep
   clean deletion boundaries beside v11.
