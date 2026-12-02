# MTG-609 open questions

Choices made headlessly while integrating Astra's review; each is in
`plan.md` under "Confirm before build" with its alternative.

1. Is the new family called `scene`? `arena` already names the evaluation
   arena and `format` names deck formats. Decide before Pass 1 writes a
   checkpoint: a saved family name is not reversible for those files.
2. Does the family selector stay private (a `SceneConfig` in the experiment
   recipe and a `policy_input: "scene"` key in Scene checkpoints) until one
   family is retired, leaving the published `ObservationConfig` untouched?
3. Does a legal Sublime Epiphany-shaped pair carry the swap test, with Bumi
   kept for composition only? Bumi's two targets cannot be swapped legally.
4. Is exact Scene re-scoring from a packed batch or a replay enough, with no
   Scene evidence added to viewer JSON?
5. May Scene checkpoints refuse search rollout pools, `BeliefRows` and
   `recent_events` for the comparison?

## Ideas, not scheduled

- Pairwise attention bias instead of pre-attention arrow messages, if the
  fused jagged attention path can carry it.
- Reading `Observation`'s existing display labels and Scene offer operands
  from one native structure, so Academy and the policy cannot drift.
