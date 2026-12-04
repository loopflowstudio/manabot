Keep the shared-inference plan, questions and tour at the branch's existing
tracked scratch paths. Incoming Crimson Vow notes remain at `ade0ca784c`,
and the search notes already have dedicated paths. Use the incoming portable
prior and seed with the branch's shared evaluator in the parity fixture.

MLX bf16 bucketed learner loss misses the parity gate (0.031 vs 0.01 at w160,
captured rows in `.runs/mtg693/mlx-compact/w160/parity-bfloat16.json`) for the
existing batched entry. Not fixed in MTG-693: it predates this Task's layout
table and needs its own investigation (padded-row reduction precision is the
first suspect).

The bf16 gradient gate's margin is narrow. The clean w160 maximum is 0.090
against a 0.15 tolerance, so a gradient scaling error under about 10% passes
on the largest minibatches. Tightening the gate needs a larger capture or a
per-term (policy/critic) gradient split; both are left for later.
