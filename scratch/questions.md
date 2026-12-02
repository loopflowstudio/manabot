Assumption for MTG-575: use one fixed seed and an exploratory throughput comparison. The frozen teacher and repeated rollout rows make optimizer equivalence and row counts directly testable on both backends.

Use the retained Etude adapter for the L4 comparison so each timed attempt
also supplies the row counts and saved-state digests.

For the two-epoch comparison, use the profiled e2 run's actor-and-critic
filtering, two Torch threads and six producers in the retained adapter.
Both arms use the previous pinned CUDA source and one shared native build.

Check the first optimizer step before tracing both full updates. A mismatch
there is enough to reject the uncached repeat control.

Use u40 and two paired seeds for the first playing-strength readout. Save
raw checkpoints every four updates to align the elapsed-time comparison.

Use the trophy recipe's bounded recovery in both strength arms after the
prior L4 stack-capacity abort. Hold capacities fixed and retain the failures
and discarded samples by update. Use the standing 32 float32 held-out deals
for head-to-head and each arm against the pinned trophy heuristic.

Use 2,000 deal bootstrap replicates with the arena pairing's seed (6510),
sharing draw indices across the three matchups in each paired reading.

For compression, preserve the measured learner and experiment source bytes.
Etude selects the training arm by the learner digest and includes the experiment
file in the held-out environment identity.

Publish against `origin/main`. The local `main` also contains five unpublished
Wave commits. Keep the December 1 Mac incident and this trial's L4-only
workload decision with the experiment notes.

Use one uncached reference epoch for the cache fixture. The rollout, teacher
weights and chunk boundaries are fixed, so both cached epochs should supply
the same legal policy and value targets to the objective.
