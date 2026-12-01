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
