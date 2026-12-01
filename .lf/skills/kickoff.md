---
extends: lf:kickoff
---
Before proposing a compatibility shim for a released policy input, check what
the engine emitted and what the policy admitted in that release and on main.
If main has stopped emitting a value the released policy already rejected,
plan a regression test at the emission point. Widen admission only for a
supported input that needs it.

For training health metrics, plan what a reader sees in the default Etude ML
report. Put the signal that flags a problem in the overview and group the
per-module charts after the core panels so readers can locate its source.

For shared training optimizations, plan matched before-and-after runs on CUDA
and MLX. Measure the affected phase and the whole update on each. If one
backend has a cheap equivalent change, include it in the comparison.

When a speedup relies on shared sccache hits, include worktree registration
in the plan. Verify that an ordinary checkout runs the hook and appears in
the shared cache configuration, even if benchmark worktrees register themselves.
