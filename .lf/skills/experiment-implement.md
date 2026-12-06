---
extends: implement
---
## Training and evaluation performance

Read `experiments/AGENTS.md` and applicable `manabot/` guides before planning.

**One profile-backed slice per session.** Implement only improvements backed by `scratch/plan.md`. Preserve observation capacities and loss denominators; precision, policy-lag, or batch-composition changes need separate learning evidence.

**Verify on the same host with matched workloads.** Re-run the declared benchmark (`scripts/bench_training_update.py` or matched workload under `.runs/`) checking behavior digests and per-phase timings (separating single-seed latency from packed throughput). For batch-shape changes, compare outputs on identical rows in float32 and measure training-precision shift. If rounding explains a parity failure, show the revised check passes the clean capture and rejects a plausible bug in its measured quantity. Fix correctness failures; revert misses and log negative results in `scratch/plan.md`.
