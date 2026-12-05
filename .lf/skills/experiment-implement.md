---
extends: implement
---
## Training and evaluation performance

Read `experiments/AGENTS.md` and the applicable `manabot/` guides first.

- **One profile-backed slice per run.** Build only speedups backed by `.lf/scratch/plan.md`. Keep observation capacities and loss denominators fixed; precision, policy-lag, or batch-composition changes need separate learning runs.
- **Verify on the same host with matched workloads.** Re-run `scripts/bench_training_update.py` (or the matched workload under `.runs/`) and check behavior digests alongside per-phase timings, separating single-seed latency from packed throughput. For batch-shape changes, compare outputs on identical rows in float32 and measure training-precision shift. Fix correctness failures; revert misses and log negative results in `.lf/scratch/plan.md`.
