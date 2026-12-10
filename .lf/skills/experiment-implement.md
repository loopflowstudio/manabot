---
extends: implement
---
## Training and evaluation performance

Read `experiments/AGENTS.md` and applicable `manabot/` guides first.

- **Build one profiled win at a time.** Implement only speedups backed by `.lf/scratch/plan.md`. Keep observation capacities and loss denominators fixed; precision, policy-lag, or batch-composition changes need separate learning runs.
- **Prove speed and equivalence on the same host.** Re-run `scripts/bench_training_update.py` (or the matched `.runs/` workload) checking behavior digests alongside per-phase timings (single-seed latency vs. packed throughput). For batch-shape changes, verify float32 parity on identical rows and measure training-precision shift. Revert misses and log negative results in `.lf/scratch/plan.md`.
