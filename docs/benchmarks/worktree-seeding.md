# Fresh Rust worktrees after a state and card edit

On 2026-12-01, worktree seeding saved a median **4.24 s** per pair from
checkout to a passing directed TLA test after a state and card edit on the
16-core M4 Max (12.01, 2.67 and 4.24 s). The seeded arm finished sooner in all
three pairs; the arm medians were 59.75 s cold and 52.11 s seeded. The median
paired CPU saving was 2.32 CPU-s (19.73, 2.32 and −6.98); the arm medians were
259.65 and 239.92 CPU-s. All six runs passed exactly one test.

| Pair | Arm | Checkout to pass (s) | CPU-s | Cargo fresh / compiled | Peak RSS (MiB) | Target `du` (GiB) | Shared Rust cache hits / misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Seeded | 52.11 | 239.92 | 59 / 23 | 4518.3 | 6.15 | 0 / 26 |
| 1 | Cold target | 64.12 | 259.65 | 0 / 82 | 4569.1 | 0.68 | 0 / 66 |
| 2 | Cold target | 53.51 | 240.10 | 0 / 82 | 4587.4 | 0.67 | 45 / 29 |
| 2 | Seeded | 50.84 | 237.78 | 59 / 23 | 4579.7 | 4.84 | 0 / 26 |
| 3 | Seeded | 55.51 | 269.18 | 59 / 23 | 4577.2 | 4.84 | 0 / 22 |
| 3 | Cold target | 59.75 | 262.20 | 0 / 82 | 4525.0 | 0.67 | 45 / 22 |

Each pair used the same checkout revision, Cargo test profile, comment at the
`CardType` declaration, and text change in the TLA card source. Both arms ran
`tla::aangs_iceberg_exiles_until_it_leaves_and_scries_only_if_sacrificed`.
The ordinary hook seeded `managym/target` from an idle sibling. It chose a
different sibling for the last two pairs, but all three seeded builds reused
59 Cargo units. The cold arm used a register-only hook. All six worktrees
appeared in the on-disk inventory before Cargo and in the serving daemon's
loaded roots after Cargo.

The one-minute load ranged from 18.58 to 52.34. Shared-daemon cache counters
include concurrent activity, so the measured difference covers the installed
workflow under those conditions. The `du -sk` columns measure each target
directory, including cloned files. They do not measure additional physical
APFS usage. The earlier unedited Ancestral Recall comparison measured
11.87 s cold and 5.10 s seeded on the same machine. [Unedited comparison and raw samples](https://github.com/loopflowstudio/manabot/tree/8f90fb22ab88b55232944859798c177b30e67660/docs/benchmarks)

## Reproduce

Use Loopflow's installed hook with the nested-workspace fix. This run used
the locally patched Machine copy while the upstream task was open. [LOO-1142](https://linear.app/loopflow/issue/LOO-1142/discover-nested-cargo-targets-when-seeding-fresh-worktrees)

Run from the Manabot repository root with cargo-nextest installed and an idle
built sibling.

```bash
uv run --no-project --python 3.13 python scripts/bench_card_rebuild.py \
  --worktrees 1e551951b --output /tmp/worktree-seeding.json
```

Cargo runs from `managym/` with the checked-in test profile and two build jobs.
The benchmark checks Cargo's effective target against the hook's seed before
timing the build. If Cargo resolves a different target, the cohort is
unavailable. Wall time adds checkout, edit application and the Cargo test.
CPU time sums the checkout and Cargo commands, and peak RSS is the larger of
their reported maxima. The receipt records the hook hash, seed sources,
toolchain, target sizes, cache counters and load at command boundaries.
[Raw paired receipt](worktree-seeding.json)
