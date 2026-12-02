# Fresh Rust worktrees

On 2026-12-01, the median time from checkout to a passing Ancestral Recall
test on the 16-core M4 Max fell from **11.87 s to 5.10 s** with the fixed
Loopflow hook. Median checkout and Cargo CPU time fell from 20.83 to 8.13 CPU-s.
All six runs passed exactly one test.

| Pair | Arm | Checkout to pass (s) | CPU-s | Cargo fresh / rebuilt | Peak RSS (MiB) | Target `du` (GiB) | Shared Rust cache hits / misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Seeded | 5.74 | 8.28 | 59 / 23 | 340.8 | 1.78 | 20 / 0 |
| 1 | Cold target | 11.87 | 20.97 | 0 / 82 | 340.3 | 0.42 | 65 / 1 |
| 2 | Cold target | 10.87 | 20.83 | 0 / 82 | 340.3 | 0.42 | 65 / 1 |
| 2 | Seeded | 5.10 | 8.13 | 59 / 23 | 340.8 | 1.78 | 20 / 0 |
| 3 | Seeded | 5.10 | 7.99 | 59 / 23 | 340.8 | 1.78 | 20 / 0 |
| 3 | Cold target | 13.72 | 20.76 | 0 / 82 | 340.4 | 0.42 | 65 / 1 |

The ordinary checkout hook cloned from the same idle sibling in all three
pairs. Its marker named `managym/target`, and Cargo reused 59 artifact units
there while rebuilding the checkout-local crates and test. The cold arm
registered through a temporary register-only hook and used the same shared
`sccache`. Every checkout appeared in the on-disk inventory before Cargo and
in the serving daemon's loaded roots after Cargo.

The daemon reported 100% Rust cache hits in seeded windows and 98.5% in cold
windows. These are shared-daemon counters. The cache was near its 10 GiB cap
throughout, and these windows do not establish eviction as the cause of any
miss. The seeded target held additional files from the sibling. The `du -sk`
columns measure each target directory and cannot establish how many physical
bytes the APFS clones added.

## Reproduce

Use Loopflow's installed hook with the nested-workspace fix. This run applied
the fix to the Machine copy while the upstream task was open. [LOO-1142](https://linear.app/loopflow/issue/LOO-1142/discover-nested-cargo-targets-when-seeding-fresh-worktrees)

Run from the Manabot repository root with cargo-nextest installed and an idle
built sibling.

```bash
uv run --no-project --python 3.13 python scripts/bench_card_rebuild.py \
  --worktrees 9583adf64 --output /tmp/worktree-seeding.json
```

The benchmark runs one locked Cargo test at a time with two build jobs.
Test inventory and timed builds run from `managym/`, as the verifier does.
Before a seeded checkout enters the comparison, the benchmark checks that
Cargo's effective target directory matches the hook's seed. A target override
that puts Cargo elsewhere makes the cohort unavailable.
The timing adds checkout and Cargo wall time, excluding status probes and cleanup.
CPU-s and peak RSS come from the two commands' system `time` reports. The
receipt records the hook hash, seed source, toolchain, target sizes, cache
counters and load at command boundaries. The one-minute load ranged from 93 to
137 during these runs. [Raw paired receipt](worktree-seeding.json)
