# Test-profile incremental builds

Keep the current Cargo profiles. Whole-profile incremental shortened a second
state-and-card edit in the same checkout and slowed the first tests after
flow-and-card and card-only edits. An unedited checkout took 4.95 s to reach
its first pass with the current profile and 40.10 s with incremental.

Each cell shows the median for the current profile → whole-profile incremental.
Measurements are from the 16-core M4 Max on 2026-12-01.

| Command | Wall (s) | CPU-s | Peak RSS (MiB) | Incremental state (MiB) |
| --- | ---: | ---: | ---: | ---: |
| State and TLA card, first test | 47.49 → 45.74 | 218.38 → 226.26 | 4,485 → 3,362 | 69 → 1,028 |
| State and TLA card, repeat test | 38.42 → 17.39 | 207.99 → 23.96 | 4,554 → 1,456 | 111 → 1,553 |
| Flow and TLA card, first test | 37.38 → 43.02 | 169.37 → 225.58 | 4,474 → 3,410 | 69 → 1,029 |
| TLA card only, first test | 26.84 → 46.35 | 33.82 → 230.29 | 666 → 3,435 | 69 → 1,031 |
| LEA card only, first test | 5.09 → 40.37 | 10.87 → 226.63 | 340 → 3,379 | 22 → 986 |
| Agent and Python edit, first test | 32.81 → 40.47 | 149.64 → 220.01 | 4,470 → 3,411 | 22 → 983 |
| Agent and Python edit, Python-featured dev check | 12.21 → 4.76 | 13.98 → 5.91 | 1,480 → 421 | 22 → 983 |
| Unedited, first test | 4.28 → 39.42 | 7.65 → 220.80 | 340 → 3,387 | 22 → 984 |
| Unedited, dev build after the test | 0.36 → 2.53 | 0.51 → 4.09 | 161 → 341 | 22 → 984 |

The first state-and-card test took 48.30 s and 46.35 s respectively from
checkout through a pass. Cargo reported 59 fresh and 23 rebuilt units in each
first test. The state-and-card timings ranged from 44.80–48.34 s with the
current profile and 43.04–50.55 s with incremental.

The incremental-only disk delta for that edit was roughly 0.94 GiB after the
first test and 1.41 GiB after the repeat. Across the 18 existing worktrees with
built debug targets, that projects to about 17–25 GiB of additional compiler
state against 114 GiB free at the start. The median unedited target measured
3.07 GiB with the current profile and 4.23 GiB with incremental.

With the current profile, all three matched-feature dev builds reused the
engine artifact from the test. Cargo rebuilt the engine in all three dev
builds after the incremental tests. The shared daemon reported 22 Rust hits
and zero misses in each of those dev build windows.

The hook selected different idle siblings during the run. The LEA baseline
included one 45.65 s run with zero shared Rust cache hits, alongside two
roughly five-second runs with 19 and 25 hits. The cache counters are shared
daemon observations. The one-minute load at Cargo command boundaries ranged
from 81 to 173. Ubuntu's 480 s Rust Tests budget is deferred to PR CI for the
retained profile.

## Reproduce

Use the [installed Loopflow hook](worktree-seeding.md) with an idle built
sibling. Run from the repository root.

```bash
uv run --no-project --python 3.13 python scripts/bench_card_rebuild.py \
  --test-profiles 4931aa9f0 --output /tmp/engine-rebuild.json
```

Each arm uses the same source revision, checkout hook and shared sccache.
The candidate passes `--config profile.test.incremental=true` to Cargo
for tests. The current profile already enables incremental compilation for
the `managym-cards` catalog crate. The dev profile stays as shipped in both
arms.

Each first test starts in a separate seeded checkout without
`debug/incremental`. The state and card case changes a comment at
the `CardType` declaration and one TLA card's printed text, then repeats the
edit in the same target. Flow, agent and Python edits also change comments.
These edits exercise build invalidation while keeping gameplay stable.
The repeat measures a small change with prior compiler state.

The unedited checkout runs a dev build with `fixtures` after the test so
the engine features match. The agent and Python checkout checks the
Python-featured library in the dev profile after the test to exercise the
edited bindings. The first attempt to link that library with plain Cargo
failed on macOS because the linker lacked Python's dynamic lookup flags.
The original first test remains in the comparison. The new checkout and
repeated setup test for the corrected probe appear as `retry_setup` in the
receipt.

The comparison runs three alternating pairs per edit shape, one Cargo
invocation at a time with two jobs, under ordinary shared-machine load. Each
test command must pass exactly its named test. Cargo artifact events supply
freshness counts. System `time` supplies CPU time and peak RSS. `du -sk`
includes the files cloned from the seed in each target. The
`debug/incremental` bytes count worktree-owned files.
[Raw paired receipt](engine-rebuild.json)
