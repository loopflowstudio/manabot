# Rust rebuild measurements

## Test-profile incremental builds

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
from 81 to 173.

### Ubuntu Rust Tests on the retained profile

The main sample covers 12 consecutive CI runs from `d81596f73` through
`4433cd324`. Nine ran Rust Tests and three skipped it. The branch sample
covers the recorded Rust Tests attempts for PR #696 across passes 22–38,
including both attempts at `d4f9726ed`. Durations run from job start to finish.

| Sample | Job durations (s), sorted | Median (s) | Over 480 s |
| --- | --- | ---: | ---: |
| `main` | 406, 427, 440, 444, 449, 455, 544, 613, 615 | 449 | 3/9 |
| PR #696 | 380, 419, 436, 461, 461, 467, 574, 599, 601, 609, 630 | 467 | 5/11 |

The medians differ by 18 s across different revisions, with both below 480 s.
Two branch jobs with identical `managym/` code and the same cache key took
380 s and 609 s. The spread limits what the medians can tell us about the
cost of the branch's uv setup, Cargo metadata call and two additional
feature-gated examples.
[380 s job](https://github.com/loopflowstudio/manabot/actions/runs/46871032354/job/143425268677) ·
[609 s job](https://github.com/loopflowstudio/manabot/actions/runs/46877620065/job/143448187563)

Rebuild each row from its GitHub Actions run IDs and attempt numbers.

```bash
rust_job_times() (
  set -o pipefail
  for sample in "$@"; do
    gh api "repos/loopflowstudio/manabot/actions/runs/${sample%/*}/attempts/${sample#*/}/jobs" \
      --jq '.jobs[] | select(.name == "Rust Tests" and .conclusion == "success")
            | (.completed_at | fromdateiso8601) - (.started_at | fromdateiso8601)' || return 1
  done | jq -s 'sort | (length / 2) as $mid
                | {seconds: ., median: ((.[($mid - 0.5) | floor] + .[$mid | floor]) / 2),
                   over_480: (map(select(. > 480)) | length), count: length}'
)

# main
rust_job_times 46741584943/1 46748465925/1 46751229837/1 46753802593/1 \
  46753968730/1 46763372089/1 46768931259/1 46775765354/1 46784008357/1 \
  46784220991/1 46811814440/1 46847974222/2

# PR #696
rust_job_times 46831485159/1 46845060963/1 46848134049/1 46852209998/1 \
  46855382042/1 46858358789/1 46858358789/2 46864167005/1 46867576909/1 \
  46871032354/1 46877620065/1
```

### Reproduce

Use the [installed Loopflow hook](worktree-seeding.md) with an idle built
sibling and cargo-nextest installed. These revisions author cards in Rust, so
run the driver from a checkout of the measured revision, at its root.

```bash
uv run --no-project --python 3.13 python scripts/bench_card_rebuild.py \
  --test-profiles 4931aa9f0 --output /tmp/engine-rebuild.json
```

Each arm uses the same source revision, checkout hook and shared sccache.
The candidate passes `--config profile.test.incremental=true` to Cargo
for tests. The measured profile already enables incremental compilation for
the `managym-cards` catalog crate. The dev profile stays as shipped in both
arms. The benchmark runs Cargo from `managym/` and requires Cargo's target
directory to match the hook's seed before recording a seeded sample.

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

## Python binding crate boundary

Moving the extension module and private policy-input code into the top
`managym` crate cuts the cost of editing `src/python/bindings.rs`. The rules
engine keeps PyO3 implementations for its own types, including deck and
format methods. Both arms use the retained Cargo profiles and keep the
wheel source paths under `managym/src/`.

Three alternating pairs measured a comment edit in `bindings.rs` after both
the Python-featured check and the linked extension were warm. The candidate
reused the engine in every pair. Cargo's timing report attributes about
34–36 s to the engine on each baseline extension rebuild and zero on each
candidate rebuild.

| Command | Wall (s) | CPU-s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Binding edit, Python-featured Cargo check | 9.61 → 1.93 | 9.40 → 1.54 | 1,483 → 383 |
| Binding edit, `maturin develop` | 34.90 → 8.54 | 173.13 → 32.03 | 5,470 → 1,329 |
| State and TLA card, first seeded test | 49.09 → 46.15 | 227.35 → 225.86 | 4,513 → 4,440 |

The state-and-card test passed in all six checkouts. Each rebuilt 23 Cargo
units and reused 59, with a median 3.13 GiB target in both arms. Within the
shared cache, the second arm of each of the first two pairs logged 18 Rust
hits and finished in about 37 s. The other runs took 46–57 s. This supports
keeping the split without treating the state-and-card median as a speedup.

One-time setup warms a distinct engine artifact for each arm. The retry's
baseline setup reused artifacts produced by the preceding attempt. The setup
rows record that cache difference and are excluded from the edit medians.

Both arms compiled the workspace tests from empty Cargo targets. The baseline
took 197.46 s and 847.00 CPU-s. The candidate took 89.88 s and 519.48 CPU-s.
Both compiled 149 Cargo units. The shared daemon logged 45 and 68 Rust hits
respectively, and the one-minute load varied from 114 to 281. This pair checks
that the split still builds the full workspace from an empty target.

The macOS debug wheel preserved the exact bytes at all 156 tracked Rust source
and lockfile paths. The staged source archive selected `extension.rs`. Both
Engine Budget examples type-checked, the Python crate type-checked with all
features, and 164 focused Python, release and CI-selection tests passed.
The local Rust 1.98.1 strict Clippy and workspace formatting checks reported
existing violations. CI and Release packages passed at `27f7d276c`. Its Ubuntu
Rust Tests job is included in the [timing sample](#ubuntu-rust-tests-on-the-retained-profile).
[CI run](https://github.com/loopflowstudio/manabot/actions/runs/46831485159) ·
[Release packages run](https://github.com/loopflowstudio/manabot/actions/runs/46831485052)

### Reproduce

Run from the root of a checkout of the candidate revision, whose cards are
Rust sources, with the installed Loopflow hook and an active CPython 3.13
environment containing Maturin. The split comparison also uses cargo-nextest to
check the card-test inventory.

```bash
uv run --no-project python scripts/bench_card_rebuild.py --python-split \
  --base c3fb01104 --candidate bbb484158 --output /tmp/python-split.json

uv run --no-project python scripts/bench_card_rebuild.py --cold-workspace \
  --base c3fb01104 --candidate bbb484158 --output /tmp/python-split-cold.json
```

The benchmark runs one build command at a time with two Cargo jobs.
`maturin develop --skip-install` builds the debug wheel and copies the extension
in place. The state-and-card comparison uses a separate seeded checkout for
each first test. Each sample records the load, target size, and shared
sccache counters.
[Raw binding and state-and-card receipt](python-split.json) ·
[Raw empty-target workspace receipt](python-split-cold.json)

## Seeded state-and-card verification

One M4 Max run on December 1 reached a passing verifier receipt in **234.18 s
from checkout**, using 944.24 CPU-s and peaking at 5.03 GiB RSS. One-minute load
rose from 16.23 to 60.64. Checkout took 1.35 s, including the hook's seed of
`managym/target`. The verifier passed 1,602 card tests across 16 targets,
275 conformance, rules and vector tests, and 214 Python tests against a fresh
dev wheel.
[Timing and test counts](seeded-verify-plan.json)

This sample uses the earlier benchmark's edit shape. Starting at `c10b56909`
in a fresh seeded worktree, add a comment at `CardType` in
`managym/state/src/card.rs` and append text to the first print text box in
`managym/cards/src/tla.rs` (today `managym/cards/data/tla.json`). Run `uv run --no-sync python scripts/verify_plan.py
run --base HEAD` from that checkout. The sample uses a prepared CPython 3.13 uv
environment. Wall time includes checkout, edits, and receipt publication, and
CPU time sums the checkout and verifier commands. The earlier paired table
measures one directed card test per sample.

## Warm card verification with JUnit proof

Three alternating pairs on the M4 Max used the same warm target and selected
the 11 LEA card tests in `h_l`. The old verifier at `66c377c33` listed the
selection before running it. The new verifier proves the required module
from the run's JUnit report. All six runs passed the same 11 tests with two
build jobs and two test threads. One-minute load held at 4.73.

| Pair | List and run (wall s) | Run with report (wall s) | List and run (CPU-s) | Run with report (CPU-s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.297 | 0.184 | 0.342 | 0.245 |
| 2 | 0.293 | 0.198 | 0.354 | 0.261 |
| 3 | 0.297 | 0.187 | 0.364 | 0.248 |
| Median | **0.297** | **0.187** | **0.354** | **0.248** |

The sample times the verifier's Rust execution, including the temporary
configuration and report check. It excludes checkout, planning, and receipt
publication.
