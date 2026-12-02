# Card rebuild benchmark

Splitting card crates and test roots cut the median time for an Ancestral
Recall edit and directed test from 38.54 s to 8.20 s in a fresh worktree with
warm caches. A repeat edit fell from 3.05 s to 1.49 s. Other small-set edits
also got faster, including VOW's single trial from 2.70 s to 0.86 s.

The largest set stayed expensive. TLA took 19.64 s before the split and
18.62 s after it in one trial per revision. A rules-type edit still rebuilt
the entire catalog and moved from 43.14 s to 38.86 s at the median. The
202-test gate across three roots slowed from 4.08 s to 4.55 s, with
non-overlapping sample ranges. The cold workspace test build took about
22 s longer, rising from 100.51 s to 122.72 s in one sample per revision.

## Per-set card crates and test roots

Three cohorts compare the engine/cards split at `639441834` with the per-set
split at `97eb8e77e`. Both ran on a 16-logical-CPU arm64 Mac with Cargo and
rustc 1.98.1 and two Cargo build jobs. Each revision used a private sccache
seeded from unedited builds. The workspace and directed tests used separate
targets to seed the cache keys for both package selections.

Each cohort starts with a fresh worktree and two successive Ancestral Recall
text edits. In the same target it then edits LEA, GTC and SOS and runs all 202
tests mounted by `d_g`, `h_l` and `sos`. The baseline runs those same 202 tests
through module filters in its single test target. Finally, a comment beside
the `CardType` declaration exercises a rebuild through the state crate. The
profiles are each revision's default and the same profile with incremental
compilation disabled.

Times are medians with the range of three samples in parentheses.

| Edit | Baseline default, s | Split default, s | Baseline incremental off, s | Split incremental off, s |
| --- | ---: | ---: | ---: | ---: |
| Fresh worktree, first Ancestral Recall edit | 38.54 (37.42–38.63) | 8.20 (6.80–8.34) | 35.78 (35.23–36.00) | 8.19 (7.20–8.24) |
| Same worktree, second Ancestral Recall edit | 3.05 (3.01–3.09) | 1.49 (1.45–2.21) | 30.98 (30.63–31.85) | 2.22 (2.21–2.25) |
| LEA, GTC and SOS edit, 202 tests | 4.08 (4.06–4.10) | 4.55 (4.46–5.44) | 31.00 (30.94–31.04) | 6.04 (5.03–6.10) |
| Rules type edit, Ancestral Recall test | 43.14 (41.63–43.93) | 38.86 (37.78–39.57) | 43.09 (42.15–43.54) | 40.55 (37.67–43.25) |

All six fresh-worktree runs on the split revision logged cache hits for
the state crate, engine, test support, tokens, shared printed objects and 14
untouched set crates. These libraries stayed Cargo-fresh on repeat card
edits in the same target. The first multi-set invocation also linked two
test roots that the preceding directed test had never run. The rules-type
edit rebuilt the engine and the whole card catalog.

The default test profile keeps incremental compilation on `managym-cards`
and its test binaries. For the split revision, disabling incremental
compilation moved the repeat median from 1.49 s to 2.22 s and the multi-set
median from 4.55 s to 6.04 s.

### Authoring check and set size

| Check after one warmed Ancestral Recall edit | Median (range), s |
| --- | ---: |
| Baseline, `cargo check -p managym-cards` | 0.90 (0.90–0.91) |
| Split, `cargo check -p managym-cards` | 0.19 (0.19–0.20) |
| Split, `cargo check -p managym-cards-h-l` | 0.12 (0.12–0.12) |

The aggregate command rechecked the edited set and the catalog. It took
0.07 s longer at the median than checking the set alone.

One directed test per set after one text edit, with that test root
warmed in the same target. These trials used the default profiles.

| Set file | Baseline, s | Split, s |
| --- | ---: | ---: |
| `lea.rs` | 2.97 | 1.49 |
| `vow.rs` | 2.70 | 0.86 |
| `sos.rs` | 3.89 | 2.20 |
| `fra.rs` | 5.37 | 3.94 |
| `fdn.rs` | 7.34 | 6.15 |
| `tla.rs` | 19.64 | 18.62 |

The VOW row runs the shared printing-index test because that revision has
no VOW-specific test root.

### Workspace test build

A single cold `cargo test --workspace --no-run` took 100.51 s on the baseline
and 122.72 s after the split. The debug target occupied 2,182 MiB on the
baseline and 2,189 MiB after the split. These samples cover compilation and
linking on the shared Mac. The directed timings above include running the
tests.

The first Ubuntu PR [Rust Tests job][rust-tests-job] took 6 min 45 s from
start to finish, 75 s under the eight-minute budget. This is a CI job
duration, including setup and test execution, on a different machine from
the local compilation and linking samples.

[rust-tests-job]: https://github.com/loopflowstudio/manabot/actions/runs/46771758550/job/143086899843

### Measurement limits

One-minute system load at command boundaries ranged from 230.4 to 341.5 on
the shared Mac's 16 logical CPUs. The per-set timings and cold workspace
build use one sample per revision.

[Per-set measurement receipt](card-rebuild-per-set.json)

## Earlier engine and cards split

Three alternating pairs compared `bde0e6578` with `ff859b159` on a
16-logical-CPU arm64 Mac with Cargo and rustc 1.98.1 and two Cargo jobs.
Each revision had its own private sccache, seeded with the unedited directed
test and ordinary dev build. Each measured worktree started without a target
directory. The edit changed the same string in both arms, with distinct text
per cohort and edit. The dev build used a different engine feature set, so it
had an untimed build in the measured worktree before its edit.

| Case | Original median (range), s | Split median (range), s |
| --- | ---: | ---: |
| First edited test in a fresh worktree | 59.86 (59.47–60.33) | 34.56 (34.09–35.88) |
| Second edited test in the same worktree | 55.27 (55.24–55.74) | 30.22 (30.10–30.34) |
| Edited build in the warmed dev target | 44.02 (44.01–44.22) | 18.75 (18.68–18.85) |

| Cargo unit | First edited test, s | Second edited test, s | Edited dev build, s |
| --- | ---: | ---: | ---: |
| Original `managym` library | 25.22 | 25.22 | 25.27 |
| Split `managym-engine` library | 0.92 | Fresh | Fresh |
| Split `managym-cards` library | 18.41 | 18.46 | 18.37 |
| Split `managym` library | 0.11 | 0.11 | 0.11 |
| Split `tests/cards.rs` | 11.17 | 11.14 | |

Cargo unit times are medians. They may overlap. The private sccache log
attributed an engine cache hit to all three fresh split worktrees. Cargo
reported the engine library fresh in all six split repeat edits and warmed
dev builds. The edited cards library missed sccache in all 18 timed builds and
tests. The one-minute load sampled at the start and end of the timed commands
ranged from 45.53 to 216.21. Raw evidence includes exact revisions, commands,
toolchain and sccache identities, workspace unit times and per-crate cache
outcomes, command-level cache counters, and load samples.
[Measurement receipt](card-rebuild.json)

### Earlier test profiles

The profile comparison used `ff859b159`, two Cargo jobs, and a single private
sccache seeded by an unedited test with incremental compilation off. Each arm
ran the unedited test once in a fresh worktree. In another fresh worktree it
ran the same three text edits as the other arms. The last two edits reused
that arm's target directory. The order rotated between edits and only one
Cargo command ran at a time. Disk figures measure allocated space under
`target/debug` after Cargo returns.

| Incremental scope | Fresh unedited, s | First edited, s | Repeat median (range), s | Fresh unedited, MiB | After third edit, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 17.58 | 35.08 | 30.36 (30.33–30.39) | 451 | 483 |
| Whole test profile | 49.39 | 48.88 | 3.18 (2.75–3.61) | 1,557 | 1,693 |
| Cards and top crate | 37.51 | 37.50 | 3.17 (3.08–3.26) | 781 | 959 |

| Cargo unit | Off first / repeat, s | Whole profile first / repeat, s | Cards and top first / repeat, s |
| --- | ---: | ---: | ---: |
| `managym-state` library | 0.19 / fresh | 2.49 / fresh | 0.20 / fresh |
| `managym-engine` library | 1.04 / fresh | 30.28 / fresh | 1.02 / fresh |
| `managym-cards` library | 18.80 / 18.46 | 17.80 / 0.91 | 19.59 / 1.04 |
| `managym` library | 0.11 / 0.11 | 0.14 / 0.23 | 0.12 / 0.12 |
| `tests/cards.rs` | 11.49 / 11.32 | 12.69 / 1.54 | 12.81 / 1.50 |

The repeat figures are medians of two edits. The engine and state libraries
hit sccache in both fresh targets with incremental off or scoped to cards
and the top crate. The whole test profile compiled the engine and state
libraries in both fresh targets. Every
repeat retained both libraries as Cargo-fresh. The unedited cards library
hit sccache with incremental off and compiled in both incremental arms.
The one-minute load at command boundaries ranged from 40.59 to 56.48.

The `639441834` test profile enabled incremental compilation for
`managym-cards` and `managym`. That scope cut about 27 seconds
from the median repeat while retaining fresh-worktree engine cache hits.
It added 2.42 seconds to the first edited test and 19.93 seconds to the
first unedited test in this run. After three edits it used about 477 MiB
more than the non-incremental target. The dev profile keeps incremental
compilation off. These measurements cover one card's text edit on this Mac.

An incremental repeat recompiles the edited set file's module, so its cost
grows with that file. One string edit to the first card of each set, built
after an unedited build in the same target on `c480d1c33`, compiled the
`managym-cards` library in:

| Set file | Lines | `managym-cards` library, s |
| --- | ---: | ---: |
| `lea.rs` | 577 | 1.0 |
| `sos.rs` | 1,235 | 1.9 |
| `fra.rs` | 3,317 | 3.4 |
| `fdn.rs` | 5,088 | 5.5 |
| `tla.rs` | 11,585 | 17.8 |

The engine library stayed fresh in every case, and `tests/cards.rs` took
about 1.4 seconds. A TLA edit gains little from incremental compilation.
These are single runs, not a paired comparison.

## Reproduce

Run from the repository root with the pinned Loopflow sccache configured as
Cargo's `rustc-wrapper` and cargo-nextest installed. The driver uses private
caches and temporary worktrees and writes each verified sample to a new
receipt. It checks the current arm's active card-test mounts and lists their
runnable tests after measuring Cargo.

```sh
uv run --no-project python scripts/bench_card_rebuild.py \
  --base 639441834 --candidate 97eb8e77e --output /tmp/card-rebuild-per-set.json
```

The receipt records commands, revisions, test counts, Cargo artifact
freshness and unit times, per-crate cache results, and one-minute load
samples. The earlier engine/cards comparison used the version of the
driver at `639441834`.
