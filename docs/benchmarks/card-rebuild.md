# Card rebuild benchmark

Editing Ancestral Recall's printed text and running its directed test took a
median of 30.22 seconds after the crate split, down from 55.27 seconds with
the original layout. Both sides used non-incremental compilation for this
comparison.

## Crate layout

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

## Test profiles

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

The default enables incremental compilation for `managym-cards` and
`managym` in the test profile. The selected scope cut about 27 seconds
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
Cargo's `rustc-wrapper`. The driver registers temporary worktrees with its
own cache and writes to new receipt paths.

```sh
uv run --no-project python scripts/bench_card_rebuild.py \
  --base bde0e6578 --candidate ff859b159 --output /tmp/card-layout.json
uv run --no-project python scripts/bench_card_rebuild.py \
  --test-profiles --candidate ff859b159 --output /tmp/card-profiles.json
```

The timed test command is the following. The profile run passes overrides via
`cargo test --config` and retains their exact arguments in each sample. The
layout run also times `cargo build` with the same manifest, lock and timing
flags.

```sh
cargo test --manifest-path managym/Cargo.toml --locked --timings --message-format=json \
  -p managym-cards --test cards lea::ancestral_recall_draws_three -- --exact
```
