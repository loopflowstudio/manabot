# Card rebuild benchmark

Cards are JSON files under `managym/cards/data/`. `managym/cards/build.rs`
reads all of them, validates them and writes the binary blobs that
`managym-cards` embeds. An edit to one card therefore reruns the build script
and recompiles that crate, whichever set it is in.

Compared with cards written in Rust, one crate per set, a TLA text edit and a
rules-type edit rebuild about twice as fast. A LEA text edit is slower.

Times are median wall seconds from edit to a passing directed test, or to a
finished build, with the range of three samples in parentheses.

| Edit | Rust set crates, s | Data files, s |
| --- | ---: | ---: |
| LEA card text, one test | 2.75 (2.71–2.80) | 4.11 (4.05–4.23) |
| TLA card text, one test | 23.69 (23.67–23.87) | 11.78 (11.74–11.78) |
| Rules type, one LEA test | 96.96 (90.41–99.26) | 47.55 (47.54–52.21) |
| Rules type, then `cargo build -p managym --lib` | 43.28 (40.20–44.81) | 44.15 (43.92–47.28) |

The rules-type edit adds a comment beside the `CardType` declaration in
`managym-state`. In the test build, the Rust layout recompiled the engine
(40.5 s of unit time) and every card crate (110 s, overlapping). The data
layout recompiles the engine (40.9 s), two copies of `managym-state` (8.4 s
and 3.8 s, because the build script needs its own), and about 3 s of
`managym-cards` units, of which running the build script is 0.5 s. CPU time
fell from 394 s to 255 s.

The `cargo build` row runs right after the test, so the build script's copy of
`managym-state` is already fresh. A build run first would also pay for it.

## Startup

Cold `catalog()` initialisation, median of 21 process runs. Instructions are
retired instructions over a run of the same binary that skips the catalog.

| Profile | Rust, ms | Data, ms | Rust, M instructions | Data, M instructions |
| --- | ---: | ---: | ---: | ---: |
| dev | 6.2 | 4.1 | 60.8 | 50.9 |
| release | 5.7 | 3.6 | 51.5 | 45.3 |

Peak resident memory over the same empty run fell from about 36 MB to 21 MB.
The embedded blobs total 1,532,038 bytes, of which `cards.bin` is 1,509,033.

## Engine benchmarks

`scripts/engine_budget.py sample` ran both builds of `bench_steps` and
`bench_search` in both orders. State digests are identical. Median
`bench_steps` instructions rose 0.36% (33.070 to 33.189 billion, three runs
each); the cause has not been isolated. Search wall times differ by at most
2.5%, on a loaded host.

## Method and limits

Measured on 2026-12-09, `ea10ccdcf6` (Rust set crates) against `d365994929`
(data files), exported side by side with their own target directories. The
host was a shared 16-logical-CPU arm64 Mac with two Cargo build jobs. Load was
13–39 during rebuilds and about 23 during startup runs, so compare wall times
within a table only. Each cell uses a warm target. Fresh worktrees, cold
workspace builds and shared compiler caches were not measured.

Raw receipts for the earlier Rust card layouts (per-set crates, and the
engine/cards split) are in
[card-rebuild-per-set.json](card-rebuild-per-set.json) and
[card-rebuild.json](card-rebuild.json).

## Reproduce

`scripts/bench_card_rebuild.py` compares card-text and source edits across two
revisions, in fresh worktrees with the pinned Loopflow sccache. Both revisions
must keep cards in data files.

```sh
uv run --no-project python scripts/bench_card_rebuild.py \
  --base <revision> --candidate <revision> --output /tmp/card-rebuild.json
```
