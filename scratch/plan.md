# MTG-491 Make replacement-effect order the affected player's choice

Slice 1 (`08b5b0307`): native source traversal, active-player-first simultaneous choices, resumable Manifest Dread; 18 focused debug tests.

Slice 2 (`d8a54ae5c`): replacement offers share public object references with continuation records; live permanent/emblem and Lightning Bolt witnesses pass across native skipping, LLM text, Academy modal/narration and Command replay. Pinned pilot, public API, frozen semantic receipts and frontend prompt test passed on the rebuilt cp313 extension.

Slice 3 (`93fdbcf63`): one active-player-first queue for meld, entry and replacement choices, with hidden-move sampling guarded by the paused member and retained replacement or entry state. All 17 focused debug tests passed, including the board wipe that commits after both players choose. The live Bolt witness has a single affected member and the pinned pilot decks cannot reach mixed member questions, so the Python checks were carried forward from Slice 2.

Concept review of Slice 3 (`1f5ee3c8a`): concepts align; one queue applies CR 101.4 to every member question; no implementation pass remains. The review re-ran the 17 focused debug tests at `a9e9d2a08` (all pass).

Chosen for review: when the active player has an entrant question and an earlier non-entry question, `next_question` offers the entrant question first (CR 101.4 lets one player order their own choices). Alternative: follow member order; passed over because both are legal and member order would add a rule.

Settled review notes: `Decision::OrderReplacement` keeps its name (hashed tokens, frozen stage strings, Academy narration keys); `OrderEntryChoices` holding `MemberQuestion` with `entrant()` panicking on a non-entrant is accepted, since `next_question` is the single constructor.

## Compress verification

All 18 focused native debug tests passed with
`test(/replacement|manifest_dread|apnap|retained_creation_precedes_allocation/)`.
The last case checks that token multiplication finishes before allocation and
that each entry retains its choices. The Academy Lightning Bolt test passed
against the existing cp313 extension. The native pass exercised the Rust
changes, including the hidden-move guard, which now includes meld order and
the chosen attack target.

The conformance, rules, scenario and broad Academy suites run in CI.

## Engine Budget comparison

Compared checkout base `cef3a3206` with `e594beeaa` on one Apple M4 Max
with Rust 1.98.1, using locked release builds and `/usr/bin/time -l`.
Both benchmarks ran without the `benchmark` feature.

| Benchmark | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 37,292,180,864 | 37,068,706,190 | −0.60% |
| `bench_search` | 637,032,073,948 | 635,432,413,758 | −0.25% |

Both step runs completed 119,453 steps in 512 games with zero caps and
digest `9897414478134187774`. Search matched all action counts, simulation
counts, and full score digests over 40 decisions per seed, with no cap hits.
The 64-bit search digests also match the recorded Engine Budget reference.

| Seed | Simulations | 64-bit digest | Score digest (BLAKE3) |
| ---: | ---: | ---: | --- |
| 1 | 6,208 | `16432375288198849020` | `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45` |
| 2 | 7,424 | `12945150739141146268` | `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2` |
| 3 | 6,976 | `200128212830785895` | `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c` |

## Replacement stress states

`bench_states` needed the same harness repair on both revisions.
`VectorEnv::step_isolated_into` requires a `Sync` callback, so the
observation buffer uses a mutex for the vector write. Both builds produced
the same work rows and digest for the `mixed` size-4 observation and vector
smoke check. Workspace formatting reports the same pre-existing diffs on
both revisions, and the example passes `rustfmt --check`.

No card definitions changed. The five existing recipes exercise replacement
ordering and a sparse-source control. Each retired-instruction count covers
one release `bench_states` process with `--features benchmark`, including
fixture setup and the selected checkpoint layers. Values within a row follow
the listed size order.

| Recipe | Sizes | Layers | Base instructions (millions) | Candidate instructions (millions) |
| --- | --- | --- | --- | --- |
| `entry-cascade` | 5, 10, 20 | `step:damage,step:choice,step:resolve` | 135.118, 142.326, 160.018 | 133.812, 142.054, 162.497 |
| `angel-life-gain` | 4, 8, 16 | `step:resolve,step:choice` | 124.947, 132.992, 147.823 | 125.287, 133.194, 148.140 |
| `giada-entry` | 4, 8, 16 | `step:resolve,step:choice` | 136.503, 148.889, 188.447 | 136.585, 149.683, 187.446 |
| `militant-mill` | 4, 8, 16 | `step:resolve,step:choice` | 123.762, 125.022, 128.271 | 123.623, 124.738, 128.231 |
| `mixed` | 4, 8, 16 | `actions,step:damage` | 106.747, 116.985, 147.451 | 106.360, 116.125, 144.758 |

All deterministic work rows matched. Payment search calls and states were
zero throughout the selected checkpoints. The Giada sweep already gained
about 40 million instructions from size 8 to 16 on the base, and the
`mixed` damage step examined 12, 112 and 448 trigger sources on both
revisions. These are existing costs.

| Recipe | Base digest prefixes (by size) | Candidate digest prefixes (by size) |
| --- | --- | --- |
| `entry-cascade` | `ee71cac61446`, `9a97be9e5d34`, `03cf4db308b5` | `d478fc06487f`, `e22f26aaeedc`, `f15338c4c0a4` |
| `angel-life-gain` | `ef2ad9146c59`, `cf9603c150b3`, `e3cdfbf88fa0` | Full match |
| `giada-entry` | `a99e2c87ab60`, `17f42a5f4af7`, `794b27ffa030` | Full match |
| `militant-mill` | `ab5c16e45a74`, `884c73d5fb9d`, `35695c788d37` | Full match |
| `mixed` | `606e817ad25f`, `52fb6e2f49cb`, `9f03be3e7f4b` | Full match |

The first `entry-cascade` digest difference is the pass into combat damage.
At every size the same seat-1 chooser sees the same ordered Gratuitous
Violence and Fog Bank offers on batch member 2. The scheduler now applies
uncontested replacements to 6, 12 and 24 additional pending damage members
before suspending to ask that question. The size-20 process retired 1.55%
more instructions. Neither Engine Budget benchmark regressed, and the
stress sweep found no new superlinear work requiring an optimization pass.
