# MTG-541 Plan: Derive card-printed deck copy-limit exceptions (Hare Apparent) in `managym.format`

## Outcome

`Constructed` derives Hare Apparent's printed "A deck can have any number of
cards named Hare Apparent." from the card definition, with no name allowlist.
Legality gates the exception (CR 113.6n: it cannot make an illegal card legal);
pool-based Limited still bounds it by pool count (CR 100.2b); explicit
`unlimited=[...]` stays as a separate format-level override and composes
idempotently. Hare Apparent is the only defined card with such an exception;
Tempest Hawk, Cid, Slime Against Humanity belong to their set Tasks and pick
the primitive up automatically.

## Done

- Pass 1 (`97730b5d3`): side-field design — `DeckCopyLimit {Unlimited, Max(NonZeroU32)}`
  on `CardDefinition` and `ObjectDefinition`, `Axis.deck_copy_limits`,
  `card_copy_limit` in `constructed.rs`, Limited pool test, Python tests in
  `tests/training/test_format_legality.py`, `format.pyi` and
  `docs/deck-building.md` text. Concept review at `a8c2c94be`
  (`scratch/concept-review.page.html`) ran `cargo test -p managym --lib format::`
  in debug: 9 passed. No other recorded test results for pass 1.
- Pass 2 (`955c9471a`) moved Hare Apparent's exception into `StaticAbility::AnyNumberInDeck`, gated it by format legality, and removed the side fields and unused fixed-count option.

## Concept review findings

- Pass-1 review (F1 side field → `StaticAbility`, F2 drop `Max(n)`, F3 cite
  CR 113.6n) all taken in `955c9471a`. **For ship-review:** F1 alternative was
  keeping the field plus a CLAUDE.md exception — passed over because it writes a
  second card model into the rules.
- Pass-2 review at `87055b551` (`scratch/concept-review.page.html`): concepts
  aligned, nothing structural. N1 (doc comment on `Axis.any_number`) applied in
  realign; N2 (`unlimited=[…]` input vs `fmt.unlimited` mask share a word) kept —
  both published and documented, a rename costs a deprecation cycle.
  Review reran debug `format::` 9, `deck_construction_ability` 1,
  `hare_apparent static_` 6 — all passed.

## Pass 2 verification

- 14 focused debug Rust tests passed across formats, game zones, Hare Apparent
  and static ability observability.
- 83 format, belief, pinned-pilot and public API tests passed against the
  rebuilt CPython 3.13 dev extension. The public API snapshot check passed.
  The rendered decision text includes the printed copy-limit sentence.
- The catalog digest moved. The Academy fixture refresh replayed the recorded
  offer labels, and 12 checked-demo and choice-navigation cases passed.
  The active Rust conformance evidence recorded 14 replay cases over 3,161
  commands. Its counts, outcomes and Phase report matched the prior evidence.
- Workspace `cargo fmt --all --check` reported 19 hunks already present at
  the start of the pass. Focused Clippy passed with `reversed_empty_ranges`
  allowed on the command line for the existing `1..=0` sentinel in
  `managym/src/flow/play.rs:1803`.

## Edge cases the tests already pin (keep passing)

`of_sets(["fdn"])` accepts 36+15 Hare Apparent; Llanowar Elves still capped at
4; `max_copies=1, include_basics=False` keeps Hare Apparent unlimited; non-FDN
formats keep it illegal and `unlimited=["Hare Apparent"]` raises; Limited pool
of 2 caps at 2.

## Card performance

Apple M4 Max, macOS arm64, Rust 1.98.1. Locked release builds from the branch
base `cef3a3206` and candidate `39b31b277` used isolated targets. The default
`bench_steps` and `bench_search` workloads ran without `benchmark` features.
Retired instructions came from `/usr/bin/time -l`.

| Benchmark | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 37,240,997,046 | 36,922,826,272 | −0.85% |
| `bench_search` | 637,325,447,081 | 634,648,540,473 | −0.42% |

Steps matched at 512 games, 119,453 decisions, zero caps and digest
`9897414478134187774`. Search matched at 40 decisions per seed, 6,208 / 7,424 /
6,976 simulations, zero caps, identical action counts and identical full score
digests in seed order:

- `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45`
- `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2`
- `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c`

The same `hare-apparent` recipe ran in both instrumented release builds with
`actions,step:resolve,characteristics,triggers,observe`. Each size resolves one
Hare trigger and checks that it makes exactly one Rabbit per existing Hare.
All layer work rows matched. Instructions cover the whole process, including
fixture setup and digest generation. The resolution counters isolate the step.

| Existing Hares | Base instructions | Candidate instructions | Resolution calls / states (both) | Trigger source visits (both) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 123,877,252 | 123,728,401 | 0 / 0 | 20 |
| 8 | 102,413,933 | 102,278,345 | 0 / 0 | 72 |
| 16 | 109,652,776 | 108,742,301 | 0 / 0 | 272 |

Stress digests bind the catalog digest, which changes when Hare Apparent gains
the printed static ability. The base and candidate digests at each size were:

| Hares | Base digest | Candidate digest |
| ---: | --- | --- |
| 4 | `c090cb24d4d811cd1efa3cb964f4582842d810adaf0bad6b1e89112c3b62ad8f` | `359811464a6c6b1ecb6fe9b2a15c2a697eabf2980db5e3bba34894950efc5e25` |
| 8 | `146c754b64979e9b4a38ae8672f2ef071204f0e5eba47b35e8dbbaedc5a77b88` | `76be5bf2a9793b942970a3711577fbd464eafbb71bb70cab9f8f74195b243fa0` |
| 16 | `52901ca3e2fa8d6ace1d5537795c7496ad743b800066e241d8520336e50f46d6` | `ba5f8f6e1dbe90581885dfb99ec94c46f9a535298dc94bbc3feab113ce7e8110` |

Route `optimize` on the newly legal large Hare board. Scope `engine-measure`
to `hare-apparent` at `resolution` in `step:resolve`. The step visits
`N × (N + 1)` trigger sources for `N` Rabbit entries and fires zero triggers.
The base reproduces that shared dispatch cost. Shared changes to event matching
belong in an `engine-performance` Task. `bench_steps` and `bench_search` pass
the branch comparison.

`bench_states` on the base already failed to compile because the vector callback
requires `Sync`. The benchmark now uses a mutex for that callback. The observe
layer has exclusive buffer access and takes no lock. The size-4 vector smoke
run passed at all three checkpoints. The existing
`recipes_reach_large_boards_and_real_combat_choices` test fails on both builds
at `convoke-duplicates`, which offers one `WaterbendTap` where the test expects
four. The base reproduced it without the Hare recipe.

## Deferred findings

- Engine Budget remains for CI.
