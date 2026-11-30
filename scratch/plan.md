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

`of_sets(["fdn"])` accepts 32 main-deck and 15 sideboard copies of Hare Apparent.
The native explicit-list test accepts 36 and 15. Llanowar Elves stays capped at
four. `max_copies=1, include_basics=False` keeps Hare Apparent unlimited.
Formats that exclude it reject `unlimited=["Hare Apparent"]`. A Limited pool
of two Hares supplies two copies.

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

## Engine measurement

The release comparison at `d29487e63` against `cef3a3206` reproduced the
step digest, all three full search score digests, action counts and cap counts
above. Both arms used the default examples without the `benchmark` feature.
The host had a one-minute load average of 20.86. Wall times include launch.

| Workload | Base wall | Candidate wall | Base retired instructions | Candidate retired instructions |
| --- | ---: | ---: | ---: | ---: |
| `bench_steps` | 3.94 s | 2.94 s | 37,282,523,311 | 36,915,299,784 |
| `bench_search` | 45.69 s | 38.83 s | 637,192,617,760 | 634,635,026,941 |

A one-second `sample` of candidate `bench_steps` caught 819 stacks, including
39 with `Observation::populate_permanents` at the top and 21 with
`evaluate_board` at the top. On the Hare recipe, Xcode CPU Profiler caught
just two stacks inside the timed steps. One was under
`resolve_top_of_stack → advance_event_batch → drain_pending_events`, the
other under `finish_game_step → populate_permanents`. These short steps
need scoped instruction counts to apportion their cost.

The recipe was `bench_states hare-apparent --sizes 4,8,16 --layers step:resolve`.
Bracketing its existing three calls to `Env::step` per size with
`proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` gave the medians below.
They include observation construction and the counter read (back-to-back
reads cost about 6,000 instructions). Forking and digest generation fall
outside the interval. Candidate wall medians from the ordinary harness
were 21, 46 and 65 µs.

| Existing Hares | Base instructions per step | Candidate instructions per step | Increase |
| ---: | ---: | ---: | ---: |
| 4 | 209,717 | 215,318 | 2.7% |
| 8 | 442,134 | 456,520 | 3.3% |
| 16 | 1,194,468 | 1,227,812 | 2.8% |

To isolate the printed ability, one diagnostic release binary ran the same
positions with Hare's printed static list empty and with `AnyNumberInDeck`
present. Each arm reproduced its corresponding step-only digest. Thread
instruction counters bracketed the step and six functions within it.
The table gives medians of three and inclusive counts for the static scan.

| Existing Hares | Whole step, empty / printed | `try_for_each_functioning_static`, empty / printed | Extra instructions in that scan |
| ---: | ---: | ---: | ---: |
| 4 | 255,425 / 260,733 | 11,813 / 13,709 | 1,896 |
| 8 | 500,618 / 513,739 | 18,569 / 25,369 | 6,800 |
| 16 | 1,278,246 / 1,311,487 | 32,081 / 57,713 | 25,632 |

At size 16, the empty-list control already spent 852,103 instructions in
`drain_pending_events`, versus 858,366 with the printed ability. Both visited
272 trigger sources and fired zero triggers. The shared entry-event matching
cost is a follow-up for `engine-performance`. The static scan accounts for
about 77% of the 33,241-instruction whole-step difference in the diagnostic
binary. Every Hare enters the battlefield static-source index on the strength
of its deck-construction ability, then each scan checks and rejects it.

A release-only probe omitted deck-only Hares at the initial index insertion
while retaining their printed statics. The static scan returned to 11,813 /
18,569 / 32,081 instructions. Whole-step medians fell to 256,476 / 502,478 /
1,277,358. All three work rows and the combined candidate digest matched.
The probe exercised printed Hares. The completed slice below covers mixed
and granted abilities and checks the index in debug builds.

### Battlefield static-source index

Completed in `b58a0ae62`. The index reads each permanent's effective statics
after layers resolve and uses the existing function-zone rule. A Hare with
only its printed ability stays out. A battlefield grant enters at its actual
ability slot. The debug oracle compares the index to a battlefield walk in
zone order. The engine no longer keeps a second list of sources during grants.

The same release harness bracketed each `Env::step` with the process retired
instruction counter. The table gives medians of three for the pre-slice engine
and the committed implementation. Each step produced exactly N Rabbits.

| Existing Hares | Before | After | Change |
| ---: | ---: | ---: | ---: |
| 4 | 215,078 | 210,983 | −1.90% |
| 8 | 455,412 | 444,398 | −2.42% |
| 16 | 1,227,911 | 1,194,054 | −2.76% |

The step-only digest matched
`5afedd15d3212aa443654730a6eedb0f472754fcc1d22a43b83940766e0beb1b`.
The work rows matched, including 20, 72 and 272 trigger visits and zero
triggers fired. The three full per-size digests in **Card performance**
also matched across actions, resolution, characteristics, triggers and observation.

| Default release workload | Pre-slice instructions | After | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 36,920,532,981 | 36,937,192,531 | +0.05% |
| `bench_search` | 634,944,989,273 | 635,551,222,954 | +0.10% |

Both totals remained below the recorded branch base. The 512 games matched
their step count and digest. All three search seeds matched every action
count, full score digest, simulation count and cap count. Wall times were
3.18 / 3.21 s for steps and 56.32 / 77.16 s for search. The one-minute host
load average after the run was 87.63.

The 18 focused debug checks passed, including format legality, Hare's entry
trigger, a copy with an additional static, the layer and payment checks, and
index membership across grants, ability loss and phasing.

## Deferred findings

- Both `bench_states` debug self-tests still fail. At size 10, Lathril
  yields no tap checkpoints where the test expects nine. The duplicate
  convoke recipe offers one `WaterbendTap` where the test expects four.
  Both assertions produced the same values on `cef3a3206`, using only the
  vector callback mutex needed to compile the base harness.

## Performance review decision

Advance to compression. The preceding pass targeted repeated battlefield scans
of Hare's deck-construction ability. Against the same-machine branch base
(`cef3a3206`), final resolution instructions at 4, 8 and 16 Hares differed by
+0.60%, +0.51% and −0.03%. The earlier 2.7–3.3% penalty disappeared at the
largest board, with the same Rabbit counts, legal actions and observations as
before the index change. The debug index test passed again on the reviewed
tree, including a Hare whose granted battlefield ability functions at slot 1.

The final uninstrumented release retired 0.93% fewer instructions for
`bench_steps` and 0.26% fewer for `bench_search` than the base in **Engine
measurement**, with matching behavior digests. The review rerun retired
36,968,871,434 instructions for steps and reproduced the 512-game digest.
Search reproduced all three score digests, simulation counts and zero caps.
Host contention limits any wall-time claim. A two-second CPU sample of the final search found
`evaluate_board` at the top of 193 stacks and mana payment source enumeration
at the top of 79. The profile and instruction counts give no further
card-specific optimization target.

The superlinear trigger dispatch remains an `engine-performance` follow-up.
In `managym/examples/bench_states.rs`, the `hare-apparent` resolution visits
20, 72 and 272 sources on both arms for zero triggered abilities. The base
already pays this cost for the same Rabbit entries.

## Compression check

The focused debug run passed all 15 selected tests across `format::`,
`flow::functioning_abilities::tests`, `static_source_index_scales` and
`play_routes_evaluates_conditional_grant`. It exercised the combined
Constructed exemption mask and the shared traversal of effective statics,
including source order and the Hare's granted ability at slot 1. The release
instruction counts above were collected before this compression pass.

## Ship review

The paired Linux Engine Budget on published head `ba1d33a8d` passed against
reference `b612847b7`. Steps per second changed from 32,838 to 31,575
(−3.85%), total Search-64 time from 62.930 to 66.066 s (+4.98%), and worst
reply from 1.681 to 1.765 s (+4.97%). Step and full search score digests,
per-seed action and simulation counts, and the slowest decision per seed
matched. The per-simulation time increase was consistent across seeds and
sample order. The stored reference predates mana, search, and heuristic
changes on the branch base.

Academy CI found two stale active authored-match receipts. The regenerated
authority and parity receipts retain the same 174 Commands, presentation,
ordered consequences, and stale rejection proofs. Only catalog-bound state
hashes and recording identifiers changed. Earlier receipts are retained.
Both focused Academy receipt suites passed locally on `997d4ef5f`.

MTG-490 now carries the Hare trigger stress witness. MTG-549 tracks the two
inherited payment benchmark failures. The reading page is
`scratch/ship-review.html`.
