# MTG-605: Measure which card abilities resolve in bounded rules fuzzing

Task sentence: "reports, per card in the catalog, which abilities ever resolve
(and which never do), plus every engine panic, hang or invariant break it hits,
each with a replayable seed." File non-trivial bugs the full-catalog sweep
surfaces as Tasks in `engine`; fix cheap localized ones here.

The catalog sweeps and verification are recorded in [the baseline](coverage-baseline.md).
The concept review (`.lf/scratch/concept-review.page.html`) found the first
plan built about twice what the Task asks: a second fuzzer and receipt, a
seven-way outcome taxonomy, a minimizer, two hang detectors, two position
tiers, two policy modes and a hand-picked cohort. This plan is the smaller one
it recommends.

## User-visible outcome

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000 \
  --report target/semantic-conformance/ability-coverage.json \
  --failure-dir target/semantic-conformance/coverage-failures
```

Debug build, so engine `debug_assert!`s are live. Prints a short summary and
writes a deterministic JSON report (`elapsed_ms` aside):

- Every non-fixture catalog card in scope (`--sets all|<csv>` or
  `--cards <csv>`), with each printed ability keyed
  `(definition, face, kind, printed_index)` and its counts. The report derives
  a status: `resolved` (resolved > 0), `stacked_never_resolved`
  (stacked > 0), `never_reached`. Replacement and prevention effects read
  `applied` or `never_applied`. Ordinary statics and keywords are listed.
  Each card and its back face use that card’s key-seeded case, regardless of
  scope. The report includes totals by kind and status.
- A ranking of `never_reached` and `stacked_never_resolved` by ability kind,
  with sample cards, so generator work and engine suspects are separated.
- Every distinct failure (panic, timeout, invariant break, `AgentError`), one
  receipt per distinct error string (shortest tape kept), replayable with
  `semantic_conformance replay <receipt.json>`.

Unknown set or card fails before any game. Exits non-zero if any failure was
recorded, after writing the report and receipts. On timeout, coverage saves
a partial report with the completed cases, the card key in `stopped_at` and
the remaining front-face keys in `not_run`.

## Shared mechanisms

- **Coverage sink.** `Option<Box<AbilityCoverageSink>>` on `Game`, outside
  `GameState`, `None` by default and on clone, never hashed — mirrors
  statistics/presentation sinks. Keeps `MATCH_STATE_HASH` and the 14 frozen
  `conformance/semantic-kernel-w17-v6/` cases untouched. `size_of::<Game>()`
  ceiling 5248 must hold.
- **Two counts per ability key**: `stacked` where an object goes on the stack,
  `resolved` beside the four existing `capture_resolution` calls
  (`flow/decision.rs:2040,2045,2047`, `flow/resolution.rs:2729`). Mana
  abilities count both at once (`flow/mana.rs`). Replacement/prevention gets
  one `applied` count at `apply_replacement` (`flow/proposed_event.rs`). No
  fizzle, CR 603.4, counter or decline hooks: a declined "may" has resolved
  (CR 608.2d); countered/fizzled/intervening-if all read as stacked, not
  resolved.
- **Granted abilities** count against the grantor's static ability that
  printed the grant (via `granted_by`); printed-in-place abilities count
  against their own `(definition, face, kind, index)`.
- **One case loop, one receipt.** `fuzz` and `coverage` share one case
  function: build a start, play seeded legal actions, run harness invariants
  after each step, catch panics, write a receipt. `fuzz` adds the reference
  executor (unchanged flags and behaviour); `coverage` turns the sink on and
  aggregates. `FailureReceipt` gains `start: Start { decks, edits:
  Vec<GameStateEdit> }` in place of `orientation` (schema bump; `Orientation`
  becomes a named start with no edits). `ReplayCase` (frozen) is untouched.
- **Starts** use only the player's own legal deck plus `GameStateEdit`s.
  `GameStateEdit` (`flow/state_edit.rs:69`) gains hand and graveyard
  destinations; nothing else gets a private placement vocabulary. Receipts say
  whether their start had edits, so triage can tell reachable positions from
  injected ones.
- **Timeouts**: keep each chosen action before stepping. A watchdog at
  `--case-timeout-ms` (default 30000, process CPU on Unix, wall elsewhere)
  writes the receipt and exits non-zero.
  Coverage also writes its partial report. No `Game::tick()` iteration cap.
- **Invariants** (`conformance/invariants.rs`): only checks the engine lacks —
  zone/stack bijections and `Observation::for_player` for both seats. A check
  that proves generally useful moves into the engine as a `debug_assert!`.
- **Positive controls** wrap the step function in the harness; no fault hook
  in the engine.

## Passes

**Pass 1 complete** in `f97a2a7309` and `bbf0302259`. The first sweep found 1,109 unreached rows and six stacked-only rows. Triggered, activated and spell programs account for 1,049 of the unreached rows. See [the baseline](coverage-baseline.md) for scope, limits and checks.

**Pass 2 complete** in `ec1172c34c`. Seeded creature, graveyard and spell targets and doubled the starting basics. [Four-set coverage](coverage-baseline.md#four-set-comparison) rose from 92 to 121 resolved rows.

**Pass 3 complete** in `2e01418034`. Shared layer reads clear the Krenko timeout. The [full sweep](coverage-baseline.md#completed-full-catalog-sweep) completed 1,843 cases with zero failures and 1,444 of 2,305 resolution-rated abilities resolved.

**Pass 4 complete** in `1b6ab3923a` and `937b673cc9`. CI runs `coverage --sets jou`, logs its resolution rate and uploads the report and receipts. [Regression checks and release digests](coverage-baseline.md#pass-4-ci-gate-and-regression-checks) passed.

**Pass 5 complete** in `d268f4901a`. The key-seeded [measurement](coverage-baseline.md#pass-5-key-seeded-measurement) returned 1,842 cases and resolved 1,421 of 2,327 rated abilities. Krenko timed out at the 30-second boundary and reproduced the case-level slowdown. The clean all-catalog criterion remains open in [MTG-765](loopflow://manabot/task/MTG-765).

**Pass 6 complete** in `cb4ca534a7` and `38b64238d4`. Step budget is process CPU on unix; replay of a timeout receipt says `reproduced` or `no longer times out`; stopped reports carry `not_run`; every count must land on a printed row (caught rules-supplied replacements on first use). [Full-catalog union](coverage-baseline.md#pass-6-full-catalog-seed-24301-128-commands-30-s-cpu-step-budget): 1,842 cases, 1,421 of 2,327 rated resolved (61.07%, identical to Pass 5), 903 never_reached, 3 stacked_never_resolved; Krenko's CPU timeout (replays `reproduced timeout at step 123 (30031.39 ms CPU)`) is the only failure, restated with numbers in [MTG-765](loopflow://manabot/task/MTG-765).

## Pass 7 (next): name the rankings for what they are, print counts on a stop

The Pass 6 concept review met targets 1, 2, 3 and 5. Target 4 failed on the
record: the baseline and plan read "17 never_reached" off the length of the
top-level `never_reached` array, which ranks kinds; rows live in `totals`.
The record is corrected in this realign. The tool invites the misreading and
a stopped run prints no counts, so one short pass (Q1a, recommended):

1. Rename the report's top-level `never_reached` and `stacked_never_resolved`
   rankings to `never_reached_by_kind` and `stacked_never_resolved_by_kind`
   (`conformance/coverage.rs`); bump the report schema version; update the
   sentence in `managym/README.md` (`### Ability coverage fuzzing`, ~line 693)
   and any test or CI step that reads the old keys.
2. On the timeout path, `write_report` already returns the
   `CoverageSummary`; the closure discards it (`.map(|_| String::new())`).
   Print the same `coverage:` summary line from it before the failure message.
   Cover it in the existing coverage watchdog subprocess test.
3. Run the focused conformance tests and `coverage --sets jou` (the CI gate).
   No new catalog sweep is needed; the Pass 6 union stands.

## Review targets

For the Pass 7 review to pass:

1. The coverage report has no top-level `never_reached` or
   `stacked_never_resolved` key; the rankings are `*_by_kind`, the report
   schema version is bumped, and the README names the new keys.
2. A coverage run stopped by a step timeout prints the `coverage:` summary
   line (definitions, resolved/rated, stacked_never_resolved, never_reached,
   failures) before the failure message; a test asserts it.
3. `coverage-baseline.md` and this plan state the Pass 6 union as 1,421 of
   2,327 rated, 903 never_reached, 3 stacked_never_resolved (done here).
4. Earlier targets still hold: CPU step budget and replay verdicts, row
   check, rows identical across scopes, `Case`/`FailureReceipt` separate, one
   rating function, shared key recovery, `totals` and CLI rate, size ceiling
   and frozen digests unchanged, no tick cap, fault hook, minimizer or cohort.

## Choices made headless (for ship-review)

Each takes the concept review's recommendation; alternative in brackets.

1. Two counts plus `applied` [full seven-outcome taxonomy — drives most of the
   generator's size and no report reader acts on the split].
2. Replacements counted at `apply_replacement` [list as not measured].
3. Grants count against the grantor's printing static [count only
   printed-in-place abilities].
4. One reshaped `FailureReceipt`; older receipt files in CI artifacts stop
   parsing [keep the old type, add a second]. Receipts are not frozen evidence.
5. No minimizer; dedupe by error string, keep the shortest tape [delta
   minimization — separate outcome if receipts prove hard to triage].
6. Subcommand named `coverage` [`ability-fuzz`]. Settle before CI and docs
   cite it.
7. Timeout ends the run, after `coverage` writes its partial report
   [continue the sweep — Rust cannot stop the stuck thread; child process per
   case — isolation this use has not asked for].
8. CI gate on failures only, no 75% floor or timing budgets set before
   measuring.
9. `--cards <csv>` takes comma-separated catalog keys (`<set>.<slug>`, e.g.
   `tla.water_tribe_rallier,lea.lightning_bolt`) [repeatable `--card <name>`
   accepting printed card names — needed if printed names are wanted because
   many card names contain commas, e.g. `Minsc, Beloved Ranger`].

10. (Pass 5, concept-review Q1) Reseed coverage by card key and rerun the
    sweep now, before the 62.65% figure is cited [keep index seeding and
    document scope dependence].
11. (Q2) `GameStateEdit::MoveCard` stays native-only; no `__init__.pyi`
    change [publish `GameStateEdit.move_card`; or fold battlefield into one
    `MoveCard` verb, which changes the edit journal wire format].
12. (Q3) Granting statics are rated, lowering the headline rate once
    [keep grants out of the rate].
13. (Q4) `fuzz` keeps the watchdog at the shared 30 s default [no watchdog
    in `fuzz`, as before this branch].
14. (Pass 6, Q1) Step budget is process CPU time on unix, with a direct
    `libc` dependency [keep the wall clock, relax only replay, document
    "quiet host" — leaves target 7 and MTG-765 hostage to machine load].
    Accepted gap: a thread blocked without CPU never fires. The engine step
    has no locks or I/O, and CI's job timeout backstops it.
15. (Q2) MTG-765 waits on the Krenko rerun and closes if the case completes
    [profile large boards regardless].
16. (Q3) Printed-slot provenance on effective activated abilities and
    statics stays deferred [file an `engine` Task; touches hot layer types
    and needs an Engine Budget run].

17. (Pass 7, Q1) Rename the per-kind rankings to `*_by_kind` and print the
    summary on a stopped run [delete both rankings, since `totals` and
    `cards` hold the data — passed over because the stacked-only cards are
    the engine suspects this Task surfaces; or leave the report and fix only
    the record].
18. (Pass 7, Q2) The branch ships with MTG-765 open: the Task asks for
    failures with replayable seeds, Krenko is one, and CI's `--sets jou`
    gate is unaffected [hold the branch until MTG-765 lands and one
    `--sets all` run completes].

## Docs drafted (pre-implementation)

- `managym/README.md` (`### Ability coverage fuzzing`)
- `conformance/README.md`
- `docs/development.md` (CI table and conformance paragraph)

## Exclusions

No second rules oracle; no Python, `managym/__init__.pyi` or Academy UI
changes (the additive `GameStateEdit` variants are the one shared surface —
check Academy's edit schema accepts them); no change to frozen conformance
digests or `MATCH_STATE_HASH_VERSION`; no long-running fuzz daemon. Training
statistics (`capture_resolution` → `Statistics::resolution`, per physical
copy) stay separate. Offline, no security surface.

## Deferred findings

- **Drop** — Tier 2 set-pool turn-1 starts: `Orientation` already is that.
- **Drop** — `SeekDeclineAndCounter` policy and counterspell choreography:
  existed only to hit taxonomy outcomes.
- **File Task if wanted** — tracked per-set never-resolved list for the
  card-coverage operator (report lands in `target/` here).
- **File Task if wanted** — in-tool `--seeds` union so `never_reached` is not
  one 128-command game's verdict (a shell loop works once Pass 5 lands).
- **Drop** — carry a printed index on every ability in `Characteristics`
  (true fix for key recovery; touches hot layer types for a diagnostic).
- **Drop** — `Start::build` opening-hand detection by `ChooseMode{0}`/`Decline`
  fails loudly on a new opening decision; fine today.
- **File Task if wanted** — tape-driven replay plus delta minimization, if
  receipts prove hard to triage.
- **File Task if wanted** — (Pass 5 review Q3) carry the printed slot on
  effective activated abilities and statics. This would delete the five sink
  side tables, the `coverage_static_source` layer-key decoder in `layers.rs`
  and the three carried `printed_index` fields. It needs an Engine Budget
  run.
- **Drop** — `CoverageSummary` repeats six numbers from `totals`. This is
  cosmetic.
- **Drop** — `coverage_rating` ends in `_ => Listed`. A new static variant
  stays listed until someone rates it. The `printed_static` `debug_assert`
  covers replacements.
- **Drop** — `--resume report.json` that runs `not_run` and merges one
  report: MTG-765 removes the only known need.
- **Drop** — tape-driven replay for every receipt (one mechanism): a failure
  raised before an action is chosen has no tape entry; speculative.
- **Drop** — `printed_trigger_key` recovers ward/vanishing slots by counting
  from the end of `face.abilities`; the row check now fails loudly if it
  drifts. Folds into the deferred printed-slot provenance Task.
