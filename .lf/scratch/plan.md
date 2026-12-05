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

## Pass 6 (in progress): a timeout means engine CPU, and every count lands on a row

Built in `cb4ca534a7` and `38b64238d4` (rules-supplied replacements such as
starting loyalty no longer count as printed rows; Garruk test covers it).
Krenko's 128-command case confirmed a real CPU timeout (step 123, 30.03 s);
MTG-765 restated with the number. Remaining: the `--sets all` sweep with the
row check, resumed past Krenko via `not_run`, recorded in the baseline.
Two attempts were stopped unfinished when their steps ended (23 s, then a few
minutes at host load ~50; the Pass 5 sweep took 989 s wall). Next pass: start
the sweep first, detached (`nohup ... &` writing `pass6/all.log` with an
`exit=` line), do no other work, and wait on that line before answering.

The Pass 5 [concept review](concept-review.page.html) held targets 1–6.
Target 7 failed on host load, not the engine: Krenko's timeout receipt
replayed at step 115 instead of 122 ("drifted"), and the whole replay process
used 16.2 s of CPU (`target/semantic-conformance/pass5/krenko-replay.log`).
The sweep got about 43% of a core while other Tasks built
(`pass5/sweep.log`: 989 s real, 422 s user). All three watchdog firings
(Garruk at 5 s, then Krenko twice) were wall-clock misreadings, not loops.
One 30–50 minute pass:

1. **CPU step budget** (review finding 1, Q1a). On unix the watchdog wakes on
   a wall interval. It fires when the process CPU time
   (`clock_gettime(CLOCK_PROCESS_CPUTIME_ID)`) since the chosen action exceeds
   `--case-timeout-ms`. The engine crate takes a direct `libc` dependency
   behind `cfg(unix)`. `libc 0.2.186` is already in `managym/Cargo.lock`.
   Non-unix builds keep the wall clock. Replaying a timeout receipt plays the
   recorded tape. It reports `reproduced` when any step times out and names
   that step and its CPU time. Otherwise it reports `no longer times out`
   with the slowest step. Panic and invariant receipts keep the exact
   step/error comparison. Delete the `"hang: case made no progress"` special
   case in `FailureReceipt::compare`.
2. **`not_run`** (finding 2). A stopped coverage report lists the front-face
   keys after `stopped_at`, so the remaining cards can be run with
   `--cards "$(jq -r '.not_run | join(",")' report.json)"`.
3. **Every count lands on a row** (finding 3). When the report is written,
   each key in `counts` for an in-scope definition must match a printed row.
   Otherwise the run fails and names the key. Run `--sets all` once. If ward
   or vanishing triggers fire it, rate printed `Ward`/`Vanishing` statics as
   resolution and key their triggers to the static slot, as granted ones are.
4. **Rerun Krenko**: `coverage --cards m13.krenko_mob_boss` at seed 24301.
   If it completes, add its row to the Pass 5 union in
   `coverage-baseline.md` to meet target 7. Then reread MTG-765, which has
   not started (Q2a). Close it, or restate it with a measured CPU cost per
   step on large token boards. A full `--sets all` rerun on a quiet host also
   restores the two keyless meld rows. That is preferred if the host allows
   it, not required.

This pass will show whether any real engine slowness remains once host load
is excluded. It will also show whether any ward or vanishing attribution
leaked.

## Review targets

For the Pass 6 review to pass:

1. A step that burns more than `--case-timeout-ms` of process CPU reports
   `timeout: step exceeded`, writes its receipt and, for `coverage`, writes
   the partial report with `stopped_at` and `not_run`. The process exits
   non-zero. A subprocess test injects a CPU clock jump while a step waits.
   A stationary CPU clock stays under budget across a longer wall interval.
2. `replay` of a timeout receipt says `reproduced` (step and CPU) or `no
   longer times out` (slowest step), never "drifted" on step number alone.
   The `hang:` special case is gone. Panic, invariant and paired receipts
   still replay exactly.
3. The report fails naming any in-scope count key without a printed row. A
   test covers the check. A `--sets all` run passes it, and ward and
   vanishing get one rating whether printed or granted.
4. Krenko completes at seed 24301 under the CPU budget, or its receipt
   replays `reproduced`. `coverage-baseline.md` records the full-catalog
   result with zero failures, or names the real engine failure. MTG-765 is
   closed or restated with a number.
5. Earlier targets still hold: rows stay identical across scopes, `Case`
   and `FailureReceipt` stay separate, rating has one function, key recovery
   is shared, `totals` and the CLI rate stay in place, the size ceiling and
   frozen digests are unchanged, and there is still no tick cap, fault hook,
   minimizer or cohort.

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

Pass 6 sweep, first half: the `--sets all` run at seed 24301 started 01:36 and exited 1 at 01:46 PST, after 615 s of elapsed time. It stopped on `m13.krenko_mob_boss` with a step timeout (replay in pass6/all-failures/), the expected confirmed Krenko CPU timeout. It ran 928 cases and 86,535 commands, with 1 failure, 9 never_reached and 2 stacked_never_resolved. 914 cards were not run. The resume over `.not_run` started detached at 01:47 and writes pass6/rest.{json,log} and pass6/rest-failures/. Next: wait for the `exit=` line in rest.log, then record the union of all.json and rest.json in coverage-baseline.md.
Pass 6 sweep, second half: the resume exited 0 with 914 cases and 0 failures. Union: 1,842 cases, and Krenko's timeout is the only failure. Recorded in coverage-baseline.md; review targets 3–4 are closed.
