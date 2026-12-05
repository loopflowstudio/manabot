# MTG-605: Measure which card abilities resolve in bounded rules fuzzing

Task sentence: "reports, per card in the catalog, which abilities ever resolve
(and which never do), plus every engine panic, hang or invariant break it hits,
each with a replayable seed." File non-trivial bugs the full-catalog sweep
surfaces as Tasks in `engine`; fix cheap localized ones here.

The first catalog sweep is recorded in [the baseline](coverage-baseline.md).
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
- A ranking of `never_reached` and `stacked_never_resolved` by ability kind,
  with sample cards, so generator work and engine suspects are separated.
- Every distinct failure (panic, hang, invariant break, `AgentError`), one
  receipt per distinct error string (shortest tape kept), replayable with
  `semantic_conformance replay <receipt.json>`.

Unknown set or card fails before any game. Exits non-zero if any failure was
recorded, after writing the report and receipts.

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
- **Hangs**: write the chosen action before each step; a watchdog that sees no
  progress for `--case-timeout-ms` (default 5000) writes the receipt and exits
  the process non-zero. No `Game::tick()` iteration cap.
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

**Pass 5 (next)** — fix the six built-concept findings from
`.lf/scratch/concept-review.page.html` (2026-12-04, reviews `1b6ab3923a`..`937b673cc9`),
then rerun the full sweep once and restate the baseline:

1. *Case identity.* `coverage` seeds each card from a stable hash of its catalog
   key (`mix_seed(seed, h*2)`, `h*2+1`; e.g. FNV-1a of `lea.lightning_bolt`)
   instead of its position among front faces in scope (`coverage.rs` `index =
   cases`). Receipt files are named for the card. `fuzz` keeps numbered cases.
2. *Timeout, not hang.* `DEFAULT_CASE_TIMEOUT_MS = 30_000`; error reads
   `timeout: step exceeded <n> ms`. The watchdog runs a caller-supplied
   closure (replacing `CaseHandoff`): `coverage` writes the receipt and the
   report so far with `"stopped_at": "<card key>"`, then exits 1; `fuzz`
   writes the receipt and exits 1. Both real firings (Garruk 5 s on a loaded
   host, Krenko 30 s slow step) were slow steps, not loops, and each lost the
   whole sweep.
3. *Case vs receipt.* Split `struct Case { start, game_seed, choice_seed,
   max_commands, case_timeout_ms, reference }` from `FailureReceipt
   { #[serde(flatten)] case, failing_step, action_tape, ... }`; `run_case`
   takes a `Case`; `replay` reads `receipt.case`; drop the redundant `measure`
   flag (all callers pass `reference.is_none()`). JSON unchanged, no schema bump.
4. *Static rating by variant.* One function beside `StaticAbility` says
   applied-rated / resolution-rated / listed, used by the report and both
   `ReplacementCandidate::printed_static` sites in `proposed_event.rs`.
   Granting statics are always rated, so unused grants read `never_reached`.
   Protection granted by another permanent counts against the grantor.
5. *One ability-key recovery.* `coverage_activation` (effects + costs) serves
   the mana, stacked and attached-grant paths in `ability_coverage.rs`; drop
   `PendingManaBonus.printed_index` if triggered mana abilities recover the
   same way (2 catalog rows depend on it).
6. *Totals in the report.* `totals: { <kind>: { <status>: n } }` in the JSON;
   the CLI summary prints `resolved N/M rated`; CI drops its `jq` step.

Also: README line that an ability whose resolution ends the game reads
`stacked_never_resolved` (Felidar Sovereign); integration test comparing two
`--sets jou` runs at 128 commands for repeat-run identity.

Teaches: the reseeded full-sweep numbers (rate and per-kind table move once;
~23 min, <100 MiB, debug) — record them in `coverage-baseline.md` as the new
baseline, superseding the 1,444/2,305 figure.

## Review targets

For the Pass 5 review to pass:

1. `coverage --cards <key> --seed S`, `--sets <set>` and `--sets all` give the
   same row for a card at the same seed (test with one card across two
   scopes); receipt filenames carry the card key.
2. A step past `--case-timeout-ms` (default 30000) reports `timeout: step
   exceeded`, writes its receipt, and for `coverage` also writes the partial
   report with `stopped_at`; process exits non-zero. The injected-hang test
   checks the report file exists.
3. `Case` and `FailureReceipt` are separate types; receipt JSON from Pass 4
   still parses; no `measure` parameter; `replay` reproduces receipts from
   `fuzz` and `coverage`.
4. Static rating is one variant-driven function used by report and
   `proposed_event.rs`; an unused granting static reads `never_reached`.
5. Stack, mana and grant paths share one key recovery.
6. Report carries `totals`; CLI prints the rate; CI has no `jq` rate step.
7. Reseeded full sweep completes with zero failures and is recorded in
   `coverage-baseline.md`. Earlier targets (size ceiling, frozen digests,
   no tick cap/fault hook/minimizer/cohort) still hold.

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

## Docs drafted (pre-implementation)

- `managym/README.md` (`### Ability coverage fuzzing`)
- `conformance/README.md`
- `docs/development.md` (CI table and conformance paragraph)

Open question from drafting docs: should single-card selection stay
`--cards <csv>` with catalog keys (`tla.water_tribe_rallier,lea.lightning_bolt`),
or switch to a repeatable `--card <name>` flag so callers can pass printed card
names that contain commas (e.g. `Minsc, Beloved Ranger`)?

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
