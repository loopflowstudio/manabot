# MTG-605: Measure which card abilities resolve in bounded rules fuzzing

Task sentence: "reports, per card in the catalog, which abilities ever resolve
(and which never do), plus every engine panic, hang or invariant break it hits,
each with a replayable seed." File non-trivial bugs the full-catalog sweep
surfaces as Tasks in `engine`; fix cheap localized ones here.

Nothing is built yet (branch holds plan commits `c3ddd0d337`, `1d6a2cf7bd`).
The concept review (`.lf/scratch/concept-review.page.html`) found the first
plan built about twice what the Task asks: a second fuzzer and receipt, a
seven-way outcome taxonomy, a minimizer, two hang detectors, two position
tiers, two policy modes and a hand-picked cohort. This plan is the smaller one
it recommends.

## User-visible outcome

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 \
  --report target/semantic-conformance/ability-coverage.json \
  --failure-dir target/semantic-conformance/coverage-failures
```

Debug build, so engine `debug_assert!`s are live. Prints a short summary and
writes a deterministic JSON report (`elapsed_ms` aside):

- Every non-fixture catalog card in scope (`--sets all|<csv>` or
  `--cards <csv>`), with each printed ability keyed
  `(definition, face, kind, printed_index)` and its counts. The report derives
  a status: `resolved` (resolved > 0), `stacked_never_resolved`
  (stacked > 0), `never_reached`; replacement/prevention effects read
  `applied`/`never_applied`; statics and keywords are listed, not counted.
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

### Pass 1 (next): whole catalog, dumbest start
Sink with two counts plus `applied`; catalog keys from
`default_content_pack()` (no hand-kept list); one shared case loop with panic
capture, invariants and watchdog; generalized `FailureReceipt`/`replay`;
`coverage` subcommand; dumbest start (target card in hand, its lands on the
battlefield, random legal play). Run `coverage --sets all` once in debug and
record in `.lf/scratch/coverage-baseline.md`: wall time, peak RSS, resolved
rate, status counts by kind, failure list. Positive-control tests (panic,
invariant break, hang → receipt → `replay` reproduces) in
`managym/tests/semantic_conformance_tests.rs`. Teaches: the real resolution
rate, the real failures, and what generator work matters. Local peak memory
expected well under 1 GiB (single process; MTG-50 fuzz measured 50 MiB).

### Pass 2: generator work ranked by Pass 1's list
Close the largest `never_reached` kinds with `GameStateEdit` starts
(graveyard-loaded, more mana, opposing creatures/spells as targets). Record
before/after in the baseline note.

### Pass 3: triage
Replay each receipt; check open `engine` Tasks for duplicates; fix small ones
with directed tests (`managym/cards/tests/cards/<set>.rs` or
`managym/tests/rules/`); file the rest with the receipt command.

### Pass 4: CI and final checks
`.github/workflows/ci.yml` `semantic_conformance` job runs
`coverage --sets <one small set>` beside the existing `fuzz` step, gating on
failures only; the rate is reported, not asserted. Run `cargo fmt --check`,
`semantic_conformance_tests`, `tests/env/test_skip_forced_decisions.py`,
`tests/test_public_api_contract.py`, release `bench_steps`/`bench_search`
digests.

## Review targets

For the Pass 1 review to pass:

1. `semantic_conformance coverage --sets all` runs to completion in debug and
   its report lists every non-fixture `Card`/`BackFace`/`MeldResult` row in
   `default_content_pack()`, with each printed ability's counts and derived
   status; two runs give identical reports apart from `elapsed_ms`.
2. A triggered ability whose intervening "if" the policy never satisfies shows
   `stacked > 0, resolved = 0` — no outcome taxonomy exists in code
   (`AbilityOutcome`, fizzle/603.4/counter/decline hooks absent).
3. `fuzz` and `coverage` call the same case function; there is one
   `FailureReceipt` type with a `Start`, and `replay` reproduces a receipt
   from either command. Existing `fuzz` flags and the 14 frozen cases pass
   unchanged.
4. Injected panic, invariant break and hang each produce a receipt that
   `replay` reproduces; the hang ends the process non-zero with the receipt
   written.
5. `size_of::<Game>() <= 5248`; `MATCH_STATE_HASH_VERSION` and frozen digests
   unchanged; no `Game::tick()` cap, no fault hook, no minimizer, no cohort
   list.
6. Measured baseline (time, RSS, rate, failures) is in
   `.lf/scratch/coverage-baseline.md`.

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
7. Hang ends the run [continue the sweep — Rust cannot stop the stuck thread,
   leaving a core spinning on a shared machine].
8. CI gate on failures only, no 75% floor or timing budgets set before
   measuring.
9. `--cards <csv>` takes comma-separated catalog keys (`<set>.<slug>`, e.g.
   `tla.water_tribe_rallier,lea.lightning_bolt`) [repeatable `--card <name>`
   accepting printed card names — needed if printed names are wanted because
   many card names contain commas, e.g. `Minsc, Beloved Ranger`].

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
- **File Task if wanted** — tape-driven replay plus delta minimization, if
  receipts prove hard to triage.
