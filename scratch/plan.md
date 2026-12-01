# MTG-558 (PR 1 of 3): Viewer-Safe Consolidated Public Step Stream

> Parallel review notes (`scratch/paradigm-*.md`, `scratch/review-rmt-*.md`) are active reference documents — do not modify or delete them.

## Concept review (`scratch/concept-review.html`, 2026-12-01) — design now in force

The review found both counterexamples come from recording *what a seat was
asked* (dispatched Actions) instead of *what happened at the table*. Headless
run took its recommended answers; each is marked for `ship-review`:

- **Q1 → 1a. Record rules facts, not actions.** Source the stream from
  `Game::emit` (`managym/src/flow/zones.rs:588`) plus the two `on_pass`
  callers (`flow/action.rs:1529`, `flow/tick.rs:629`). Shared Roots gives one
  `Searched` fact in both deals by construction. *Alternative passed over:*
  keep action capture and patch search; leaves every other "resolved without
  asking" path to be found by tests. **For review** — hard to undo once PR 2
  trains on the vocabulary.
- **Q2 → 2a. Store immutable facts; groups are a reading.** Cursor = fact id;
  a slice is `[since, len)`; a growing pass run is just more facts. Drops the
  mutable `PassRun`, the staged cast entry and its cancel path, and the
  board-fingerprint question. *Alternative:* stored groups with
  `(entry, offset)` cursor.
- **Boards are cut, not stored per step.** A fact names the board it happened
  on; cut a new `PublicObservation` only when a non-pass fact has landed since
  the last cut (PresentationSink's rule). Both locked conditions hold: a
  group's board is its first fact's board; nothing public is dropped.
- **One decision cursor.** Keep `last_decision_cursor: [u32; 2]` on `Game`
  (fact id). Drop `last_exchange_cursor`; the delta arm walks back from the
  mark in the reader.
- **Q3 → keep Jack's lock (deviates from review's 3a).** Questions.md locked
  "Legacy `DecisionLog` / `MemoryStore` / `policy_history` remain untouched on
  `0.Y.x`". The fact stream *replaces* decision memory's history for new
  work; `docs/belief-and-memory.md` states decision memory's pass capture is
  dispatch-dependent and must stay off for new runs. **For review:** review
  recommended stopping opponent-pass capture there with a declared
  pinned-pilot break.
- **Q4 → separate Task (deviates from 4a).** Academy's `presentation_passed`
  fires only on dispatched passes; see Deferred findings.
- **Q5 → grouping reader lives in Rust**, in the internal export helper, so
  Torch and MLX read one grouping. Groups are never stored.

## Native design (PR 1)

```rust
pub struct PublicFact {
    pub id: u32,              // cursor unit, never reused
    pub board: u32,           // index into boards: board before this fact
    pub kind: PublicFactKind, // exhaustive over GameEvent + Passed,
                              // Activated, Kept, Mulliganed, NoAttack,
                              // NoBlock, ModesChosen
}
pub struct PublicStepLog { facts: Arc-chunked Vec<PublicFact>,
                           boards: Arc-chunked Vec<PublicObservation> }
```

- One exhaustive classifier (`managym/src/agent/public_steps.rs`) over
  `GameEvent`, no wildcard: each event is told, told with identity withheld
  (`CardDrawn`, moves to hand/library, reveals as counts), or not public.
  `emit_trigger_event` stays out.
- Facts no event carries today get emitted at their rules site: pass (both
  `on_pass` callers), ability activated (now only a presentation note,
  `flow/decision.rs:1644`), keep/mulligan (`flow/opening.rs`), empty attack,
  empty block, chosen modes.
- `PublicObservation`: both hands empty (sizes kept), libraries hidden, no
  action space/prompt, no private facts.
- Seat-neutral, opt-in (`public_steps_enabled`, default false, zero cost off;
  engine budget digests must not move). `rollback_snapshot()` truncates/
  restores log length (a cast cancelled mid-payment must equal one never
  started). Default `Game::clone()` disables recording.
- Debug assertion: a board change inside a pass run with no fact between is a
  missing event.
- Internal Python surface via `setattr` on `managym._managym` only: export a
  `[since, len)` slice as viewer-rebased `ObservationBatch` boards + facts +
  derived groups (`PlayLand`, `CastOrActivate`, `DeclareAttackers`,
  `DeclareBlockers`, `ResolveChoice`, `PassRun`).

## Direction

Replace ad-hoc per-decision history capture with a **viewer-safe public fact log** in `managym` (`PublicFact` + cut boards; groups are a reading), across **3 PRs**:

- **PR 1 (`MTG-558`, this checkout):** Native public fact log (design above), invariance tests, TLA count & timing census, sibling `PublicEventLog` pass-leak fix, and `docs/belief-and-memory.md` Track 2 update. Strictly internal on `0.Y.x` (`tests/public_api.json` and `managym/__init__.pyi` stay unchanged; legacy `DecisionLog` stays untouched until `0.(Y+1).0` deletion).
- **PR 2 (follow-up Task):** Compressed memory space `Z_t: [B, K, D]` (`latent_plus_delta` primary, plus `none` / `delta` / `full → K` controls) in `OpponentHandPredictor` (Torch & MLX parity, whole-game BPTT), comparing checkpoint digest architectures (RMT-style `GameObjectAttention([Z; board; facts])` with RATE `GRUCell` gate vs. factored `ObjectEncoder → GRU` vs. lightweight cross-attention) on held-out NLL and throughput.
- **PR 3 (follow-up Task):** Wire detached `Z_t: [B, K, D]` into `ActorCritic` (A/B testing **both** readouts: appending `Z` into `GameObjectAttention` self-attention vs. head-only cross-attention, keeping PPO 100% row-shuffled) + PUCT search leaf carry (`[leaves, K, D]`) + Elo benchmark.

## Done in this checkout

- `ee375a617` — `PublicEventLog` no longer records passes; regression in
  `tests/belief/test_deck_hypothesis.py`; Track 2 note in
  `docs/belief-and-memory.md`. Public API check matched.

## What Stays Untouched in PR 1

- Legacy `DecisionLog` (`managym/src/agent/decision_memory.rs`), `MemoryStore`, `policy_history.rs`, and all published APIs in `tests/public_api.json` / `managym/__init__.pyi` stay untouched (deleted together at the `0.(Y+1).0` standardization cut).
- No neural model changes (`OpponentHandPredictor`, `ActorCritic`, `HandHead`) in PR 1 — those belong to PR 2 and PR 3.

## Passes

1. **Native fact log, end to end (next).** `public_steps.rs` classifier +
   `PublicStepLog` with board cuts, new facts at their rules sites, pass hook
   on both `on_pass` callers, opt-in on `Game`, rollback/clone semantics, one
   decision cursor, Rust grouping reader, `setattr` export. Tests in the same
   pass: Shared Roots pair (Forest in hand vs library → identical opponent
   slice), hidden-hand pair (castable instant vs dead card, `skip_trivial`
   on/off → identical facts), 18-`Action` coverage test, mid-payment cancel vs
   never-started, cursor slice across a growing pass run. Teaches whether the
   event vocabulary is complete (missing-event assertion).
2. **TLA census + docs + contract checks.** 40+ TLA games: facts and boards
   per game, steps per board, groups by kind (median/p90/p99/max), bytes,
   board-cut timing. Record in this plan. Update the rest of Track 2 in
   `docs/belief-and-memory.md` to the fact-log design and the decision-memory
   caveat. `public_api.py check`, pinned pilot, deck hypothesis tests.

## Done When

- `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 public_steps` passes in debug with the pass-1 tests.
- Census numbers recorded here.
- `uv run python scripts/public_api.py check` clean; `uv run python -m pytest tests/belief/test_deck_hypothesis.py tests/test_public_api_contract.py tests/model/test_pinned_pilot.py -q` passes after rebuilding the extension.
- Engine Budget digests unchanged (recording off by default).

## Deferred findings

- **Academy pass line is dispatch-dependent.** `presentation_passed` runs only
  for a dispatched `PassPriority`; `tick_priority`'s automatic pass tells
  nothing, so with `skip_trivial` on a person sees an opponent "pass" only when
  they had another legal action. Found by reading; not run. Fix: move the note
  to both `on_pass` callers and collapse runs in the track; refreshes Academy
  fixtures. Own bug Task.
- **Decision-memory pass leak** (`decision_memory.rs` capture gated on
  `actions.len() > 1`) stays until `0.(Y+1).0` per the lock, unless review
  takes 3a (stop opponent-pass capture, declare pinned-pilot break).
- **Readers onto the fact log.** `policy_history` (last-32 window),
  `PresentationSink`, `PublicEventLog`, `DecisionLog` deletion: one Task per
  reader after PR 2 settles the vocabulary, each with its frozen-evidence check.
