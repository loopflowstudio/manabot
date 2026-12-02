# MTG-558 (PR 1 of 4): Minimal Viewer-Safe Public Fact Log

> Parallel review notes (`scratch/paradigm-*.md`, `scratch/review-rmt-*.md`) are active reference documents — do not modify or delete them.

## Review targets (minimalism simplification pass before re-entering `ship-review`)

Jack Heart's direction after Neon's minimalism concept review (`62f309640`, `scratch/concept-review.html`): **"Let's get to the simplest, the most minimal model and then I'll take a look."**

Do one focused simplification pass applying `f1`–`f5` + `2a` + `3b` from `scratch/concept-review.page.html` — delete YAGNI machinery, add zero new features, and stop looping once these targets hold:

1. **`f1` — Delete `PublicFactKind::Changed`, `PublicFact.mana_sources`, and raw JSON `facts` export:**
   - Remove `PublicFactKind::Changed`, `PublicFact.mana_sources`, `PublicGroupSlice.facts`, `serde_json::to_vec` in `_public_groups`, and `#[derive(serde::Serialize)]` added to internal public-fact types and `flow/event.rs:EventKind`.
   - Close the exported tail on turn change in `Game::public_groups` by comparing `current.observation.turn.turn_number != tail_board.observation.turn.turn_number` (and on turn change between consecutive facts in `group_facts` via board `turn_number`), with zero `Changed` facts stored.
   - Every `PublicFact` unconditionally carries a commit board (`board: u32`, no `Option`).
2. **`f2` — Drop `before` boards (`PublicFactBoards { before, after }` → `board: u32`):**
   - Replace `PublicFactBoards` with single commit-time `board: u32`.
   - Remove `FrameCompletion::Event.public_before`, `Game::emit_with_public_before`, `PublicFactLog.declaration_before`, `start_public_declaration`, `PublicPayment.before`, and all `before` captures across `flow/*.rs`.
   - Shrink `group_positions` from `(first_fact, last_fact, before, after)` to `(first_fact, last_fact, board)`.
3. **`f3` — Read `PaymentReceipt` directly instead of shadow tap staging:**
   - Delete `PublicPayment`, `PublicFactLog.{identity, payment, priority_mana, taps}`, `PaymentProgress.public_payment`, `capture_public_payment`, `start_public_payment`, `start_public_priority_mana`, and `record_public_mana_production`.
   - Replace with a small pure helper reading `PaymentReceipt::mana_sources()` and `PaymentReceipt::contributions()` directly at commit time to emit `Paid` roles for objects live on the commit board (identical across manual and `automatic_payment_action`).
   - Revert `managym/src/flow/interchangeable.rs` and `managym/src/flow/cast_permission.rs` to zero diff against `origin/main`.
4. **`f4` + `3b` — Keep only the 7 active TLA/core `PublicChoice` kinds and collapse `PublicFactKind` 1:1 onto the 6 group families:**
   - Cut `ModeChosen` (revert `Decision::Modal.public_menu` across `flow/decision.rs`, `flow/resolution.rs`, `flow/resolution_tests.rs`, `agent/continuation.rs`), `ManaProduced`, `TargetsChosen` (revert `flow/retarget.rs`), `CardNamed`, `Foretold`, and `TurnedFaceUp`.
   - Keep only the 7 active choices: `Searched`, `Scried`, `Surveilled`, `Kept`, `Mulliganed`, `Revealed`, `CostPaid`.
   - Collapse `PublicFactKind` 1:1 onto the 6 group families (`Passed`, `LandPlayed`, `Stack`, `AttackersDeclared`, `BlockersDeclared`, `Choice`), hoisting `actor: PlayerId` onto `PublicFact`, dropping unread `spell`/`ability` IDs and duplicate `PublicFactKind::Revealed`.
   - Revert `flow/triggers.rs` if no longer needed beyond `Game::emit` / single `Stack` hook (minimize `flow/*.rs` footprint).
5. **`2a` — Drop `CostRemoved` and `role_definitions`:**
   - Keep only the 6 uniform live commit-board roles (`Subject=1`, `Target=2`, `Paid=3`, `Attacker=4`, `Blocker=5`, `Blocked=6`). Remove `PublicRole::CostRemoved`, `RoleBinding.definition`, and `PublicGroupSlice.role_definitions` (and `role_definitions` key from `_public_groups`).
6. **`f5` — Named `PublicGroupHeader` struct, `tail_closed: bool`, drop redundant `now` and `last_decision_cursor`:**
   - Replace the 11-tuple type alias in `groups.rs` with a named Rust struct (`kind`, `actor`, `passers`, `first_step`, `last_step`, `turn`, `choice`, `amount`, `amount2`, `definition`) putting primary count (`mana` / `looked` / `mulligans`) consistently in `amount` and secondary (`x` / `moved`) in `amount2`.
   - Move per-row `closed` out of `PublicGroupHeader` into a single `tail_closed: bool` on `PublicGroupSlice` (and Python dict), and drop redundant `now` from `_public_groups` (always `boards.batch_size - 1`).
   - Drop `last_decision_cursor: [u32; 2]` and its write in `flow/tick.rs`; take explicit `since: u32` (default `0` in Python).

## What Must Survive Unchanged

- Allowlisted absolute-seat `Observation::public(game)` + `public_for_viewer` (`managym/src/agent/observation.rs`) and `object_coordinates` (`managym/src/agent/observation_encoder.rs`).
- Unified `Game::pass_priority` (`flow/tick.rs`, `flow/action.rs`) so explicit, `skip_trivial`, and `tick_priority` passes hit one rules hook.
- Sibling `PublicEventLog` pass suppression in `manabot/belief/deck_gameplay.py` (`ee375a617`) + regression test in `tests/belief/test_deck_hypothesis.py`.
- Opt-in `Option<Box<PublicFactLog>>` + O(1)-clone `Journal<T>` + `rollback_snapshot` / `fork_with_public_facts`, zero capture-off overhead (Engine Budget digests unchanged).
- 6 group families (`PlayLand`, `Stack`, `DeclareAttackers`, `DeclareBlockers`, `Choice`, `PassRun`) + pass folding on equal boards + single Rust `Game::public_groups` read to the current public board with `game_over` / `won`.
- Patch-clean `0.Y.x` private `setattr` export boundary (`tests/public_api.json` and `managym/__init__.pyi` unchanged; legacy `DecisionLog` untouched until `0.(Y+1).0`).
- Core adversarial invariance & positive-control tests (hidden-hand instant vs. dead card with `skip_trivial` on/off, possible-world resample, Shared Roots 0-action search, manual vs. auto payment `Paid` parity, tapped Blue vs. Red positive control, blocker-swap & target positive controls, private scry/mulligan/face-down invariance, cast-cancel rollback, fork/clone isolation, terminal read & closed tail).
- Update `docs/belief-and-memory.md`, `scratch/public_fact_census.py`, `.lf/qa/engine.md`, `tests/belief/test_public_facts.py`, and PR #686 description to match the simplified contract, and re-run the 64-game census so the new fact/board/overhead numbers are recorded.

## Done When

- All 6 review targets (`f1`–`f5`, `2a`, `3b`) are met, and the six reverted files (`agent/continuation.rs`, `flow/interchangeable.rs`, `flow/retarget.rs`, `flow/resolution_tests.rs`, `flow/cast_permission.rs`, plus `flow/triggers.rs` if untouched) have zero unnecessary diff against `origin/main`.
- `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 public_facts` passes in debug.
- `uv run python scripts/public_api.py check` is clean; `uv run python -m pytest tests/belief/test_public_facts.py tests/belief/test_deck_hypothesis.py tests/test_public_api_contract.py -q` passes against a rebuilt wheel.
- Updated 64-game TLA census numbers (groups, stored boards, raw facts, capture-on µs/step) recorded here.

## Deferred Findings (Unchanged — Do Not Build in PR 1)

- **PR 2:** Typed Python dataclass wrapper over `_public_groups` + offline `none` vs. `delta` vs. `full → K` hand predictor on strong `w160l8` self-play journals (judged on decisive tactical slices + global NLL).
- **PR 3:** Revision-counter fast-path for `record_public_pass` and read-time `current` capture + `VectorEnv` batching + `SlotGRU` `latent_plus_delta` + search-root cache + MLX parity.
- **PR 4 / `0.(Y+1).0`:** Detached `Z` in `ActorCritic` (append with `-4` bias vs. head-only readout) + legacy `DecisionLog` / `MemoryStore` / `policy_history` deletion.
- **Academy `presentation_passed` dispatch-dependent pass line:** separate bug Task.
- **`GameEnded` fact:** only when a standalone stored-log reader without a live `Game` exists.
