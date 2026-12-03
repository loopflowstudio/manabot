# MTG-678: Fire state triggers whose source leaves and returns within one resolution (CR 603.8)

## Pass 1 finding: keep a resolving state trigger's occurrence visible to matching

The boundary-only design fails CR 603.8. `Game::resolve_top_of_stack` in
`managym/src/flow/resolution.rs` pops triggered abilities before their first
instruction. `Game::state_trigger_waiting` in `managym/src/flow/triggers.rs`
checks only unplaced occurrences and the stack. At the first frame boundary,
the condition can still hold while the resolving occurrence is absent from
both. The resulting duplicate stays queued after the original resolves and
clears the condition. Skipping the first instruction boundary would leave the
same problem when the condition holds through a later instruction or batch.

The temporary two-site patch reproduced the failure in the existing
`m21::mazemind_tome_exiles_itself_once_its_fourth_page_counter_is_paid` test.
After the Tome exiles itself, the stack has two entries where the waiting
Scry ability should be alone. The unignored
`cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` test also
leaves an extra trigger after the original draws a card. The Maro test and
`mazemind_tome_state_trigger_is_not_held_by_another_trigger_of_the_tome` passed.
The four focused tests ran in 0.24 s on the warm build. The patch was removed.

Realign the design in `resolution.rs`, `decision.rs` and `triggers.rs` before
trying these boundaries again. Preserve the exact resolving occurrence for
matching until resolution ends, including through nested frames, choices and
restore. A different source or grant remains eligible at the same boundaries.
Check both existing failure witnesses and a trigger whose condition stays true
through a committed event and a suspended choice of its own resolution.
The assumption below that the current unplaced and stack lookup is sufficient,
and the review target that permits only a guard in that code, need revisiting.
Candidate benchmarks, the extension rebuild and passes 2–3 are deferred.

## User-visible outcome

State-triggered abilities (CR 603.8) trigger as soon as the game state matches their condition at any committed event boundary inside a resolution or event batch, not only at the priority check afterward.

- Blinking **Olivia, Crimson Bride** inside one resolution (an **Airbender Ascension** end-step resolution) captures her reanimated creature's granted state trigger while Olivia is in exile; it goes on the stack at the next priority window although Olivia has returned.
- Blinking the only other creature beside **Emperor Crocodile** inside one resolution captures Crocodile's printed state trigger while it is alone; it goes on the stack at priority although the other creature has returned.
- Emptying a hand and redrawing within one spell captures an empty-hand state trigger while state-based actions still wait for priority (CR 704.4: Maro survives a discard-then-draw spell).
- Captured occurrences wait in `GameState::pending_triggers` without changing priority timing, survive mid-resolution choices, exact `GameSnapshot::restore`, and grant or ability loss before priority (CR 113.7a), and never double-trigger while waiting or on the stack.
- Games with no state trigger in play keep identical behavior and digests.

The untap step is no longer a promised capture site (concept review finding 1): no card makes a condition true by expiry/phase-in and false by untapping. Add it back only with a witness test.

## Done when

1. `cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` (`managym/tests/rules/cr_603_trigger_examples.rs`) and `cr_704_4_maro_survives_but_transient_empty_hand_triggers` (`managym/tests/rules/cr_704_sba.rs`) run without `#[ignore]` and pass.
2. **Emperor Crocodile** (printed) and **Olivia, Crimson Bride** (granted, from MTG-578) witness transient mid-resolution capture across simultaneous batches, non-batch mutations, mid-resolution choices, exact `GameSnapshot::restore`, and grant/ability loss before priority.
3. Simultaneous departure of a state-trigger source and its watched permanent in one batch does not fire; CR 603.8's single-waiting-occurrence invariant holds across repeated boundaries, placement and the stack.
4. `conformance_tests`, `semantic_conformance_tests`, `public_api.py check` and release `bench_steps`/`bench_search` (Engine Budget) pass. Digests stay unchanged unless a benchmark game has a state trigger in play, in which case a moved digest is a `engine_budget.py record --reason` decision surfaced for a person, not a bug.

## Demo & acceptance check

```bash
cargo test --manifest-path managym/Cargo.toml --test rules \
  cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness \
  cr_704_4_maro_survives_but_transient_empty_hand_triggers
```
Both run (not ignored) and pass; Maro survives at 7/7 while the empty-hand trigger resolves at priority.

```bash
cargo test --manifest-path managym/Cargo.toml --test s_z emperor_crocodile
```
(Use the card test root Cargo names for `uds.rs`.) Airbender Ascension blinking Gray Ogre sacrifices Crocodile after Gray Ogre returns; blinking Clone keeps the capture across `EnterAsCopy` and exact restore.

```bash
cargo run --release --example bench_steps --manifest-path managym/Cargo.toml
cargo run --release --example bench_search --manifest-path managym/Cargo.toml
```
Baseline at `d351e71a3`: `bench_steps` 512 games / `117146` steps, digest `14376018159429316568`; `bench_search` seeds 1–3 digests `10922039126271956452`, `8584956419611041454`, `2451713630975542384`. Re-read `managym/perf/baseline.json` after syncing MTG-578, which may move these.

## Mechanism (after concept review, `scratch/concept-review.html`)

### One named event boundary (finding 1, Fix here)

Replace `Game::settle_day_night` (`managym/src/flow/day_night.rs:107`) with `Game::settle_event_boundary`:

```rust
/// What follows the board at an event boundary inside a resolution or
/// event batch, before the next instruction or choice can change it:
/// day and night turn over (CR 603.2) and state triggers whose condition
/// holds trigger (CR 603.8). Triggers wait in `pending_triggers`;
/// state-based actions and placement stay at priority (CR 704.3).
/// Also runs inside cost-payment frames; payment rollback restores captures.
pub(crate) fn settle_event_boundary(&mut self) {
    if self.sync_day_night() { self.process_game_events(); }
    self.check_state_triggers();
}
```

Two callers only: the end of `advance_event_batch` (`proposed_event.rs:1590`, after the whole batch commits) and the `run_payment_frame` loop (`decision.rs:1906`) moved so it runs before the frame pops the next instruction *or* takes a completion arm; the duplicate call at `decision.rs:1696` (`FrameCompletion::Decision`) goes. `check_state_triggers` stays private to `triggers.rs`, reached through this and `collect_waiting_triggers` (priority).

Dropped from the earlier plan (no witness): `FrameCompletion::Paid` cast-window parking, `continue_resolution` parking, `StepKind::Untap`. A suspension is not a mutation; the loop boundary sees whatever changed before it. Re-add a site only with the test that fails without it.

Known gap kept: one instruction that mutates twice with no batch between hides a transient state. No listed card does this.

### One owner for "has a state trigger": the trigger index (finding 2, Fix here)

No `SourceSeed`/`LayerBoard` flag and no parity assertion. Store the union of event kinds on `TriggerIndex` when built (`TriggerIndex { sources, kinds }`, `managym/src/flow/triggers.rs` `build_trigger_index`) and open `check_state_triggers` with `if !self.trigger_index().kinds.intersects(EventKinds::STATE_TRIGGER) { return; }`. The index is invalidated on board/trigger revisions (`statics.rs:635-639`) and already built at every stabilization; new builds happen only at boundaries that changed characteristics. Measure with the `benchmark` feature's `trigger_indexes` count and release `bench_steps` before/after.

**Choice for review:** if the index build measurably breaks the Engine Budget, add a conservative board-side hint ("some permanent's effective triggers include a state condition", permanents only, no parity assertion, falls through to the index). Passed over making the index build cheaper first: larger, and the hint stays a cache of the index's answer rather than a second definition. (`scratch/questions.md` Q2.)

### Build on MTG-578 (finding 3, Fix here)

PR #718 (MTG-578, Olivia + granted state triggers via `TriggerAbility::{Printed, Granted}`, `state_trigger_waiting(source, origin, granted)`) rewrites `check_state_triggers` and is in `deliver` (`land --wait-and-fix`) as of 2026-12-03. This Task does not re-implement any of it. Pass 1 starts by `lf sync main` if #718 has merged, else `lf sync MTG-578`. **Choice for review:** stacking passed over proceeding printed-only, which leaves Olivia unproven and guarantees a conflict in the same function.

### Unchanged and verified

- `GameState::pending_triggers` / `PendingTrigger` hold captures with `source_lki`, `inline_effects`, `acquired`, `program`; cloned by `GameSnapshot` (`agent/env/snapshot.rs`), hashed (`state/hash.rs`), restored by payment rollback. No new field, no hash bump.
- `state_trigger_waiting` already derives CR 603.8 "already triggered" from unplaced triggers and the stack.
- SBAs stay at `stabilize_before_priority`; placement stays at priority.
- No observation, token, wire or public API change. Captured-but-unplaced triggers stay invisible to viewers mid-resolution, as waiting event triggers are.

### Second witness: Emperor Crocodile (finding 4, kept)

`uds.emperor_crocodile`, `{3}{G}` 5/5 Crocodile, "When you control no other creatures, sacrifice this creature." Existing types only: `TriggerCondition::State(Condition::compare(ObjectSelector::each_other_you_control(CardPredicate::creature()).count(), CompareOp::Eq, 0))` + `Effect::sacrifice_this()`. Pairs with Airbender Ascension (`tla.rs`) blinking Gray Ogre and Clone. Catalog shift (definition ids, conformance evidence, Academy fixtures) is the ordinary cost of a new card.

## Review targets

The next concept review checks these first:

1. `settle_day_night` no longer exists; `settle_event_boundary` is the only function pairing day/night with state-trigger capture, with exactly two callers (`advance_event_batch`, the `run_payment_frame` loop) plus priority's `collect_waiting_triggers`.
2. No `has_state_triggers` field on `SourceSeed` or `LayerBoard`; the fast path reads `TriggerIndex` kinds (or, only if measured over budget, a hint documented as a cache of the index).
3. The branch is synced to main-with-#718 or MTG-578; `check_state_triggers` / `state_trigger_waiting` diff against #718 contains only the guard, no parallel granted-trigger logic.
4. Done-when 1–3 tests exist and pass; release `bench_steps` before/after numbers and `trigger_indexes` counts recorded in this plan.

## Passes

### Pass 1: Boundary + index guard on MTG-578

The pass started at `60d69f4e247bcae7022a91316b20c37884b27bfe` after
`lf sync MTG-578`. PR #718 was open, and the recorded Engine Budget reference
was unchanged by the sync.

The instrumented local release baseline ran `bench_steps` across 512 games
and 117,146 steps. Its digest was `14376018159429316568`, with 188,684 trigger
index builds and 2,775.5 steps/s over 42.21 s. Search seed 1 matched digest
`10922039126271956452`, with 2,602,048 trigger index builds and 189.15 s total.
The search run was stopped after 334 s on the shared host before seed 2
reported. Use the paired Engine Budget job to assess timing and seeds 2–3.

- `lf sync main` (if #718 merged) or `lf sync MTG-578`; rebuild the extension.
- `settle_event_boundary` replacing `settle_day_night`; two callers; delete the `decision.rs:1696` duplicate.
- `TriggerIndex.kinds` and the guard in `check_state_triggers`.
- Un-ignore the two CR tests.
- Release `bench_steps`/`bench_search` and `trigger_indexes` counts before/after; record here.
- **Teaches:** whether the index guard fits the Engine Budget (decides the hint choice above).

### Pass 2: Witness coverage

- Add Emperor Crocodile to `managym/cards/src/uds.rs` (+ `managym/tests/fixtures/scryfall_cards.json` row, appended as text).
- `managym/cards/tests/cards/uds.rs`: Gray Ogre blink fires; Clone blink across `EnterAsCopy` + exact restore; simultaneous wipe of Crocodile and Gray Ogre does not fire; a non-batch mutation (control change or type loss and back within one resolution) captures.
- `vow.rs` tests: Olivia blink captures the granted trigger; survives choice, restore and grant loss (`LoseAllAbilities`, grantor departure) before priority; no duplicates across repeated boundaries; distinct `GrantKey`s and blinked `ObjectId`s trigger independently.

### Pass 3: Catalog evidence and budget

- Refresh conformance records and Academy fixtures shifted by the new card (`semantic_conformance -- record`, authored-match receipt/parity, `scripts/refresh_academy_fixtures.py`).
- Run `conformance_tests`, `semantic_conformance_tests`, `rules`, the uds card root, `observability`, `public_api.py check`, `test_current_content.py`, `test_experience_protocol.py`; Engine Budget.

## Deferred findings

- **Untap-step capture site** (finding 1): Drop until a card makes a condition true by expiry/phase-in and false by untap.
- **Cast-window and `continue_resolution` parking sites** (finding 1): Drop; the loop boundary covers them. Re-add with a failing test.
- **Double mutation within one instruction** (finding 1 counterexample): Drop; no listed card.

## What goes

- `#[ignore = "MTG-611: ..."]` on the two CR tests.
- `Game::settle_day_night` and the `FrameCompletion::Decision` duplicate call.
- Must survive: `mazemind_tome_state_trigger_is_not_held_by_another_trigger_of_the_tome`, `a_state_trigger_loop_draws_while_its_condition_stays_true`, `maro_survives_the_discard_then_draw_of_one_resolving_spell`, all CR 603/704 and semantic conformance tests.

## Docs

- `docs/engine.md` (`## Cards as programs` state-trigger example & CR 603.8 contract; `## Resolution contracts` `Game::settle_event_boundary` contract).
