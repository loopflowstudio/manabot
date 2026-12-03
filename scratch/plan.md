# MTG-678: Fire state triggers whose source leaves and returns within one resolution (CR 603.8)

The initial trial (`539845033`) reproduced duplicate Mazemind Tome and
empty-hand triggers because the engine pops an ability before running its
first instruction. Pass 1 now retains the resolving trigger in `GameState`.

## User-visible outcome

State-triggered abilities (CR 603.8) trigger as soon as the game state matches their condition at any committed event boundary inside a resolution or event batch, not only at the priority check afterward.

- Blinking **Olivia, Crimson Bride** inside one resolution (an **Airbender Ascension** end-step resolution) captures her reanimated creature's granted state trigger while Olivia is in exile; it goes on the stack at the next priority window although Olivia has returned.
- Blinking the only other creature beside **Emperor Crocodile** inside one resolution captures Crocodile's printed state trigger while it is alone; it goes on the stack at priority although the other creature has returned.
- Emptying a hand and redrawing within one spell captures an empty-hand state trigger while state-based actions still wait for priority (CR 704.4: Maro survives a discard-then-draw spell).
- Captured occurrences wait in `GameState::pending_triggers` without changing priority timing, survive mid-resolution choices, exact `GameSnapshot::restore`, and grant or ability loss before priority (CR 113.7a), and never double-trigger while waiting or on the stack.
- With a fixed catalog, games with no state trigger in play keep identical behavior and digests.

The untap step is no longer a promised capture site (concept review finding 1): no card makes a condition true by expiry/phase-in and false by untapping. Add it back only with a witness test.

## Done when

1. `cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` (`managym/tests/rules/cr_603_trigger_examples.rs`) and `cr_704_4_maro_survives_but_transient_empty_hand_triggers` (`managym/tests/rules/cr_704_sba.rs`) run without `#[ignore]` and pass.
2. **Emperor Crocodile** (printed) and **Olivia, Crimson Bride** (granted, from MTG-578) witness transient mid-resolution capture across simultaneous batches, non-batch mutations, mid-resolution choices, exact `GameSnapshot::restore`, and grant/ability loss before priority.
3. Simultaneous departure of a state-trigger source and its watched permanent in one batch does not fire; CR 603.8's single-waiting-occurrence invariant holds across repeated boundaries, placement and the stack.
4. `conformance_tests`, `semantic_conformance_tests`, `public_api.py check` and release `bench_steps`/`bench_search` (Engine Budget) pass. Digests stay unchanged unless a benchmark game has a state trigger in play, in which case a moved digest is a `engine_budget.py record --reason` decision surfaced for a person, not a bug.

## Demo & acceptance check

```bash
cd managym
CARGO_BUILD_JOBS=2 cargo nextest run -p managym --test rules_tests \
  -E 'test(cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness) | test(cr_704_4_maro_survives_but_transient_empty_hand_triggers)'
```
Both run (not ignored) and pass; Maro survives at 7/7 while the empty-hand trigger resolves at priority.

```bash
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test s_z emperor_crocodile
```
Airbender Ascension blinking Gray Ogre sacrifices Crocodile after Gray Ogre returns; blinking Clone keeps the capture across `EnterAsCopy` and exact restore.

```bash
CARGO_BUILD_JOBS=2 cargo run --locked --release --features benchmark --example bench_steps
CARGO_BUILD_JOBS=2 cargo run --locked --release --features benchmark --example bench_search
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

### The resolving state trigger has a home in `GameState` (review 2 finding 1, Fix here)

CR 608.2 keeps a resolving ability on the stack until its last step; the engine
pops abilities first. CR 603.8's "until it has left the stack" therefore needs
a third place. One writer, one clearer, one reader:

```rust
// GameState
/// The state-triggered ability now resolving. The rules keep a resolving
/// ability on the stack until the final part of its resolution (CR 608.2);
/// the engine pops it first, so CR 603.8's "until it has left the stack"
/// reads this too. Cleared when pre-priority stabilization begins.
pub resolving_state_trigger: Option<Box<TriggeredAbilityOnStack>>,
```

- Writer: `resolve_triggered_ability` (`resolution.rs`), state conditions only.
- Clearer: first line of `stabilize_before_priority` (`stabilization.rs`), with
  `debug_assert!(suspended_decision.is_none() && cast_caller.is_none())` to
  prove nothing reaches stabilization while a resolution is parked (CR 608.2g).
- Reader: third arm of `state_trigger_waiting`, same `same` closure as #718.
- Serialized and hashed only when set (`state/hash.rs`, `skip_serializing_if`),
  so games with no state trigger keep digests. Classify it in
  `interchangeable.rs`'s exhaustive `GameState` destructure like
  `suspended_decision`. Snapshots, search clones and payment rollback carry it.
- Retrigger after resolution still works: stabilization clears, then
  `collect_waiting_triggers` rechecks (`a_state_trigger_loop_draws_while_its_condition_stays_true`).

Passed over (review 2): identity threaded on `EffectFrame` (every completion arm
must clear it; batches cannot see frames); skipping the first boundary (condition
can hold later); holding every popped ability on the stack (finding 4, its own Task).

### Unchanged and verified

- `GameState::pending_triggers` / `PendingTrigger` hold captures with `source_lki`, `inline_effects`, `acquired`, `program`; cloned by `GameSnapshot` (`agent/env/snapshot.rs`), hashed (`state/hash.rs`), restored by payment rollback.
- SBAs stay at `stabilize_before_priority`; placement stays at priority.
- No observation, token, wire or public API change. Captured-but-unplaced triggers stay invisible to viewers mid-resolution, as waiting event triggers are.

### Second witness: Emperor Crocodile (finding 4, kept)

`uds.emperor_crocodile`, `{3}{G}` 5/5 Crocodile, "When you control no other creatures, sacrifice this creature." Existing types only: `TriggerCondition::State(Condition::compare(ObjectSelector::each_other_you_control(CardPredicate::creature()).count(), CompareOp::Eq, 0))` + `Effect::sacrifice_this()`. Pairs with Airbender Ascension (`tla.rs`) blinking Gray Ogre and Clone. Catalog shift (definition ids, conformance evidence, Academy fixtures) is the ordinary cost of a new card.

## Review targets

Review 4 (`5d57c5579`, `scratch/concept-review.html`) found review 3's three targets met (one `TriggerCondition::is_state` owner; Olivia's granted double-trigger fails a test; digests, tokens and observations unchanged) and asked for no change. No open targets. Remaining for ship: CI's same-runner Engine Budget (search seeds 2–3, timing) and filing the deferred CR 608.2 Task (questions Q9, 2a).

## Passes

### Pass 1 complete

`37efa012d` captures state triggers at both event boundaries, suppresses duplicates during resolution, enables the two CR tests, and updates the engine guide.

### Pass 2 complete

`edea109c1` adds Emperor Crocodile and six card tests covering blinks, exact restore, simultaneous destruction, transient type loss, distinct appearances and grants, and ability loss before priority.

### Pass 3 complete

`4b8751ae8` refreshes current conformance and Academy fixtures and adds Emperor Crocodile's Scryfall printing and booster rows.

### Pass 4 complete

`1d364628d` shares state-trigger classification across indexing, capture and resolution, and checks that Olivia's granted trigger resolves exactly once.

## Pass 1 verification

The pass started at `8dd6f6853`, synced with PR #718 at `ed6fabff3`.

- The 10 directed debug tests passed in 104.68 s including build. Both CR
  tests ran, as did Maro, both Tome cases, the mandatory loop, Olivia, day/night,
  and cast during resolution. The parked-resolution assertion held.
- `verify_plan.py run --base 8dd6f6853` passed in 829.771 s. It covered the
  allocation check, catalog conformance, 293 rules tests, 2,026 card tests,
  38 vector tests, a rebuilt dev extension, and 218 Python tests.
  `public_api.py check` matched the snapshot in 4.32 s.
- Paired instrumented release `bench_steps` runs had 512 games and 117,146
  steps each, with digest `14376018159429316568` throughout. Trigger index
  builds went from 188,684 to 191,146 (+1.3%). The two before runs averaged
  6.30 s wall and 5.36 s user CPU. The two after runs averaged 6.14 s wall and
  5.35 s user CPU. Keep the index guard.
- Instrumented release `bench_search` seed 1 retained digest
  `10922039126271956452` over 40 decisions in 66.29 s. It rebuilt 2,641,672
  trigger indexes, up from 2,602,048 at `60d69f4e2`. Seeds 2–3 remain for CI.

## Pass 2 verification

- `cargo check -p managym-cards` passed in 23.53 s. All 12 directed
  Crocodile and Olivia tests passed in 13.54 s of build time and 0.26 s of
  test time.
- `uv run --no-sync python scripts/verify_plan.py run --base 15b918a9c`
  passed in 254.450 s. It ran 3 catalog conformance, 293 rules, 133 card,
  and 38 vector environment tests.

## Pass 3 verification

- The pass started at `a87aa10e5`. Semantic recording regenerated 14 cases
  with 2,810 Commands and 15 Phase rows in 57.69 s. Cases kept their command
  counts and outcomes. Catalog-dependent trace and state hashes changed.
- The authored match kept the same 174 chosen offers and verified 1,050
  viewer projections across live, headless and replay surfaces. The parity
  recorder ran in 57.01 s. The Academy refresh replayed four demos and five
  navigation positions in 38.77 s, preserving offer IDs and labels.
- `refresh_printings.py` ran in 14.51 s against the cached Scryfall Default
  Cards snapshot. Crocodile is available through both set and booster
  lookups for `uds`, `8ed`, `9ed` and `ema` in the rebuilt extension.
- `verify_plan.py run --base a87aa10e5` passed in 359.095 s with 3 catalog
  conformance, 293 rules, 20 semantic conformance, 21 card catalog, 38 vector
  and 218 Python tests. Directed Urza's Destiny and observability checks
  passed all 103 tests in 13.40 s including build. The 64 focused content,
  experience, authored-match and Academy tests passed in 152.21 s.
  `public_api.py check` matched the snapshot in 7.24 s.
- The instrumented release step workload matched the baseline digest
  `14376018159429316568` over 512 games and 117,146 steps, with 191,146
  trigger index builds in 8.90 s wall time. Search seed 1 matched digest
  `10922039126271956452` over 40 decisions, with 2,641,672 index builds in
  56.73 s wall time. CI owns search seeds 2–3 and the same-runner timing
  comparison. The baseline needs no digest update.

## Pass 4 verification

- The pass started at `a548b900d`. Ascension's quest-counter trigger is
  ordered above the Ogre's trigger and resolves first. The test keeps the
  ordinary blink and forks a line where Olivia leaves again before the exile
  trigger resolves. Temporarily disabling tracking of resolving granted
  triggers left an extra ability on the stack and failed the new assertion.
- All 35 directed debug checks passed in 246.75 s including build. Olivia,
  Crocodile, Tome, the mandatory trigger loop and CR 603/704 passed. All 14
  frozen replay cases matched their trace and final-state digests.
- `uv run --no-sync python scripts/verify_plan.py run --base a548b900d`
  passed in 588.619 s. It covered 3 catalog conformance, 293 rules, 2,032
  card and 38 vector tests, a rebuilt dev extension, and 218 Python tests.
  `public_api.py check` matched the snapshot in 2.01 s.
- Workspace rustfmt reports the same existing diffs in seven files as at
  pass start. CI retains the Engine Budget search seeds 2–3 and same-runner
  timing checks.

## Compression verification

The trigger index now applies its event-kind mask to every source lookup.
Crocodile and Olivia share the Ascension blink and restore checks. Each
restore rewinds a completed continuation to its suspended decision, then
compares the resumed outcome by digest. The wipe scenario puts the companion
first in battlefield order so checking between deaths would expose Crocodile
alone.

`cargo check -p managym-cards` and the 22 focused tests across seven binaries
passed. The directed wipe test also passed on the final fixture.

## Deferred findings

- **`is_state` guard plus `unreachable!` arm in `check_state_triggers`** (review 4 note): Drop; folding evaluation into the rules-type crate would move board reads there; not worth it for two variants.
- **Keep resolving abilities on the stack until their final step (CR 608.2)** (review 2 finding 4): File Task. Truer model; deletes `resolving_state_trigger`; but moves every digest and policy input at mid-resolution ability decisions (`pinned_pilot.py record`, `engine_budget.py record`, both person decisions) and clones a stack object per ability resolution. Needs its own measurement.
- **Keyless granted state trigger** (review 3 note): Drop until a static ability grants a state trigger; then mark occurrences as state triggers at capture.
- **State condition under a wrapper (`ActiveIf { State(..) }`)** (review 3 note): Drop; indexed but skipped by capture, as before this branch; decide on `leaf().is_state()` with the first card.
- **Bespoke witness: condition holds through a choice of its own resolution** (review 2 finding 3): Drop. No installed state trigger has a choice while its condition holds; the field lives in `GameState`, so choices and restore carry it. Add with the first such card.
- **Untap-step capture site** (finding 1): Drop until a card makes a condition true by expiry/phase-in and false by untap.
- **Cast-window and `continue_resolution` parking sites** (finding 1): Drop; the loop boundary covers them. Re-add with a failing test.
- **Double mutation within one instruction** (finding 1 counterexample): Drop; no listed card.

## What goes

- `#[ignore = "MTG-611: ..."]` on the two CR tests.
- `Game::settle_day_night` and the `FrameCompletion::Decision` duplicate call.
- Must survive: `mazemind_tome_state_trigger_is_not_held_by_another_trigger_of_the_tome`, `a_state_trigger_loop_draws_while_its_condition_stays_true`, `maro_survives_the_discard_then_draw_of_one_resolving_spell`, all CR 603/704 and semantic conformance tests.

## Docs

- `docs/engine.md` (`## Cards as programs` state-trigger example & CR 603.8 contract; `## Resolution contracts` `Game::settle_event_boundary` contract).
