# MTG-683: Keep resolving abilities on the stack until their final step (CR 608.2)

## User-visible outcome

Activated and triggered abilities remain on the stack (`GameState::stack_objects`) through every instruction and suspended mid-resolution choice until their final step (CR 608.2m/n), matching how spells already behave. While an ability is suspended mid-resolution (for example, choosing a target/card/mode, scrying, choosing copy/replacement, or casting a spell during resolution under CR 608.2g), rules checks, `Observation.stack_objects`, `Observation.continuation`, v11 policy inputs, Scene graphs, Academy's stack panel, and exact `GameSnapshot` state digests all reflect the resolving ability on the stack. `GameState::resolving_state_trigger` is removed because `GameState::stack_objects` directly supplies the CR 603.8 duplicate-suppression identity.

**Done when:**
- Directed tests show both an activated ability and a triggered ability that suspend for a choice remain visible on `GameState::stack_objects`, `Observation.stack_objects`, `Observation.continuation`, v11 encoded `stack`/`relations`/`facts` tensors, and `Scene`, and exact `GameSnapshot` restore resumes the same instruction and removes the ability at its final step.
- Stack exit behavior is preserved for normal completion (including when a CR 608.2g spell is cast on top of the resolving ability), CR 608.2b all-targets-illegal fizzles, CR 603.4 intervening-if failures, CR 701.6b countered abilities, and CR 725.1b `EndTheTurn`.
- Printed (Emperor Crocodile, empty hand) and Olivia-granted CR 603.8 state-trigger duplicate guards suppress repeats while waiting, on the stack, and throughout suspended resolution and exact restore without `GameState::resolving_state_trigger`, and allow re-triggering at pre-priority stabilization once the ability leaves the stack if the condition still holds.
- Same-host paired release measurements compare `bench_steps`, `bench_search` (`total_s` and `worst_s`), and `bench_footprint` (inline sizes, heap allocation, and clone cost, plus suspended-ability clone cost) against base commit `8936514ea`, confirming Engine Budget tolerance and reporting whether any Engine Budget digest, conformance receipt, or pinned v11 pilot recording changes.
- `tests/model/test_pinned_pilot.py` and the affected Rust (debug profile) and Python test suites pass, with any baseline or pinned-pilot update brought back with full evidence for decision.

## Acceptance check

```bash
# 1. Debug Rust rules, resolution, snapshot, state-trigger, and conformance checks
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 \
  -E 'test(cr_608) | test(emperor_crocodile) | test(olivia) | test(resolution_) | test(semantic_conformance)'

# 2. Same-host paired release Engine Budget + footprint comparison (expected peak RSS < 256 MiB)
cargo run --release --manifest-path managym/Cargo.toml --example bench_steps
cargo run --release --manifest-path managym/Cargo.toml --example bench_search
cargo run --release --manifest-path managym/Cargo.toml --example bench_footprint -- exact

# 3. Rebuild native extension and run pinned v11 pilot + public API check
(cd managym && uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels)
# Atomically install matching _managym.cpython-313-darwin.so into managym/
uv run python -m pytest tests/model/test_pinned_pilot.py
uv run python scripts/public_api.py check
```

Expected result: all directed CR 608.2 / CR 603.8 / exact-restore tests pass in debug; paired release `bench_steps` and `bench_search` stay within 10% of the reference on this host with any digest delta explicitly accounted for; `bench_footprint exact` confirms `GameState` shrinks by 8 bytes and non-suspended clone traffic does not regress; `test_pinned_pilot.py` and `public_api.py check` pass.

## Source of truth

`GameState::stack_objects: Vec<StackObject>` (`managym/src/flow/game.rs:127`) is the single authority for what spells and abilities are currently on the stack, paired with `FrameCompletion::Ability(PublicId)` (`managym/src/flow/decision.rs:105`) on the resolving ability's root `EffectFrame` to remove that exact ability on its final step.

### Design and de-risked mechanism

1. **`FrameCompletion::Ability(PublicId)` for root resolving abilities.**
   - `managym/src/flow/decision.rs`: add `Ability(PublicId)` to `FrameCompletion`. Keep `FrameCompletion::Priority` for standalone/unit-test `EffectFrame::new` calls that are not backed by a stack entry.
   - `FrameCompletion` already holds larger variants (`Activated`, `Paid`, `Spell`), so `Ability(PublicId)` adds 0 bytes to `size_of::<FrameCompletion>()`. Deleting `GameState::resolving_state_trigger: Option<Box<TriggeredAbilityOnStack>>` reduces `size_of::<GameState>()` by 8 bytes.
   - In `Game::run_payment_frame` (`managym/src/flow/decision.rs:1748-2006`), `self.settle_event_boundary()` runs *before* dispatching `frame.completion`, so every mid-resolution and end-of-last-instruction event boundary sees the resolving ability still on `stack_objects`. When the queue empties and hits `FrameCompletion::Ability(id)`:
     1. `self.remove_stack_ability(id)` removes the ability from `stack_objects`.
     2. `self.capture_resolution(&frame)` records resolution statistics/exposure.
     3. `self.restart_priority_round()` resets priority (shared tail at line 2004).
     4. Returns to `tick_priority` / `execute_decision_action`, which next runs `stabilize_before_priority()` — where the ability is now off the stack, so a still-true state trigger can fire again (CR 603.8).

2. **`Game::remove_stack_ability(id: PublicId)` with O(1) top-of-stack fast path (`managym/src/flow/zones.rs`).**
   - Checks `stack_objects.last()` first (`item.as_target() == Target::StackAbility(id)`) and calls `pop_stack()` in O(1) for the common case where nothing was placed above the resolving ability.
   - Falls back to `stack_index_of(Target::StackAbility(id))` + `remove(index)` when a spell was cast during resolution (CR 608.2g, `Decision::CastDuringResolution`) or a copy was placed above it, so only the resolving ability leaves the stack and the newly cast spell remains on top.
   - Returns `Option<StackObject>` and is a no-op if already removed.

3. **Zero-clone borrow in `Game::resolve_top_of_stack` (`managym/src/flow/resolution.rs:1041`).**
   - Currently `resolve_top_of_stack` clones `StackObject::Spell` unconditionally (`spell.clone()`) and pops abilities (`self.pop_stack()`). Naively cloning `ActivatedAbilityOnStack` or `TriggeredAbilityOnStack` would allocate multiple `Vec`s / `ObjectLki` on every ability resolution.
   - Instead, borrow `self.state.stack_objects.last()` directly through `effect_source()`, `resolution_targets(...)`, a zero-clone `presentation_resolving_top(&mut self)` (`managym/src/flow/presentation.rs:345` computes `lines` while borrowing `&self`, then writes to `self.presentation`), and `EffectFrame` construction for all three variants:
     - **Spells**: read `object`, `controller`, `kicked`, `x`, clone `spent`, evaluate `spell_effects_for_modes(&spell.chosen_modes)`. Eliminates `SpellOnStack::clone()` (`targets`, `target_shares`, `target_req_indices`, `target_divisions`, `chosen_modes`) on every spell resolution.
     - **Triggered abilities**: borrow `&TriggeredAbilityOnStack`, read `Copy` fields + `source_lki` scalar fields, clone only `remembered` and `spent` (both empty / zero-alloc on ordinary triggers), and compute `effects` from `stacked_trigger_rule`. Zero extra allocations on printed triggers compared to popping, and eliminates `Box::new(triggered.clone())` on state triggers.
     - **Activated abilities**: borrow `&ActivatedAbilityOnStack`, clone `effects` (and `paid` if non-empty, plus `Arc::clone` of `copiable_ability`), avoiding cloning `targets`, `target_req_indices`, `target_divisions`, and `ActivatedAbilityOnStack`.
   - De-risking fallback: if paired release measurements in Pass 1 show activated-ability `effects.clone()` or suspended-ability `GameState::clone()` hurts `bench_steps`/`bench_search` beyond tolerance, evaluate sharing immutable `effects` via `Arc<[Effect]>` on `ActivatedAbilityOnStack` before adopting.

4. **CR 603.8 state triggers without `resolving_state_trigger` (`managym/src/flow/triggers.rs:2290-2337`).**
   - `state_trigger_waiting` checks `self.unplaced_triggers()` and `self.state.stack_objects` only. Because the resolving triggered ability remains in `stack_objects` through every `settle_event_boundary()` call and every suspended decision until `FrameCompletion::Ability(id)` runs, both printed (`TriggerAbility::Printed`) and Olivia-granted (`TriggerAbility::Granted` with `acquired`) state triggers suppress duplicates identically to before, without any separate `GameState` field or `stabilize_before_priority` clear.

5. **Token vocabulary stability and `MATCH_STATE_HASH_VERSION` (choices made for review).**
   - **No new `effect_execution` token (reversible, made for review):** in `managym/src/agent/effect_execution.rs:742`, match `FrameCompletion::Priority | FrameCompletion::Ability(_) => {}` (and leave `scene/execution.rs` on `_ => {}`). Raw `PublicId` must not enter learning tokens (`managym/AGENTS.md`), and the resolving ability is already represented in `stack_objects` and `continuation`. *Passed over:* emitting `("return", "finish ability")` into `effect_execution`, which would require adding a new hashed name to `record_vocabulary.rs` and `token_renames.rs` and would change `effect_execution` tokens without conveying information absent from `stack_objects`.
   - **Keep `MATCH_STATE_HASH_VERSION = 41` (reversible, made for review):** removing `resolving_state_trigger` (which used `#[serde(skip_serializing_if = "Option::is_none")]` and was added in PR #724 without bumping version 41) leaves every state outside ability resolution bit-for-bit identical. Only positions suspended during ability resolution change their canonical JSON (`stack_objects` now includes the resolving ability and `suspended_decision.frame.completion` is `Ability(id)`). *Passed over:* bumping `MATCH_STATE_HASH_VERSION` to `42`, which would churn every semantic conformance receipt, authored-match receipt, and Academy opening fixture regardless of whether it ever suspends during ability resolution.

6. **Coordination with MTG-625 (backlog, unstarted).**
   - MTG-625 will reshape triggered-ability identity/provenance (`TriggeredAbilityOnStack`, modal trigger programs, event labels). MTG-683 does not alter `TriggeredAbilityOnStack`'s fields or `state_trigger_waiting`'s identity comparison, and `FrameCompletion::Ability(PublicId)` depends only on `PublicId`. Deleting `GameState::resolving_state_trigger` removes a duplicated copy of `TriggeredAbilityOnStack` that MTG-625 would otherwise have to keep in sync.

## Affected surfaces and consumers

| Surface / Consumer | File(s) | Effect of change |
|---|---|---|
| Stack resolution & completion | `managym/src/flow/resolution.rs`, `decision.rs`, `zones.rs`, `presentation.rs` | Keep resolving abilities on `stack_objects` via zero-clone borrow + `FrameCompletion::Ability(PublicId)`; pop on CR 608.2b fizzle; remove on CR 603.4 intervening-if failure; O(1) top-of-stack removal on final step. |
| Game state & stabilization | `managym/src/flow/game.rs`, `setup.rs`, `stabilization.rs`, `triggers.rs` | Delete `GameState::resolving_state_trigger` and `resolving_state_trigger_mut`; `state_trigger_waiting` reads `unplaced_triggers()` and `stack_objects` only. |
| Interchangeability & hashing | `managym/src/flow/interchangeable.rs`, `managym/src/state/hash.rs` | Handle `FrameCompletion::Ability(_)` in `walk_frame_completion`; delete `resolving_state_trigger` from both. Exact replay digests change **only** at positions suspended during ability resolution. |
| Observations & v11 policy input | `managym/src/agent/observation.rs`, `continuation.rs`, `effect_execution.rs`, `observation_encoder.rs` | Outside suspended ability resolution: **no change**. At suspended choices during ability resolution: (1) `Table::Stack` (`obs.stack_objects`) gains the resolving ability row (`ActivatedAbility` or `TriggeredAbility`); (2) `Table::Relations` (`obs.continuation`) gains the resolving ability's `kind::ACTIVATED_ABILITY`/`kind::TRIGGERED_ABILITY` frame before `RESOLUTION`/`OBLIGATION`, shifting subsequent 1-based `FRAME`/`PARENT` indices by +1; (3) `Table::Facts` gains any stack-frame facts and shifts `RESOLUTION`/`OBLIGATION` continuation frame indices by +1. `player.zone_counts[Stack]` (`stack_count`) is unchanged (counts card/spell objects in `ZoneManager`). `effect_execution` tokens add no new vocabulary. |
| Scene graph | `managym/src/scene/mod.rs`, `scene/execution.rs` | Suspended ability-resolution choices now include the resolving ability's `stack_node` and `stack_links` (same as resolving spells); no new `scene/words.rs` terms. |
| Academy / DecisionContext / Snapshots | `managym/src/decision_context.rs`, `experience.rs`, `agent/env/snapshot.rs` | `LegacyHeroObservation.stack_objects`, `decision_context`, and `SnapshotMetadata` (`stack_len`, `active_card_defs`) now reflect the resolving ability during suspended choices; cold/exact `GameSnapshot` restore resumes the exact same instruction with the ability still on the stack. |
| Heuristic & Search | `managym/src/agent/heuristic/impact.rs`, `priority.rs`, `flow/search.rs`, `flow/selection_sampling.rs` | `priority.rs` only runs at priority (no resolving ability); `selection_sampling::trigger_bindings_mut` already rebinds `remembered` on `stack_objects` alongside `EffectFrame`; `impact.rs` reads `stack_objects` on counter/airbend/stack-target heuristics — Pass 1 checks empirically whether any `bench_search` digest moves. |
| Pinned v11 pilot | `tests/fixtures/pinned_pilot/v11/game.json`, `tests/model/test_pinned_pilot.py` | Decks are Gray Ogre + Mountain vs. Badgermole Cub + Forest (Badgermole Cub's ETB targets at placement and does not suspend mid-resolution), so the pilot is expected to stay green without re-recording; Pass 1 verifies empirically. |
| Conformance & existing tests | `conformance/`, `managym/cards/tests/cards/uds.rs:63`, `managym/tests/rules/cr_608_resolution.rs` | `uds.rs:63` (`emperor_crocodile_capture_survives_clone_entry_choice_and_exact_restore`) currently asserts `stack_objects.is_empty()` during Airbender Ascension's suspended `EnterAsCopy` and must be updated to assert the resolving Airbender Ascension triggered ability is on `stack_objects`. Pass 1 checks whether any semantic conformance or authored-match trace suspends during ability resolution. |
| Documentation | `docs/engine.md` (lines 2498–2501) | Replace the note about popping abilities and `resolving_state_trigger` with CR 608.2 stack residency. |

## Absent and error states

- **Empty stack (`stack_objects.is_empty()`):** `resolve_top_of_stack` returns immediately.
- **All targets illegal (CR 608.2b):** ability is popped from `stack_objects` before `presentation_ability_fizzled` and never enters `run_frame`.
- **Intervening-if false (CR 603.4):** `resolve_triggered_ability` calls `remove_stack_ability(id)` and returns without incrementing `ability_resolutions_this_turn` or calling `capture_resolution`.
- **Countered ability (CR 701.6b):** `counter_ability` removes the ability by `PublicId` and emits `GameEvent::AbilityCountered`; unchanged.
- **`EndTheTurn` (CR 725.1b) inside a resolving ability:** `Effect::EndTheTurn` calls `exile_stack()` (which strips all abilities from `stack_objects`) and replaces the frame with `FrameCompletion::EndTurn`, so `FrameCompletion::Ability` never runs afterward.
- **Game over mid-resolution:** `run_payment_frame` exits its `while !self.is_game_over()` loop early (matching `FrameCompletion::Spell`).
- **Missing stack entry at `FrameCompletion::Ability(id)`:** `remove_stack_ability(id)` returns `None` without panicking.
- **Departed source during suspended choice:** `Observation::stack_object_data`, `continuation::stack_frame`, `effect_execution::project_stack_object`, and `scene::stack_links` already read `object_lki` / `source_lki` / `source_definition_id` safely when the source permanent has left the battlefield.

## Operational boundary

- **Engine Budget (`managym/perf/baseline.json`):** release `bench_steps` throughput and `bench_search` `total_s` / `worst_s` must stay within the 10% tolerance against the reference on the same runner.
- **Inline footprint (`managym/src/flow/game.rs:1361-1373`):** `Object <= 40`, `Permanent <= 168`, `GameState <= 4096` (shrinks by 8 bytes), `TrackedState <= 4136`, `Game <= 5248`, `DerivedCache <= 112`.
- **Local host memory (laptop measurement):** single-process release `bench_steps`, `bench_search`, and `bench_footprint exact` each stay under 256 MiB peak RSS; run one measurement process at a time and never run `bench_footprint --bank-mib` without verifying available RAM.
- **Debug CI test timeout:** run focused debug nextest suites with `CARGO_BUILD_JOBS=2 --test-threads 2 --profile ci --ignore-default-filter`.

## Exclusions

- Triggered-ability provenance, acquired definition/slot tracking, event label recovery, and modal trigger programs (tracked by MTG-625).
- Spell stack residency (`FrameCompletion::Spell` already keeps spells on the stack through resolution).
- Mana abilities (CR 605.3b: do not use the stack).
- New v11 observation columns, new `record_vocabulary.rs` / `scene/words.rs` tokens, or public Python API changes.

## What goes

- `GameState::resolving_state_trigger` (`managym/src/flow/game.rs:138`) and `Game::resolving_state_trigger_mut` (`managym/src/flow/game.rs:889`).
- All `resolving_state_trigger` wiring in `setup.rs:161`, `resolution.rs:1330,1394-1396`, `stabilization.rs:21`, `triggers.rs:2332-2336`, `interchangeable.rs:260,436-438`, and `state/hash.rs:261,309,382`.
- Eager `StackObject::Spell` cloning in `resolve_top_of_stack` (`managym/src/flow/resolution.rs:1046`) and pre-resolution ability popping (`resolution.rs:1047`).
- Outdated prose describing popped abilities / `resolving_state_trigger` in `docs/engine.md:2499-2501` and the comment at `managym/src/flow/resolution.rs:1042-1043`.
- Pre-608.2 assertion `assert!(s.game().state.stack_objects.is_empty());` during suspended `EnterAsCopy` in `managym/cards/tests/cards/uds.rs:63` (replaced with an assertion that the resolving Airbender Ascension triggered ability is on the stack).

## Passes

### Pass 1 — Core CR 608.2 residency, zero-clone resolution, and de-risking measurements
Implement `FrameCompletion::Ability(PublicId)`, `remove_stack_ability`, zero-clone `resolve_top_of_stack` + `presentation_resolving_top`, remove `GameState::resolving_state_trigger` everywhere, and update `uds.rs:63`. Immediately verify what could sink the plan:
1. Run existing debug tests (`cr_608`, `uds`, `vow`, `resolution_tests`, `semantic_conformance_tests`, `match_state_hash_tests`, `snapshot` tests) to surface any hidden assumption of an empty stack during ability resolution.
2. Run paired same-host release measurements comparing base `8936514ea` vs. candidate on `bench_steps`, `bench_search`, and `bench_footprint exact` (plus a suspended-ability clone check) using `scripts/engine_budget.py` methodology (expected peak RSS < 256 MiB). Record exact step throughput, total search time, worst reply, digests, and allocation/clone deltas.
3. Rebuild `_managym` and run `tests/model/test_pinned_pilot.py` to determine whether any pinned-pilot decision or v11 probability moves.
- *Proves or disproves:* whether zero-clone borrowing keeps Engine Budget within tolerance without needing `Arc<[Effect]>` on `ActivatedAbilityOnStack`, and exactly which Engine Budget digests, conformance traces, or pinned-pilot decisions (if any) move.

### Pass 2 — Directed rules, observability, exact-restore, and CR 603.8 tests
Add focused tests in `managym/tests/rules/cr_608_resolution.rs`, `managym/src/flow/resolution_tests.rs`, `managym/src/agent/env/snapshot.rs` (or `managym/tests/`), `managym/cards/tests/cards/uds.rs`, and `managym/cards/tests/cards/vow.rs`:
1. **Activated ability suspending for a choice:** verify it stays on `stack_objects`, appears in `Observation.stack_objects`, `Observation.continuation`, encoded v11 `stack`/`relations`/`facts` tensors, and `Scene`; verify `GameSnapshot` exact restore resumes the same instruction and removes the ability at its final step.
2. **Triggered ability suspending for a choice:** verify the same visibility, v11/Scene encoding, exact restore, and final-step removal; also test a CR 608.2g spell cast during a resolving ability's resolution so the resolving ability is removed from beneath the newly cast spell when its final step finishes.
3. **All stack exit paths:** verify CR 608.2b fizzle, CR 603.4 intervening-if failure, CR 701.6b counter, and CR 725.1b `EndTheTurn` from an activated ability leave `stack_objects` clean.
4. **CR 603.8 state triggers:** verify printed (Emperor Crocodile and empty hand) and Olivia-granted duplicate suppression during suspended resolution and across exact restore, plus re-triggering at stabilization if the condition still holds after the ability leaves the stack.
5. **Exact replay digest & v11 policy-input diff:** verify digests and v11 tensors are identical outside ability resolution and reflect only the documented resolving-ability stack/continuation/fact additions during suspended ability choices.

### Pass 3 — Documentation, evidence reconciliation, and full verification
1. Update `docs/engine.md` Event boundaries prose for CR 608.2 stack residency.
2. If Pass 1 found any moved semantic conformance receipt, Engine Budget digest, or pinned-pilot recording, prepare the exact diff and before/after evidence (recording only what is justified and explicitly flagging any baseline or pilot decision for `ship-review`).
3. Run `cargo fmt --manifest-path managym/Cargo.toml --all`, `cargo check -p managym --features python`, affected debug nextest suites, `uv run python -m pytest tests/model/test_pinned_pilot.py`, affected Academy/replay Python tests, and `uv run python scripts/public_api.py check`.
