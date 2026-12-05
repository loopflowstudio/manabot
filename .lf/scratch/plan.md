# MTG-631: Keep pending abilities observable and resolvable after their source or target leaves its zone

Absorbs child Tasks `MTG-359`, `MTG-354`, and `MTG-387` as one contract: once a pending ability’s source or target changes zones, every observation and focus projection stays viewer-safe and valid, and resolution reads the departed source’s last known copy, face, token, and mana-value facts without touching a later appearance or panicking on stale ids.

## Outcome & demo

- **Outcome:**
  1. **Visible focus after source departure (`MTG-359`):** `ActionSpace.focus` and `ActionOption.focus` never emit an unmatched or hidden `PublicId`. When a suspended decision’s source is no longer visible (sacrificed Food token, departed manifest, hidden card, or unplaced token entrant), focus falls back to the live resolving stack row (`FrameCompletion::Ability(stack_id)` or `FrameCompletion::Spell`) if one is on the stack, or empty focus if off-stack.
  2. **Departed-source copy, face, token, and mana-value LKI (`MTG-354`):** `Game::object_mana_value` and `Game::target_mana_value` read LKI / retained base instead of panicking on stale `ObjectId`s; simultaneous-batch departures capture `ObjectLki.copiable` before any batch member commits (CR 603.10a); and regression witnesses lock down departed copy exceptions (`AddSubtypes(["Lesson"])`), distinct canonical state hashes, transformed front-face mana value (CR 712.8e), token status, and `source_face` isolation after card re-entry.
  3. **Departed graveyard target observation and resolution (`MTG-387`):** `Observation::stack_target_data` (already fixed in `2ae692ac787`), v11 encoding, Scene projection, and CR 608.2b resolution are locked down with the directed Boiling Rock Rioter regression test in `managym/cards/tests/cards/tla.rs`.
- **Demo (concrete headless acceptance check):**
  ```bash
  CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-engine --lib \
    'sacrificed_food|departed_copy_with_exception|heuristic_sweep_focus' && \
  CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-cards-tla \
    boiling_rock_rioter_departed_graveyard_target
  ```
  Each directed witness passes in debug with `debug_assert!` active: (a) a sacrificed Food token’s resolving `ChooseMode` focuses its live stack ability row (resolving to a valid index in v11 `action_focus`, never `-1`), and the Elemental heuristic-play sweep records zero unmatched focus IDs; (b) Gray Ogre copies with and without `AddSubtypes(["Lesson"])` produce distinct `ObjectLki` and `deterministic_hash()` values, keep `source_face` / predicate / `object_mana_value` fidelity after re-entry, and preserve pre-batch copy facts in simultaneous sweeps; and (c) two Boiling Rock Rioter activations targeting the same graveyard card observe cleanly across `Observation`, v11, and Scene after the top activation exiles the target, then fizzle the second under CR 608.2b.

## Source of truth & affected surfaces

- **Focus visibility & stack fallback (`MTG-359`):**
  - Canonical visibility authority: `VisibleObjects::reference(object)` (`managym/src/agent/continuation.rs:383`) — returns `Some` iff the object has a live visible row in `object_coordinates` (`managym/src/agent/observation_encoder.rs:230`).
  - Canonical resolving stack authority: `Game::resolution_continuation()` (`managym/src/flow/decision.rs:1530`), where resolving abilities remain on `state.stack_objects` under `FrameCompletion::Ability(stack_id)` until their final step (`879aee0a37`).
  - One shared helper family on `Game` (`managym/src/flow/identity.rs`):
    - `visible_focus_id(object, viewer) -> Option<PublicId>`: returns `Some(self.observed_object_id(object))` iff `self.visible_reference(object, viewer).object.is_some()` (preserving exact existing live IDs, including `object_id` for live non-manifested resolution payments per `managym/AGENTS.md` and `permanent.id` for manifested/face-down permanents).
    - `resolving_stack_focus() -> Option<PublicId>`: scans `self.resolution_continuation()` innermost-first for a live `FrameCompletion::Ability(id)` (returns `Some(id)`) or `FrameCompletion::Spell { object, .. }` (returns `Some(self.state[object].id)`).
    - `decision_source_focus(source: Option<ObjectId>, viewer: PlayerId) -> Vec<PublicId>`: if `source` is `Some(obj)`, returns `visible_focus_id(obj, viewer)` else `resolving_stack_focus()`; if `source` is `None`, returns empty (preserving unfocused prompts such as mulligans and plain mana spend).
  - Consumers wired to this source of truth:
    - `Game::suspended_decision_action_space` (`managym/src/flow/decision.rs:2297`): `source_focus` and entry-choice arms (`EnterAttacking`, `EnterAsCopy`, `OrderEntryChoices`, `ChooseEntryValue`, `NameCard(AfterNaming::Entry)`).
    - `Observation::action_focus` (`managym/src/agent/observation.rs:2779-2939`): `Decline | PayCost | ChooseMode` source fallback, entry-choice arms, and `pending_choice` fallbacks.
    - Downstream consumers (`observation_encoder.rs`, `decision_memory.rs`, `heuristic/`, Academy) automatically receive valid visible IDs; `encode_actions` keeps mapping synthetic unknown IDs to `-1` for deserialized/unit-test observations.
  - Absent/error semantics: an off-stack decision whose source departed (e.g. a sacrificed Treasure/Food mana ability’s cost or suffix frame) emits empty focus `[]`, never a dangling or hidden `PublicId`.

- **Departed-source LKI & mana value (`MTG-354`):**
  - Canonical record: `ObjectLki` (`managym/state/src/game_object.rs:359`) with `battlefield: Arc<BattlefieldFacts>` (`name`, `types`, `subtypes`, `supertypes`, `colors`, `mana_value`, `token`, `face_down`, `manifested`, etc.) and `copiable: Option<Arc<CopiableValues>>` (captured via `ContentPack::retain_copiable_values`).
  - Pre-batch capture: `Game::snapshot_departing_permanent` (`managym/src/flow/identity.rs`) captures both `snapshot_current_permanent` and `lki.copiable` before any batch member commits, called at the two retirement sites (`managym/src/flow/proposed_event.rs:1515` and `managym/src/flow/state_edit.rs:699`). `retire_permanent` (`managym/src/flow/zones.rs:1657`) drops its mid-batch `retain_copiable_values` read.
  - Stale-safe mana value: `Game::object_mana_value` (`managym/src/flow/resolution.rs:5170`) falls back on `Err(_)` in order: `object_lki(object)` -> `spell_lki.get(&object)` -> `entry_object(object)` (only when `zones.is_latest(object)`) -> `source_base(object)` printed mana value. `Game::target_mana_value` (`managym/src/flow/targeting.rs:995`) reads `departed_permanent_lki(id)` when `permanents[id]` is `None`.
  - State hashes: `CanonicalMatchState.object_lki` (`managym/src/state/hash.rs:249`) already hashes `ObjectLki` (both `battlefield` and `copiable`). Hash contract version stays unchanged and frozen evidence is not regenerated.
  - Docs: refresh stale references (`lki_face_printing`, `lki_mana_printing`, `renamed`) in `docs/engine.md` under "Objects and zones".

- **Departed graveyard target (`MTG-387`):**
  - Canonical record: `GameState::object(object)` (`Err(Stale)` after departure). `Observation::stack_target_data` (`managym/src/agent/observation.rs:2264`) already projects departed `Target::GraveyardCard` as `None`; `Scene::target`, `VisibleObjects::target`, `DecisionContext::decision_target`, `PolicyHistory`, `DecisionMemory`, `PresentationLines`, and `target_is_present` all handle stale graveyard targets safely.
  - Directed regression witness lives in `managym/cards/tests/cards/tla.rs` alongside existing Boiling Rock Rioter tests.

## Boundaries & security

- **Performance & memory:** `visible_focus_id` runs only at observation/action-space projection (outside layer/trigger hot paths), `resolving_stack_focus` runs only when the source is not visible, and moving `retain_copiable_values` from `retire_permanent` to `snapshot_departing_permanent` performs the exact same number of snapshots with zero change to `size_of::<GameState>()` or clone allocations.
- **Compatibility:** No public Python API (`managym/__init__.pyi`, `tests/public_api.json`), protocol schema (`protocol/*.schema.json`), v11 layout width, or hash contract version changes. Live-source decisions keep identical focus IDs and observation digests.
- **Viewer privacy:** Routing focus through `visible_reference(object, viewer)` closes a latent leak where a source moved to a hidden zone (opponent’s hand, library, face-down exile) could emit its `PublicId` in `action.focus` / `action_space.focus`.
- **Security review:** Not needed (in-process engine/projection only; no auth, secrets, network, or untrusted external inputs).

## What goes

- Remove the mid-batch `retain_copiable_values` read inside `Game::retire_permanent` (`managym/src/flow/zones.rs:1660`) once pre-batch `snapshot_departing_permanent` owns it.
- Replace stale LKI method/field names (`lki_face_printing`, `lki_mana_printing`, `renamed`) in `docs/engine.md`.
- Complete child Tasks `MTG-359`, `MTG-354`, and `MTG-387` with this PR after merge.
- Exclusions: no v11 column/schema edits, no hash contract version bump, no frozen evidence regeneration, and no heuristic-score tuning.

## Passes

1. **Pass 1 — Visible focus for pending abilities and departed/hidden/entry sources (`MTG-359`):**
   - Implement `visible_focus_id`, `resolving_stack_focus`, and `decision_source_focus` in `managym/src/flow/identity.rs`.
   - Route `suspended_decision_action_space` (`managym/src/flow/decision.rs`) and `Observation::action_focus` (`managym/src/agent/observation.rs`) — including entry-choice and `pending_choice` paths — through the shared helpers.
   - Add directed tests in `managym/src/agent/observation_encoder.rs` (or `managym/src/agent/observation.rs`): sacrificed Food token resolving `ChooseMode` (both `OrderReplacement` on life gain and `Decision::Modal` from a sacrificed Food/token source) focusing the live stack ability row, departed manifest, source moved to hidden zone, off-stack sacrificed mana ability (empty focus), and token entrant (`EnterAsCopy`/`ChooseEntryValue`).
   - Add an Elemental heuristic-play sweep test asserting zero unmatched `action.focus` or `action_space.focus` IDs across `object_coordinates`.
   - Verify existing `observation`, `observation_encoder`, `heuristic`, `scene`, `snapshot`, and `semantic_conformance_tests` suites remain green with zero unintended digest drift.

2. **Pass 2 — Departed-source LKI hardening, pre-batch copy capture, and `MTG-354` witnesses:**
   - Add `snapshot_departing_permanent` in `managym/src/flow/identity.rs`, wire `proposed_event.rs:1515` and `state_edit.rs:699`, and drop the duplicate mid-batch `retain_copiable_values` write in `zones.rs:1660`.
   - Harden `Game::object_mana_value` (`managym/src/flow/resolution.rs`) and `Game::target_mana_value` (`managym/src/flow/targeting.rs`) to read LKI / retained base cleanly on stale `ObjectId`s.
   - Add directed regression tests in `managym/src/flow/resolution_tests.rs`: (a) exact MTG-354 Gray Ogre copy with/without `AddSubtypes(["Lesson"])` (distinct `ObjectLki`, distinct `deterministic_hash()`, predicate & `source_face` survival after card re-entry as a different copy), (b) transformed DFC front-face mana value (CR 712.8e) + token status + `object_mana_value(departed)`, and (c) simultaneous-batch departure under a Layer-1 continuous copy effect (CR 603.10a).
   - Update stale LKI names in `docs/engine.md`.

3. **Pass 3 — Departed graveyard target witness (`MTG-387`) & cross-suite verification:**
   - Add the directed Boiling Rock Rioter test in `managym/cards/tests/cards/tla.rs` (two activations targeting the same graveyard card; top resolves and exiles it; `Observation::for_player` for both seats, v11 encoding, and Scene projection omit the departed target without panicking; second activation fizzles under CR 608.2b).
   - Run debug Rust checks (`managym-engine`, `managym-cards-tla`, `rules`, `match_state_hash_tests`, `semantic_conformance_tests`), `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`, rebuild extension if Python tests are exercised, and run `uv run python scripts/public_api.py check` + `uv run python -m pytest tests/env/test_observation.py`.
