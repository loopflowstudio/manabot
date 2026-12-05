# MTG-631: Keep pending abilities observable and resolvable after their source or target leaves its zone

Absorbs child Tasks `MTG-359`, `MTG-354`, and `MTG-387` as one contract: once a pending ability’s source or target changes zones, every observation and focus projection stays viewer-safe and valid, and resolution reads the departed source’s last known copy, face, token, and mana-value facts without touching a later appearance or panicking on stale ids.

## Outcome & demo

- **Outcome:**
  1. **Visible focus after source departure (`MTG-359`):** `ActionSpace.focus` and `ActionOption.focus` never emit an unmatched or hidden `PublicId`. When a suspended decision’s source is no longer visible (sacrificed Food token, departed manifest, hidden card, or unplaced token entrant), focus names the resolving ability's own stack row (`FrameCompletion::Ability(stack_id)`, CR 113.7a: the ability exists independently of its source) if one is on the stack, or is empty off-stack. Focus therefore reads "the source while the chooser can see it, otherwise the ability"; naming the ability row on every resolving decision is a policy-input change outside this Task (`questions.md` 5).
  2. **Departed-source copy, face, token, and mana-value LKI (`MTG-354`):** `Game::object_mana_value` is total over any `ObjectId` (live, entering or departed) instead of panicking on a stale one; simultaneous-batch departures capture `ObjectLki.copiable` before any batch member commits (CR 603.10a); and regression witnesses lock down departed copy exceptions (`AddSubtypes(["Lesson"])`), distinct canonical state hashes, transformed front-face mana value (CR 712.8e), token status, and `source_face` isolation after card re-entry.
  3. **Departed graveyard target observation and resolution (`MTG-387`):** `Observation::stack_target_data` (already fixed in `2ae692ac787`), v11 encoding, Scene projection, and CR 608.2b resolution are locked down with the directed Boiling Rock Rioter regression test in `managym/cards/tests/cards/tla.rs`.
- **Demo (concrete headless acceptance check):**
  ```bash
  CARGO_BUILD_JOBS=1 cargo test --manifest-path managym/Cargo.toml -p managym-engine --lib \
    -- --test-threads=1 pending_ability_focus departed_copy_with_exception departed_spell_keeps \
    departed_transformed_token simultaneous_departure_keeps quiet_removal_keeps \
    heuristic_builtin_steps_retain_live_event_parity && \
  CARGO_BUILD_JOBS=1 cargo test --manifest-path managym/Cargo.toml -p managym-cards --test tla \
    boiling_rock_rioter_departed_graveyard_target
  ```
  Each directed witness passes in debug with `debug_assert!` active: (a) a sacrificed Food token’s resolving `ChooseMode` focuses its live stack ability row (resolving to a valid index in v11 `action_focus`, never `-1`), and the Elemental heuristic-play sweep records zero unmatched focus IDs; (b) Gray Ogre copies with and without `AddSubtypes(["Lesson"])` produce distinct `ObjectLki` and `deterministic_hash()` values, keep `source_face` / predicate / `object_mana_value` fidelity after re-entry, and preserve pre-batch copy facts in simultaneous sweeps; and (c) two Boiling Rock Rioter activations targeting the same graveyard card observe cleanly across `Observation`, v11, and Scene after the top activation exiles the target, then fizzle the second under CR 608.2b.

## Source of truth & affected surfaces

- **Focus visibility & stack fallback (`MTG-359`):**
  - Canonical visibility authority: `VisibleObjects::reference(object)` (`managym/src/agent/continuation.rs:383`) — returns `Some` iff the object has a live visible row in `object_coordinates` (`managym/src/agent/observation_encoder.rs:230`).
  - Canonical resolving stack authority: `Game::resolution_continuation()` (`managym/src/flow/decision.rs:1530`), where resolving abilities remain on `state.stack_objects` under `FrameCompletion::Ability(stack_id)` until their final step (`879aee0a37`).
  - The viewer of every focus is the chooser. `Observation` copies `ActionSpace.focus` and builds `ActionOption.focus` only when `expose_actions` holds (`space.player == Some(viewer)`, `observation.rs:1230`), and `suspended_decision_action_space` runs before `publish_action_space` resolves that chooser. Both producers therefore derive the viewer the same way the `OrderReplacement` arm already does: `self.decision_controller(decision.player())`. No helper takes a free `viewer` argument that a caller could fill with the wrong seat.
  - One reader of "which ability is resolving": `Game::resolving_abilities() -> impl Iterator<Item = PublicId>` beside `resolution_continuation()` in `managym/src/flow/decision.rs`, yielding each `FrameCompletion::Ability(id)` outermost first. `Projection::link_resolving_ability` (`managym/src/scene/execution.rs:26`) moves onto it, so Scene's `AnswerLabel::Ability` edge and v11 focus name the same row from one calculation.
  - Two helpers on `Game` (`managym/src/flow/identity.rs`):
    - `visible_focus_id(object, chooser) -> Option<PublicId>`: `Some(self.observed_object_id(object))` iff `self.visible_reference(object, chooser).object.is_some()`. It keeps today's ids (`object_id` for a live resolution payment per `managym/AGENTS.md`, the alias for a manifested or face-down permanent). `VisibleReference.object` answers the same question with the permanent's `id`; both index one row in `object_coordinates`, and the sweep test asserts that for every focus emitted.
    - `decision_source_focus(source: Option<ObjectId>, player: PlayerId) -> Vec<PublicId>`: `None` gives empty focus (mulligans, plain mana spend). `Some(obj)` gives `visible_focus_id(obj, decision_controller(player))`, else the innermost `resolving_abilities()` row, else empty.
  - No `FrameCompletion::Spell` arm: a resolving spell is its own frame source and stays a live, public stack row until completion, so `visible_focus_id` already names it. Add the arm only with a directed witness whose resolving-spell decision has an invisible source.
  - Per-option focus for `Decision::OrderReplacement` candidates stays "the candidate's source if visible, else empty" (`observation.rs:2786`) with no ability fallback: the options differ by replacement source, and a shared fallback would give every option the same row. Only the space focus (the affected event's frame source) takes the fallback.
  - Consumers wired to this source of truth:
    - `Game::suspended_decision_action_space` (`managym/src/flow/decision.rs:2297`): `source_focus` and entry-choice arms (`EnterAttacking`, `EnterAsCopy`, `OrderEntryChoices`, `ChooseEntryValue`, `NameCard(AfterNaming::Entry)`).
    - `Observation::action_focus` (`managym/src/agent/observation.rs:2779-2939`): `Decline | PayCost | ChooseMode` source fallback, entry-choice arms, and `pending_choice` fallbacks. Entry-choice arms use `visible_focus_id` on the entrant (empty when unplaced), never `entry_object(..).id` unchecked.
    - Downstream consumers (`observation_encoder.rs`, `decision_memory.rs`, `heuristic/`, Academy) automatically receive valid visible IDs; `encode_actions` keeps mapping synthetic unknown IDs to `-1` for deserialized/unit-test observations.
  - Absent/error semantics: an off-stack decision whose source departed (e.g. a sacrificed Treasure/Food mana ability’s cost or suffix frame) emits empty focus `[]`, never a dangling or hidden `PublicId`.

- **Departed-source LKI & mana value (`MTG-354`):**
  - Canonical record: `ObjectLki` (`managym/state/src/game_object.rs:359`) with `battlefield: Arc<BattlefieldFacts>` (`name`, `types`, `subtypes`, `supertypes`, `colors`, `mana_value`, `token`, `face_down`, `manifested`, etc.) and `copiable: Option<Arc<CopiableValues>>` (captured via `ContentPack::retain_copiable_values`).
  - Pre-batch capture: `Game::snapshot_departing_permanent` (`managym/src/flow/identity.rs`) captures effective battlefield facts and copiable values from the same appearance before any batch member commits. Event batches and quiet state edits use it. `retire_permanent` only adds the meld partner discovered at separation.
  - Total mana value: `Game::object_mana_value` (`managym/src/flow/resolution.rs`) reads the live object or the allocated entrant, then for a departed appearance reads battlefield LKI, spell LKI, or the retained printing's mana value. Cascade uses the same read. Missing provenance has no mana value to contribute.
  - `Game::target_mana_value` (`managym/src/flow/targeting.rs:995`) is unchanged. Its callers read candidates at choice time or run after `target_is_legal` rejects a departed target, so a departed permanent's `0` is unreachable. Change it only with a named card whose resolution reads a departed target's mana value.
  - State hashes: `CanonicalMatchState.object_lki` (`managym/src/state/hash.rs:249`) already hashes `ObjectLki` (both `battlefield` and `copiable`). Hash contract version stays unchanged and frozen evidence is not regenerated.
  - Docs: `docs/engine.md` under "Objects and zones" describes the retained printing, pre-batch copiable capture, and the source mana-value read.

- **Departed graveyard target (`MTG-387`):**
  - Canonical record: `GameState::object(object)` (`Err(Stale)` after departure). `Observation::stack_target_data` (`managym/src/agent/observation.rs:2264`) already projects departed `Target::GraveyardCard` as `None`; `Scene::target`, `VisibleObjects::target`, `DecisionContext::decision_target`, `PolicyHistory`, `DecisionMemory`, `PresentationLines`, and `target_is_present` all handle stale graveyard targets safely.
  - Directed regression witness lives in `managym/cards/tests/cards/tla.rs` alongside existing Boiling Rock Rioter tests.

## Boundaries & security

- **Performance & memory:** `visible_focus_id` runs only at observation/action-space projection (outside layer/trigger hot paths), `resolving_abilities()` is walked only when the source is not visible (and by Scene as today), and `object_mana_value` keeps its live branch first and unchanged (layers and statics call it per object). Pre-batch capture reuses the copiable object it already reads for battlefield facts. Trigger-only snapshots still omit the retained copy. No state layout or clone changes.
- **Compatibility:** No public Python API (`managym/__init__.pyi`, `tests/public_api.json`), protocol schema (`protocol/*.schema.json`), v11 layout width, or hash contract version changes. Live-source decisions keep identical focus IDs and observation digests.
- **Viewer privacy:** Routing focus through `visible_reference(object, viewer)` closes a latent leak where a source moved to a hidden zone (opponent’s hand, library, face-down exile) could emit its `PublicId` in `action.focus` / `action_space.focus`.
- **Security review:** Not needed (in-process engine/projection only; no auth, secrets, network, or untrusted external inputs).

## What goes

- Remove the mid-batch `retain_copiable_values` read inside `Game::retire_permanent` (`managym/src/flow/zones.rs:1660`) once pre-batch `snapshot_departing_permanent` owns it.
- Collapse the cascade arm's `spell_info` -> `object_lki` -> `object_mana_value` chain (`managym/src/flow/resolution.rs:4366-4373`) onto total `object_mana_value`.
- Move `Projection::link_resolving_ability`'s scan of `resolution_continuation()` onto `Game::resolving_abilities()`.
- Replace stale LKI method/field names (`lki_face_printing`, `lki_mana_printing`, `renamed`) in `docs/engine.md`.
- Complete child Tasks `MTG-359`, `MTG-354`, and `MTG-387` with this PR after merge.
- Exclusions: no v11 column/schema edits, no hash contract version bump, no frozen evidence regeneration, and no heuristic-score tuning.

## Passes

1. **Pass 1 complete (`54652bccee`, MTG-359).** Chooser-visible focus, shared stack fallback, and debug witnesses for Food, player control, hidden and departed sources, unplaced entrants, and Elemental heuristic play. Public IDs can outlive exact appearances, so test visibility of the source before looking up its ID (receipt in `questions.md`).

2. **Pass 2 complete (`12417259ef`, MTG-354).** Pre-batch copy capture and total mana value keep departures exact, including a quietly removed token whose generation is still latest. Four cases reproduced on the pass base. Seven final debug witnesses and nine cascade checks passed (receipts in `questions.md`).

3. **Pass 3 — Departed graveyard target witness (`MTG-387`) & cross-suite verification:**
   - Add the directed Boiling Rock Rioter test in `managym/cards/tests/cards/tla.rs` (two activations targeting the same graveyard card; top resolves and exiles it; `Observation::for_player` for both seats, v11 encoding, and Scene projection omit the departed target without panicking; second activation fizzles under CR 608.2b).
   - Run directed debug checks, including the `managym-engine` lib witnesses and card roots `--test tla --test a_c` (Boiling Rock Rioter and the existing `cmr::cascade_uses_last_known_mana_value_when_its_spell_is_countered`), then focused `rules_tests`, `match_state_hash_tests` and `semantic_conformance_tests`. Build serially. Check formatting and the public API. Leave the broad verifier and Python observation tests to CI if Maturin and pytest are still absent.
   - Compare `bench_search` and `bench_steps` digests with `managym/perf/baseline.json`. A departed-source focus is part of the action space the state digest covers; if a digest moves, confirm the moved step is a departed-source decision and adopt it with `scripts/engine_budget.py record --reason`.

## Shared mechanisms

- **Copiable facts at departure.** Phase stores copiable values by incarnation and records co-departure explicitly on the zone-change record. Forge's `DestroyAllEffect` gives its `CardZoneTable` the last battlefield state for look-back triggers. XMage's `rememberLKI` clones the permanent and keys extended LKI by zone-change counter. Those establish exact-source and look-back patterns, not proof that the three engines capture this particular duration in the same way. Managym already holds the entire batch until replacement choices finish. `simultaneous_departure_keeps_copiable_values_before_source_leaves` proves why it captures both kinds of facts at that boundary, before the first source's exit clears the other member's Layer 1 effect. [Phase zone exits](https://raw.githubusercontent.com/phase-rs/phase/main/crates/engine/src/game/zones.rs), [Forge zone table](https://raw.githubusercontent.com/Card-Forge/forge/master/forge-game/src/main/java/forge/game/card/CardZoneTable.java), [XMage LKI](https://raw.githubusercontent.com/magefree/mage/master/Mage/src/main/java/mage/game/GameImpl.java).
- **Mana value at departure.** Phase puts effective mana value in the zone-change record. Forge freezes CMC in `CardCopyService.getLKICopy`, noting transformed Harvest Hand as a case. XMage cascade reads `getSpellOrLKIStack` before getting the spell's mana value. Managym reads its existing battlefield or stack snapshot by exact `ObjectId`. `departed_transformed_token_keeps_its_front_face_mana_value` covers CR 712.8e and token status, and `departed_spell_keeps_announced_x_but_its_other_appearances_do_not` covers the stack rule and the printed fallback (CR 202.3e). [Phase zone-change projection](https://raw.githubusercontent.com/phase-rs/phase/main/crates/engine/src/game/game_object.rs), [Forge LKI copy](https://raw.githubusercontent.com/Card-Forge/forge/master/forge-game/src/main/java/forge/game/card/CardCopyService.java), [XMage cascade](https://raw.githubusercontent.com/magefree/mage/master/Mage/src/main/java/mage/abilities/keyword/CascadeAbility.java).

## Docs

- `docs/engine.md` (`## Objects and zones` -> `### Identity`): replaced stale LKI references (`lki_face_printing`, `lki_mana_printing`, `renamed`) with `ObjectLki` (`battlefield: BattlefieldFacts`, `definition_id`, `copiable: Option<Arc<CopiableValues>>`) and total `Game::object_mana_value`; added examples for departed copy exceptions, departed-source focus fallback, and departed graveyard targets.
- `docs/observation-and-model.md` (`### Input v11: one row per game thing`): documented viewer-safe focus resolution (`action_space.focus`, `action.focus`, `action_focus`) across visible sources, departed/hidden sources (resolving-ability stack row fallback or empty off-stack), replacement-order options, entry choices, and departed graveyard targets.
