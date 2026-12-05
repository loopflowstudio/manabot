# MTG-652: Emit block triggers when effects add blockers (CR 509.3a–d)

## User-visible outcome

Block triggers (`"Whenever [subject] blocks"`, `"Whenever [subject] blocks a creature"`, `"Whenever [subject] becomes blocked"`, and `"Whenever [subject] becomes blocked by a creature"`) fire accurately not only when blockers are declared in `DeclareBlockers`, but also when an effect makes an existing creature block an attacker, puts one or more creatures onto the battlefield blocking an attacker, or makes an attacking creature become blocked without a blocker (CR 509.3a–d).

Each route follows the Comprehensive Rules distinctions:
- **Generic becomes-blocked (CR 509.3c)** triggers once when an unblocked attacker becomes blocked by any route (declaration, effect-made block, creature entering blocking, or blocked-without-a-blocker), and does **not** re-trigger if the attacker is already blocked (CR 509.1h).
- **Becomes-blocked-by-a-creature (CR 509.3d)** triggers once per newly blocking creature matching the predicate (by declaration, effect-made block, or creature entering blocking — even when the attacker was already blocked), and does **not** trigger when an attacker becomes blocked without a blocker or when a creature was already blocking that attacker.
- **Generic blocks (CR 509.3a)** triggers once per creature that newly becomes a blocking creature by declaration or effect (not if it was already a blocking creature under CR 509.1g, even if its previous attacker left combat), and does **not** trigger when a creature is put onto the battlefield blocking.
- **Blocks-a-creature (CR 509.3b)** triggers once per newly blocked matching attacker by declaration or effect (not if already blocking that attacker), and does **not** trigger when a creature is put onto the battlefield blocking.
- **Counterpart and target binding** preserve the bound creature (`ObjectSelector::Triggering`) and its controller (`PlayerSelector::TriggeringPlayer`) alongside any chosen trigger targets (`TargetSpec`), and native `Observation`, `Scene`, and Academy (`experience` / grouped `decision_group` blocker declaration) remain consistent with completed declarations and effect-added blocks.

## Source of truth

One shared trigger event payload, `BlockAssignment`, carried by `GameEvent::BlocksAssigned(Box<BlockAssignment>)` in `managym/src/flow/event.rs`, plus `CombatState` in `managym/src/flow/combat.rs`:

```rust
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct BlockAssignment {
    /// Attackers that transitioned from unblocked to blocked (CR 509.3c).
    pub became_blocked: Vec<PermanentId>,
    /// `(attacker, blocker)` pairs newly formed by this occurrence (CR 509.3b, 509.3d).
    pub blocked_by: Vec<(PermanentId, PermanentId)>,
    /// Creatures that newly became blocking creatures by declaration or effect,
    /// deduplicated per creature (CR 509.3a; empty when creatures entered blocking).
    pub newly_blocking: Vec<PermanentId>,
    /// True when `blocked_by` came from creatures put onto the battlefield
    /// blocking, suppressing CR 509.3a–b ("blocks" / "blocks a creature").
    pub entered_blocking: bool,
}
```

- **De-risking finding (`GameEvent` size ceiling)**: `managym/src/flow/event.rs:344` enforces `assert!(size_of::<GameEvent>() <= 56)`. Boxing `BlockAssignment` shrinks the `BlocksAssigned` variant from 24 bytes (`Vec`) to 8 bytes (`Box`).
- **De-risking finding (empty-blocker suppression in `managym/src/flow/tick.rs:541-561`)**: `tick.rs` previously filtered `combat.attacker_to_blockers` by `!blockers.is_empty()` and suppressed `BlocksAssigned` when `assignments.is_empty()`, because every attacker has a `vec![]` entry in `attacker_to_blockers`. With `BlockAssignment`, suppression checks `!assignment.is_empty()` (`became_blocked`, `blocked_by`, and `newly_blocking` all empty), so an effect making an attacker blocked without a blocker (`became_blocked: [attacker]`, `blocked_by: []`) is never suppressed, while unblocked attackers still emit nothing.
- **De-risking finding (`CombatState` pre-declaration & CR 509.1g state)**:
  - `DeclareAttackers` already tracks `combat.already_attacking: usize` (`managym/src/flow/combat.rs:70`, `tick.rs:360`, `decision_group/combat.rs:428`) so attackers that entered combat before declaration are not double-emitted. `DeclareBlockers` lacked the equivalent: `tick.rs:541` read all of `combat.attacker_to_blockers` and `decision_group/combat.rs:443` read all of `combat.attacker_to_blockers`.
  - Adding `blocking: Vec<PermanentId>` (CR 509.1g: a blocking creature remains a blocking creature even if its attacker leaves combat), `already_blocked: Vec<PermanentId>`, and `already_blocking: BTreeMap<PermanentId, usize>` on boxed `CombatState` (0 inline bytes added to `GameState`, which has `size_of::<GameState>() <= 4096` in `managym/src/flow/game.rs:1379`) fixes pre-declaration blocking, prevents double-emission in `BlocksAssigned` / `BlockersDeclared` / `record_public_blockers`, prevents already-blocking creatures from being re-offered in `eligible_blockers` / `can_block`, and keeps `decision_group::combat::declared_blocks` aligned with `BlockersDeclared`.
- **De-risking finding (hand-constructed test fixtures)**: `managym/src/agent/env/state_edit_tests.rs:280` and `managym/cards/tests/cards/observability.rs:5695` build `CombatState` with `attacker_to_blockers` and `..Default::default()`. `CombatState::is_blocking(id)` checks `self.blocking.contains(&id) || self.attacker_to_blockers.values().any(|bs| bs.contains(&id))`, and `remove_from_combat(attacker)` moves `attacker`'s blockers into `self.blocking` before removing `attacker`'s map entry, so hand-constructed fixtures stay valid while orphaned blockers still preserve CR 509.1g.
- **De-risking finding (`MATCH_STATE_HASH_VERSION = 42` preservation)**: In `managym/src/state/hash.rs`, `CanonicalCombat` serializes `orphaned_blockers` (entries in `combat.blocking` absent from `attacker_to_blockers`), `already_blocked`, and `already_blocking` with `#[serde(skip_serializing_if = "...")]`, and `ZoneEntry.blocking` uses `#[serde(skip_serializing_if = "Option::is_none")]`. Every state without pre-declaration blocks, orphaned blockers, or blocking entries remains byte-identical, preserving `MATCH_STATE_HASH_VERSION = 42`, existing conformance receipts, Academy opening fixtures, and `Engine Budget` digests.

### Producers on the shared path

All four producers construct a `BlockAssignment` and emit `GameEvent::BlocksAssigned` through `Game::emit_trigger_event` so `managym/src/flow/triggers.rs` (both permanent triggers and delayed triggers) is the sole matcher:

1. **Completed blocker declaration (`managym/src/flow/tick.rs`)**:
   - `on_step_start(StepKind::DeclareBlockers)` snapshots `already_blocked` and `already_blocking` (nonempty prefixes only).
   - `perform_turn_based_actions(StepKind::DeclareBlockers)` computes `declared_assignments` from slices past each attacker's `already_blocking` prefix, records `record_public_blockers` and `BlockersDeclared` from `declared_assignments` only, and emits `BlocksAssigned` with `became_blocked` = attackers in `declared_assignments` not in `already_blocked`, `blocked_by` = declared `(attacker, blocker)` pairs, `newly_blocking` = deduplicated declared blockers, `entered_blocking: false`.
2. **Effect makes an existing creature block (`Game::make_creature_block(blocker, attacker)` in `managym/src/flow/combat_actions.rs`)**:
   - Validates active combat, `attacker` still in combat and in `attack_targets`, `blocker` still in combat and a creature, `blocker`'s controller equals `defending_player_of(attacker)` (CR 506.3d), and `blocker` is not already blocking `attacker` (CR 509.3b/d).
   - Records `was_blocking = combat.is_blocking(blocker)` and `was_blocked = combat.is_blocked(attacker)`, updates `attacker_to_blockers`, `blocking`, and `blocked`, emits `BlocksAssigned` (`became_blocked` iff `!was_blocked`, `blocked_by: [(attacker, blocker)]`, `newly_blocking` iff `!was_blocking`, `entered_blocking: false`), and settles the event boundary (`process_game_events` + `settle_event_boundary`) so triggers capture current characteristics immediately (CR 509.3f, 603.2).
3. **Effect puts one or more creatures onto the battlefield blocking (`ZoneEntry.blocking: Option<ObjectId>` in `managym/src/flow/proposed_event.rs` & `managym/src/flow/zones.rs`)**:
   - `ZoneEntry.blocking` holds the attacking creature's exact `ObjectId` (CR 400.7-safe; preserved by `ZoneEntry::for_zone(ZoneType::Battlefield)` and cleared for other zones).
   - `install_permanent` checks active combat, CR 506.3a (`characteristics(id).types.is_creature()`), and CR 506.3d (`attacker` still in combat and attacking `controller` or a planeswalker `controller` controls). When valid, updates `attacker_to_blockers`, `blocking`, and `blocked`, and returns the blocking arrival in `EventResult.entered_blocking`.
   - `commit_batch` aggregates all `entered_blocking` arrivals from the simultaneous batch into one `BlockAssignment` (`became_blocked` deduplicated for newly blocked attackers, `blocked_by` for every `(attacker, blocker)`, `newly_blocking: []`, `entered_blocking: true`) and emits `BlocksAssigned` right before `process_event_batch` + `settle_event_boundary`.
   - Public engine entry helpers on `Game` in `managym/src/flow/zones.rs` (mirroring `create_token_attacking`): `create_token_blocking`, `create_tokens_blocking`, and `move_onto_battlefield_blocking`.
4. **Effect makes an attacker blocked without a blocker (`Game::make_attacker_blocked(attacker)` in `managym/src/flow/combat_actions.rs`)**:
   - Validates active combat, `attacker` still in combat and in `attack_targets`, and `!combat.is_blocked(attacker)`.
   - Adds `attacker` to `combat.blocked`, emits `BlocksAssigned` (`became_blocked: [attacker]`, `blocked_by: []`, `newly_blocking: []`, `entered_blocking: false`), and runs `process_game_events` + `settle_event_boundary`.

### Design choices made for review

- **Engine rules producers without speculative card-language `Effect` variants** (reversible; logged in `.lf/scratch/questions.md`): Expose `make_creature_block`, `make_attacker_blocked`, `ZoneEntry.blocking`, `create_token_blocking`, `create_tokens_blocking`, and `move_onto_battlefield_blocking` directly in `managym` (mirroring `create_token_attacking` for CR 508.4) rather than adding unused `Effect` variants to `managym-state`.
  - *Passed over*: Adding speculative `Effect::MakeBlock` / `Effect::BecomeBlocked` / `Effect::Move { blocking }` variants to `managym-state` before any authored card in `managym/cards/src/` uses them (which would widen `observability.rs`, `ability_description.rs`, and `catalog_tokens` with unexercised targeting shapes).
- **Keep `MATCH_STATE_HASH_VERSION = 42`** via `skip_serializing_if` on `CanonicalCombat` (`orphaned_blockers`, `already_blocked`, `already_blocking`) and `ZoneEntry.blocking`:
  - *Passed over*: Bumping `MATCH_STATE_HASH_VERSION` to 43 and regenerating all conformance receipts, Academy fixtures, and `Engine Budget` baselines when no existing game state changes behavior.

## Affected surfaces and consumers

- `managym/src/flow/event.rs` — `BlockAssignment` struct and `GameEvent::BlocksAssigned(Box<BlockAssignment>)`.
- `managym/src/flow/combat.rs` — `CombatState` (`blocking`, `already_blocked`, `already_blocking`, `is_blocking`, `already_blocking_count`, updated `remove_from_combat`).
- `managym/src/flow/combat_actions.rs` — `declare_blocker` (records `combat.blocking`), `can_block` (excludes already-blocking creatures), `defending_player_of`, `make_creature_block`, `make_attacker_blocked`.
- `managym/src/flow/proposed_event.rs` — `ZoneEntry.blocking`, `EventResult.entered_blocking`, `PendingEvent::retains_choice_state`, `commit_batch` blocking-entry aggregation and emission.
- `managym/src/flow/zones.rs` — `install_permanent`, `commit_zone_move`, `create_token_blocking`, `create_tokens_blocking`, `move_onto_battlefield_blocking`.
- `managym/src/flow/tick.rs` — `DeclareBlockers` start snapshot and completion emission via `BlockAssignment`.
- `managym/src/flow/triggers.rs` — `match_event_members` for `TriggerCondition::Blocks` and `TriggerCondition::BecomesBlocked` reading `BlockAssignment`; `event_player` continues resolving `TriggerMember::Combatant`.
- `managym/src/flow/statics.rs` — `permanent_in_combat` reads `combat.is_blocking`.
- `managym/src/flow/interchangeable.rs` — `walk_combat_state`, `walk_event`, and `walk_zone_entry` mark the new fields/references.
- `managym/src/flow/decision_group/combat.rs` — `declared_blocks` slices past `combat.already_blocking_count(attacker)` (Academy grouped blocker declaration parity with native).
- `managym/src/state/hash.rs` — `CanonicalCombat` hashes `orphaned_blockers`, `already_blocked`, and `already_blocking` when nonempty.
- `managym/src/agent/observation.rs` — `BlocksAssigned` ignored in observation event projection (matches existing trigger-only contract); `PermanentData.blocked` and `blocking` already derive from `combat.is_blocked` and `combat.attacker_to_blockers`.
- `managym/src/agent/effect_execution.rs` — add `"enters blocking"` to `FIELD_NAMES` and project `entry.blocking` beside `entry.attack_target`.
- `managym/src/scene/mod.rs` & `managym/src/scene/replacements.rs` — `blocking` node flag includes `combat.blocking` (CR 509.1g); replacement context emits `(EdgeKind::Blocks, None)` for `entry.blocking`.
- `managym/tests/rules/cr_509_blockers.rs` — directed witnesses for all CR 509.3a–d routes, edge cases, target/counterpart binding, and native/Academy/Scene consistency.

No Python public API (`scripts/public_api.py`), protocol schema (`protocol/*.schema.json`), Academy frontend (`academy/ui`), or conformance receipt format changes; existing Academy `blocked` badge and `blocking` indicator already read `PermanentData.blocked` and `PermanentData.blocking`.

## Absent and error states

- **No active combat / attacker not attacking / attacker departed (CR 400.7)**: `make_creature_block` and `make_attacker_blocked` return `false` and emit nothing; `ZoneEntry.blocking` with a departed or non-attacking object enters the battlefield normally as a non-blocking permanent and emits no `BlocksAssigned`.
- **Noncreature entering blocking (CR 506.3a) or wrong controller / departed planeswalker defender (CR 506.3d, 506.4c)**: permanent enters the battlefield normally, is not recorded in `attacker_to_blockers`/`blocking`/`blocked`, and emits no block trigger. `make_creature_block` returns `false` and emits nothing for noncreatures, departed/phased-out permanents, or wrong controller.
- **Already blocking same attacker (CR 509.3b, 509.3d)**: `make_creature_block(blocker, attacker)` returns `false` and emits nothing.
- **Already blocking another attacker (including orphaned blocker after its attacker left combat, CR 509.1g)**: `make_creature_block(blocker, other_attacker)` adds the block and emits `BlocksAssigned` with `newly_blocking: []` (suppressing CR 509.3a while still firing 509.3b, 509.3d, and 509.3c if `other_attacker` was unblocked).
- **Attacker already blocked (CR 509.1h, 509.3c)**: `make_attacker_blocked` returns `false` and emits nothing; `make_creature_block`, entering blocking, and `DeclareBlockers` omit the attacker from `became_blocked` (suppressing 509.3c) while still firing 509.3d (and 509.3a–b for non-entering routes).
- **Empty declaration / no new blocks**: `BlockAssignment::is_empty()` is true -> no `BlocksAssigned` or `BlockersDeclared` emitted.

## Operational boundary

- **Inline size ceilings**: `size_of::<GameEvent>() <= 56` (`event.rs:344`, shrinks by 16 bytes) and `size_of::<GameState>() <= 4096` (`game.rs:1379`, unchanged since `CombatState` is boxed).
- **Performance / Engine Budget**: Zero extra allocations on the hot path when no blockers are assigned before `DeclareBlockers` (empty `already_blocked` and `already_blocking`); `bench_steps` and `bench_search` keep identical digests and stay within the 10% CI budget.
- **Debug-mode invariant checks**: Must pass in debug builds (`cargo nextest run --profile ci --ignore-default-filter` with `CARGO_BUILD_JOBS=2 --test-threads 2`), where `TrackedState` revision caches and `debug_assert!` invariants run.

## Exclusions

- CR 509.3e ("blocks or becomes blocked by [exact/at least N] creatures") and CR 509.3g ("isn't blocked") trigger conditions.
- Multi-blocking declaration (CR 702.19b, e.g. "can block an additional creature") during `DeclareBlockers`.
- New authored card definitions or new `Effect` variants in `managym-state` (e.g. Flash Foliage, Curtain of Light, Aetherplasm) — future card work will plug directly into the producers built here.
- Changing Academy's `Kind::Blocked` presentation event schema to narrate blockerless blocks (Academy's board already displays the `blocked` badge via `PermanentData.blocked`).

## What goes

- `GameEvent::BlocksAssigned { assignments: Vec<(PermanentId, Vec<PermanentId>)> }` struct-variant payload is replaced in-place by `GameEvent::BlocksAssigned(Box<BlockAssignment>)`.
- The `.filter(|(_, blockers)| !blockers.is_empty())` over the full `combat.attacker_to_blockers` map in `managym/src/flow/tick.rs:541-546` is replaced by slicing newly declared blockers past `already_blocking` and constructing `BlockAssignment`.
- All existing completed-declaration tests in `managym/tests/rules/cr_509_blockers.rs`, `managym/cards/tests/cards/sth.rs` (Wall of Tears), `vow.rs` (Dorothea), `fra.rs` (Tetsuko Umezawa), `c17.rs`, `usg.rs`, `decision_group.rs`, `presentation_events.rs`, `structured_offers.rs`, and `interchangeable.rs` must survive unchanged and pass.

## Passes

### Pass 1: Shared `BlockAssignment` event, `CombatState` tracking, and all four producers

Implement the complete engine mechanism end-to-end:
- Replace `GameEvent::BlocksAssigned` payload with `Box<BlockAssignment>` in `managym/src/flow/event.rs` and update `triggers.rs`, `interchangeable.rs`, and `observation.rs`.
- Add `blocking`, `already_blocked`, and `already_blocking` to `CombatState` (`combat.rs`), update `remove_from_combat`, `is_blocking`, `permanent_in_combat` (`statics.rs`), `CanonicalCombat` (`hash.rs`), `interchangeable.rs`, `scene/mod.rs`, and `decision_group/combat.rs`.
- Update `DeclareBlockers` start/completion in `tick.rs` and `declare_blocker`/`can_block` in `combat_actions.rs`.
- Implement `make_creature_block`, `make_attacker_blocked`, and `defending_player_of` in `combat_actions.rs`.
- Implement `ZoneEntry.blocking` + `EventResult.entered_blocking` + `commit_batch` aggregation in `proposed_event.rs`, `install_permanent` + `create_token_blocking` / `create_tokens_blocking` / `move_onto_battlefield_blocking` in `zones.rs`, and projection hooks in `effect_execution.rs` and `scene/replacements.rs`.
- Verify `cargo check -p managym --features python` and existing `cr_509_blockers`, `decision_group`, `interchangeable`, `state_edit`, `presentation_events`, and card tests (`sth`, `vow`, `fra`, `c17`, `usg`) pass unchanged.

### Pass 2: Directed CR 509.3a–d witnesses, Academy/Scene parity, and full validation

Add comprehensive directed tests in `managym/tests/rules/cr_509_blockers.rs` covering:
1. **Effect makes creature block (CR 509.3a–d)**: unblocked attacker fires all 4 trigger forms with exact bindings; repeating on the same pair is a no-op; a creature already blocking another attacker (including an orphaned blocker whose attacker left combat, CR 509.1g) suppresses 509.3a while firing 509.3b/c/d; noncreature or wrong-controller call is a no-op.
2. **Creature put onto the battlefield blocking (CR 509.3a–d, 506.3a, 506.3d)**: token (`create_token_blocking`), simultaneous multiple tokens (`create_tokens_blocking`), and card (`move_onto_battlefield_blocking`) suppress 509.3a–b while firing 509.3c once and 509.3d per entering blocker; noncreature (CR 506.3a) and wrong-controller / non-attacking target (CR 506.3d) enter non-blocking with zero triggers.
3. **Attacker blocked without a blocker (CR 509.3c–d)**: fires 509.3c once, suppresses 509.3a/b/d; prevents unblocked combat damage (unless trample); sets `blocked == true` with no `blocking` creature across native `Observation`, `Scene`, and `experience`.
4. **Attacker already blocked (CR 509.1h, 509.3c–d)**: across every route (effect-makes-block, enters-blocking, blocked-without-a-blocker, and `DeclareBlockers` declaration after a pre-declaration effect — including after an earlier blocker left combat), generic `BecomesBlocked { by: None }` does not re-trigger while `BecomesBlocked { by: Some(_) }` triggers for each newly added blocker.
5. **Target and counterpart binding**: triggers with `ObjectSelector::Triggering` (Wall of Tears return-attacker, attacker destroying/debuffing its new blocker), `PlayerSelector::TriggeringPlayer` (Tetsuko Umezawa pinging blocker's controller on effect-made block and not on entering-blocking), and combined `TargetSpec` + `ObjectSelector::Triggering` open `Decision::ChooseTarget`, resolve on both the chosen target and bound counterpart, and keep `EventData` / stack context accurate.
6. **Completed declaration & native/Academy consistency**: pre-declaration blocker excluded from `eligible_blockers`, omitted from `decision_group::combat::declared_blocks`, `BlockersDeclared`, and `record_public_blockers`; newly declared second blocker still emitted normally through both native and grouped Academy command execution; deterministic hash distinguishes orphaned blocking and pre-declaration block state while existing conformance/replay hashes remain unchanged.

Run full validation in debug mode (`CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 ...`), `cargo fmt --manifest-path managym/Cargo.toml --all --check`, `cargo check -p managym --features python`, rebuild the extension if Python tests are exercised, and verify `uv run python scripts/public_api.py check` plus semantic conformance tests.

## Acceptance check & Demo

Headless command:
```sh
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 --test rules cr_509_
```
Expected result: all existing CR 509 tests and all new directed witnesses (effect-made block, entering blocking, blocked without a blocker, already-blocked attacker, already-blocking/orphaned blocker, CR 506.3a/d rejections, target + counterpart binding, and native/Academy grouped-declaration consistency) pass in debug mode with zero failures, alongside `cargo nextest run ... --test semantic_conformance_tests` and `decision_group` passing with unchanged digests.

## Done when

- Every CR 509.3a–d trigger condition fires with the exact rule-specified multiplicity and counterpart/player/target binding across completed blocker declarations, effect-made blocks, creatures entering blocking (tokens and cards, single and batched), and attackers made blocked without a blocker.
- Already-blocked attackers never re-fire generic `BecomesBlocked`, already-blocking creatures (including orphaned blockers under CR 509.1g) never re-fire generic `Blocks`, creatures entering blocking never fire `Blocks` or `Blocks a creature`, and blockerless blocks never fire `BecomesBlocked by a creature`.
- Pre-declaration effect blocks and completed `DeclareBlockers` declarations agree across native `Observation`, `Scene`, `public_facts`, and Academy's `experience` / `decision_group` APIs, while preserving deterministic replay identities and existing conformance digests.
