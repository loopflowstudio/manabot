# MTG-652: Emit block triggers when effects add blockers (CR 509.3a–d)

## User-visible outcome

Block triggers (`"Whenever [subject] blocks"`, `"Whenever [subject] blocks a creature"`, `"Whenever [subject] becomes blocked"`, and `"Whenever [subject] becomes blocked by a creature"`) fire accurately not only when blockers are declared in `DeclareBlockers`, but also when, once blockers have been declared, an effect makes an existing creature block an attacker, puts one or more creatures onto the battlefield blocking an attacker, or makes an attacking creature become blocked without a blocker (CR 509.3a–d).

Each route follows the Comprehensive Rules distinctions:
- **Generic becomes-blocked (CR 509.3c)** triggers once when an unblocked attacker becomes blocked by any route (declaration, effect-made block, creature entering blocking, or blocked-without-a-blocker), and does **not** re-trigger if the attacker is already blocked (CR 509.1h).
- **Becomes-blocked-by-a-creature (CR 509.3d)** triggers once per newly blocking creature matching the predicate (by declaration, effect-made block, or creature entering blocking — even when the attacker was already blocked), and does **not** trigger when an attacker becomes blocked without a blocker or when a creature was already blocking that attacker.
- **Generic blocks (CR 509.3a)** triggers once per creature that newly becomes a blocking creature by declaration or effect (not if it was already a blocking creature under CR 509.1g, even if its previous attacker left combat), and does **not** trigger when a creature is put onto the battlefield blocking.
- **Blocks-a-creature (CR 509.3b)** triggers once per newly blocked matching attacker by declaration or effect (not if already blocking that attacker), and does **not** trigger when a creature is put onto the battlefield blocking.
- **Counterpart and target binding** preserve the bound creature (`ObjectSelector::Triggering`) and its controller (`PlayerSelector::TriggeringPlayer`) alongside any chosen trigger targets (`TargetSpec`), and native `Observation`, `Scene`, and Academy `experience` show effect-added blocks through the existing `PermanentData.blocked` / `blocking` fields.

**Scope (review choice 1a, made headless, mark for ship-review):** the three effect routes act only after the blocker declaration has completed (declare blockers step after its turn-based action, or a later combat step). Before that they return `false` / enter non-blocking and emit nothing. CR 509.1h creates "blocked"/"unblocked" at the declaration, and no catalog card adds a block earlier. *Passed over:* the kickoff's pre-declaration tracking (`already_blocked`, `already_blocking`, a `can_block` exclusion, a `declared_blocks` slice, three hash fields). It would change every Academy and training game's blocker offer for a rules reading the CR does not state. If a card ever needs it, add those fields with the card. The question is in `questions.md`.

**Reach (review choice 2a, headless):** engine verbs plus directed tests, no authored card and no new `Effect` variant, matching `create_token_attacking` (CR 508.4). *Passed over:* authoring one card per route here.

## Source of truth

One trigger event payload, `BlockAssignment`, carried by `GameEvent::BlocksAssigned(Box<BlockAssignment>)` in `managym/src/flow/event.rs`, matched only in `managym/src/flow/triggers.rs` (permanent and delayed triggers):

```rust
pub struct BlockAssignment {
    /// Attackers that went from unblocked to blocked (CR 509.3c).
    pub became_blocked: Vec<PermanentId>,
    /// `(attacker, blocker)` pairs newly formed (CR 509.3b, 509.3d).
    pub blocked_by: Vec<(PermanentId, PermanentId)>,
    /// Creatures that newly became blocking creatures by declaration or effect (CR 509.3a).
    /// Always empty when `entered_blocking` (debug-asserted where built).
    pub newly_blocking: Vec<PermanentId>,
    /// `blocked_by` came from creatures put onto the battlefield blocking:
    /// suppresses CR 509.3a–b.
    pub entered_blocking: bool,
}
```

The `BlocksAssigned` doc comment drops "nonempty list of blockers from one completed declaration". Boxing shrinks the variant (`size_of::<GameEvent>() <= 56`, `event.rs:344`). Emission is suppressed only when `became_blocked`, `blocked_by` and `newly_blocking` are all empty, so a blockerless block is never dropped.

**CR 509.1g lives in one field.** `attacker_to_blockers` already says who blocks. The only fact it loses is a blocker whose attacker left combat, so `CombatState` gains `orphaned_blockers: Vec<PermanentId>` (skip-if-empty), written only by `remove_from_combat` when it deletes an attacker's row, and cleared of a blocker that itself leaves. It sits beside `attacker_removed`. `CombatState::is_blocking(id)` = in the map or orphaned, and every reader goes through it: `permanent_in_combat` (`statics.rs`), Scene's `blocking` flag, and the 509.3a check in the verb. `declare_blocker` gains no write. Native `PermanentData.blocking` stays the attacker id and is `None` for an orphan. `CanonicalCombat` hashes `orphaned_blockers` skip-if-empty, so `MATCH_STATE_HASH_VERSION` stays 42 and ordinary games' digests are unchanged.

### Producers

1. **Completed declaration (`tick.rs` DeclareBlockers TBA):** the map is empty when the declaration starts, so completion still reads the whole map and only changes the payload: every declared attacker is in `became_blocked`, every pair in `blocked_by`, every distinct declared blocker in `newly_blocking`, `entered_blocking: false`. `on_step_start`, `can_block`, `eligible_blockers`, `declared_blocks`, `BlockersDeclared` and `record_public_blockers` are untouched.
2. **`Game::make_creature_block(blocker, attacker) -> bool`** (`combat_actions.rs`): requires the declaration to be complete, `attacker` attacking, `blocker` a battlefield creature (tapped or not) controlled by `defending_player_of(attacker)` (CR 506.3d), and the pair not already formed. It emits `became_blocked` iff `!was_blocked`, the pair, and `newly_blocking` iff `!is_blocking(blocker)` before the write.
3. **Entering blocking:** `ZoneEntry.blocked_attacker: Option<ObjectId>` beside `attack_target` (exact object, CR 400.7; kept only for battlefield entries). `install_permanent` checks CR 506.3a (creature) and 506.3d, then writes the map and `blocked`. `commit_batch` aggregates one `BlockAssignment` per simultaneous batch (`entered_blocking: true`, `newly_blocking: []`). One helper, `Game::create_token_blocking`, mirrors `create_token_attacking`. The batch and card-move cases are tested through existing `ZoneEntry`-taking paths; add `create_tokens_blocking` / `move_onto_battlefield_blocking` only if a test cannot reach `ZoneEntry` otherwise.
4. **`Game::make_attacker_blocked(attacker) -> bool`:** requires the declaration to be complete, the attacker attacking and not already blocked. It adds the attacker to `blocked` and emits `became_blocked: [attacker]` only.

**Settling (open, decide in implement):** the declaration emits and lets the step settle. The verbs should do the same, emit-only, if the tests can settle after the call. Settling inside a verb could put triggers on the stack in the middle of a future card's effect. Keep `process_game_events` + `settle_event_boundary` inside the verbs only if a test shows emit-only loses CR 509.3f/603.2 characteristics.

## Shared mechanisms

- **One block event, all routes.** `BlocksAssigned` is the only event block triggers hear. Declaration, both verbs and entering-blocking construct the same payload. Precedent: Forge `forge-game/.../ability/effects/BlockEffect.java` skips an existing pair, fires AttackerBlockedByCreature and Blocks per new pair, and fires AttackerBlocked only when `!wasBlocked`. It does not check whether the blocker was already blocking, so Forge re-fires 509.3a. `newly_blocking` is stricter and matches the rule text. `BecomesBlockedEffect.java` fires AttackerBlocked with an empty blocker list, guarded by "got blocked this combat". XMage (`BecomeBlockedTargetEffect` fetch returned nothing) and Phase were not read. Record no further precedent unless implement reads them.
- **CR 509.1g = map ∪ `orphaned_blockers`**, read only through `CombatState::is_blocking`.

## Absent and error states

- No combat, declaration not yet complete, attacker departed or not attacking (CR 400.7): verbs return `false`, entries enter non-blocking, and nothing is emitted.
- Noncreature entering blocking (506.3a), wrong controller or departed planeswalker defender (506.3d, 506.4c): the permanent enters non-blocking with no trigger, and `make_creature_block` returns `false`.
- Pair already formed: `make_creature_block` returns `false`.
- Blocker already blocking another attacker, orphan included: the block is added with `newly_blocking: []`. 509.3b/d fire, and 509.3c fires if the attacker was unblocked.
- Attacker already blocked: `make_attacker_blocked` returns `false`. The other routes omit the attacker from `became_blocked` and still fire 509.3d (plus 509.3a–b except when entering blocking).

## Exclusions

CR 509.3e/509.3g triggers. Multi-blocking declaration (702.19b). Pre-declaration blocks (above). Authored cards and new `Effect` variants. Academy narration of blockerless blocks (`Kind::Blocked`). No Python public API, protocol schema, Academy UI or receipt changes.

## Passes

### Pass 1: payload, orphan field, four producers, directed witnesses (next)

Deliver in one pass:
- `BlockAssignment` + boxed variant, with `triggers.rs`, `interchangeable.rs` (`walk_event`, `walk_combat_state`, `walk_zone_entry`) and `observation.rs` updated.
- `orphaned_blockers` + `is_blocking`, with `remove_from_combat`, `statics.rs`, `scene/mod.rs` and `hash.rs` updated.
- Declaration payload in `tick.rs`, both verbs plus `defending_player_of`, `ZoneEntry.blocked_attacker` / `EventResult` arrival / `commit_batch`, `create_token_blocking`, and projections in `effect_execution.rs` (`"enters blocking"`) and `scene/replacements.rs`.
- Directed tests in `managym/tests/rules/cr_509_blockers.rs`, one per route, each naming its scenario:
  1. Effect-made block on an unblocked attacker fires all four forms with exact bindings. Repeating the pair is a no-op. An already-blocking or orphaned blocker suppresses 509.3a only. Noncreature or wrong-controller calls are no-ops.
  2. Entering blocking: a single token, a simultaneous batch and a card move fire 509.3c once and 509.3d per blocker, never 509.3a–b. CR 506.3a/d rejections enter non-blocking.
  3. Blockerless: 509.3c fires once and 509.3a/b/d do not. Unblocked damage is prevented (not with trample). `blocked` with no blocker shows in Observation, Scene and `experience`.
  4. Already-blocked attacker, on every route: generic becomes-blocked does not re-fire, and by-a-creature fires per new blocker.
  5. Binding: `ObjectSelector::Triggering`, `PlayerSelector::TriggeringPlayer` and `TargetSpec` + Triggering resolve on the bound counterpart and the chosen target.
  6. Before the declaration completes, each route does nothing (one test).
  7. Damage: a blocker added by an effect or by entering is assigned damage and deals damage (first-strike snapshot and assignment order traced).
  8. Hash: an orphaned blocker changes the digest, and existing conformance digests stay unchanged.
- Existing declaration tests (`cr_509_blockers`, `sth`, `vow`, `fra`, `c17`, `usg`, `decision_group`, `presentation_events`, `structured_offers`, `interchangeable`, `state_edit`) pass unchanged.

Checks, in the foreground: `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 --test rules cr_509_`, then `semantic_conformance_tests` and the card tests above; `cargo fmt --all --check`; `cargo check -p managym --features python`.

### Pass 2: release check

Run `concept-review` against the targets, then Engine Budget digests (`bench_steps`, `bench_search` identical) and `uv run python scripts/public_api.py check`.

## Review targets

From concept review 1 (plan only). The next review checks:
- `CombatState` gains exactly one field, `orphaned_blockers`. There is no `already_blocked` / `already_blocking`, `can_block` / `eligible_blockers` / `declared_blocks` / `on_step_start` are unchanged, and `CanonicalCombat` has one new skip-if-empty field.
- Every "is this a blocking creature" read goes through `CombatState::is_blocking`. `declare_blocker` writes no extra state.
- Each effect route is a no-op before the blocker declaration completes, pinned by a test.
- The entry field is `ZoneEntry.blocked_attacker`. `BlockAssignment.newly_blocking` is empty whenever `entered_blocking`, with a doc comment and a debug assert. The `BlocksAssigned` doc comment describes every route.
- Of the speculative helpers, only `create_token_blocking` is public on `Game`, unless a test needs another.
- Directed tests 1–8 above pass, and the existing declaration tests and digests are unchanged.

## Deferred findings

- Effect-made blocks write no public fact and no `BlockersDeclared`. The board still shows them through `PermanentData.blocked` / `blocking`. Drop: nothing disappears from a seat's view.
- Pre-declaration block tracking. File a Task only when a card needs it (see Scope).

## Docs

- `docs/engine.md` (`### Block triggers and effect-added blockers` and updated `TriggerCondition::Blocks` / `BecomesBlocked` listing under `## Cards as programs`)
- `managym/README.md` (`### Combat declaration and damage rules`)

**Design details surfaced while writing docs (settle in implement):**
- **`Game::create_token_blocking` attacker parameter type:** documented as `create_token_blocking(&mut self, key: &str, controller: PlayerId, attacker: PermanentId) -> Option<PermanentId>` to match `make_creature_block`, `make_attacker_blocked`, and `CombatState::attackers()`, converting the live attacker permanent to its `ObjectId` for `ZoneEntry.blocked_attacker` internally. Alternative: take `attacker: ObjectId` directly.
- **`ZoneEntry` visibility for batched/card-move tests:** `ZoneEntry` is `pub(crate)` in `managym-engine`, so integration tests in `managym/tests/rules/cr_509_blockers.rs` cannot construct `ZoneEntry` directly. Either place the batched-token and card-move entering-blocking witnesses in `managym-engine` unit tests or add `pub` helpers (`create_tokens_blocking` / `move_onto_battlefield_blocking`) on `Game` and document them if made public.

## Done when

- Every CR 509.3a–d condition fires with the rule's multiplicity and counterpart/player/target binding across completed declarations, effect-made blocks, creatures entering blocking (token and card, single and batched) and blockerless blocks made once blockers are declared.
- Already-blocked attackers never re-fire generic becomes-blocked. Blocking creatures, orphans included, never re-fire generic blocks. Entering blocking never fires blocks/blocks-a-creature, and blockerless blocks never fire by-a-creature.
- Observation, Scene and `experience` agree on effect-added blocks, and existing replay identities and conformance digests are unchanged.
