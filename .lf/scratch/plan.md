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

**CR 509.1g lives in one field.** `attacker_to_blockers` records assignments, including retained rows after normal departures. `CombatState::remove_from_combat` records surviving blockers whose last attacker row it deletes in `orphaned_blockers`. A blocker leaving combat clears its entry. `CombatState::is_blocking(id)` reads the map and orphan list for live creatures. `PermanentData.blocking` links to a surviving attacker when there is one. `CanonicalCombat` omits an empty orphan list from version 42 and includes it when populated.

### Producers

1. **Completed declaration (`tick.rs` DeclareBlockers TBA):** the map is empty when the declaration starts, so completion still reads the whole map and only changes the payload: every declared attacker is in `became_blocked`, every pair in `blocked_by`, every distinct declared blocker in `newly_blocking`, `entered_blocking: false`. `on_step_start`, `can_block`, `eligible_blockers`, `declared_blocks`, `BlockersDeclared` and `record_public_blockers` are untouched.
2. **`Game::make_creature_block(blocker, attacker) -> bool`** (`combat_actions.rs`): requires a completed declaration, a live attacker, a battlefield creature controlled by its defender, and a new pair. It records the pair, the attacker's transition to blocked, and the blocker's transition to blocking.
3. **Entering blocking:** `ZoneEntry.blocked_attacker: Option<ObjectId>` names an exact attacker (CR 400.7). After the batch installs entrants and refreshes control, it checks the entrants' types and controllers (CR 506.3a, 506.3e–f) and the attacker's current combat status. One `BlockAssignment` captures the simultaneous blocks (`entered_blocking: true`, `newly_blocking: []`). `Game::create_token_blocking` mirrors `create_token_attacking`. The batch and card-move tests use `ZoneEntry` directly.
4. **`Game::make_attacker_blocked(attacker) -> bool`:** requires the declaration to be complete, the attacker attacking and not already blocked. It adds the attacker to `blocked` and emits `became_blocked: [attacker]` only.

**Settling.** Effect verbs match event predicates and bind counterparts on the event board. Stack placement and targeting occur at pre-priority stabilization. The simultaneous batch uses its ordinary event boundary.

## Shared mechanisms

- **One block event, all routes.** `BlocksAssigned` is the only event block triggers hear. Declaration, both verbs and entering-blocking construct the same payload. Precedent: Forge `forge-game/.../ability/effects/BlockEffect.java` skips an existing pair, fires AttackerBlockedByCreature and Blocks per new pair, and fires AttackerBlocked only when `!wasBlocked`. It does not check whether the blocker was already blocking, so Forge re-fires 509.3a. `newly_blocking` is stricter and matches the rule text. `BecomesBlockedEffect.java` fires AttackerBlocked with an empty blocker list, guarded by "got blocked this combat". XMage (`BecomeBlockedTargetEffect` fetch returned nothing) and Phase were not read. Record no further precedent unless implement reads them.
- **CR 509.1g = map ∪ `orphaned_blockers`**, read only through `CombatState::is_blocking`.

## Absent and error states

- No combat, declaration not yet complete, attacker departed or not attacking (CR 400.7): verbs return `false`, entries enter non-blocking, and nothing is emitted.
- A creature assigned as a blocker must have the attacker's live defender as its controller. A noncreature entry, wrong controller, or departed planeswalker permits entry without a block (CR 506.3a, 506.3e).
- Pair already formed: `make_creature_block` returns `false`.
- Blocker already blocking another attacker, orphan included: the block is added with `newly_blocking: []`. 509.3b/d fire, and 509.3c fires if the attacker was unblocked.
- Attacker already blocked: `make_attacker_blocked` returns `false`. The other routes omit the attacker from `became_blocked` and still fire 509.3d (plus 509.3a–b except when entering blocking).

## Exclusions

CR 509.3e/509.3g triggers. Multi-blocking declaration (702.19b). Pre-declaration blocks (above). Authored cards and new `Effect` variants. Academy narration of blockerless blocks (`Kind::Blocked`). No Python public API, protocol schema, Academy UI or receipt changes.

## Passes

### Pass 1: implemented in `98dfbfa870`

One payload covers declaration, effect-made pairs, simultaneous card/token
entry and blockerless blocks. Directed witnesses cover the four trigger forms,
binding and targeting, deferred entry, orphaned blockers, damage, and the
native board projections. Academy's `decision_surface_view` reads the same
native fields. See the review checkpoint for the remaining damage and
state-hash decisions.

### Review checkpoint

The many-to-many block relationship reaches damage assignment. A directed probe
used the two attackers and Gray Ogre from `effect_block_fixture`, disabled the
observer's abilities, declined the normal block, and called `make_creature_block`
for both attackers before combat damage. Summing the Ogre's combat `DamageDealt`
events gives **4**, against the CR 510.1d budget of **2**. The trigger occurrences
are correct. `visit_combat_damage` visits each attacker row independently and
assigns the blocker its entire power in each row. The current damage prompt also
assumes the active player chooses. Before exposing this route through a card,
realign the plan around one outgoing damage budget per combatant and a defending
player decision for the blocker's split. Keep the trigger witnesses for both
pairs. [Comprehensive Rules 510.1d](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.pdf)

Ordinary battlefield departures retain their combat rows. Actual detachment
via phasing, control change, or a state edit drops a row and needs the orphan
field. Effect verbs check that the attacker is still live even when the row
survives. Observation selects a surviving attacker if the blocker has both a
retained dead-attacker row and a live assignment. The phased-out-attacker
fixture isolates the added canonical hash field. Replay states with that field
need a compatibility decision. The frozen `ur-vs-gw-5eed` trace passed on the
final implementation run.

### Pass 2: release check after realignment

Run `concept-review` against the targets, then Engine Budget digests (`bench_steps`, `bench_search` identical) and `uv run python scripts/public_api.py check`.

## Verification

Pass base `723589102b32f3b0aa0accb0e4a061dbaf30169e` contained the plan, docs
and sync. It supplied no implementation test result.

From `managym/`, nextest filtered `rules_tests`, `semantic_conformance_tests`,
and the engine library to `cr_509_blockers`,
`simultaneous_token_and_card_entries_block`, `scene_shows_blockerless_attacker`,
and `frozen_ur_vs_gw_5eed`. All 17 tests passed in 1.070 s after a 4m 58s
debug build. `cargo fmt --manifest-path managym/Cargo.toml --all --check`
and `git diff --check` passed. From `managym/`,
`CARGO_BUILD_JOBS=2 uv run --no-sync --project .. cargo check --locked -p managym --features python`
passed in 1m 27s.

`uv run --no-sync python scripts/verify_plan.py run --base 723589102b32f3b0aa0accb0e4a061dbaf30169e`
stopped at its environment check for `maturin` and `pytest`. The public API
script requires `pydantic`. The full verifier, remaining card and corpus
checks, and Engine Budget are deferred.

## Review targets

From concept review 1 (plan only). The next review checks:
- `CombatState` gains exactly one field, `orphaned_blockers`. There is no `already_blocked` / `already_blocking`, `can_block` / `eligible_blockers` / `declared_blocks` / `on_step_start` are unchanged, and `CanonicalCombat` has one new skip-if-empty field.
- Every "is this a blocking creature" read goes through `CombatState::is_blocking`. `declare_blocker` writes no extra state.
- Each effect route is a no-op before the blocker declaration completes, pinned by a test.
- The entry field is `ZoneEntry.blocked_attacker`. `BlockAssignment.newly_blocking` is empty whenever `entered_blocking`, with a doc comment and a debug assert. The `BlocksAssigned` doc comment describes every route.
- Of the speculative helpers, only `create_token_blocking` is public on `Game`, unless a test needs another.
- The directed tests and frozen trace pass. Review replay compatibility for
  states where explicit removal populates `orphaned_blockers`.

## Deferred findings

- Effect-made blocks write no public fact and no `BlockersDeclared`. The board still shows them through `PermanentData.blocked` / `blocking`. Drop: nothing disappears from a seat's view.
- Pre-declaration block tracking. File a Task only when a card needs it (see Scope).

## Docs

- `docs/engine.md` (`### Block triggers and effect-added blockers` and updated `TriggerCondition::Blocks` / `BecomesBlocked` listing under `## Cards as programs`)
- `managym/README.md` (`### Combat declaration and damage rules`)

## Done when

- Every CR 509.3a–d condition fires with the rule's multiplicity and counterpart/player/target binding across completed declarations, effect-made blocks, creatures entering blocking (token and card, single and batched) and blockerless blocks made once blockers are declared.
- Already-blocked attackers never re-fire generic becomes-blocked. Blocking creatures, orphans included, never re-fire generic blocks. Entering blocking never fires blocks/blocks-a-creature, and blockerless blocks never fire by-a-creature.
- Observation, Scene and `experience` agree on effect-added blocks, and existing replay identities and conformance digests are unchanged.
