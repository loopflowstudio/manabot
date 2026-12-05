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

**CR 509.1g lives in `CombatState`.** `attacker_to_blockers` records assignments, including retained rows after normal departures. `CombatState::remove_from_combat` records blockers whose last attacker row it deletes in `orphaned_blockers`. It clears a blocker from both stores when explicitly removing it from combat. `CombatState::is_blocking(id)` reads both stores for live creatures. `PermanentData.blocking` links to a surviving attacker when there is one. `CanonicalCombat` omits an empty orphan list from version 42 and includes it when populated.

### Producers

1. **Completed declaration (`tick.rs` DeclareBlockers TBA):** the map is empty when the declaration starts, so completion still reads the whole map and only changes the payload: every declared attacker is in `became_blocked`, every pair in `blocked_by`, every distinct declared blocker in `newly_blocking`, `entered_blocking: false`. `on_step_start`, `can_block`, `eligible_blockers`, `declared_blocks`, `BlockersDeclared` and `record_public_blockers` are untouched.
2. **`Game::make_creature_block(blocker, attacker) -> bool`** (`combat_actions.rs`): requires a completed declaration, a live attacker, and a battlefield creature controlled by its defender with no assignment to an attacker still in combat. It records the pair, the attacker's transition to blocked, and the blocker's transition to blocking.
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
- Blocker already blocking a different attacker that is still in combat: `make_creature_block` returns `false` (review 2 choice 1a, headless, mark for ship-review). The engine's model is one attacker per blocker: the declaration, CR 510.1d damage and `PermanentData.blocking: Option<id>` all assume it. *Passed over:* 1b, fixing damage with a per-combatant budget and a defending-player split decision plus a wider Observation field (a new decision shape with no card behind it); 1c, keeping the silent illegal damage for the first card. Multi-block (702.19b or by effect) is one later outcome carrying all three.
- Blocker whose attacker died (retained row) or left combat (orphan): the block is added with `newly_blocking: []`. 509.3b/d fire, and 509.3c fires if the attacker was unblocked. Printed effect blocks (False Orders, Balduvian Warlord) remove the creature from combat first, so they reach the ordinary newly-blocking path.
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

### Pass 2: implemented in `32db495a82`

Concept review 2 fixes: `make_creature_block` refuses a blocker already blocking a different live attacker (CR 510.1d damage assumes one), decision memory reads `is_blocking`, and only `CombatState::remove_from_combat` writes `orphaned_blockers`.

### Pass 3: verified in `5f511bcf5f`

Release verification passed on `0085664a28fd0b41dac6fcc0b685601eb9f2ce7c`. Keep `MATCH_STATE_HASH_VERSION = 42` for ship-review (review 2 choice 2a). Empty orphan lists keep their canonical bytes. The directed orphan test confirms that populated lists affect the state hash.

### Pass 4: implemented in `04f0822768`

`make_creature_block` and `Observation` share `Game::attacker_blocked_by`; the lookup uses `still_in_combat` to skip retained rows for departed attackers. This closes the remaining finding from review 3 (`b22245cdc0`).

## Verification

Pass 4 started at `e4a70ca6ea41a895f674dab77478353c6054020a`.

- Nextest passed all 33 focused checks in 17.077 s (246.74 s with the build),
  including the CR 509 blocker tests, simultaneous entries, Scene, decision
  memory, public fact blocker bindings, and the inventory plus all 14 frozen
  traces. Frozen checkpoint hashes and trace digests matched at hash version 42.
- `uv run --no-sync python scripts/verify_plan.py run --base e4a70ca6ea41a895f674dab77478353c6054020a`
  passed 2,832 Rust tests and 275 Python tests in 1,025.573 s. That includes
  `blocking_one_attacker_differs_from_blocking_another`, which checks the
  encoded Observation's blocker link. The receipt is `.cache/verify-plan.json`.
- With the verifier-built extension, `uv run --no-sync python -m pytest -o addopts= -q tests/academy/test_play_modes.py::test_projection_states_combat_assignments_only_while_they_hold`
  passed in 7.45 s. `cargo fmt --manifest-path managym/Cargo.toml --all --check`
  and `git diff --check origin/main...HEAD` passed. Engine Budget digest and
  timing checks remain with PR CI for this revision.

Pass 3 started at `0085664a28fd0b41dac6fcc0b685601eb9f2ce7c`.
The candidate reproduced the committed `bench_search` digest for each of
seeds 1–3 and the `bench_steps` digest for 512 games and 115,897 decisions.
Paired timing remains a PR CI check.
[Engine Budget recording](https://github.com/loopflowstudio/manabot/actions/runs/47490472284)

- Locked Python 3.13 sync supplied Maturin, pytest, and Pydantic. With the
  verifier-built extension, `uv run --no-sync python scripts/public_api.py check`
  matched `tests/public_api.json` in 3.69 s.
- `uv run --no-sync python scripts/verify_plan.py run --base 439d62472b4596f9e91f4026c5054bf27be279dd`
  passed 2,848 selected Rust tests and 275 Python tests in 1,839.281 s.
  The receipt is `.cache/verify-plan-mtg-652-pass-3.json`.
- The `test(frozen_)` filter on `semantic_conformance_tests` passed the inventory
  check and all 14 frozen replay traces in 17.04 s, preserving the checkpoint
  hashes and trace digests. `git diff --check origin/main...HEAD` also passed.

Pass 2 started at `439d62472b4596f9e91f4026c5054bf27be279dd`.
From `managym/`, the pass-1 nextest filter plus
`decision_memory_records_blocking_after_the_attacker_leaves_combat` passed all
18 tests in 1.162 s, including `frozen_ur_vs_gw_5eed`. The debug build took
3m 18s and the command took 3m 21.73s. `cargo fmt --manifest-path managym/Cargo.toml --all --check`
and `git diff --check` passed. The scoped verifier stopped in 0.274 s at
its `maturin` and `pytest` preflight. Pass 3 completed the verifier and release checks.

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
script required `pydantic`. Pass 3 completed those checks.

## Review targets

Review 3 met every review-2 target. The next review checks:
- One `Game::attacker_blocked_by` answers "the live attacker this blocker blocks"; `make_creature_block`'s precondition and `Observation`'s `PermanentData.blocking` both call it, and no other site rescans `attacker_to_blockers` for that question (rows keyed by attacker for damage, Scene edges, `declared_blocks` and menace remain direct).
- Retained-row and orphan tests still pass unchanged; frozen traces and Engine Budget digests are identical (hash version stays 42).

Open for ship-review (headless choices, all recommended "keep"): one live attacker per blocker (review question 1), `MATCH_STATE_HASH_VERSION = 42` (question 2), no pre-declaration blocks (question 3).

## Deferred findings

- Effect-made blocks write no public fact and no `BlockersDeclared`. The board still shows them through `PermanentData.blocked` / `blocking`. Drop: nothing disappears from a seat's view.
- Pre-declaration block tracking. File a Task only when a card needs it (see Scope).
- Multi-block (a creature blocking several attackers): CR 510.1d split decision, wider `PermanentData.blocking`, declaration support. File Task when a card needs it.
- `first_strikers` reads the map directly and skips a first-strike orphan; only whether a first-strike damage step occurs differs. Drop.
- `BlockAssignment` allows `entered_blocking` with non-empty `newly_blocking`; debug assert guards it, a two-variant payload costs the flat matcher. Drop.
- Shared-mechanism precedent is Forge only; XMage and Phase unread. Drop (review 3 finding 2): no card on these routes, and managym's stricter 509.3a and one-attacker readings follow the rule text.
- `make_creature_block(blocker, attacker)` argument order is the reverse of `add_blocker` and the `(attacker, blocker)` pairs; a swapped call returns `false`. Drop (review 3 note).
- The verbs call `process_game_events` themselves; whether that is the right capture point inside a multi-step card effect waits for that card. Drop (review 3 note).

## Docs

- `docs/engine.md` (`### Block triggers and effect-added blockers` and updated `TriggerCondition::Blocks` / `BecomesBlocked` listing under `## Cards as programs`)
- `managym/README.md` (`### Combat declaration and damage rules`)

## Done when

- Every CR 509.3a–d condition fires with the rule's multiplicity and counterpart/player/target binding across completed declarations, effect-made blocks, creatures entering blocking (token and card, single and batched) and blockerless blocks made once blockers are declared.
- Already-blocked attackers never re-fire generic becomes-blocked. Blocking creatures, orphans included, never re-fire generic blocks. Entering blocking never fires blocks/blocks-a-creature, and blockerless blocks never fire by-a-creature.
- Observation, Scene and `experience` agree on effect-added blocks, and existing replay identities and conformance digests are unchanged.
