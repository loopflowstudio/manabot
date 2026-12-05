# MTG-228 — Track a land's new incarnation when earthbend returns it to the battlefield (CR 400.7e, 603.6, 603.7c)

## Outcome & demo

Earthbend's delayed return trigger tracks only the exact destination appearance a departing land becomes in the graveyard or exile (CR 400.7e, 603.6, 603.7c) and returns it as a fresh battlefield incarnation. The last ignored rules audit in `managym/tests/rules/` (`audit_earthbend_return_does_not_follow_a_second_zone_change`) is replaced by active, real-card CR 400.7e / 603.6 / 603.7c regressions in `managym/tests/rules/cr_400_identity.rs`.

**Probe finding on `main` (`8bfe753c6d`).** Running the ignored audit test today (`cargo test --locked -p managym --test rules_tests audit_earthbend_return_does_not_follow_a_second_zone_change -- --ignored`) already passes (`1 passed; 0 failed`). After MTG-177 filed MTG-228 (Oct 2026), MTG-341 (`f6f99d91b7`) introduced per-zone `ObjectId` generations and `ZoneManager::successor(old)` (`generation + 1`), and `45ddf3bca7` routed `Game::source_objects` through `Game::departure_arrivals(departed)`. No engine or state code change is needed to satisfy CR 400.7e, 603.6, and 603.7c for earthbend.

**Concept-review finding (plan stage, read from code, not yet run).** Tracking is right; the *firing* test beside it is not. `handle_leaves_battlefield` fires a `Leaves` watcher whenever `to_zone == Graveyard`, but "dies" means a *creature* going to the graveyard (CR 700.4). An earthbent land that stopped being a creature (**Imprisoned in the Moon**, `managym/cards/src/emn.rs`, cast after the earthbend) and is then destroyed or sacrificed did not die, so the land must stay in the graveyard; exile still returns it. The same condition serves `DelayedEvent::Dies` ("when that creature dies this turn"). `ObjectLki::was_creature()` already holds the fact. Pass 2 probes this and fixes it here.

**Demo (headless acceptance check).** From `managym/`:

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --locked --profile ci --ignore-default-filter \
  -p managym --test rules_tests --test-threads 2 \
  -E 'test(cr_400_7e_earthbend) | test(cr_603_7c_earthbend)'
```

All active earthbend incarnation regressions pass in debug with zero ignored tests remaining in `managym/tests/rules/`.

## Source of truth & affected surfaces

- **Canonical identity & one-step tracking:**
  - `managym/state/src/zone.rs` — `ZoneManager::slots` owns each slot's monotonic `generation` and current `zone`; `ZoneManager::successor(old)` returns `Some((slot, old.generation() + 1))` only while that exact one-step successor is still live in a zone.
  - `managym/src/flow/zones.rs` — `move_object` retires the departing permanent into `ObjectLkiLog`, mints `(slot, G + 1)` in `to_zone`, and calls `handle_leaves_battlefield(prior_object, to_zone, followups)`. `handle_leaves_battlefield` partitions out every `DelayedTriggerEvent::Leaves { watched, .. }` matching `prior_object`, firing it only when `to_zone == Graveyard || (or_exiled && to_zone == Exile)` and dropping it on any other departure (Hand, Library).
  - `managym/src/flow/resolution.rs` — `Effect::Earthbend` registers `DelayedTriggerEvent::Leaves { watched, or_exiled: true }` with `source_identity = AbilitySource::new(watched, Some(watched))` and `Effect::Move { what: ObjectSelector::This, to: ZoneType::Battlefield, tapped: true, .. }`. At resolution, `select(ObjectSelector::This)` → `source_objects` → `departure_arrivals(watched)` reads `zones.successor(watched)` filtered to `Graveyard | Exile` (including any `meld_partner` from `ObjectLki`).
- **Absent / stale states:**
  - Any second zone change after death or exile (e.g., Graveyard → Exile, Exile → Battlefield, or Graveyard → Battlefield → Graveyard) advances the slot's generation to `G + 2` or `G + 3`; `ZoneManager::successor((S, G))` returns `None`, so `Effect::Move` selects nothing and leaves the card untouched.
  - Tokens that cease to exist in graveyard/exile have `zone = None` (`successor` returns `None`, and `Effect::Move` also skips `!is_card()`).
  - A returned land enters as `(S, G + 2)` with a new `PermanentId` and `PublicId`, same `CardId`, tapped, plain land (animation records ended in `handle_leaves_battlefield`), and both `(S, G)` and `(S, G + 1)` fail checked lookups with `ObjectLookupError::Stale`.
- **Affected surfaces in this change:**
  - `managym/tests/rules/cr_608_resolution.rs` — remove the ignored synthetic `audit_earthbend_return_does_not_follow_a_second_zone_change`.
  - `managym/tests/rules/cr_400_identity.rs` — add active CR 400.7e / 603.6 / 603.7c earthbend incarnation regressions using real catalog cards (plus one direct-move round-trip case).
  - `managym/tests/rules/cr_603_triggers.rs` — the `cr_603_7c_…` and `cr_700_4_…`-style delayed-trigger tests live with the other CR 603 trigger tests, so a test's rule prefix matches its file.
  - `managym/src/flow/zones.rs` (`handle_leaves_battlefield`) — Pass 2 only, if its probe fails: one condition. `managym/src/flow/effects.rs:129` — correct the stale `CR 702.182a` citation to `CR 701.66a` (comment only).
  - No changes to `managym/state/`, `managym/cards/`, serialized shapes, `MATCH_STATE_HASH_VERSION`, policy inputs, protocol schemas, or `managym/perf/baseline.json`.

## Boundaries & security

- **Performance / digest / ABI:** Pass 1 is test-only. Pass 2 adds one boolean read of an `ObjectLki` already fetched on the same path; no serialized field changes. A recorded digest moves only if a recorded game sends a watched non-creature permanent to the graveyard; if Engine Budget or semantic conformance digests move, stop and report the game rather than re-recording.
- **Test runtime bound:** Each directed rules test finishes in <0.1s under `cargo nextest --profile ci` with `CARGO_BUILD_JOBS=2 --test-threads 2`.
- **Security:** No auth, secrets, network, or untrusted-input surfaces touched; `lf security-review` is not needed.

## What goes

- Delete `audit_earthbend_return_does_not_follow_a_second_zone_change` (and its `#[ignore = "audit proposal: ..."]` attribute) from `managym/tests/rules/cr_608_resolution.rs`.
- **Out of scope (not changed here):**
  - `Effect::Earthbend` (`managym/src/flow/resolution.rs:4228`) sets `under: Some(PlayerSelector::Owner)` rather than `under: None` (CR 701.66a: "under your control"). Changing `under` alters serialized `DelayedTrigger` bytes across Badgermole Cub conformance and Engine Budget digests, a break nobody has approved; it differs from the rules only for an earthbent land its controller does not own. Belongs in a separate CR 701.66a Task.
  - Earthbend names "it" by making the watched land the delayed trigger's `source_identity` and moving `ObjectSelector::This`; `Effect::CreateDelayedTrigger` names its object through `remembered`, whose selector reads live objects only. One departure-aware "the watched object" selector could serve both, but no implemented card needs "when that creature dies, return it" today and the change moves serialized trigger bytes. Note only.
  - `ObjectSelector::This` vs `ExactSource` for non-zone-change abilities whose source departed is separate from earthbend.

## Passes

### Pass 1 (single end-to-end pass): Replace the ignored audit with active CR 400.7e / 603.6 / 603.7c earthbend incarnation regressions

1. Remove `audit_earthbend_return_does_not_follow_a_second_zone_change` from `managym/tests/rules/cr_608_resolution.rs`.
2. Add four focused tests in `managym/tests/rules/cr_400_identity.rs`:
   - `cr_400_7e_earthbend_return_does_not_follow_graveyard_exile`: Real-card play sequence — cast **Badgermole Cub** to earthbend a Forest, kill it with **Lightning Bolt** so the return trigger stacks, activate **Scavenging Ooze** in response to exile the Forest from the graveyard. Assert the Forest stays in Exile after the earthbend return trigger resolves, with the original battlefield and graveyard `ObjectId`s stale.
   - `cr_400_7e_earthbend_exile_return_respects_linked_exile_order_and_new_incarnation`: Real-card two-branch test using **Badgermole Cub**, **Banisher Priest**, and **Lightning Bolt**:
     - Branch A (Banisher Priest killed before earthbend resolves): `ExileLink` returns the land untapped as a new incarnation; resolving the stacked earthbend trigger afterwards leaves that untapped incarnation untouched.
     - Branch B (earthbend resolves first, then Banisher Priest dies): earthbend returns the land tapped as a fresh incarnation (`new_obj != old_obj`, `new_perm != old_perm`, `new_pub != old_pub`, same `CardId`, old battlefield and exile `ObjectId`s `ObjectLookupError::Stale`, not animated, 0 counters, delayed trigger empty); Banisher Priest dying later does not re-move it; a subsequent death of the returned land stays in the graveyard.
   - `cr_400_7e_earthbend_return_ignores_reentered_and_redied_graveyard_incarnation`: Earthbend a land, kill it so the return trigger stacks, move it Graveyard → Battlefield → Graveyard before the trigger resolves. Even though the same physical card is back in the expected zone (Graveyard), its generation is `G + 3 != G + 1`, so the resolving trigger fails to find it and leaves it in the graveyard.
   - `cr_603_7c_earthbend_survives_characteristic_loss_but_drops_on_hand_bounce`: Real-card two-branch test:
     - Branch A (**Honest Work** strips abilities/counters and rewrites characteristics on the earthbent land, then **Lightning Bolt** kills it): earthbend's delayed trigger still fires and returns it tapped as a fresh plain-land incarnation.
     - Branch B (**Unsummon** bounces the earthbent land to hand): `state.delayed_triggers` is empty as soon as the land reaches the hand. Replay the land, then put the new incarnation into the graveyard with a direct move (a replayed Forest is not a creature, so no burn spell can kill it, and earthbending it again would create a fresh trigger and prove nothing): nothing goes on the stack and it stays in the graveyard.
   - Place this test in `managym/tests/rules/cr_603_triggers.rs`; the three `cr_400_7e_…` tests go in `cr_400_identity.rs`.
   - Turn structure for the **Banisher Priest** test: Priest targets a creature an opponent controls at sorcery speed, so seat 0 earthbends on its own turn and seat 1 casts Priest on the following turn.
3. Verify:
   - Each new test fails when its rule breaks: temporarily make `ZoneManager::successor` return the slot's current appearance and confirm the three `cr_400_7e_…` tests fail, then revert.
   - Run the demo nextest filter and the full `rules_tests` binary (confirming zero ignored tests in `rules_tests`).
   - Run `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` and `git diff --check`.


### Pass 2: A watched permanent that is not a creature does not die (CR 700.4)

1. Probe first, in `managym/tests/rules/cr_603_triggers.rs`: `cr_700_4_earthbend_return_needs_a_creature_to_die`. Earthbend a Forest with **Badgermole Cub**, then enchant it with **Imprisoned in the Moon** (later timestamp: it is a non-creature colorless land that keeps its counters and its watcher).
   - Branch A: put it into the graveyard (a real destroy-permanent or sacrifice effect if one is at hand, else a direct move). No return trigger goes on the stack; the Forest stays in the graveyard; `state.delayed_triggers` is empty.
   - Branch B: exile it. The return trigger fires and the Forest comes back tapped ("or is exiled" has no creature condition).
2. If Branch A fails as predicted, fix `handle_leaves_battlefield` (`managym/src/flow/zones.rs`): fire when `(to_zone == Graveyard && lki.was_creature()) || (or_exiled && to_zone == Exile)`. The watcher is still removed on any departure. If the probe passes, keep the test and change no engine code.
3. Correct the `CR 702.182a` citation at `managym/src/flow/effects.rs:129` to `CR 701.66a`.
4. Verify: the Pass 1 checks, `cards::tla` earthbend tests and `fatal_fissure_earthbends_four_when_that_creature_dies_this_turn`, then the engine checks `managym/AGENTS.md` requires for a `managym/src/flow` change (Engine Budget and semantic conformance digests must not move; see Boundaries).

## Review targets

- Every new test's name prefix matches the rule file it lives in.
- The Unsummon branch never claims to kill a non-creature land.
- A non-creature earthbent land put into the graveyard stays there; an exiled one returns.
- `managym/tests/rules/` has zero `#[ignore]` attributes.
