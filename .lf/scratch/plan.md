# MTG-228 — Track a land's new incarnation when earthbend returns it to the battlefield (CR 400.7e, 603.6, 603.7c)

## Outcome & demo

Earthbend's delayed return trigger tracks only the exact destination appearance a departing land becomes in the graveyard or exile (CR 400.7e, 603.6, 603.7c) and returns it as a fresh battlefield incarnation. The last ignored rules audit in `managym/tests/rules/` (`audit_earthbend_return_does_not_follow_a_second_zone_change`) is replaced by active, real-card CR 400.7e / 603.6 / 603.7c regressions in `managym/tests/rules/cr_400_identity.rs`.

**Probe finding on `main` (`8bfe753c6d`).** Running the ignored audit test today (`cargo test --locked -p managym --test rules_tests audit_earthbend_return_does_not_follow_a_second_zone_change -- --ignored`) already passes (`1 passed; 0 failed`). After MTG-177 filed MTG-228 (Oct 2026), MTG-341 (`f6f99d91b7`) introduced per-zone `ObjectId` generations and `ZoneManager::successor(old)` (`generation + 1`), and `45ddf3bca7` routed `Game::source_objects` through `Game::departure_arrivals(departed)`. No engine or state code change is needed to satisfy CR 400.7e, 603.6, and 603.7c for earthbend.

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
  - No changes to `managym/src/`, `managym/state/`, `managym/cards/`, `MATCH_STATE_HASH_VERSION`, policy inputs, protocol schemas, or `managym/perf/baseline.json`.

## Boundaries & security

- **Performance / digest / ABI:** Test-only change under `managym/tests/rules/`. Zero runtime cost, zero state-hash or Engine Budget impact, no Python extension rebuild required.
- **Test runtime bound:** Each directed rules test finishes in <0.1s under `cargo nextest --profile ci` with `CARGO_BUILD_JOBS=2 --test-threads 2`.
- **Security:** No auth, secrets, network, or untrusted-input surfaces touched; `lf security-review` is not needed.

## What goes

- Delete `audit_earthbend_return_does_not_follow_a_second_zone_change` (and its `#[ignore = "audit proposal: ..."]` attribute) from `managym/tests/rules/cr_608_resolution.rs`.
- **Out of scope (not changed here):**
  - `Effect::Earthbend` (`managym/src/flow/resolution.rs:4228`) sets `under: Some(PlayerSelector::Owner)` rather than `under: None` (CR 701.66a: "under your control"), and `managym/src/flow/effects.rs:129` cites pre-release `CR 702.182a`. Changing `under` alters serialized `DelayedTrigger` bytes across Badgermole Cub conformance and Engine Budget digests and belongs in a separate CR 701.66a Task.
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
     - Branch B (**Unsummon** bounces the earthbent land to hand, then it is replayed and killed): the delayed trigger was dropped on hand departure, and killing the new incarnation leaves it in the graveyard.
3. Verify:
   - Run the demo nextest filter and the full `rules_tests` binary (confirming zero ignored tests in `rules_tests`).
   - Run `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` and `git diff --check`.
