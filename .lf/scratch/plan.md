# MTG-228 — Track a land's new incarnation when earthbend returns it to the battlefield (CR 400.7e, 603.6, 603.7c)

## Outcome & demo

Earthbend's delayed return trigger tracks only the exact destination appearance a departing land becomes in the graveyard or exile (CR 400.7e, 603.6, 603.7c) and returns it as a fresh battlefield incarnation. Active regressions in `managym/tests/rules/cr_400_identity.rs` and `managym/tests/rules/cr_603_triggers.rs` replace the last ignored rules audit.

**Probe finding on `main` (`8bfe753c6d`).** The ignored audit already passed. MTG-341 (`f6f99d91b7`) introduced per-zone `ObjectId` generations and `ZoneManager::successor(old)` (`generation + 1`), and `45ddf3bca7` routed `Game::source_objects` through `Game::departure_arrivals(departed)`. No engine or state behavior change is needed to satisfy CR 400.7e, 603.6, and 603.7c for earthbend.

**Pass 2 finding.** The planned creature-only check would introduce a rules bug. [CR 700.4](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.pdf) defines “dies” by the battlefield-to-graveyard move alone. CR 603.7c keeps the delayed trigger bound to the same object through characteristic changes. A Forest earthbent by **Badgermole Cub**, stripped of its creature type by **Imprisoned in the Moon**, and destroyed by **Meteor Sword** still returns tapped. `handle_leaves_battlefield` already handles this correctly.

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
  - `managym/tests/rules/cr_603_triggers.rs` — the `cr_603_7c_…` delayed-trigger regressions check characteristic changes and watcher lifetime.
  - `managym/src/flow/effects.rs` — cite CR 701.66a for the animation (comment only). No change to `handle_leaves_battlefield`.
  - No changes to `managym/state/`, `managym/cards/`, serialized shapes, `MATCH_STATE_HASH_VERSION`, policy inputs, protocol schemas, or `managym/perf/baseline.json`.

## Boundaries & security

- **Performance / digest / ABI:** Tests and an engine comment only. No runtime or serialized field changes. If Engine Budget or semantic conformance digests move, report the game rather than re-recording.
- **Test runtime bound:** Each directed rules test finishes in <0.1s under `cargo nextest --profile ci` with `CARGO_BUILD_JOBS=2 --test-threads 2`.
- **Security:** No auth, secrets, network, or untrusted-input surfaces touched; `lf security-review` is not needed.

## What goes

- Delete `audit_earthbend_return_does_not_follow_a_second_zone_change` (and its `#[ignore = "audit proposal: ..."]` attribute) from `managym/tests/rules/cr_608_resolution.rs`.
- **Out of scope (not changed here):**
  - `Effect::Earthbend` (`managym/src/flow/resolution.rs:4228`) sets `under: Some(PlayerSelector::Owner)` rather than `under: None` (CR 701.66a: "under your control"). Changing `under` alters serialized `DelayedTrigger` bytes across Badgermole Cub conformance and Engine Budget digests, a break nobody has approved; it differs from the rules only for an earthbent land its controller does not own. Belongs in a separate CR 701.66a Task.
  - Earthbend names "it" by making the watched land the delayed trigger's `source_identity` and moving `ObjectSelector::This`; `Effect::CreateDelayedTrigger` names its object through `remembered`, whose selector reads live objects only. One departure-aware "the watched object" selector could serve both, but no implemented card needs "when that creature dies, return it" today and the change moves serialized trigger bytes. Note only.
  - `ObjectSelector::This` vs `ExactSource` for non-zone-change abilities whose source departed is separate from earthbend.

## Passes

- **Pass 1 complete (`20f3130580`, base `aa761e02bb`).** Replaced the ignored audit with four active witnesses across `cr_400_identity.rs` and `cr_603_triggers.rs`. Following the current physical card broke the Ooze and same-graveyard cases. Removing arrival lookup broke the Priest and Honest Work return cases. Both mutations were reverted. See `questions.md` for the turn-order correction.

- **Pass 2 complete (`2c3e94446e`, base `e87f21eaa7`).** The real-card graveyard regression passed on the existing engine and failed at the stack assertion with the proposed creature-only check. Reverted the mutation and corrected the CR 701.66a citation. The Banisher Priest regression covers return from exile.

`uv run --no-sync python scripts/verify_plan.py run --base e87f21eaa7` passed in 277.618s (363 rules, 2,560 card, 3 card-shell conformance, 40 vector, and 235 Python tests). All 14 frozen semantic replay digests and the frozen-case inventory passed (4.38s across two nextest runs). Engine Budget and broader semantic fuzz/coverage are CI checks. No baselines regenerated.

## Review targets

All four targets from the plan review hold at `a54e3da089` (name prefixes match rule files; the Unsummon branch moves the replayed land directly; the watcher survives creature-type loss, returns from exile and loses a twice-moved land; `managym/tests/rules/` has no `#[ignore]`). The five earthbend regressions pass, slowest 0.078s. Nothing open.

## Deferred findings

- `Effect::Earthbend` returns under the owner's control, not the controller's (CR 701.66a). Separate Task: the fix moves serialized `DelayedTrigger` bytes and needs an approved re-recording. The branch does not touch the field.
- `earthbend_forest` is `pub(super)` in `cr_400_identity.rs` and imported by `cr_603_triggers.rs`; `tests/support/play.rs` is the usual home for a shared cast sequence. Cosmetic.
