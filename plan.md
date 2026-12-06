# Plan: Enforce affine live-object to LKI transition discipline across zone-moving helpers

## Outcome & demo

Zone-moving and object-cessation helpers across `managym/src/flow/` consume a non-`Copy`, non-`Clone` `LiveObject` handle and return a typed transition (`AppearanceTransition`, `ZoneTransition`, or `DepartedObject`) so Rust's move semantics statically forbid acting on a stale departed `ObjectId` after a zone change (CR 400.7, CR 608.2h). Three latent CR 400.7j / zone-transition edge cases surfaced by auditing `flow/` are fixed alongside the refactor (`BecomeCopy` and `GameValueEnv::property` on `ObjectSelector::Paid(How::Exiled)` for non-battlefield cards, and `reveal_object_to_hand` gating `known_hand` increments on a committed arrival), while `ObjectId` remains `Copy` in storage/wire types, all public APIs stay unchanged, `flow/game.rs` `size_of` ceilings hold, and `bench_steps` / `bench_search` preserve exact baseline digests and throughput.

**Headless acceptance demo:**
```sh
cd managym && \
  CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --ignore-default-filter && \
  CARGO_BUILD_JOBS=2 cargo check -p managym --features python && \
  CARGO_BUILD_JOBS=2 cargo run --release --example bench_steps && \
  CARGO_BUILD_JOBS=2 cargo run --release --example bench_search
```
Expected: all debug tests pass (including new affine-transition, `!Copy`/`!Clone` static-guard, and CR 400.7j regression tests), Python feature check passes, release `size_of` assertions pass, `bench_steps` reports `steps: 113735, digest: 4384023519714133525`, and `bench_search` reports seed 1/2/3 digests `5846306511490100383`, `6849724801651806960`, `874563612510166907` with no regression vs `managym/perf/baseline.json`.

## Source of truth & affected surfaces

### Canonical types (internal to `managym/src/flow/identity.rs`)

All four types are `pub(crate)`, stack-only, and zero-overhead (`#[repr(transparent)]` where single-field). `managym-state` (`ObjectId`, `ZoneManager`, `ObjectLki`, `SpellLki`, `PaymentReceipt`) and all serialized/wire formats stay untouched.

- **`LiveObject(ObjectId)`** — `#[repr(transparent)]`, 8 bytes, intentionally **neither `Copy` nor `Clone`** (enforced by a compile-time `!Copy`/`!Clone` test guard).
  - Constructed only through validated accessors (`GameState::live_object`, `GameState::entry_live_object`, `Game::live_object`, `Game::entry_live_object`) or freshly minted inside `TrackedState::mint_appearance`, `TrackedState::renew_library_appearance`, `Game::retire_permanent` (separated meld partner), and `ZoneTransition::Moved`.
  - Absent/stale state: `live_object` returns `None` when `zones.zone_of(id).is_none()`; `entry_live_object` returns `None` when `!zones.is_latest(id)` (rejects any retired generation while permitting newly allocated tokens, outside-game cards, and separated meld partners).
  - Read-only borrow `id(&self) -> ObjectId`, `object(&self, &GameState)`, `entry_object(&self, &GameState)`; consuming `into_id(self) -> ObjectId` when storing into `Copy` state tables or public return values.
- **`DepartedObject(ObjectId)`** — `#[repr(transparent)]`, 8 bytes, **`Copy`** (LKI is immutable historical evidence shared by triggers, effects, and logs).
  - Exposes departure-only reads: `lki(&Game) -> Option<&ObjectLki>`, `spell_lki(&Game) -> Option<&SpellLki>`, `object_lki_definition(&Game) -> Option<&ObjectDefinition>`, and explicit `id(self) -> ObjectId` for event/cleanup records.
  - Cannot be passed to live zone-moving or cessation helpers (compile error).
- **`AppearanceTransition { departed: DepartedObject, arrival: LiveObject }`** — `#[must_use]`, 16 bytes. Returned by atomic generation-advancing operations (`mint_appearance`, `renew_library_appearance`).
- **`ZoneTransition`** — `#[must_use]`:
  - `Moved { departed: DepartedObject, arrival: LiveObject, meld_arrival: Option<LiveObject> }`
  - `Unchanged(LiveObject)` — returned when a move is prevented, same-zone no-op, or forbidden by CR 111.8 (non-battlefield token); preserves affine ownership instead of silently returning a stale ID.
  - Helpers: `departed()`, `departed_lki(&Game)`, `departed_spell_lki(&Game)`, `arrival()`, `into_arrival()`, `into_current() -> LiveObject`, `departed_or_current_id() -> ObjectId`, `into_event_result() -> EventResult`.

### Affected helpers & consumers

- **`managym/src/flow/game.rs`**:
  - `TrackedState::mint_appearance(&mut self, object: LiveObject, ...) -> AppearanceTransition`
  - `TrackedState::renew_library_appearance(&mut self, owner, object: LiveObject) -> AppearanceTransition`
  - `GameState::live_object`, `GameState::entry_live_object`
- **`managym/src/flow/zones.rs`**:
  - `Game::commit_zone_move(&mut self, prior: LiveObject, ..., departing_lki: Option<ObjectLki>, ...) -> ZoneTransition`
  - `Game::retire_permanent(&mut self, lki: ObjectLki) -> Option<LiveObject>` (returns separated meld partner as `LiveObject`)
  - `Game::handle_leaves_battlefield(&mut self, departed: DepartedObject, to_zone, followups)`
  - `Game::cease_object(&mut self, object: LiveObject, from: Option<ZoneType>, owner: PlayerId) -> DepartedObject` (unifies `zones.remove_object` + `capture_object_move`)
  - `Game::move_object_with_entry(&mut self, object: LiveObject, to_zone, entry) -> ZoneTransition`
  - `Game::move_live_object(&mut self, object: LiveObject, to_zone) -> ZoneTransition` (internal affine counterpart with `refresh_visible_cards()`)
  - `Game::put_library_top_in_hand(&mut self, object: LiveObject) -> ZoneTransition`
  - `Game::commit_draw(&mut self, player, draw_step) -> Option<ZoneTransition>`
  - `Game::reveal_object_to_hand(&mut self, object: LiveObject, player, entry) -> ZoneTransition` (fixes `known_hand` to increment only on `ZoneTransition::Moved` whose arrival is in `Hand`)
  - `Game::push_spell_to_stack(&mut self, object: LiveObject, ...) -> LiveObject`
  - `Game::renew_library_appearance(&mut self, owner, object: LiveObject) -> AppearanceTransition`
  - `Game::place_in_library(&mut self, owner, object: LiveObject, index) -> LiveObject`
  - Public entry points `pub fn Game::move_object` and `pub fn Game::manifest` keep their exact published signatures and delegate via `entry_live_object`.
- **`managym/src/flow/proposed_event.rs`**:
  - Add `pub departed: Option<DepartedObject>` (and `departed_lki` / `departed_spell_lki` helpers) to ephemeral `EventResult` (never stored in `GameState` or hashed).
  - `commit_proposed_event` acquires `entry_live_object` and converts `commit_zone_move` / `commit_draw` via `ZoneTransition::into_event_result()`.
  - `advance_event_batch` builds `Death` records from `result.departed` + `departed.lki(self)` instead of smuggling pre-move `dying` tuples from `pending.event`.
- **`managym/src/flow/decision.rs`**:
  - `apply_batch_results` reads `result.departed` for `frame.moved_from` and `EventBinding::Countered`.
  - Migrate internal calls (`SearchNamed`, `Learn`, `close_cast_window`, `place_library_order`, `put_on_top_of_library`, `put_on_bottom_of_library_in_order`, `reposition_library_object`) to affine handles.
- **`managym/src/flow/sba.rs`**:
  - `finish_state_based_batch` replaces raw `zones.remove_object` + `capture_object_move` with `live_object` + `cease_object`.
- **`managym/src/flow/state_edit.rs`**:
  - `move_to_zone`, `draw_card_of_type`, `quiet_enter`, `quiet_move_permanent`, `place_edited_card` consume `LiveObject` via `mint_appearance` / `cease_object`.
- **`managym/src/flow/resolution.rs`**:
  - Fix `Effect::BecomeCopy` (`ObjectSelector::Paid(how)`): prefer `object_lki` (CR 608.2h for sacrificed/exiled permanents), else resolve `paid_appearance(object, *how)` (CR 400.7j for non-battlefield exiled cards).
  - Fix `GameValueEnv::property` (`ObjectSelector::Paid(how)`): fall back to `paid_appearance(object, *how).and_then(property_of)` when `live_or_lki` is `None`.
  - Migrate `ShuffleGraveyardIntoLibrary`, `PutTopCardsInHand`, `CastFrom::EachLibraryTop`, and `exile_until` to `live_object` + affine helpers.
- **`managym/src/flow/payment.rs`**:
  - Migrate `CostComponent::Exile`, `CostComponent::ExileFromGraveyard`, `CostComponent::ExileFromHand`, and `delve` to `live_object` + `move_live_object`. `CostComponent::Exile` explicitly passes `transition.departed_or_current_id()` (preserving `Contribution`'s pre-move identity contract and `Dollhouse of Horrors` digests); the other three pass `transition.into_current().id()`.
- **`managym/src/flow/cast_permission.rs`, `play.rs`, `opening.rs`, `knowledge.rs`**:
  - Migrate internal zone moves and library renewals to affine handles; update unit test callers in `card_capture.rs`, `functioning_abilities.rs`, `statics.rs`, `proposed_event.rs`.

## Boundaries & security

- **Footprint:** Zero size growth in `Object` (≤40 B), `Permanent` (≤168 B), `GameState` (≤4096 B), `TrackedState` (≤4136 B), `Game` (≤5248 B), or `DerivedCache` (≤112 B). Verified by release `const` assertions in `managym/src/flow/game.rs`.
- **Performance:** `LiveObject` and `DepartedObject` are `#[repr(transparent)]` over `ObjectId`; no heap allocations, no extra map lookups on hot paths. `bench_steps` and `bench_search` must stay within baseline tolerance with identical digests.
- **Host safety:** `bench_steps` and `bench_search` are single-process Rust examples (<100 MB RSS); run sequentially with `CARGO_BUILD_JOBS=2` and `--test-threads 2`.
- **Security:** Internal engine refactor with no auth, secrets, network, or untrusted-input boundary changes; `lf security-review` is not needed.

## What goes

- **Removed patterns:**
  - Direct raw `self.state.zones.remove_object(...)` + separate `self.capture_object_move(..., None, ...)` pairs in `sba.rs`, `zones.rs`, and `state_edit.rs` (replaced by `Game::cease_object`).
  - Pre-move `dying` smuggling tuple in `proposed_event.rs::advance_event_batch` and post-commit `pending.event` re-extraction of departed `object_id` in `decision.rs::apply_batch_results` (replaced by `EventResult.departed`).
  - Internal production callers in `managym/src/flow/` calling the `Copy`-accepting `pub fn Game::move_object`.
- **Exclusions:**
  - Do not modify `ObjectId` (`Copy`), `ZoneManager` public methods, `PaymentReceipt` serialization, wire schemas, or Python bindings.
  - Do not change external integration test callers of `pub fn Game::move_object` / `pub fn Game::manifest` under `managym/tests/` or `managym/cards/tests/`.

## Passes

### Pass 1: Affine handle types & core commit/cessation boundaries
1. Define `LiveObject`, `DepartedObject`, `AppearanceTransition`, `ZoneTransition`, and `GameState`/`Game` constructors (`live_object`, `entry_live_object`) in `managym/src/flow/identity.rs`, with compile-time `size_of` and `!Copy`/`!Clone` guards.
2. Convert `TrackedState::mint_appearance`, `TrackedState::renew_library_appearance`, `Game::commit_zone_move`, `Game::retire_permanent`, `Game::handle_leaves_battlefield`, `Game::commit_draw`, and add `Game::cease_object`.
3. Add `EventResult.departed: Option<DepartedObject>` in `proposed_event.rs`; wire `commit_proposed_event`, `advance_event_batch`, `decision.rs::apply_batch_results`, `sba.rs::finish_state_based_batch`, and `state_edit.rs`.
4. Check with `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-engine`.

### Pass 2: Remaining `flow/` zone-moving helpers, CR 400.7j/608.2h fixes, and tests
1. Convert `move_object_with_entry`, `put_library_top_in_hand`, `reveal_object_to_hand`, `push_spell_to_stack`, `renew_library_appearance`, `place_in_library` to take `LiveObject` and return typed transitions; add `Game::move_live_object`; keep `pub fn move_object` and `pub fn manifest` as thin public wrappers.
2. Migrate all internal production callers in `resolution.rs`, `payment.rs`, `decision.rs`, `cast_permission.rs`, `play.rs`, `opening.rs`, `knowledge.rs` (plus internal unit tests in `flow/`).
3. Apply the three audited fixes:
   - `resolution.rs` (`Effect::BecomeCopy` on `ObjectSelector::Paid`): resolve LKI first, then `paid_appearance`.
   - `resolution.rs` (`GameValueEnv::property` on `ObjectSelector::Paid`): fall back to `paid_appearance` + `property_of`.
   - `zones.rs` (`reveal_object_to_hand`): increment `known_hand` only on a committed `ZoneTransition::Moved` arrival in `Hand`.
4. Add targeted unit/rules tests in `flow/identity.rs` and `flow/resolution_tests.rs` covering `LiveObject` -> `ZoneTransition` (battlefield LKI, spell LKI, meld two-arrival split, CR 111.8 unchanged token, `cease_object` capture, `renew_library_appearance`), `BecomeCopy` & property reads on `Paid(How::Exiled)` from graveyard, and `reveal_object_to_hand` unchanged-move guard.

### Pass 3: Full debug validation, release layout check, and benchmark digest parity
1. Run full debug suite: `cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --ignore-default-filter`.
2. Verify Python feature check (`CARGO_BUILD_JOBS=2 cargo check -p managym --features python`) and release build `size_of` assertions (`CARGO_BUILD_JOBS=2 cargo check --release`).
3. Run `bench_steps` and `bench_search` in release and verify exact digest parity with `managym/perf/baseline.json` and no throughput regression.
