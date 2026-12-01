# MTG-616: Record meld results and fixtures as definition kinds instead of inferring them

## User-visible outcome

Deck admission, the world content pool (`managym.content_pool("world")`), counterfactual state edits (`managym.GameStateEdit.move_to_battlefield`), naming vocabulary (`managym.naming_catalog()`), and Scryfall conformance checks classify every catalog row from the `DefinitionKind` recorded when `ContentPack` registers it, instead of inferring meld results or rules fixtures from empty keys, Scryfall IDs, or adjacent front faces.

- A meld result remains deck-ineligible (`Eligibility::Unsupported`, reason `"A meld result formed on the battlefield"`) and rejected by `GameStateEdit::MoveToBattlefield` (`"not a front-face card"`) even if given a non-empty key (CR 712.4 / 713).
- `"Ragnarok, Divine Deliverance"` remains ineligible and keeps `CardDefId(1218)`.
- Rules fixtures (`Crossroads of Destiny`, `Thornwood Arbor`, `Tidal Errand`, `Tidal Haven`, `Kelp Hollow`, `Kelp Warden`) are explicitly recorded as fixtures, closing the leak where fixture back faces `Tidal Haven` and `Kelp Warden` slipped into `ContentPack::name_candidates()` because of the old `front_face(id).is_some()` check.
- `ContentPack::content_digest()`, all 1,219 `CardDefId` assignments, `catalog_tokens()`, `record_vocabulary()`, `MatchStateHash`, and the published Python API (`tests/public_api.json`) remain byte-identical.

## Acceptance check

From the repository root (stacked on MTG-585 via `lf sync MTG-585`):

```bash
# 1. Confirm no key/Scryfall-id meld inference remains
! rg -n "is_meld_result" managym/

# 2. Rust unit & integration checks (debug profile, matching CI)
cargo test --manifest-path managym/Cargo.toml -p managym-engine \
  cards::pool::tests flow::state_edit::tests flow::naming_tests
cargo test --manifest-path managym/Cargo.toml \
  --test conformance_tests --test content_pack_tests --test match_state_hash_tests
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings

# 3. Rebuild Python extension and verify consumers, pinned pilot, and public API
uv run --extra play maturin develop --release \
  --manifest-path managym/Cargo.toml --features python
uv run --no-sync python scripts/public_api.py check
uv run --no-sync pytest \
  tests/env/test_game_state_edits.py \
  tests/semantic/test_current_content.py \
  tests/semantic/test_learning_projection.py \
  tests/model/test_pinned_pilot.py \
  tests/model/test_writer_catalog.py \
  tests/model/test_catalog_naming.py
```

Expected result:
- Every check exits 0.
- Directed tests confirm:
  - A meld result registered with a non-empty key (e.g. `"fin.keyed_meld_result"`) records `DefinitionKind::MeldResult`, is `Eligibility::Unsupported` in `describe_pack(&pack)` with reason `"A meld result formed on the battlefield"`, is rejected by `admit_in_world` with code `"unsupported"`, and is rejected by `validate_edit_card_in` with `"not a front-face card"`.
  - A rules fixture registered with a non-empty key and Scryfall ID (and optional back face) records `DefinitionKind::Fixture` on both faces, is `Eligibility::Unsupported`, and is excluded from `name_candidates()`.
  - `"Ragnarok, Divine Deliverance"` has `CardDefId(1218)` (verified baseline on HEAD: 1,149 Scryfall card/back/meld rows + 60 tokens + 4 emblems + 6 fixture rows = 1,219 rows, last index 1218), `DefinitionKind::MeldResult`, and `Eligibility::Unsupported`.
  - `content_digest()`, `CardDefId` ordering, and `catalog_tokens()` bytes before and after the change are identical (captured and compared during implementation).

## Source of truth

`DefinitionKind` in `managym/src/cards/content_pack.rs`, stored beside each `ObjectDefinition` inside `ContentPack` as a private `CatalogRow { definition: ObjectDefinition, kind: DefinitionKind }` entry and assigned strictly at registration time:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DefinitionKind {
    CardFace,
    BackFace,
    MeldResult,
    Fixture,
    Token,
    Emblem,
}
```

Registration methods on `ContentPack`:
- `register_card(&mut self, card: CardDefinition)`: front face as `DefinitionKind::CardFace`, optional `back_face` as `DefinitionKind::BackFace`.
- `register_fixture(&mut self, card: CardDefinition)`: front face as `DefinitionKind::Fixture`, optional `back_face` as `DefinitionKind::Fixture`.
- `register_meld_result(&mut self, definition: ObjectDefinition)`: registers with `DefinitionKind::MeldResult` (asserting `definition.kind == ObjectKind::Card` and `definition.back_face.is_none()`).
- `register_token(&mut self, token: &TokenDefinition)`: registers with `DefinitionKind::Token`.
- `register_emblem(&mut self, emblem: &EmblemDefinition)`: registers with `DefinitionKind::Emblem`.
- `definition_kind(&self, id: CardDefId) -> Option<DefinitionKind>`: sole reader of a registered row's kind.

In `ContentPack::default()`:
- `Row` gains `Row::Fixture(&'a CardDefinition)` alongside `Row::Card`, `Row::Token`, and `Row::Emblem`.
- `rows.sort_by(|left, right| (left.name(), left.key()).cmp(&(right.name(), right.key())))` keeps the exact same sort keys (`&card.name`, `card.key`), preserving every `CardDefId`.
- `(sets.meld_results)()` registers last via `out.register_meld_result(result)`, keeping `"Ragnarok, Divine Deliverance"` at `CardDefId(1218)`.

### Design choices made for review (headless kickoff)

1. **Store `DefinitionKind` on `ContentPack` (`CatalogRow`) rather than as a field on `ObjectDefinition` (`managym/state/src/card.rs`).**
   - *Why:* `ObjectDefinition` is also constructed for ephemeral runtime snapshots outside the catalog: `ContentPack::object_row(&self, card: &Object)` (where `card.kind()` can be `ObjectKind::SpellCopy`, which is none of the six catalog row kinds), `decision_memory.rs` (`ObjectDefinition::face`), and `observability.rs` test helpers. Putting `DefinitionKind` on `ObjectDefinition` would either force a bogus/optional variant for `SpellCopy` or duplicate `ObjectKind` in ways that can drift. Every consumer that needs a row's catalog kind already has `(&ContentPack, CardDefId)`. Keeping `DefinitionKind` in `ContentPack` also ensures it cannot enter `DefinitionWire`, `CopiableValues`, `CanonicalCard`, or any serialized/hashed record.
   - *Passed over:* Adding `pub definition_kind: DefinitionKind` (or `Option<DefinitionKind>`) to `ObjectDefinition` in `managym-state` and overwriting it in `ContentPack::register`.
2. **Record modal fixture back faces (`Tidal Haven`, `Kelp Warden`) as `DefinitionKind::Fixture` rather than `DefinitionKind::BackFace`.**
   - *Why:* Both are rules fixtures in `managym/src/cards/fixtures.rs` and listed in `NOT_REAL_CARDS` in `managym/tests/conformance_tests.rs`. Under the old `scryfall_id.is_none() && key.is_empty() && self.front_face(id).is_none()` check in `ContentPack::name_candidates()`, `Tidal Haven` and `Kelp Warden` accidentally leaked into `name_candidates()` even though `Tidal Errand` and `Kelp Hollow` were excluded and `managym/README.md` specifies "excluding tokens and rules fixtures". Recording them as `Fixture` makes `name_candidates()` match `CardFace | BackFace | MeldResult` cleanly, makes `NOT_REAL_CARDS` match `DefinitionKind::Fixture` 1-to-1, and leaves their modal gameplay (`back_face_row`, `front_face`, `spell_definition`) untouched. Verified no frozen writer catalog (`manabot/model/writer_catalogs/*.json`) or fixture (`naming_vocabulary.json`) contains `Tidal Haven` or `Kelp Warden`, and `record_vocabulary.rs` still registers every `definition_entries()` row's name.
   - *Passed over:* Marking `Tidal Haven` and `Kelp Warden` as `DefinitionKind::BackFace` (which would keep them leaking into `name_candidates()` unless `name_candidates()` walked `front_face` to check the parent's kind).
3. **In `flow/state_edit.rs::validate_edit_card`, reject `BackFace`, `MeldResult`, and any row with `pack.front_face(definition).is_some()` (fixture back faces) rather than `kind != DefinitionKind::CardFace`.**
   - *Why:* Preserves existing behavior for front-face rules fixtures (`Thornwood Arbor`, `Kelp Hollow`) in non-submitted test games while rejecting real back faces, meld results (keyed or unkeyed), and fixture back faces with the exact `"not a front-face card"` message.
   - *Passed over:* `kind != DefinitionKind::CardFace` (which would also reject front-face fixtures with `"not a front-face card"`).

## Hashing and serialization guarantee

`DefinitionKind` does **not** derive `serde::Serialize` and does **not** enter any hashed record:
- `ContentPack::content_digest()` hashes `ObjectDefinition` via `DefinitionWire` (`managym/state/src/card.rs:1874-2006`), which is unchanged.
- `catalog_tokens()` (`managym/src/cards/tokens.rs`) walks `ObjectDefinition` via `DefinitionWire`, which is unchanged.
- `MatchStateHash` (`managym/src/state/hash.rs`) hashes `content_digest` and `CanonicalCard`, which is unchanged.
- `ContentPackDefinitionManifest` (`managym/src/cards/content_pack.rs:38`) and `PoolDefinition` (`managym/src/cards/pool.rs:22`, `managym/src/python/bindings.rs:5188`, `managym/__init__.pyi:174`) keep their exact field sets and wire types.
- `NameVocabulary` (built by `ContentPack::name_candidates()`) drops the two leaked fixture back faces `Tidal Haven` and `Kelp Warden`; no frozen fixture or pinned pilot depends on them.

## Affected surfaces and consumers

- `managym/state/src/card.rs`: remove `ObjectDefinition::is_meld_result`; update `ObjectDefinition` doc comments so they no longer imply empty key determines catalog kind. `CardSets.meld_results` keeps its MTG-585 signature.
- `managym/src/cards/content_pack.rs`: add `DefinitionKind` and private `CatalogRow`; add `register_fixture`, `register_meld_result`, `register_emblem`, and `definition_kind`; split `Row::Fixture` in `ContentPack::default()`; replace key/Scryfall-id/front-face inference in `name_candidates()` with `matches!(self.definition_kind(id), Some(DefinitionKind::CardFace | DefinitionKind::BackFace | DefinitionKind::MeldResult))`.
- `managym/src/cards/pool.rs`: factor `pub(crate) fn describe_pack(content: &ContentPack) -> ContentPool`; replace the `ObjectKind` / `front_face` / `is_meld_result` / `key.is_empty()` chain with an exhaustive `match` on `content.definition_kind(card_def_id)`.
- `managym/src/flow/state_edit.rs`: factor `pub(crate) fn validate_edit_card_in(pack: &ContentPack, name: &str, attached_to: Option<i32>)`; read `pack.definition_kind(definition)` instead of `card.is_meld_result()`.
- `managym/src/python/bindings.rs`: update `token_definitions` to filter via `DefinitionKind::Token` (behavior-identical).
- `managym/src/flow/naming_tests.rs`: update `installed_naming_vocabulary_preserves_the_exact_real_catalog` to assert against `DefinitionKind` instead of replicating the removed `scryfall_id / key / front_face` inference, and verify Ragnarok is present while all six fixture faces are excluded.
- `managym/tests/conformance_tests.rs`: read `registry.definition_kind(id)` to skip `Token`, `Emblem`, and `Fixture`, and assert `NOT_REAL_CARDS` matches the exact set of `DefinitionKind::Fixture` rows.
- `managym/src/cards/setups.rs`, `managym/src/world.rs`, `managym/src/cards/deck_admission.rs`, `manabot/`, Academy: read `world_pool()` / `content_pool("world")` / `ContentPackManifest`; require no code changes and keep working identically.

## Absent and error states

- `ContentPack::definition_kind(id)` returns `None` for out-of-range or `CardDefId::ANONYMOUS` IDs, matching `ContentPack::definition(id)`.
- `ContentPack::register` panics with a diagnostic message if a caller passes an `ObjectDefinition` whose `ObjectKind` disagrees with the `DefinitionKind` being registered, or passes a `back_face` on a non-front-face kind (`BackFace`, `MeldResult`, `Token`, `Emblem`), or duplicates a key/name in its lookup table.
- Deck admission (`admit_deck` / `admit_in_world`) rejects `MeldResult` rows with `code: "unsupported"` and message `"<name>: A meld result formed on the battlefield"`, regardless of whether `key` is populated.
- `validate_edit_card` rejects `BackFace`, `MeldResult`, and fixture back faces with `AgentError("game state edits: <name> is not a front-face card")`.

## Operational boundary

- Zero extra heap allocations per match or search fork: `CatalogRow` lives in the process-wide `DEFAULT_CONTENT_PACK` (`OnceLock<ContentPack>`), adding 1 byte (padded alongside `ObjectDefinition`) per row (~1.2 KB total across 1,219 rows).
- `definition_kind(id)` is an O(1) slice index, replacing O(1) field checks + `front_face` lookups.

## Security and privacy

No auth, credentials, network I/O, outbound telemetry, untrusted input parsing changes, or deployment changes. `lf security-review` is not needed.

## Exclusions

- No changes to `PoolDefinition` Python dict keys or `managym/__init__.pyi` (keeps `tests/public_api.json` patch-clean).
- No changes to `CardSets.meld_results` signature or `managym/cards/src/fin.rs` (MTG-585's boundary stays intact).
- No changes to `scripts/refresh_card_fixture.py` (offline Scryfall refresh helper).
- No changes to meld rules execution (`flow/zones.rs`, `flow/proposed_event.rs`, `flow/resolution.rs`).

## What goes

- `ObjectDefinition::is_meld_result` in `managym/state/src/card.rs`.
- Key/Scryfall-id/front-face kind inference in `managym/src/cards/pool.rs`, `managym/src/flow/state_edit.rs`, `managym/src/cards/content_pack.rs` (`name_candidates`), and `managym/src/flow/naming_tests.rs`.
- Nothing else removed; all existing tests, fixtures, IDs, digests, and tokens survive intact.

## Passes

This is a single, coherent end-to-end pass:

1. **Record `DefinitionKind` in `ContentPack`, migrate all readers, remove inference, and verify byte-identical outputs:**
   - Capture baseline `content_digest`, Ragnarok `CardDefId` (`1218`), and `catalog_tokens` hash before editing.
   - Implement `DefinitionKind`, `CatalogRow`, and typed registration methods in `managym/src/cards/content_pack.rs`; update `ContentPack::default()` and `name_candidates()`.
   - Remove `ObjectDefinition::is_meld_result` from `managym/state/src/card.rs`.
   - Switch `managym/src/cards/pool.rs`, `managym/src/flow/state_edit.rs`, `managym/src/python/bindings.rs` (`token_definitions`), `managym/src/flow/naming_tests.rs`, and `managym/tests/conformance_tests.rs` to read `definition_kind`.
   - Add directed tests in `pool.rs` and `state_edit/tests.rs` for keyed meld results, keyed fixtures, and Ragnarok (`CardDefId(1218)`, ineligible, rejected from decks and state edits).
   - Run the full acceptance check above and verify byte-identical `content_digest`, `CardDefId`s, and `catalog_tokens`.
