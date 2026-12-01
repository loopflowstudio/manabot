# MTG-616 assumptions and design choices

Recorded during headless kickoff (2026-12-01) after syncing onto MTG-585 (`lf sync MTG-585`):

1. **`DefinitionKind` lives on `ContentPack` (`CatalogRow`), not on `ObjectDefinition`.**
   - `ObjectDefinition` is also built for runtime `ObjectKind::SpellCopy` snapshots (`ContentPack::object_row`), decision-memory snapshots (`decision_memory.rs`), and test helpers (`observability.rs`), where no catalog row kind applies. Every reader of catalog row kind already has `(&ContentPack, CardDefId)`.
   - Alternative passed over: adding `definition_kind` to `ObjectDefinition` in `managym-state`.

2. **Modal fixture back faces (`Tidal Haven`, `Kelp Warden`) record `DefinitionKind::Fixture`.**
   - Previously they leaked into `ContentPack::name_candidates()` because `self.front_face(id).is_some()` bypassed the `scryfall_id.is_none() && key.is_empty()` fixture exclusion. Recording them as `Fixture` aligns `name_candidates()` with `managym/README.md` ("excluding tokens and rules fixtures") and aligns `DefinitionKind::Fixture` 1-to-1 with `NOT_REAL_CARDS` in `managym/tests/conformance_tests.rs`.
   - Verified neither name appears in `manabot/model/writer_catalogs/*.json` or `managym/tests/fixtures/naming_vocabulary.json`, and `record_vocabulary.rs` still registers every `definition_entries()` row's name.
   - Alternative passed over: marking fixture back faces as `DefinitionKind::BackFace`.

3. **`state_edit::validate_edit_card` rejects `BackFace`, `MeldResult`, and any row with `pack.front_face(definition).is_some()`.**
   - Keeps front-face rules fixtures (`Thornwood Arbor`, `Kelp Hollow`) valid in non-submitted test games while rejecting real back faces, keyed/unkeyed meld results, and fixture back faces with `"not a front-face card"`.
   - Alternative passed over: `kind != DefinitionKind::CardFace` (which would also reject front-face rules fixtures).
