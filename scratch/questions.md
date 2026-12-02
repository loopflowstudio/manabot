# MTG-616 open choices (taken headlessly; ship-review should confirm)

1. Five `DefinitionKind`s plus `fixture: bool` on `CatalogRow`, not a `Fixture` kind (concept review finding 1).
2. Fixture back faces (`Tidal Haven`, `Kelp Warden`) stay in `name_candidates()` this Task; removing them shifts naming rows and is deferred.
3. `PoolDefinition` gains published `kind` / `fixture` keys. Reversible until the next release; after that the literal spellings are public API.
4. `CardSets.meld_results` (added by parent MTG-585) changes to return authored data. Alternative: keep the signature and assert at registration.
5. The extension always returns `kind` and `fixture`. The stub marks them `NotRequired` so the patch release still accepts caller-constructed `PoolDefinition` dictionaries with the previous shape.
6. Concept review (016220ccd) Q3: fix the Academy card-art sort here (3a, taken). Passed over: keep it deferred.
7. Expose read-only Rust catalog rows for both lookup and iteration. The two field-specific Rust accessors existed only on this branch. Python retains its published pool fields.

Ship review, headless: 1a keeps the two fixture names so recorded name-choice indices and group boundaries still resolve. 2a keeps Ragnarok’s existing name binding. Removing the naming offers or changing the binding would need its own compatibility work, and this run established no play or evaluation problem that warrants filing either Task.
