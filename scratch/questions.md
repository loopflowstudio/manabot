# MTG-616 open choices (taken headlessly; ship-review should confirm)

1. Five `DefinitionKind`s plus `fixture: bool` on `CatalogRow`, not a `Fixture` kind (concept review finding 1).
2. Fixture back faces (`Tidal Haven`, `Kelp Warden`) stay in `name_candidates()` this Task; removing them shifts naming rows and is deferred.
3. `PoolDefinition` gains published `kind` / `fixture` keys. Reversible until the next release; after that the literal spellings are public API.
4. `CardSets.meld_results` (added by parent MTG-585) changes to return authored data. Alternative: keep the signature and assert at registration.
