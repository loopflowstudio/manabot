# Open choices (headless defaults taken; see plan "Design decisions")

- F1/F15: new cost parts go in `ActivatedAbilityDefinition.costs` only when the
  flag bag cannot express them. Alternative: all new FRA parts in `costs`.
- F3: kept `hybrid: Vec<[Color;2]>`, added `monocolored_hybrid`; both announced
  at CR 601.2b. Alternative: one `HybridPip` list (moves hybrid digests).
- F6: adopt `token_renames.rs` entries for Flashback, EntersTappedUnlessControls,
  Half, DistinctManaValues, CastFromHandWithoutManaCost, AttacksDespiteDefender.
  These serialized names are hard to undo once shipped.
- F8: outside-game selection domain (Learn + Extrapolate) in scope.
- F14: Molten Tide as a delayed triggered mana ability, not a player record.
