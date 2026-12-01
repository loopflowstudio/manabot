# MTG-624 open choices (headless; recommended directions taken)

- Field naming `source_relation: Option<SourceRelation>` and variant names become learning tokens; renaming later needs token_renames.rs entries. Chosen over `source_relations: Vec<_>` and over field name `source` (already a field token with other meanings).
- Release fallback for a rules-verb predicate that reads a source: fail the whole predicate. Alternative: panic in release too, so training stops rather than misplays. Passed over: aborts Academy games/rollouts for a fault debug CI catches.
- The refactor carries source identities in derived static permissions and land-type overwrites. Pending choices and sampling constraints that run independently of an ability keep checked rules predicates and are covered by the catalog audit.
- Departed sources supply their last known name. Existing departure records carry no entry choice, so a chosen-value relation can read a live or prospective choice only. No authored predicate uses a departed source's entry choice. Supporting that case would require retaining the choice in last known information.
- Reused the Rust libraries from the wheel build for local conformance, card tests and benchmark digests. Paired Engine Budget timing runs in CI.
- The local focused engine tests kept debug assertions enabled with test optimization and debug symbols set to zero.
- Code-stage concept review Q1: verb layer as one verb per candidate kind taking `Asker` (option a, recommended) rather than three renamed verbs (b) or findings-only fixes (c). Reversible; Pass 4 builds (a).
- Code-stage review Q2: stores that dropped the source (`LoyaltyAtInstantSpeed`, `combat_attackers`, `ZoneSelection`, pending decisions) are audited, not changed, in this Task.
