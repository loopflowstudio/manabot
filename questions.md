# Assumptions & reversible choices (kickoff)

1. **Where the differential checkers live and how they stay zero-cost in release**: Placed in `managym/src/conformance/differential.rs` alongside `invariants.rs`, `bounded.rs`, and `coverage.rs`. `Game::step`, Python bindings, `VectorEnv`, and benchmarks never call `conformance`, so release runtime overhead is strictly zero while both `cargo test` and the `semantic_conformance` CLI exercise the checks.
2. **Sampling cadence in `bounded::fuzz`**: Run `check_history_views` on every step via `invariants::check` (linear scan, <0.1 ms/step), and run the clone-based active mutation probes (`check_noop_write_silence` and `check_replacement_and_prohibition_invariants`) on every 16th step plus initial/final state during `fuzz` so fuzz cases stay fast and deterministic without perturbing live RNG or failure receipts.
3. **Non-event-backed turn counters**: Counters without dedicated `EventLedger` events (`exhaust_abilities_activated`, `equip_abilities_activated`, `warped_this_turn`, `crewed_this_turn`, `lands_played`) are excluded from exact ledger recomputation rather than adding new `GameEvent` variants that would change serialized event streams and frozen replay digests.
4. **`evidence.json` stability**: Keep `build_evidence`'s `property_checks` list unchanged unless frozen replay traces genuinely change from a rules fix, preserving deterministic replay digests per the task brief.

# Concept review (plan pass)

5. **Probes run from `run_case`, not only `fuzz`**: taken so persisted failure receipts replay the failure and coverage boards feed the probes. Costs one `Game` clone per 16 steps in coverage runs; revert to a fuzz-only hook if coverage wall time moves noticeably.
6. **No-op silence compares the whole `Checkpoint`, state hash included**: stricter than counting events. If a rules-correct no-op legitimately moves `state_hash`, list it as a named exception with its CR reason.
7. **For a person, not blocking**: should rule-supplied replacements get a namespace in `ReplacementId` (changes serialized `OrderReplacement` candidates), and should `Game::emit` become the single history reducer (needs ledger events for crew/land-play/exhaust/equip/warp, changing frozen digests)? This Task keeps both shapes and fixes only the index.


# History fold (implementation)

8. **Combat-hit snapshots are not in the ledger.** Check the exact ordered first occurrences of (recipient, source appearance), then check that every extra distinct snapshot corresponds to another committed hit in order. Do not read current or departure characteristics as if they were recorded at hit time. No new wire fields.
9. **Spell casts have independent retained facts.** Derive the profile and paid mana from the exact live stack row or `SpellLki`, rather than trusting the cast accumulator, current card face or the event's own spend delta.
