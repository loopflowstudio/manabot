# Headless design choices — 3ad017

1. **Omit `token_renames.rs` entries:** The task brief anticipated `token_renames.rs` mappings, but probing `tokens.rs`, `record_vocabulary.rs`, and `manabot/policy/binding.py` confirmed zero tokens leave `PROGRAM_VOCABULARY` (all emitted fields/variants stay live, and `Effect` does not derive `serde::Deserialize`). Verified in Pass 2 via `test_checkpoint_binding.py` and `test_pinned_pilot.py`.
2. **Drop redundant `targeting` / `TargetClause` wrappers on the 10 counter-tax spells:** Mirrors `Effect::Counter` and commit `29ab1f4cb2` ("Player-only effects take their player directly as a PlayerSelector"); `Effect::target_spec()` infers the exact same single target requirement.
3. **Keep `triggers.rs:2098` `PermanentTargeted | PlayerTargeted` context capture as-is:** Avoids changing `trigger_event_label` stack text for unrelated `BecomesTargeted` triggers (e.g., Stormchaser Drake).
