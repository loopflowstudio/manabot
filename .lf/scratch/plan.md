# MTG-240: Apply keyword grants and removals in layer timestamp order

## Outcome

Keep Layer 6 keyword grants and removals in dependency and timestamp order, preserve attachment ability acquisition order across renewal, and show the same effective keywords across every projection. Do not coalesce `EffectRecords` or change published APIs, schemas, card definitions, catalog tokens, frozen evidence, or performance baselines.

## Passes

1. **Done in `7798d1545d` (start `e3d4eab139`).** The base failed after reattachment for inverted Rune/Hammer slots, a live Hammer copy, and an entry keyword counter. Slot reuse is not modeled and Copy Artifact is an entry replacement, so the witnesses use a storage permutation and an expiring copy record. Debug rules/KHM passed 66 tests in 40.0 s, Scene passed 9 in 47.3 s, and Rust format and whitespace checks passed. The diff verifier preview selects all 17 card roots plus other suites, so the unrestricted verifier run and CI-scale gates were deferred under the implement step's narrow-only instruction. See `questions.md` for details.
2. **Done in `3411731691` (start `77c69976d4`).** A real Hammer/Rune/Charm sequence in `tests/verify/test_shared_effect_transport.py` checks that Observation, v11 rows, captured text, and the experience projection lose flying with the temporary record and restore it at cleanup, with trivial skipping on. The pass verifier passed 13 tests in 2.986 s on the rebuilt dev extension, and the public API snapshot matched. Unrestricted Rust suites, release build and Engine Budget remain for CI.

3. **Done in `958e5a94ca` (start `e4584c1763`).** Granted statics use the host permanent's own timestamp even while a copy is active, as documented in `docs/engine.md`. The Hammer/Rune/Charm regression failed before the fix and now holds flying off until cleanup. Seven directed timestamp tests and both KHM Rune reattachment tests passed. The full verifier and CI-scale gates remain deferred. See `questions.md` for commands and elapsed times.

## Deferred findings

- An entry keyword counter retains `Permanent.id` after its attachment renews. The v11 timestamp rank only sees the renewed timestamp and explicit placement entries. No catalog card currently enters as an attachment with a keyword counter. The first such card should preserve the implicit timestamp in `keyword_counter_timestamps` when `Game::attach` renews the permanent timestamp.
- `CopyData` in `managym/src/agent/observation.rs` reports `copy_timestamp.unwrap_or(permanent.timestamp)` while layers reads `unwrap_or(p.id)` for the same fact. The diff does not edit it and changing it moves an observed value.
- Only `Game::attach` renews `Permanent.timestamp` today. Face changes and transforms (CR 613.7f/g) are outside this diff.

## User docs

- `docs/engine.md` under “Layer 6 keyword timestamps”
- `managym/README.md` under “Types and abilities during entry”
