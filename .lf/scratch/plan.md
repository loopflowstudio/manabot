# MTG-240: Apply keyword grants and removals in layer timestamp order

## Outcome

Keep Layer 6 keyword grants and removals in dependency and timestamp order, preserve attachment ability acquisition order across renewal, and show the same effective keywords across every projection. Do not coalesce `EffectRecords` or change published APIs, schemas, card definitions, catalog tokens, frozen evidence, or performance baselines.

## Passes

1. **Done in `7798d1545d` (start `e3d4eab139`).** The base failed after reattachment for inverted Rune/Hammer slots, a live Hammer copy, and an entry keyword counter. Slot reuse is not modeled and Copy Artifact is an entry replacement, so the witnesses use a storage permutation and an expiring copy record. Debug rules/KHM passed 66 tests in 40.0 s, Scene passed 9 in 47.3 s, and Rust format and whitespace checks passed. The diff verifier preview selects all 17 card roots plus other suites, so the unrestricted verifier run and CI-scale gates were deferred under the implement step's narrow-only instruction. See `questions.md` for details.
2. **Next: Python observation parity.** In `tests/verify/test_shared_effect_transport.py`, drive real catalog cards: equip Colossus Hammer (removes flying), enchant the Hammer with Rune of Flight (restores flying), then resolve Emerald Charm's third mode (removes flying until cleanup). Before cleanup, check that Observation, v11 `observation_arrays`, `capture_text_decision`, and `managym/experience_projection.py` show no flying and retain the active `LoseKeywords` shared record. After cleanup, check restored flying and no temporary record. Use the scenario fixtures in `tests/fixtures/representation.py`; keep a live next-turn decision with native trivial skipping on. Rebuild and atomically install a matching dev extension from `managym/` using the development verifier command as the reference in `docs/development.md`. Run the directed Python test and `uv run --no-sync python scripts/public_api.py check`, leaving unrestricted Rust suites, the release build and Engine Budget to CI.

## Deferred findings

- An entry keyword counter retains `Permanent.id` after its attachment renews. The v11 timestamp rank only sees the renewed timestamp and explicit placement entries. No catalog card currently enters as an attachment with a keyword counter. The first such card should preserve the implicit timestamp in `keyword_counter_timestamps` when `Game::attach` renews the permanent timestamp.
- Only `Game::attach` renews `Permanent.timestamp` today. Face changes and transforms (CR 613.7f/g) are outside this diff.

## User docs

- `docs/engine.md` under “Layer 6 keyword timestamps”
- `managym/README.md` under “Types and abilities during entry”
