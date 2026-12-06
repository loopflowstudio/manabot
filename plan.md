# Plan: Retire `Condition::TargetDealtDamageThisTurn` onto `CardPredicate.dealt_damage_this_turn`

## Outcome & demo

`tla.sold_out` uses `Condition::TargetMatches(CardPredicate { dealt_damage_this_turn: true, ..Default::default() })` — the same predicate field introduced in MTG-712 (`fin.qutrub_forayer`) — and the redundant `Condition::TargetDealtDamageThisTurn` variant is deleted across `managym/state`, `managym/src`, and `managym/cards`, with its retired token classified in `token_renames.rs` so existing v11 checkpoints load cleanly and all mutable conformance receipts and Academy opening fixtures are refreshed in place.

**Release-profile and pre-PR acceptance check (deferred from implement):**
```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 --ignore-default-filter -E 'test(sold_out) | test(token_renames) | test(observability) | test(definitions)' && \
  ./scripts/record-conformance && \
  uv run --extra dev python scripts/refresh_academy_fixtures.py && \
  uv run --no-sync python -m pytest tests/model/test_pinned_pilot.py tests/model/test_checkpoint_binding.py tests/model/test_effect_vocabulary.py tests/academy/test_authored_match_authority.py tests/academy/test_authored_match_parity.py tests/infra/test_conformance_inventory.py tests/model/test_fdn_capacity.py tests/verify/test_shared_effect_transport.py -q
```
Pass bar: `sold_out_exiles_and_makes_a_clue_only_for_a_creature_dealt_damage_this_turn` passes on both undamaged and damaged-then-exiled targets; `RUL5_PARITY_OK` prints from `./scripts/record-conformance`; `test_pinned_pilot.py` and `test_champion_checkpoint_token_vocabulary_binds` pass without touching `tests/fixtures/pinned_pilot/v11/`; the recorded games that deal `Sold Out` (`tests/fixtures/fdn-stack-and-facts-capacity.jsonl`, `tests/fixtures/shared_effects/drill-270.json`) still replay to their asserted capacity counts now that its program is a five-token compound; and `uv run --no-sync python scripts/verify_plan.py run` is green.

## Source of truth & affected surfaces

**Canonical rules path (already implemented):**
- `CardPredicate.dealt_damage_this_turn` ([predicate.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/state/src/predicate.rs#L218)) + `Condition::TargetMatches(CardPredicate)` ([ability.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/state/src/ability.rs#L857)).
- Resolution in [statics.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/flow/statics.rs#L2463-L2474) already dispatches `Target::Permanent(id)` through `with_permanent_or_lki` to `permanent_matches_predicate` (live: `permanent.damage_history.taken_this_turn()`) and `lki_matches_predicate` → `matches_departure` (departed: `lki.dealt_damage_this_turn`, [layers.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/flow/layers.rs#L4260,L4386,L4417)).
- Absent/non-permanent primary target returns `false` on both live and LKI paths, matching the retired variant.
- `Condition::needs` returns `Needs::FRAME` (since `Needs::predicate` is empty for `{ dealt_damage_this_turn: true, ..Default::default() }`), matching the retired variant.
- `ReadSet` ([layers.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/flow/layers.rs#L847)) and heuristic impact ([impact.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/agent/heuristic/impact.rs#L1181-L1251)) already handle `CardPredicate.dealt_damage_this_turn`.

**Consumers updated:**
- **Card definition:** [tla.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/cards/src/tla.rs#L8412) — rewrite `tla.sold_out` to `Condition::TargetMatches(CardPredicate { dealt_damage_this_turn: true, ..Default::default() })`.
- **Doc comment accuracy:** [ability.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/state/src/ability.rs#L855-L857) — update `Condition::TargetMatches` doc comment from "is still a permanent" to note that departed targets are checked against last known information.
- **Ability description:** [ability_description.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/agent/ability_description.rs#L1107-L1114) — `tla.sold_out`'s generated condition text shifts from `"that target was dealt damage this turn"` to `"that target is a permanent that was dealt damage this turn"` via the existing `Condition::TargetMatches` + `predicate_description` arms. No test or vocabulary entry pins the old string.
- **Checkpoint token ledger:** [token_renames.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/cards/token_renames.rs) — classify `(Variant, "Condition::TargetDealtDamageThisTurn", None)` in `TOKENS` and add a directed unit test.
  - Probe confirmed both `tests/fixtures/pinned_pilot/v11/pilot.safetensors` and `tests/fixtures/checkpoint-vocabulary-tla-fdn-champion-u800.json` contain `(Variant, "Condition::TargetDealtDamageThisTurn")` in `record_token_keys`, neither contains `(Structure, "/Condition::TargetDealtDamageThisTurn")` (`serialize_unit_variant` never emitted a closing token), and neither has any `record_name_keys` entry for it.
  - Successor is `None` (not `Some("Condition::TargetMatches")`) because `Condition::TargetMatches` already has its own learned vector in stored checkpoints and the replacement is a multi-token compound.
  - No `record_vocabulary.rs` additions are needed: `Condition::TargetMatches`, `/Condition::TargetMatches`, `CardPredicate`, `/CardPredicate`, and `dealt_damage_this_turn` are already live in `PROGRAM_VOCABULARY`.
- **Mutable receipts & Academy opening fixtures (catalog `content_digest` moves):**
  - `conformance/semantic-kernel-w17-v6/evidence.json`
  - `conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0.json`
  - `conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json`
  - `managym/academy/fixtures/{choice-navigation,convoke-demo,learn-demo,precision-demo,precision-mana-demo}-opening-v1.json`

## Boundaries & security

- **Pinned pilot (`tests/fixtures/pinned_pilot/v11/`):** Probe confirmed the old TLA pinned pilot (`u1952`) was removed in #612 (`916a75ab19`). The sole pinned pilot on `main` is `v11`, whose decks are `Gray Ogre`/`Mountain` vs `Badgermole Cub`/`Forest` (no `Sold Out`) and whose weights are world-bound (`rebind_program_tokens` retains retired rows verbatim for stored programs). Therefore **no pinned-pilot break or re-recording is required**. If `test_pinned_pilot.py` unexpectedly fails, diagnose the binding regression rather than re-recording.
- **State hash (`MATCH_STATE_HASH_VERSION`):** Keep at `47` in [hash.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/state/hash.rs#L31). Removing a dead enum variant leaves encoding byte-identical for all remaining state values, and `CanonicalMatchState` already hashes `content_digest`.
- **Public Python API / wire protocol / observations:** Unchanged (`Permanent.dealt_damage_this_turn` column 36, `ObjectLki.dealt_damage_this_turn`, `experience-v1`, `tests/public_api.json` stay untouched).
- **Host/build safety:** Run Cargo and Maturin builds sequentially with `CARGO_BUILD_JOBS=2` and `--test-threads 2`.
- **Security:** Pure internal rules-AST refactor; no auth, secrets, outbound data, or untrusted input surface changes. `lf security-review` is not needed.

## What goes

**Deleted symbols & match arms (same change):**
- `Condition::TargetDealtDamageThisTurn` variant in [ability.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/state/src/ability.rs#L858-L861) and its `Condition::needs` arm ([ability.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/state/src/ability.rs#L1176)).
- `Condition::TargetDealtDamageThisTurn` evaluation arm in [statics.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/flow/statics.rs#L2593-L2606).
- `Condition::TargetDealtDamageThisTurn` text arm in [ability_description.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/src/agent/ability_description.rs#L1114).
- `Condition::TargetDealtDamageThisTurn` arm and witness in [observability.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/cards/tests/cards/observability.rs#L1922,L2006).
- `"TargetDealtDamageThisTurn"` tag in `TargetAudit::read_name` ([definitions.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/cards/tests/cards/definitions.rs#L953)), and swap the intervening-if test witness on [definitions.rs](file:///Users/jack/src/manabot.76bfbf-retire-condition-targetdealtdama/managym/cards/tests/cards/definitions.rs#L1216) to `Condition::TargetControlledByYou`.

**Exclusions (do not touch):**
- Frozen receipts (`conformance/public-commitment-parity-w17-v1/`, `conformance/public-commitment-parity-w17-v2/`), historical Academy fixtures (`managym/academy/fixtures/*-w17*.json`), `tests/fixtures/checkpoint-vocabulary-tla-fdn-champion-u800.json`, and `tests/fixtures/pinned_pilot/v11/`.
- `Permanent.dealt_damage_this_turn`, `ObjectLki.dealt_damage_this_turn`, observation column `DEALT_DAMAGE_THIS_TURN`, and `CardPredicate.dealt_damage_this_turn` — all live and required.

## Passes

- **Pass 1 complete at `e6128fe62a`.** Migrated Sold Out, retired the old checkpoint token, and refreshed all three active receipts and five opening fixtures with a dev-profile extension. Six focused Rust tests and 19 focused Python tests passed (including the unchanged pinned pilot, champion vocabulary and capacity fixtures). Semantic conformance checked 14 cases and 2,596 Commands, and Academy parity reported `RUL5_PARITY_OK` for 174 Commands. The active receipts changed only digest values. Full suites, release-profile confirmation, and `scripts/verify_plan.py run` remain for pre-PR review or CI.

- **Concept review 1 (built): advance.** No review target open. Reran the directed Sold Out and ledger tests, plus `tests/verify/test_native_buffer_capacities.py` and `tests/model/test_fdn_capacity.py` (33 passed); the former replays `tests/fixtures/tla-pilot-action-capacity.jsonl`, which deals Sold Out and was not in pass 1's list.

## Deferred findings

- Release-profile `./scripts/record-conformance`, `scripts/verify_plan.py run` and the full Rust/Python suites are unrun; receipts were written from a dev-profile build. For CI or `ship-review`.

- `Condition::TargetMatches` text reads "that target is a …" even when the question is asked after the target left (Sold Out: "that target is a permanent that was dealt damage this turn"). Fix belongs in the shared rendering arm in `ability_description.rs`, not a per-card case. Note only.
- Checkpoints trained before this change lose the learned vector for Sold Out's condition (successor `None` is correct; `Condition::TargetMatches` already owns one). Note only.
- `Condition::TargetControlledByYou` stays: control is a relation to the asker, not a `CardPredicate` characteristic.
