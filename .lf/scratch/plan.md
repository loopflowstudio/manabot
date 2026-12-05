# MTG-764 — Preserve prepare-spell identity when copying a spell

## Outcome & demo

Copying a prepare spell on the stack preserves its prepare-spell rules identity (`from_prepared == true`) per CR 723.3d, including when copying from last known information after the original leaves the stack or when copying a copy. A stack copy still was never cast (CR 707.10): it emits no `GameEvent::SpellCast`, records no turn cast, clears `spent` mana, never re-triggers cast-only triggers such as `Codie, Ravenous Codex` (`TriggerCondition::Prepared`), and still drops casting-permission exit replacements such as flashback (`leave_stack = LeaveStack::Normal`, CR 702.34a).

Every shared projection — `Observation` (`StackObjectData.from_prepared`), v11 `stack::FROM_PREPARED`, Scene `ObjectNode.from_prepared`, Experience `StackEntryView.from_prepared`, Academy's `prepare spell` badge, and LLM text observation — reports the copy as a prepare spell without claiming the copy was cast.

**Headless acceptance check** (from repo root, after rebuilding the dev/release Python extension):

```sh
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run \
  --locked --profile ci --ignore-default-filter --test-threads 2 \
  -p managym -p managym-cards --test sos --test fra \
  --test experience_protocol_tests --test match_state_hash_tests \
  -E 'test(copying_a_prepare_spell_preserves_its_rules_identity) | test(fra::heartwood_mana_pays_its_prepared_spell) | test(fra::codie_copies_prepared_spells) | test(fra::twinned_vision_draws_two_only_when_cast_from_outside_hand) | binary(=experience_protocol_tests) | test(stack_identity_is_typed_while_legacy_serialization_is_preserved)') \
&& uv run --no-sync python -m pytest -q \
  tests/semantic/test_text_observation.py::test_prepare_spell_identity_does_not_imply_mana_was_spent_to_cast \
  tests/semantic/test_text_observation.py::test_every_observed_field_has_llm_text \
  tests/model/test_scene_prepared.py \
  tests/academy/test_experience_protocol.py
```

Confirm the nextest summary reports the SOS witness and the generated-schema comparison as run and passed. The full diff verifier is wider than this acceptance check and routes the shared-engine change to all card test roots.

## Vocabulary

One flag, two printed terms. Use each where it is true:

- **prepare spell** — what the object is: the inset spell of a preparation card on the stack, whether cast from a prepared copy or made by copying one (CR 723.3d). This is what `SpellOnStack.from_prepared` and every projection of it now mean. LLM text, Academy's badge and all field docs say "prepare spell".
- **prepared spell** — Codie's cast-time term ("whenever you cast a prepared spell"). Keep it only on `TriggerCondition::Prepared` and its `ability_description.rs` rendering, which read the flag at `GameEvent::SpellCast`. A prepare spell reaches the stack only by such a cast or by copying one, so at cast time the two terms coincide and one flag serves both.
- **`CastChoices.from_prepared`** (`managym/src/flow/game.rs`) stays a fact of the announced cast route. Its doc comment is already true; leave it.

## Shared mechanisms

**Prepare-spell identity on stack copies.** Owner: `SpellOnStack.from_prepared`, carried by `prepare_copy` like `profile` and `kicked`; `spent` and `leave_stack` are the cast facts it resets.

- XMage: `PrepareTest.copiedPrepareSpellRemainsPrepareSpell` (Double Vision copies Craft with Pride; both stack spells report `SpellAbilityType.PREPARE_SPELL`; two Treasures). Codie filters separately on `getCard() instanceof PreparedSpellCopy` inside a cast trigger.
- Forge: Codie is `Mode$ SpellCast | ValidCard$ Card.prepared`; no copy-identity regression found.
- Phase: `crates/engine/src/game/effects/prepare.rs` casts a fresh exile copy through the normal pipeline; no copy-identity regression found there.
- managym: one flag, no second "prepared spell" type, because nothing reads the cast-time term outside a `SpellCast` trigger. Directed test: `sos::copying_a_prepare_spell_preserves_its_rules_identity` (a cast-sorcery copy trigger standing in for Double Vision; both spells `from_prepared`, two Treasures).

## Source of truth & affected surfaces

- **Canonical state:** `SpellOnStack.from_prepared: bool` (`managym/state/src/stack_object.rs`), set from `CastChoices.from_prepared` in `managym/src/flow/zones.rs::push_spell_to_stack` when casting via `PlayKeyword::Prepared`, retained on `CopiableSpell.spell` in `spell_lki` (`zones.rs`), and preserved through `Game::prepare_copy` (`managym/src/flow/retarget.rs`).
  - Keeping the existing `from_prepared` field name preserves patch compatibility on the `0.3.x` published API (`managym/__init__.pyi`, `tests/public_api.json`), v11 column layout (`stack::FROM_PREPARED`), Scene node layout, `token_renames.rs`, and `Experience` wire keys.
  - Absent/false state means an ordinary (non-prepare) spell or an ability on the stack (`from_prepared` is omitted when false in JSON serialization).
  - Non-cast distinction for stack copies: `publish_copy` never emits `GameEvent::SpellCast` or pushes to `turn.casts`; `prepare_copy` clears `spell.spent = spell.spent.without_mana()` and resets `spell.leave_stack = LeaveStack::Normal`; all `spell.cast_from` readers (`Condition::CastFrom`, `cast_from_owners_hand`, `ZoneEntry.cast_from`, `cast_from_graveyard`, `event_origin`) already exclude stack copies via `is_card()`/`card_of()` or by running only on `GameEvent::SpellCast`.
- **Consumers updated or verified:**
  - **Engine copy path:** `managym/src/flow/retarget.rs::prepare_copy` — remove `spell.from_prepared = false;` and cite CR 723.3d alongside CR 707.10 / 702.34a.
  - **Triggers:** `managym/src/flow/triggers.rs` (`TriggerCondition::Prepared`) — already gates on `GameEvent::SpellCast`, so copies never re-trigger Codie; update doc comment in `managym/state/src/ability.rs`.
  - **Ability coverage:** `managym/src/flow/ability_coverage.rs::coverage_stack` — copied prepare spells now count as `AbilityKind::Prepared` (matching how copied Adventures/Omens count under their inset kind).
  - **Observations & policy inputs:** `managym/src/agent/observation.rs`, `observation_encoder.rs` (v11 `stack::FROM_PREPARED`), `observation_json.rs`, `managym/src/scene/{mod,choices}.rs` (both live stack copies and pending copies during `Decision::Retarget`) — all already forward `SpellOnStack.from_prepared` directly; no layout/width/vocabulary change. Update doc comments in `observation.rs` and `managym/__init__.pyi`.
  - **Experience protocol & Academy:** `managym/src/experience.rs` (`StackEntryView.from_prepared`), `protocol/experience-v1.schema.json` (must match `schemars` byte-for-byte), `managym/experience.py`, `managym/experience_projection.py`, `academy/ui/src/lib/types.ts`, `academy/ui/src/lib/board/view.ts` (`stackProvenance` renders the badge for `from_prepared: true`; change its text from `'prepared'` to `'prepare spell'` and its doc comment, which today says copies are not). Update comments/schema description; no wire-format break.
  - **LLM text observation:** `manabot/semantic/text_observation.py` — render `item.from_prepared` as `"prepare spell"` instead of `"cast from a prepared copy"` (see Vocabulary); update the field-coverage phrase in `tests/semantic/test_text_observation.py` to match.
  - **State hash & replay:** `GameState::deterministic_hash` serializes `SpellOnStack`, so stack snapshots containing a copied prepare spell now include `"from_prepared": true`. No checked-in conformance receipt, Academy opening fixture, pinned pilot fixture, or `Engine Budget` workload casts a prepare spell (`Codie, Ravenous Codex` appears only in catalog listings), and no card definition changes, so catalog digest, conformance receipts, and `managym/perf/baseline.json` stay untouched.
  - **Docs (updated in `write-docs`):** `docs/engine.md` — updated the prepare-spell/flashback copy explanation and Scene Codie copy description with the Soul Tether + Codie example, `'prepare spell'` badge/text wording, and LKI/chained-copy preservation.
  - **External scenario ledger:** `managym/tests/fixtures/external_scenarios.jsonl` line 516 already maps `PrepareTest.java::copiedPrepareSpellRemainsPrepareSpell` (CR 723.3d) to `cards::sos::copying_a_prepare_spell_preserves_its_rules_identity`; removing `#[ignore]` activates it with no ledger edit needed.

## Boundaries & security

- Zero new fields, allocations, tensor columns, or vocabulary tokens; negligible runtime impact (removes one field overwrite in `prepare_copy`).
- No auth, secrets, outbound data, or untrusted external input changes; `lf security-review` is not required.
- Patch compatibility on `0.3.x` is verified with `uv run --no-sync python scripts/public_api.py check`.

## What goes

- Delete `spell.from_prepared = false;` and its obsolete comment in `managym/src/flow/retarget.rs`.
- Delete `#[ignore = "MTG-764: spell copies lose prepare-spell identity"]` on `copying_a_prepare_spell_preserves_its_rules_identity` in `managym/cards/tests/cards/sos.rs`.
- Delete the stale `"cast from a prepared copy"` text rendering and obsolete "copy is not prepared" assertions/comments across `manabot/semantic/text_observation.py`, `managym/cards/tests/cards/fra.rs`, `tests/semantic/test_text_observation.py`, `tests/model/test_scene_prepared.py`, `academy/ui/src/lib/board/view.test.ts`, and `docs/engine.md`.
- **Exclusions:** No renaming of `from_prepared` (breaks published API and stored checkpoints). No new "was_cast" column or wire field on stack objects (existing `SpellCast` event / `spent` / `is_card()` already preserve non-cast semantics for copies). No regeneration of conformance receipts, Academy opening fixtures, or engine performance baselines.

## Passes

- Pass 1, `2e52b8499a` from `b78df833042d78964c3419f453f1a119f37c372b`: retained prepare-spell identity on live, last-known and chained copies, preserved cast-only facts, and verified the same flag across policy and presentation surfaces. No further implementation pass.

## Verification

- The acceptance command above passed 12 Rust tests in 42.56 s including build and 32 Python tests in 12.81 s. The SOS witness ran and passed, and the checked-in Experience schema matched the Rust-generated bytes.
- `CARGO_BUILD_JOBS=2 cargo check --locked -p managym-cards` passed in 7.16 s. The CPython 3.13 dev extension built and installed atomically in 92.66 s. `uv run --no-sync python scripts/public_api.py check` matched the snapshot in 11.27 s. `npm test -- src/lib/board/view.test.ts` in `academy/ui` passed all 122 tests in 0.47 s. Rust formatting, Python lint and `git diff --check` passed.
- `uv run --no-sync python scripts/verify_plan.py plan --base b78df833042d78964c3419f453f1a119f37c372b` expanded this engine change to all 17 card targets and separate conformance, rules and engine checks. The full verifier run and its receipt are deferred to CI coverage to keep this pass on directed tests.

## Compress handoff

Tested commit `7d0b77a9d8`. The Craft with Pride scenario checks both spells directly and plays the two- and three-Treasure outcomes from one priority decision. Twinned Vision checks the library size immediately after each resolution.

- `cargo check --locked -p managym-cards` passed. One nextest build with `CARGO_BUILD_JOBS=2` passed all 51 selected tests. These included the 12 acceptance tests above, all 3 conformance tests, all 12 catalog `scryfall::` tests and all 24 engine `state_edit` tests.
- The Python acceptance cases, text label and observed-field checks, and full input-scale file passed together (47 tests). They used the extension built for `2e52b8499a`. The only subsequent changes outside scratch were to card tests and engine documentation.

## Publication checks

- After syncing to `main` at `7779223640`, 17 focused Rust checks passed, including the re-enabled XMage scenario, the upstream phasing witnesses, catalog conformance, and native Experience schema parity.
- With the extension rebuilt from the synced code, all 44 focused Python tests passed (Scene, text, Experience, and v11 named layout). The published API snapshot still matches. All 122 Academy board tests passed.
- A fresh seed-3 Craft with Pride replay cold-restored to its saved digest. Both viewers saw the copy and original with `from_prepared` set and mana spent of 0 and 1 respectively. Forking the copy in the live continuation made a third Treasure. This does not verify old replays recorded with the previous rules value.

## Deferred findings

- **Field name reads as a cast fact.** After this change `SpellOnStack.from_prepared` and its projections mean "is a prepare spell", while `CastChoices.from_prepared` still means "this cast uses the preparation grant". Renaming the published field is a `0.4.0` break (public API, v11 column, Scene node, Experience wire key); not approved here.
- **A cast prepare spell and its stack copy can look identical to a viewer.** Both are `is_copy` (the cast object is itself an exile copy) and both now carry `from_prepared`; only `mana_spent` and stack order differ, and a prepare spell cast for no mana loses the first. No current card reads "was cast" off a stacked instant or sorcery. Add a cast fact to the stack row when a card needs it.
- **Rule citation verified.** Preparation is rule 723 in the November 6, 2026 rules, matching the ledger. XMage's pinned test quotes the earlier numbering. The unrelated "end the turn" citation in `managym/state/src/ability.rs` was left alone. [Wizards' Comprehensive Rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.pdf)
