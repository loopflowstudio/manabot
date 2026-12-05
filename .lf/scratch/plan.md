# MTG-764 — Preserve prepare-spell identity when copying a spell

## Outcome & demo

Copying a prepare spell on the stack preserves its prepare-spell rules identity (`from_prepared == true`) per CR 723.3d, including when copying from last known information after the original leaves the stack or when copying a copy. A stack copy still was never cast (CR 707.10): it emits no `GameEvent::SpellCast`, records no turn cast, clears `spent` mana, never re-triggers cast-only triggers such as `Codie, Ravenous Codex` (`TriggerCondition::Prepared`), and still drops casting-permission exit replacements such as flashback (`leave_stack = LeaveStack::Normal`, CR 702.34a).

Every shared projection — `Observation` (`StackObjectData.from_prepared`), v11 `stack::FROM_PREPARED`, Scene `ObjectNode.from_prepared`, Experience `StackEntryView.from_prepared`, Academy's `'prepared'` badge, and LLM text observation — reports the copy as a prepared spell without claiming the copy was cast.

**Headless acceptance check** (from repo root, after rebuilding the dev/release Python extension):

```sh
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run \
  -p managym -p managym-cards \
  --test sos --test fra --test experience_protocol_tests --test-threads 2 \
  -E 'test(copying_a_prepare_spell_preserves_its_rules_identity) | test(fra::heartwood_mana_pays_its_prepared_spell) | test(fra::codie_copies_prepared_spells) | test(experience_protocol)') \
&& uv run --no-sync python -m pytest -q \
  tests/semantic/test_text_observation.py -k "prepared or field_coverage" \
  tests/model/test_scene_prepared.py \
  tests/academy/test_experience_protocol.py
```

And full diff verification via `uv run --no-sync python scripts/verify_plan.py run`.

The filters match by substring. Confirm the nextest summary reports the `sos` test as run and passed: an exact-name filter that matched nothing would leave the other filters green.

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

### Pass 1 — Preserve `from_prepared` on stack copies and align all consumers, docs, and witnesses

1. Update `managym/src/flow/retarget.rs::prepare_copy` to retain `spell.from_prepared` per CR 723.3d while keeping `spent` cleared and `leave_stack` reset to `Normal`.
2. Update doc comments and schema description in `managym/state/src/stack_object.rs`, `managym/state/src/ability.rs`, `managym/src/agent/observation.rs`, `managym/__init__.pyi`, `managym/src/experience.rs`, `protocol/experience-v1.schema.json`, `managym/experience.py`, `academy/ui/src/lib/types.ts`, `academy/ui/src/lib/board/view.ts`, and `docs/engine.md`.
3. Update `manabot/semantic/text_observation.py` to emit `"prepare spell"` for `item.from_prepared`, and Academy's `stackProvenance` badge to `'prepare spell'`. Leave `ability_description.rs`'s "(a prepared spell)" and `CastChoices.from_prepared`'s doc alone.
4. Un-ignore `cards::sos::copying_a_prepare_spell_preserves_its_rules_identity` and add directed assertions/witnesses covering:
   - non-cast invariants on the copy (`spent.total() == 0`, cast count == 1, no cast trigger re-fire);
   - LKI copy after the original prepare spell is countered (`from_prepared == true`, `spent.total() == 0`);
   - chained copy of a copied prepare spell (`from_prepared == true`);
   - flashback copy control (`leave_stack == Normal`, `flashback == false`).
5. Update `managym/cards/tests/cards/fra.rs`, `tests/semantic/test_text_observation.py`, `tests/model/test_scene_prepared.py`, and `academy/ui/src/lib/board/view.test.ts` to assert CR 723.3d behavior and non-cast mana-spent separation.
6. Rebuild the native extension, run `cargo fmt --manifest-path managym/Cargo.toml --all --check`, run the headless acceptance check, `scripts/public_api.py check`, `academy/ui` unit test (`view.test.ts`), and `scripts/verify_plan.py run`.

## Deferred findings

- **Field name reads as a cast fact.** After this change `SpellOnStack.from_prepared` and its projections mean "is a prepare spell", while `CastChoices.from_prepared` still means "this cast uses the preparation grant". Renaming the published field is a `0.4.0` break (public API, v11 column, Scene node, Experience wire key); not approved here.
- **A cast prepare spell and its stack copy can look identical to a viewer.** Both are `is_copy` (the cast object is itself an exile copy) and both now carry `from_prepared`; only `mana_spent` and stack order differ, and a prepare spell cast for no mana loses the first. No current card reads "was cast" off a stacked instant or sorcery. Add a cast fact to the stack row when a card needs it.
- **CR section numbers disagree across sources.** The scenario ledger files preparation under 723.3x (27 rows); `managym/state/src/ability.rs` cites CR 723.1 for "end the turn"; XMage's `PrepareTest` comments quote preparation rules as 722.3. Cite 723.3d as the ledger does and check the current Comprehensive Rules before landing; one of the existing citations is stale.
