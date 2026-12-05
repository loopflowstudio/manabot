# Prevent unregistered DefinitionRef tokens from copy_overrides_faces and runtime object_row serialization (MTG-746)

- **Task:** `c7554d` (MTG-746)
- **Base revision:** `31a2adc5c38708c89a263eeeb1b82916ee65518b`
- **Wave:** `engine` (`.lf/wave/engine/GOAL.md`)

## User-visible outcome

Self-play training runs (`fra-vow`, `curriculum-s2-vow`, and any matchup with double-faced copy effects), v11 `policy.prepare(batch)`, debug Rust builds (`TokenWriter::into_rules_tokens`), and Scene projections no longer crash or panic when a transforming or modal double-faced card (such as `Mirrorhall Mimic`, `Glasspool Mimic`, or `Delver of Secrets`) copies a single-faced creature, another DFC, a token, a face-down manifest, or a renamed creature and then departs to LKI, enters a pending token-copy batch, or receives a duration `Modification::Copy`.

Existing v11 checkpoints (including `fra-vow@40903`, `curriculum-s2-vow@40902`, and the pinned pilot) admit the fixed engine output with zero vocabulary changes or checkpoint rebinding.

## Done when

From the brief: transforming/modal DFC copies of single-faced cards, other DFCs and tokens never emit an unregistered `DefinitionRef` or panic; every runtime `DefinitionRef` path is audited; Rust tests cover `object_row`/`copiable_values` across single-faced, DFC and token targets through `missing_program_tokens`; a Python v11 `policy.prepare` regression test reproduces Mirrorhall Mimic copying Stitched Assistant and exploiting itself.

- `ContentPack::object_row` returns `back_face: None` whenever `card.copy_overrides_faces()` is true; otherwise unchanged (catalog back-face name only for front-face-up transforming objects).
- The Rust tests and the Python test in `## Review targets` pass, along with the existing consumers `tests/model/test_effect_vocabulary.py`, `tests/model/test_pinned_pilot.py`, `managym/cards/tests/cards/{dsk,vow}.rs`, `managym/tests/rules/cr_202_mana_cost.rs` and `scripts/verify_plan.py run`.

## Review targets

The next concept review passes when all of these hold:

1. The `card.name.clone()` branch is gone from `ContentPack::object_row`; its doc comment says the back face is named "on a transforming object's front face, unless a copy covers both faces".
2. One table test on `object_row` + `catalog_copiable_row`. Hosts: Mirrorhall Mimic (transforming), Glasspool Mimic (modal) and Delver of Secrets under a duration `Modification::Copy`. Targets: Stitched Assistant (single-faced), `token.zombie`, a face-down manifest, Cecil, Dark Knight (front face) and Cecil, Redeemed Paladin (back face). Asserts `back_face == None` for all 15 pairs. The single-faced card, registered token and back-face targets match their catalog rows. The front-face and manifest targets take the inline path. Both an uncopied Cecil and a transforming token copy of Cecil keep `back_face == Some("Cecil, Redeemed Paladin")`.
3. One debug-build v11 writer run (`copiable_values` on a departed LKI frame) for a Mimic that copied Stitched Assistant and for one that copied `token.zombie`. Both produce empty `missing_program_tokens` and no panic. These are the two failure shapes: an unregistered reference, and a name with no catalog row.
4. One Scene projection of a DFC under a copy of a token projects without `SceneReadError`.
5. `tests/model/test_copy_override_vocabulary.py` has one test. Mirrorhall Mimic copies Stitched Assistant, exploits itself and reaches the `Scry 1` decision with the departed copy LKI in the frame. `encode_observation_batch` and v11 `ActorCritic.prepare(batch)` (`record_vocabulary="catalog"`) then succeed. It has no forward pass and no companion token test, because the Rust test in target 3 covers tokens.
6. No catalog-invariant test over `Token`/`Emblem`/`MeldResult`/`BackFace` rows. No change to `record_vocabulary.rs`, `test_effect_vocabulary.py`, `content_digest` or the token-embedding row count.

## Root cause and de-risked audit

### 1. Primary defect in `ContentPack::object_row`

In `managym/src/cards/content_pack.rs:651-669`:

```rust
back_face: self
    .transforming_faces(card)
    .filter(|faces| !faces.back_up)
    .map(|faces| {
        if card.copy_overrides_faces() {
            card.name.clone()
        } else {
            faces.back.1.name.clone()
        }
    }),
```

When a front-face-up transforming or modal DFC has `copy_overrides_faces() == true` (`managym/state/src/game_object.rs:1066-1068`: `form_faces().is_some() && backing().is_some() && copy().is_some()`), `object_row` populates `ObjectDefinition.back_face` with `card.name` (the copied target's name):

1. `catalog_copiable_row` (`managym/src/cards/content_pack.rs:695`) rejects the catalog match because `row.definition.back_face != values.definition.back_face` (`None != Some("Stitched Assistant")`), forcing `effect_execution::copiable_values` (`managym/src/agent/effect_execution.rs:1146-1150`) onto its `append_definition(&values.definition)` fallback.
2. `TokenWriter::serialize_str` (`managym/src/cards/tokens.rs:518-520`) treats `"back_face"` (in `CARD_NAME_FIELDS`) as a `TokenKind::DefinitionRef` via `pack.definition_id(value)`:
   - For any of the ~1,756 single-faced or front-face cards not referenced in printed card programs (e.g., `vow.stitched_assistant`), this emits an unregistered `(TokenKind::DefinitionRef, id)` token, crashing v11 `policy.prepare(batch)` (`managym/src/policy_input/admission.rs:404-412`, `managym/src/policy_input/projection/records.rs:36-41`) and panicking in debug `TokenWriter::into_rules_tokens()` (`managym/src/cards/tokens.rs:371-385`).
   - For any token (`token.zombie`, etc., indexed in `tokens_by_key` rather than `cards_by_name`), face-down manifest (`name == ""`), or renamed creature (`"Legitimate Businessperson"`, `"Humble Merchant"`), `pack.definition_id(value)` returns `None`, causing `ContentError` and an immediate panic in release and debug (`effect_execution.rs:1149`) as well as `SceneReadError::projection` in Scene (`managym/src/scene/mod.rs:654`, `managym/src/scene/replacements.rs:82`).
3. `Glasspool Mimic` (`managym/cards/src/znr.rs:300`, a modal DFC with `EntersAsCopy`) and any DFC hit by `Effect::BecomeCopy` (`managym/src/flow/resolution.rs:3251-3264`, permanent or duration) hit the same path.

### 2. Exhaustive audit of runtime `TokenKind::DefinitionRef` paths

Probed `catalog_tokens(default_content_pack())` on `31a2adc5c3`:
- **Catalog inventory:** 1,935 total rows, 179 printed `DefinitionRef`s. **Zero** `DefinitionKind::BackFace`, `Token`, `Emblem`, or `MeldResult` rows are absent from `catalog_tokens()`'s `DefinitionRef` set. The 11 referenced `DefinitionKind::Card` rows are the printed meld/named cards (`Ancestral Anger`, `Bride's Gown`, `Fang, Fearless l'Cie`, `Graf Rats`, `Groom's Finery`, `Hare Apparent`, `Huntmaster of the Fells`, `Midnight Scavengers`, `Sphinx's Approach`, `Vanille, Cheerful l'Cie`, `Wretched Throng`).
  - The brief mentions "4 FRA land back faces absent from printed def_refs". On `31a2adc5c3`, `managym/cards/src/fra.rs` defines no `back_face` rows, and every `BackFace` row appears among the printed `DefinitionRef`s. The brief's premise is stale, and nothing needs to change.

Audited all 7 `DefinitionRef`-emitting field names in `TokenWriter::serialize_str` (`managym/src/cards/tokens.rs:516-524`):

| Field | Serialized structs/enums | Runtime risk & verdict |
| --- | --- | --- |
| `back_face` (`CARD_NAME_FIELDS`) | `DefinitionWire.back_face` (`managym/state/src/card.rs:2347`) | **Broken in `ContentPack::object_row` when `copy_overrides_faces()` is true.** Fixed by setting `back_face: None` when `copy_overrides_faces()` is true. When false, `transforming_faces` always originates from `ContentPack::catalog_faces` -> `back_face_row`, so `faces.back.1.name` is always a catalog `DefinitionKind::BackFace`. `decision_memory.rs:430` uses `ObjectDefinition::face` (`back_face: None`). |
| `token_name` | `Effect::CreateTokens`, `Effect::CreateTokenAndAttach`, `ReplacementEffect::ReplaceTokenCreation` | Printed definitions (plus `Effect::empower_jace` using `"token.jace"`, printed on FRA cards). All registered tokens are in printed `DefinitionRef`s. Safe. |
| `emblem_key` | `Effect::CreateEmblem` | Printed definitions only. All registered emblems are in printed `DefinitionRef`s. Safe. |
| `partner`, `fronts`, `result` (`CARD_NAME_FIELDS`) | `TriggerCondition::Meld`, `Effect::Meld` | Printed definitions only. (`EventBinding::Damage { result: Option<usize> }` and `EntryFace::Melded { partner: CardId, result: CardDefId }` serialize integers/newtypes, never `&str`.) Safe. |
| `named` | `CardPredicate.named`, `StaticBecome.named` | All tokenized instances come from printed definitions (`resolution.rs:4408` builds a local transient `CardPredicate { named }` for `TargetAndSameName` evaluation only; `decision_memory::PublicChoice.named` never enters `TokenWriter`; `Effect::SearchNamed { named: ObjectSelector }` has no bare-string variant). Safe. |

Audited all runtime token writers (`effect_execution.rs`, `observation.rs`, `continuation.rs`, `observation_encoder.rs`, `decision_memory.rs`, `scene/mod.rs`, `scene/replacements.rs`):
- `observation.rs:799-802` leaves `Modification::Copy` `program` empty (`description` only).
- `effect_execution.rs:1106-1131` (`characteristic_values`) writes `battlefield.name` inside a tuple (`self.field == None` -> `TokenKind::Text`, all names registered via `VOCABULARY.content_name`).
- `effect_execution.rs:1133-1169` (`copiable_values`) and `scene/{mod,replacements}.rs` are the only runtime consumers of `values.definition`, and both are fixed once `object_row` sets `back_face: None` for `copy_overrides_faces() == true`.

## Chosen approach

Change `ContentPack::object_row` (`managym/src/cards/content_pack.rs:651-669`) to omit `back_face` whenever `card.copy_overrides_faces()` is true:

```rust
pub fn object_row(&self, card: &Object) -> ObjectDefinition {
    ObjectDefinition {
        key: "",
        label: None,
        scryfall_id: None,
        printed: card.copiable_definition(),
        kind: card.kind(),
        back_face: (!card.copy_overrides_faces())
            .then(|| self.transforming_faces(card))
            .flatten()
            .filter(|faces| !faces.back_up)
            .map(|faces| faces.back.1.name.clone()),
    }
}
```

How every case behaves under this design:
- **Transforming/modal DFC copying a single-faced card, token, meld result, or back-face-up DFC** (`copy_overrides_faces == true`): `values.definition.back_face` is `None`. `catalog_copiable_row` matches the copied target's catalog row directly (fast path, no full-definition dump), and `effect_execution::copiable_values` emits `"copy definition"`, `"copy overrides faces": true`, optional `"copy front face"` (if `back_up`), and `"copy exceptions"`.
- **Transforming/modal DFC copying a front-face-up DFC** (e.g., `Cecil, Dark Knight`): `values.definition.back_face` is `None` while Cecil's catalog row has `back_face: Some("Cecil, Redeemed Paladin")`. `catalog_copiable_row` returns `None` (matching the existing single-faced Clone behavior in `effect_execution.rs:2641-2658`), and `append_definition(&values.definition)` serializes Cecil's front characteristics with no `back_face` field plus `"copy overrides faces": true`—zero unregistered `DefinitionRef`s.
- **Transforming/modal DFC copying a face-down manifest or renamed creature**: `values.definition.back_face` is `None`; `append_definition` and Scene's `definition_tokens_unchecked` serialize cleanly without panicking.
- **Non-overridden transforming DFC or transforming token copy of a DFC (CR 707.8a)** (`copy_overrides_faces == false`): unchanged (`back_face` remains `Some(faces.back.1.name)` when `!faces.back_up`, preserving `managym/cards/tests/cards/dsk.rs:465-471`).
- **Canonical state hashing (`managym/src/state/hash.rs:328`)**: for a card (`object.is_card() == true`), `copied_characteristics` is already `None`; for a token copy with `copy_overrides_faces == true`, `CanonicalCard.backing_definition_id` (`Some(faces.front.0)`) and `front_definition_id` still distinguish it from single-faced copies and across transforms.

### Alternatives passed over (for review)

1. **Register all 1,935 `CardDefId`s as `TokenKind::DefinitionRef` in `record_vocabulary.rs`**: Rejected—still panics on token/manifest/renamed copy targets absent from `cards_by_name`, adds ~1,756 unused rows to `token_embedding`, breaks existing checkpoints (`fra-vow@40903`, `curriculum-s2-vow@40902`, pinned pilot) instead of letting them resume, widens admission for an erroneous emission, and collides with MTG-736.
2. **Fall through to `faces.back.1.name` (the physical card's own printed back face) when `copy_overrides_faces()` is true**: Rejected—rules-inaccurate (the copy overrides both faces, so `Ghastly Mimicry` is not the copied permanent's back face) and still breaks `catalog_copiable_row` for every single-faced target.
3. **Coerce unknown `back_face` strings to `Text`/`Null` in `TokenWriter::serialize_str`**: Rejected—masks genuine catalog errors instead of fixing the broken producer.

## Source of truth

- `ContentPack::object_row` (`managym/src/cards/content_pack.rs`) for runtime `ObjectDefinition` rows.
- `CopiableValues` (`managym/state/src/game_object.rs`) for copy provenance (`definition`, `faces`, `copy_overrides_faces`, `copy`).
- `catalog_tokens()` + `record_vocabulary::PROGRAM_VOCABULARY` (`managym/src/cards/tokens.rs`, `managym/src/agent/record_vocabulary.rs`) for v11 program vocabulary admission.

## Affected surfaces and consumers

- `managym/src/cards/content_pack.rs`: fix `object_row` and doc comment.
- `managym/src/agent/effect_execution.rs`: consumer of `catalog_copiable_row` and `append_definition` (no behavior-breaking code change; add Rust unit tests).
- `managym/src/scene/{mod,replacements}.rs`: consumer of `definition_tokens_unchecked(&values.definition, ...)` (no code change needed; add test covering duration `Modification::Copy` of a token onto a DFC).
- `tests/model/test_copy_override_vocabulary.py`: new Python v11 `policy.prepare(batch)` regression test (distinct basename; avoids touching `test_effect_vocabulary.py` to coordinate cleanly with MTG-736).
- Unchanged consumers that must stay green: `managym/cards/tests/cards/dsk.rs`, `managym/cards/tests/cards/vow.rs`, `managym/tests/rules/cr_202_mana_cost.rs`, `tests/model/test_effect_vocabulary.py`, `tests/model/test_pinned_pilot.py`, `tests/public_api.json`, and `managym/perf/baseline.json` (verify engine budget digests do not move).

## Absent and error states

- Non-transforming, back-face-up, face-down, and `copy_overrides_faces() == true` objects emit `object_row.back_face == None`.
- Only front-face-up transforming objects with `copy_overrides_faces() == false` emit `object_row.back_face == Some(catalog_back_face_name)`.
- `TokenWriter::serialize_str` continues to fail fast (`Err(ContentError)`) if a `CARD_NAME_FIELDS` string is not in `cards_by_name`, and debug `TokenWriter::into_rules_tokens()` continues to panic on any token outside `PROGRAM_VOCABULARY`.

## Operational boundary

- Strictly less work on DFC copies of single-faced cards/tokens (no `card.name.clone()`, hits `catalog_copiable_row` instead of serializing an inline `CardDefinition`).
- Zero change to `content_digest`, `token_embedding` row count, `record_token_keys`, observation buffer layout, or published Python API.

## Security and privacy

No auth, credentials, telemetry, untrusted-input, or viewer-privacy changes (`transforming_faces` already returns `None` for face-down objects). `lf security-review` is not needed.

## Exclusions

- No changes to `managym/src/agent/record_vocabulary.rs` or `tests/model/test_effect_vocabulary.py` (clean coordination with MTG-736).
- No vocabulary widening or checkpoint schema migration.
- No card definition edits.

## What goes

- The `if card.copy_overrides_faces() { card.name.clone() }` branch in `ContentPack::object_row` (`managym/src/cards/content_pack.rs:662-666`).
- No files, tests, or fixtures are removed.

## Concept review (plan stage, `d858e49c58`)

The review confirmed the one-expression fix. It found that `back_face` on runtime rows overloads a catalog link ("the next row is my back") with "my copied name". It walked every listed case against current code, and the fix holds for all of them, including the back-face target: `values.faces` is the Mimic's own, so the single-faced-copy-of-back-face guard does not reject it. Review findings and how this plan answers them:

- **Delete the branch and fix the doc comment.** Review target 1.
- **Drop the catalog-invariant test.** Done: it was not in the brief and would not have caught this defect, which referenced an ordinary card row. Back faces are referenced by construction. An unreferenced token or emblem is legitimate, and the existing debug assertion in `TokenWriter::into_rules_tokens` guards this class. *For ship-review:* the alternative was to keep it as a guard for future card batches. It was passed over because it fails whenever a token is registered before the card that creates it.
- **Collapse 12 cases × 6 surfaces into one table test plus one run per writer.** Review targets 2–5.
- **Drop the Python forward pass and the companion token test.** Review target 5.

## Passes

### Pass 1: fix `object_row` and land review targets 1–6

1. Edit `ContentPack::object_row` (`managym/src/cards/content_pack.rs`) as in `## Chosen approach`, and update its doc comment.
2. Add the Rust tests (targets 2–4) beside `copiable_values` in `managym/src/agent/effect_execution.rs`, or in the existing copy test module there. Put the Scene case with the Scene tests.
3. Rebuild the CPython 3.13 extension atomically and add `tests/model/test_copy_override_vocabulary.py` (target 5).
4. Validate with `cargo fmt --check`, the debug nextest filter from `## Acceptance check` plus `cr_202_mana_cost`, `dsk`, `vow` and `scene`, the three pytest files, and `scripts/verify_plan.py run`. Confirm that `managym/perf/baseline.json` engine-budget digests do not move, since only overriding DFC copies change.

The 15 host and target pairs confirmed the copy writer admits tokens for every form. The registered Zombie matches by definition ID once the bogus back-face name is absent. This corrects the earlier expected inline path for Zombie and agrees with the chosen approach.

Pass 1 is complete in `3f101bcb65`. The live Python game reached Scry 1 with the departed copy in its continuation and prepared the v11 batch. The CPython 3.13 dev extension was installed atomically. The pinned pilot replay and public API check passed.

`uv run --no-sync python scripts/verify_plan.py run --base 3ca4d8d7422742f64c76282c6b464ea7de426fb6` passed in 285.714 seconds. The receipt at `.cache/verify-plan.json` covers the Rust conformance, rules, card and engine checks and 294 Python tests, including both copy vocabulary and effect vocabulary. The separate debug Scene selection passed all eight tests.

Formatting passed on the edited Rust and Python files. The workspace `cargo fmt --check` reports an existing difference in `managym/src/agent/env/snapshot.rs`. The Engine Budget digest comparison remains with CI. Both benchmark workloads use the curated Lessons versus Allies decks, which contain no double-faced copy host.

## Deferred findings

- **File Task: serialize the runtime back face from `faces.back.0`, not by name.** Runtime `back_face` is derived from `faces` and `copy_overrides_faces` in the same struct, and the writer turns the name back into an id it already holds. This change would remove the name lookup and the "two back faces share a name" risk. It moves the token stream and state digests for transforming tokens, so it needs an engine-budget recording and a pinned-pilot check. Fold it into the next change that already moves those digests. No present failure.
- **File Task (rules question): token copies of a Mimic that is a copy.** `from_copiable_values` gives such a token the Mimic's physical faces as backing. Whether the token should instead be a plain token Stitched Assistant (CR 707.8a vs 707.2) is a separate rules outcome. Pass 1 asserts only that this shape encodes without crashing. There is no pending `TokenSource::Copy` shape assertion.
