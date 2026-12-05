# Prevent unregistered DefinitionRef tokens from copy_overrides_faces and runtime object_row serialization (MTG-746)

- **Task:** `c7554d` (MTG-746)
- **Base revision:** `31a2adc5c38708c89a263eeeb1b82916ee65518b`
- **Wave:** `engine` (`.lf/wave/engine/GOAL.md`)

## User-visible outcome

Self-play training runs (`fra-vow`, `curriculum-s2-vow`, and any matchup with double-faced copy effects), v11 `policy.prepare(batch)`, debug Rust builds (`TokenWriter::into_rules_tokens`), and Scene projections no longer crash or panic when a transforming or modal double-faced card (such as `Mirrorhall Mimic`, `Glasspool Mimic`, or `Delver of Secrets`) copies a single-faced creature, another DFC, a token, a face-down manifest, or a renamed creature and then departs to LKI, enters a pending token-copy batch, or receives a duration `Modification::Copy`.

Existing v11 checkpoints (including `fra-vow@40903`, `curriculum-s2-vow@40902`, and the pinned pilot) admit the fixed engine output with zero vocabulary changes or checkpoint rebinding.

## Done when

- `ContentPack::object_row` returns `back_face: None` whenever `card.copy_overrides_faces()` is true, and returns the catalog back-face name only for front-face-up transforming objects whose copy does not override both physical faces.
- Rust debug tests verify `object_row`, `catalog_copiable_row`, `effect_execution::copiable_values`, `InputRows::read`, `missing_program_tokens`, and Scene projection across single-faced, front-face DFC, back-face DFC, token, face-down manifest, modal DFC, transformed-copy, duration `Modification::Copy`, and pending `TokenSource::Copy` cases—plus non-overridden transforming DFC and transforming-token controls.
- A Rust catalog invariant test verifies that every `DefinitionKind::BackFace`, `Token`, `Emblem`, and `MeldResult` row in `default_content_pack()` is present in `catalog_tokens()`'s `DefinitionRef` set and `PROGRAM_VOCABULARY`.
- A Python v11 `policy.prepare(batch)` regression test reproduces `Mirrorhall Mimic` entering as a copy of `Stitched Assistant`, exploiting itself, and reaching the triggered `Scry 1` decision with departed copy LKI (plus a token copy target), and passes through `managym.encode_observation_batch` and `ActorCritic.prepare(batch)` with `record_vocabulary="catalog"`.
- `tests/model/test_effect_vocabulary.py`, `tests/model/test_pinned_pilot.py`, `managym/cards/tests/cards/dsk.rs`, `managym/cards/tests/cards/vow.rs`, `managym/tests/rules/cr_202_mana_cost.rs`, and `scripts/verify_plan.py` pass cleanly.

## Acceptance check (demo)

After implementing the fix and atomically installing the rebuilt CPython 3.13 extension:

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --profile ci --ignore-default-filter --test-threads 2 \
  -p managym-engine --lib \
  -E 'test(copiable) | test(object_row) | test(definition_ref)'

uv run --no-sync python -m pytest \
  tests/model/test_copy_override_vocabulary.py \
  tests/model/test_effect_vocabulary.py \
  tests/model/test_pinned_pilot.py -q
```

Expected result:
- Every Rust debug test passes with zero panics from `TokenWriter::into_rules_tokens()`'s vocabulary assertion and empty `missing_program_tokens`.
- The Python regression test reaches the `Scry 1` decision after `Mirrorhall Mimic` copies `Stitched Assistant` and exploits itself, confirms the continuation frame carries the departed copy LKI, encodes with `managym.encode_observation_batch`, and passes `ActorCritic.prepare(batch)` without `ValueError: policy received a program token outside the vocabulary`.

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
  - Note on the brief's mention of "4 FRA land back faces absent from printed def_refs": verified on `31a2adc5c3` that `managym/cards/src/fra.rs` defines no `back_face` rows and zero `BackFace` rows are absent from printed `DefinitionRef`s. Adding an automated catalog invariant test ensures no future back face, token, emblem, or meld result can drift out of printed `DefinitionRef`s.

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
- `managym/src/cards/tokens.rs`: add catalog invariant test covering all non-Card definitions against `catalog_tokens()` `DefinitionRef`s and `PROGRAM_VOCABULARY`.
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

## Passes

### Pass 1 — Fix `object_row`, verify all copy/DFC/token paths in Rust and Python

Single end-to-end pass:

1. **Fix `ContentPack::object_row`** (`managym/src/cards/content_pack.rs`): omit `back_face` when `card.copy_overrides_faces()` is true and update its doc comment.
2. **Add Rust tests**:
   - In `managym/src/cards/tokens.rs`: verify every `DefinitionKind::BackFace`, `Token`, `Emblem`, and `MeldResult` row in `default_content_pack()` appears as `(TokenKind::DefinitionRef, id)` in `catalog_tokens()` and has empty `missing_program_tokens`.
   - In `managym/src/agent/effect_execution.rs`: test `object_row`, `catalog_copiable_row`, `copiable_values`, departing LKI frames, pending `TokenSource::Copy` frames, and `InputRows::read` across:
     - `Mirrorhall Mimic` copying single-faced `Stitched Assistant` (front-up and transformed back-up),
     - `Mirrorhall Mimic` copying front-face `Cecil, Dark Knight` and back-face `Cecil, Redeemed Paladin`,
     - `Mirrorhall Mimic` copying a token (`token.zombie`) and a face-down manifest (`""`),
     - `Glasspool Mimic` (modal DFC) copying `Stitched Assistant` and `token.zombie`,
     - Duration `Modification::Copy` on `Delver of Secrets` copying `Stitched Assistant` and `token.zombie` (including Scene projection),
     - Non-overridden transforming DFC (`Cecil, Dark Knight`) and transforming token copy of `Cecil, Dark Knight` retaining `back_face == Some("Cecil, Redeemed Paladin")`.
3. **Rebuild the CPython 3.13 extension atomically** and add `tests/model/test_copy_override_vocabulary.py`:
   - Deterministic reproducer: `Mirrorhall Mimic` enters as a copy of `Stitched Assistant`, exploits itself, and reaches the triggered `Scry 1` decision -> verify departed copy LKI is encoded and `managym.encode_observation_batch` + v11 `ActorCritic.prepare(batch)` (and forward pass) succeed.
   - Companion test: `Mirrorhall Mimic` enters as a copy of a Zombie token (`token.zombie`) and departs to LKI -> verify `encode_observation_batch` + `policy.prepare(batch)` succeed without panic or `ValueError`.
4. **Validate**:
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - Rust debug nextest runs (`managym-engine`, `cr_202_mana_cost`, `dsk`, `vow`, `scene`)
   - `uv run --no-sync python -m pytest tests/model/test_copy_override_vocabulary.py tests/model/test_effect_vocabulary.py tests/model/test_pinned_pilot.py -q`
   - `uv run --no-sync python scripts/verify_plan.py run`
