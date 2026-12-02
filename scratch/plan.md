# MTG-616: Record meld results and fixtures as definition kinds instead of inferring them

## Outcome

Every reader that asks "what is this catalog row?" (world pool and deck
admission, state edits, name vocabulary, Scryfall conformance, and the Python
scripts that read `content_pool("world")`) reads a kind `ContentPack` recorded
when it registered the row. Nothing infers meld results or fixtures from empty
keys, Scryfall ids or an adjacent front face.

- A meld result stays deck-ineligible (reason `"A meld result formed on the
  battlefield"`) and is rejected by `GameStateEdit::MoveToBattlefield` (`"not a
  front-face card"`) even with a non-empty key (CR 712.4, 713).
- `"Ragnarok, Divine Deliverance"` stays ineligible at `CardDefId(1218)`.
- Byte-identical: `content_digest()`, all 1,219 `CardDefId`s, `catalog_tokens()`,
  `record_vocabulary()`, `MatchStateHash`, every pool `reason` string and the
  full `naming_catalog()`. The published API only gains two `PoolDefinition`
  keys.

## Design (revised after the concept review at 8ac0818dc)

The review found the earlier six-variant enum put two independent facts in one
value ("which face" and "made up for tests"), which forced `state_edit` to
keep the `front_face(id)` inference and silently changed one pool reason and
the name vocabulary. The design is now:

```rust
/// What part of the game a catalog row defines.
pub enum DefinitionKind { Card, BackFace, MeldResult, Token, Emblem }

struct CatalogRow {
    definition: ObjectDefinition,
    kind: DefinitionKind,
    /// A made-up card for rules tests, in no set file.
    fixture: bool,
}
```

- Lives on `ContentPack` (`managym/src/cards/content_pack.rs`), never on
  `ObjectDefinition`: that type is also built for spell copies and
  decision-memory snapshots, and staying off it keeps the kind out of
  `DefinitionWire`, `CanonicalCard` and every hash. No `Serialize`.
- Readers use `row(id) -> Option<&CatalogRow>` or iterate `rows()` in ID order.
  Anonymous and out-of-range IDs have no row.
- Typed registration builds each row and sets `ObjectKind` from the kind, so no
  caller can make them disagree and no runtime "kind mismatch" panics are
  needed. Card and fixture registration share `register_card_faces` (front
  `Card`, back `BackFace`, the fixture flag on both). Meld results, tokens and
  emblems each have a typed registration function.
- `CardSets.meld_results` returns what a set file authors (`scryfall_id` and
  `printed`, as a back face is authored) instead of a finished
  `ObjectDefinition`; the pack builds the row. Edits `fin.rs`, `cards/src/lib.rs`
  and `state/src/card.rs` (the signature MTG-585 added; this Task is stacked on
  it). Row bytes unchanged.
- In `ContentPack::default()`, the local pre-registration `enum Row` is renamed
  `Authored` and gains `Fixture`; sort keys unchanged, meld results still
  registered last.
- `ObjectDefinition`'s doc is reworded to "the definition a catalog row or
  snapshot holds"; `ObjectDefinition::is_meld_result` is deleted.

### Readers

- `cards/pool.rs`: factor `fn describe_pack(&ContentPack) -> ContentPool`
  (`admit_in_world` already takes a pool, so the keyed-meld test needs nothing
  more). Reason by `match`: `Emblem`, `Token`, `BackFace`, `MeldResult` → their
  existing strings (a fixture back face keeps the back-face reason, as today);
  `Card` with `fixture` → `"A rules fixture, not a printed card"`; `Card`
  otherwise → eligible.
- `flow/state_edit.rs`: reject `kind != DefinitionKind::Card` with `"not a
  front-face card"`. Front-face fixtures (`Kelp Hollow`, `Thornwood Arbor`)
  stay editable; no `front_face` call.
- `ContentPack::name_candidates()`: keep today's set exactly — non-fixture
  `Card | BackFace | MeldResult` rows plus fixture back faces — with one comment
  naming the fixture-back-face exception (deferred below).
- `python/bindings.rs`: `token_definitions` filters by `DefinitionKind::Token`;
  `PoolDefinition` gains `kind` (`"card" | "back_face" | "meld_result" |
  "token" | "emblem"`) and `fixture: bool`, mirrored in `managym/__init__.pyi`
  and recorded with plain `uv run python scripts/public_api.py record`.
- Python readers switch to the recorded kind:
  `managym/cards/tests/cards/coverage.py` (skips `fixture` and non-`card` rows
  instead of treating every keyless row as a fixture) and
  `scripts/refresh_card_fixture.py::registered_names` (card rows plus back
  faces by `kind`, no Scryfall-layout join; this now also covers meld results).
- `tests/conformance_tests.rs`: check the full naming vocabulary against the
  Scryfall snapshot, inset names and the two retained fixture names.
  `NOT_REAL_CARDS` must equal the flagged fixture rows exactly.

### Choices taken headlessly, for ship-review

1. **Five kinds plus `fixture: bool`** (concept review). Passed over: the plan's
   six-variant enum with `Fixture` (needs `front_face` inference back; changes a
   pool reason) and a seventh `FixtureBackFace` variant (every reader lists it
   beside `BackFace`).
2. **Keep fixture back faces in `name_candidates()`** (review Q1, option 1a).
   Dropping them shifts every naming row after "Kelp Warden"/"Tidal Haven",
   group boundaries and recorded name-choice indices; that is its own outcome.
3. **Publish `kind` and `fixture` on `PoolDefinition`** (review Q2, option 2a).
   Additive and patch-clean, but the literal spellings become published API at
   the next release. Passed over: leaving Python inferring, which keeps a keyed
   meld result classified as a real card by both scripts.
4. **Change `CardSets.meld_results` to authored data** (review Q3, option 3a).
   Passed over: keep MTG-585's signature and assert `ObjectKind::Card` and no
   back face at registration.

## Acceptance check

```bash
! rg -n "is_meld_result" managym/
cargo test --manifest-path managym/Cargo.toml -p managym-engine --lib -- \
  cards::pool::tests flow::state_edit::tests flow::naming_tests
cargo test --manifest-path managym/Cargo.toml \
  --test conformance_tests --test content_pack_tests --test match_state_hash_tests
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings
# rebuild the extension per CLAUDE.md (maturin build + atomic .so replace), then
uv run --no-sync python scripts/public_api.py check
uv run --no-sync pytest tests/env/test_game_state_edits.py \
  tests/semantic/test_current_content.py tests/semantic/test_learning_projection.py \
  tests/model/test_pinned_pilot.py tests/model/test_writer_catalog.py \
  tests/model/test_catalog_naming.py
```

Before editing, capture from the current extension and compare after:
`content_digest`, `(card_def_id, registry_name)` list, `catalog_tokens()` bytes,
every pool `(registry_name, eligibility, reason)` and the full
`naming_catalog()`. All must be identical.

Directed tests:
- A keyed meld result (`"fin.keyed_meld_result"`) is `MeldResult`, unsupported
  with the meld reason in `describe_pack`, rejected by `admit_in_world`
  (`"unsupported"`) and by `validate_edit_card` (`"not a front-face card"`).
- A keyed fixture with a Scryfall id and back face is `fixture` on both faces;
  its front is unsupported as a fixture, its back keeps the back-face reason.
- Ragnarok: `CardDefId(1218)`, `MeldResult`, unsupported.
- `Kelp Hollow` stays editable; `Tidal Haven` is rejected as not a front face.

## Passes

1. **Built in `64e4383ed`.** The catalog records kind and fixture status at registration. Pool admission, state edits, naming, conformance, and the three Python card-maintenance readers use those fields.
2. **Built in `89ca4132d`.** Hidden foretell candidates and two Rust test deck builders use the world eligibility mask. Academy gives front-face artwork precedence for names shared with tokens.

No implementation remains (realign, decision pass 2): both concept-review
findings in scope (1: deck-card readers; 2: card-art sort, question 3a) are
built; `DeckEvidence::read`'s `ObjectKind::Card` (`known_decklist.rs:155`)
asks card versus token and stays. Deferred to CI: workspace Clippy and the
Rust debug suite.

## Validation

- All 43 focused Rust tests passed across pool admission, state edits, naming,
  Scryfall conformance, content pack identity, and match-state hashing.
- The baseline came from the MTG-585 CPython 3.13 extension. The catalog,
  rules state, and record vocabulary sources matched the Task base. A byte
  comparison against the rebuilt extension matched the 1,219 definition IDs,
  content digest, old pool fields and reasons, catalog tokens, record
  vocabulary, full naming catalog, serialized definitions, token definitions,
  and the initial state digest of a seeded TLA match. Both snapshots had
  SHA-256 `185da762b260559c239476de432c9326dcfe6343dec9f54a6f0dac5a6994f21f`.
- All 84 focused Python tests passed on the rebuilt CPython 3.13 dev wheel,
  including pinned pilot replay and policy naming. The public API check
  passed. The coverage CLI listed seven FIN front-face cards. The Python
  deck-admission smoke rejected Ragnarok at ID 1218.
- Changed files passed rustfmt and Ruff. Workspace formatting reports
  pre-existing differences. Workspace Clippy is deferred to CI.
- Pass 2 passed 78 focused Rust tests across known decklists, decisions and
  vector environments. The rebuilt CPython 3.13 development extension returned
  the same complete hidden foretell candidate list as before (`["Sozin's Comet"]`).
- The public API check and all 91 focused Python tests passed on the rebuilt
  extension. The new Academy regression put the Pridemate token first and
  reproduced the wrong printing before the fix. It now selects the M11 card.
- Compress pass (`ffc9e450c`): the 1,219-row pool, catalog tokens, record
  vocabulary, serialized definitions, token definitions and naming catalog
  produced SHA-256 `77218de2ec4fb2af924453712285c79494f14553545e49aa25be48e658875477`
  before and after the CPython 3.13 development rebuild. The keyed meld and
  fixture regressions, state edits, deck readers and Scryfall naming check
  passed. All 12 focused Python binding and fixture checks passed.
- Publishing sync (`cbcfcdc92`): FIN now exports Ragnarok from its set
  crate. On the synced branch, 93 focused Rust unit tests, 19 Rust
  integration tests, 90 Python tests and the public API check passed. The
  CPython 3.13 release build and the MTG-585 extension produced the same
  catalog and seeded opening-state snapshot (`d77461cac462e1019ceb9882ff364c1a80f3be734fadb0228c9e08dd8dd9b897`).
  Ragnarok was rejected from decks and direct battlefield edits, and the
  scripted Fang and Vanille game melded in all six seeds. Changed files
  passed rustfmt and Ruff. Workspace rustfmt reports differences in files
  inherited from main.

## Docs

Updated before implementation (read these alongside the code during implementation):

- `docs/engine.md` (`Card definition IDs` and `Decks`)
- `managym/README.md` (`Architecture`)
- `content/semantic/README.md` (`Support is definition` and `The catalog and identity`)

## Deferred findings

- **Fixture back faces in the name vocabulary.** `Tidal Haven` and
  `Kelp Warden` are choosable names, preserving recorded name-choice indices.
  Removing them would require a `!fixture` filter in `name_candidates()`,
  replay verification for a recorded name choice, and a declared naming row
  shift. Refresh Academy fixtures such as `choice-navigation-opening-v1.json`
  with `scripts/refresh_academy_fixtures.py`.
  Checkpoints rebind name rows by name (`manabot/policy/binding.py`).
- **Meld result keys** (review finding 3). `MeldResultDefinition.key` is
  empty for Ragnarok; keying it would change `catalog_tokens()["keys"]` and
  `writer_catalog` binding, which this Task forbids. Separate outcome: key it,
  add a binding rename, declare the digest move.
- **Small, left as is** (review finding 4): `NOT_REAL_CARDS` duplicates the
  fixture rows but keeps a visible conformance diff; make
  `PoolDefinition` `kind`/`fixture` required when 0.3.0 is cut;
  `card_definitions_json()` stays kind-free because decision captures reuse it.
