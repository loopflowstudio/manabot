# MTG-612 Plan — Derive unnamed token names under CR 111.4

Stacked on MTG-588. Outcome: an unnamed token's name is its subtypes plus "Token" (CR 111.4). 55 of 64 catalog tokens derive it. The other 9 keep the name their creating text specifies or copies: Ajani's Pridemate, Ballistic Boulder, Boo, Cadet, Koma's Coil, Marit Lage, Scion of the Deep, Tarmogoyf, Zeppelin. Jace and Heartwood count as unnamed (questions.md #1). Frozen `v2/manifest.json` packs and frozen evidence stay byte-identical (questions.md #3). No wire, `.pyi` or `public_api.json` change.

## Done

- Pass 1 (`b4fca3f07`): `default_token_name` in `state/src/card.rs`, `face`/`named_face` in `cards/src/tokens.rs`, prose stem in `ContentPack::token_name`, `token_renames.rs` (41 name records, 5 multi-subtype text tokens, `execution/6/<old>` retirements), CR 111.4 #1 `tested`, curated-pack `' Token'` suffix fallback.
- Pass 2 (`dcfbc86bf`, `d0d8afb1c`): extension rebuilt, Python tests and Academy fixtures read `<X> Token`, cr-examples evidence and receipts re-recorded in place (questions.md #8). Passing then: public_api check, the Python list, authored-match parity, all 20 `semantic_conformance_tests`. Not run: curated-pack vitest, `bench_states`.

## Concept review 3 (`scratch/concept-review.html`, at `a34c2e41c`)

Confirmed: Dwarf Berserker Tokens, Minsc keeps Boo, Rite copies Cadet's name, Precision Treasure payment through reload/retry, pilot Ally seeding (a writer that learned both spellings keeps both), the three Beasts share only agreed fields. Review 2 findings are all answered by pass 5. Findings, all queued for pass 6:

1. **Card/token name collision in Academy.** Ajani's Pridemate card (`f70d1452-…`, {1}{W}) and token (`b0819e8e-fb7e-43c7-a7cf-d768f43193ac`, no cost): `card_faces` and `card_art` let the card overwrite the token entry, so an inspected token shows {1}{W} and M11 art. Disa's Tarmogoyf token is the same shape. Fix: one match decision behind faces, images and credits, keyed by request kind: an explicit deck-card request gets the exact card; an inspected permanent whose face is unresolved (name shared by card and token, or several tokens) gets only agreed fields, no image/credit. A token flag alone can't pick the token printing (a token can copy the card). Tests: real card lookup, token inspection, token copying the card, historical name-only view; distinguish the two printing ids. Credits only for images shown.
2. **Pending copy summary.** Two Doubling Seasons + unkicked Rite of Replication on Cadet: at `order_replacement`, `decision_context_json(0)` omits `pending`. Add "Pending: create 1 token copy of Cadet." (viewer-safe; visible copy exceptions when they change the outcome). Exercise both orders to resolution; check names and distinct objects (four new Cadets).
3. **Unknown keyword source shows "Printed".** Beast 4/4 with trample from Garruk's Uprising in a sparse recording: `shared_face.keywords = null`, `badges.ts::abilitiesOf` gives no source, Inspect tooltip says "Printed". Show "Trample" alone. Test beside a detailed frame with the named grant and a Beast with intrinsic trample.
4. **TLA allocation audit picks the wrong Spirit.** `definitions.rs::tla_allocation_has_every_face_and_fixed_token_in_the_catalog` takes the first "Spirit Token" by name (`token.flying_spirit`); producers (Realm of Koh, Foggy Swamp Spirit Keeper) make `token.spirit`. Bind the template by key and check against producers; removing/substituting it must fail while other Spirits stay registered. Historical face title "Spirit" stays.
5. **Tapped entry dropped from descriptions.** `ability_description.rs::effect_description` variable-count arm drops tapped (Revenge of the Rats, Dread Summons final effect); `flow/action.rs::mode_description` singleton shortcut drops both entry flags. Share entry wording across count forms; test variable count and singleton modal; keep Food/Treasure singleton labels.
6. **Live pool contract test.** `tests/semantic/test_current_content.py::test_world_pool_reports_registered_kind_and_fixture` fails on the rebuilt extension: `KeyError: 'Ally'` (now "Ally Token"); Ragnarok index 1218 → 1249 is fixed on MTG-588 in `7873b46a9` (not yet in this branch). Sync MTG-588, fix the Ally assertion here.

Review questions (recommended, taken): (1) ship conservative inspection for ambiguous names, exact-printing enrichment separate (questions.md #12); (2) keep seeding the new name text from the old vector (questions.md #9).

## Next passes

- Pass 3 (`91b96d1fd` sync + pass): pilot seeds new name text from the old row; `ContentPack::token_noun`; explicit-name pins; Rite/Minsc probes.
- Pass 4 (`4a5e4dd9a`): Academy `tokenNoun`, retired-name aliases in faces/printings, pack token fallback, Treasure payment e2e.
- Pass 5 (`3e115d0b6`, `179981e73`): shared-token faces keep agreed fields, printings only when unique; counted pending summary and `mode_description`; Rite copies Cadet; `explicit_token_names.json`; vector rollback rejects "Ally Token". `effect-execution-v8.json` keeps "create 1 Food tokens." as frozen evidence. Extension was not rebuilt in pass 5.
- **Pass 6 (next):** `lf sync` MTG-588 to take `7873b46a9`, then review 3 findings 1–6 in one pass. Rebuild the extension (debug-check Rust first). Delivers: Academy inspection never claims a card's cost/art for a token or ambiguous name; pending copy summary; honest keyword source; TLA Spirit audit by key; tapped wording in all count forms; `test_current_content.py` green. Teaches whether the one-match-decision boundary in `card_faces`/`card_art` holds without per-object definition identity. Checks: test_card_faces, test_card_art, test_current_content, inspect/badges vitest, svelte-check, affected card roots (`tla`, `zen`, the Rats/Dread Summons sets) and engine unit tests in debug with `CARGO_BUILD_JOBS=2`.
- Final check (deferred to review/CI; release build): card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load.

Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
