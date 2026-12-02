# MTG-612 Plan — Derive unnamed token names under CR 111.4

Stacked on MTG-588. Outcome: an unnamed token's name is its subtypes plus "Token" (CR 111.4). 55 of 64 catalog tokens derive it. The other 9 keep the name their creating text specifies or copies: Ajani's Pridemate, Ballistic Boulder, Boo, Cadet, Koma's Coil, Marit Lage, Scion of the Deep, Tarmogoyf, Zeppelin. Jace and Heartwood count as unnamed (questions.md #1). Frozen `v2/manifest.json` packs and frozen evidence stay byte-identical (questions.md #3). No wire, `.pyi` or `public_api.json` change.

## Done

- Pass 1 (`b4fca3f07`): `default_token_name` in `state/src/card.rs`, `face`/`named_face` in `cards/src/tokens.rs`, prose stem in `ContentPack::token_name`, `token_renames.rs` (41 name records, 5 multi-subtype text tokens, `execution/6/<old>` retirements), CR 111.4 #1 `tested`, curated-pack `' Token'` suffix fallback.
- Pass 2 (`dcfbc86bf`, `d0d8afb1c`): extension rebuilt, Python tests and Academy fixtures read `<X> Token`, cr-examples evidence and receipts re-recorded in place (questions.md #8). Passing then: public_api check, the Python list, authored-match parity, all 20 `semantic_conformance_tests`. Not run: curated-pack vitest, `bench_states`.

## Concept review 3 (`scratch/concept-review.html`, at `a34c2e41c`)

All six findings answered by pass 6 (below). Review questions taken: conservative inspection for ambiguous names, exact-printing enrichment separate (questions.md #12); keep seeding the new name text from the old vector (questions.md #9).

## Next passes

- Pass 3 (`91b96d1fd` sync + pass): pilot seeds new name text from the old row; `ContentPack::token_noun`; explicit-name pins; Rite/Minsc probes.
- Pass 4 (`4a5e4dd9a`): Academy `tokenNoun`, retired-name aliases in faces/printings, pack token fallback, Treasure payment e2e.
- Pass 5 (`3e115d0b6`, `179981e73`): shared-token faces keep agreed fields, printings only when unique; counted pending summary and `mode_description`; Rite copies Cadet; `explicit_token_names.json`; vector rollback rejects "Ally Token". `effect-execution-v8.json` keeps "create 1 Food tokens." as frozen evidence. Extension was not rebuilt in pass 5.
- Pass 6 (`fc9bcc100`): MTG-588 `7873b46a9` already merged by sync. `card_faces.name_match(name, request)` is the one decision behind faces, art and credits (`of=card` for deck entries: DeckSelector, CardImage there, deck tracker; `object` elsewhere); `CopyException::map` replaces `resolve`; `token_copies_description` gives "Pending: create 1 token copy of Cadet."; `token_creation_description` shares entry wording; `Badge.printed`; TLA audit `TLA_TOKEN_KEYS` + producers; `test_current_content` reads "Ally Token". Finding: Disa's Tarmogoyf token prints {1}{G}, so only its type line disagrees with the card.
- Restack on main `125767c54` (MTG-588 merged): `cargo check -p managym-cards --tests` passes.
- Final check (deferred to review/CI; release build): card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load.

Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
