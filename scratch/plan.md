# MTG-612 Plan — Derive unnamed token names under CR 111.4

Stacked on MTG-588. Outcome: an unnamed token's name is its subtypes plus "Token" (CR 111.4). 55 of 64 catalog tokens derive it. The other 9 keep the name their creating text specifies or copies: Ajani's Pridemate, Ballistic Boulder, Boo, Cadet, Koma's Coil, Marit Lage, Scion of the Deep, Tarmogoyf, Zeppelin. Jace and Heartwood count as unnamed (questions.md #1). Frozen `v2/manifest.json` packs and frozen evidence stay byte-identical (questions.md #3). No wire, `.pyi` or `public_api.json` change.

## Done

- Pass 1 (`b4fca3f07`): `default_token_name` in `state/src/card.rs`, `face`/`named_face` in `cards/src/tokens.rs`, prose stem in `ContentPack::token_name`, `token_renames.rs` (41 name records, 5 multi-subtype text tokens, `execution/6/<old>` retirements), CR 111.4 #1 `tested`, curated-pack `' Token'` suffix fallback.
- Pass 2 (`dcfbc86bf`, `d0d8afb1c`): extension rebuilt, Python tests and Academy fixtures read `<X> Token`, cr-examples evidence and receipts re-recorded in place (questions.md #8). Passing then: public_api check, the Python list, authored-match parity, all 20 `semantic_conformance_tests`. Not run: curated-pack vitest, `bench_states`.

## Done (continued)

- Passes 3–6 (`91b96d1fd`, `4a5e4dd9a`, `3e115d0b6`, `179981e73`, `fc9bcc100`): pilot seeds "X Token" text from the old "X" row when the writer lacks one; `ContentPack::token_noun`; Academy `tokenNoun` and retired-name aliases; `card_faces.name_match(name, request)` behind faces, art and credits; `CopyException::map`; Cadet copy wording; `explicit_token_names.json`; TLA audit. `effect-execution-v8.json` keeps "create 1 Food tokens." as frozen evidence.
- Restack on main `125767c54`: `cargo check -p managym-cards --tests` passes.

## Concept review 4 (`scratch/concept-review.html`, at `2198a3528`)

Review questions taken (recommended answers, reversible, marked for ship-review in questions.md #15–16):
1. A name-only history link omits disputed rules text rather than borrowing a namesake's.
2. Name-based art URLs carry the request kind and revalidate; the server keeps images by Scryfall ID. Alternative passed over: a public printing-ID immutable route (needs a caller that knows the authorized printing).

## Pass 7 (next): Academy inspection by subject, catalog join by id

All six are this work; one pass.

1. **History subject.** `tell.ts::tokenNoun`, `Rail.svelte::hover`, `Board.svelte::previewName` keep the event's viewer-safe subject and read its text at that stop; name-only, departed or mixed plural segments show the name and omit text. Regression: seed 23, create `token.beast_4_4_g_trample` (83) then `token.beast_3_3_g` (85); hover/focus the later creation with both present, after 83 leaves, and in a restored track; plus a coalesced creation of unlike equal-named tokens.
2. **Art URL cache.** Both browser art/credit URLs include `of=card|object`; name-to-printing responses require revalidation (no one-year immutable). Keep a warm-cache upgrade regression (old `/api/card-art/art/ajani-s-pridemate.jpg` cached immutable) beside the fresh-cache server test.
3. **Known hand card.** Carry `of=card` from a known hand `CardState` through face batching, client cache, image loading and credits (BoardCard, Inspect); permanents and label-only stay `object`; stack copies are not deck cards. Test hand Pridemate (seed 23, 20 Plains + 20 Ajani's Pridemate, ids 10/11/13; token 83) and permanent together in both lookup orders and after replay: expect {1}{W}, Creature — Cat Soldier, M11 art in hand. Tarmogoyf likewise.
4. **Shared colors.** `frameColors` returns known nonempty colors when the type line is unknown; the type line only derives basic-land colors. Cover Ajani's Pridemate (white), Disa's Tarmogoyf (green), basic Forest.
5. **Catalog join by definition index.** `card_definitions_json()` is in `CardDefId` order and every pool row carries that index (all 1,250 checked). Pair rows by index, group by registry label for public lookups, use pool kind/eligibility for `of=card`; compute the common object answer after pairing. Removes `definitions_by_name`'s parallel name tables and first-match. Cover the Beast group (rows 102–104), an emblem's registry label (4 emblems have empty rules names), and `name_match("Avatar Kuruk", "card")` (back face) failing.
6. **Pending entry terms.** Render the pending create sentence from the resolved count and entry terms (`Projection::entry` currently goes to notes). Revenge of the Rats + one Gray Ogre in graveyard + 2 Doubling Season: expect "Pending: create 1 tapped Rat token."; second witness Cityscape Leveler's tapped Powerstone. Keep Cadet copy wording and singular Soldier control.

Pass 7 teaches whether Academy inspection now settles; if review 5 finds only exact-printing questions, advance.

Final check (deferred to review/CI; release build): card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load. Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
