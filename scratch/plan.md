# MTG-612 Plan — Derive unnamed token names under CR 111.4

Stacked on MTG-588. Outcome: an unnamed token's name is its subtypes plus "Token" (CR 111.4). 55 of 64 catalog tokens derive it. The other 9 keep the name their creating text specifies or copies: Ajani's Pridemate, Ballistic Boulder, Boo, Cadet, Koma's Coil, Marit Lage, Scion of the Deep, Tarmogoyf, Zeppelin. Jace and Heartwood count as unnamed (questions.md #1). Frozen `v2/manifest.json` packs and frozen evidence stay byte-identical (questions.md #3). No wire, `.pyi` or `public_api.json` change.

## Done

- Pass 1 (`b4fca3f07`): `default_token_name` in `state/src/card.rs`, `face`/`named_face` in `cards/src/tokens.rs`, prose stem in `ContentPack::token_name`, `token_renames.rs` (41 name records, 5 multi-subtype text tokens, `execution/6/<old>` retirements), CR 111.4 #1 `tested`, curated-pack `' Token'` suffix fallback.
- Pass 2 (`dcfbc86bf`, `d0d8afb1c`): extension rebuilt, Python tests and Academy fixtures read `<X> Token`, cr-examples evidence and receipts re-recorded in place (questions.md #8). Passing then: public_api check, the Python list, authored-match parity, all 20 `semantic_conformance_tests`. Not run: curated-pack vitest, `bench_states`.

## Done (continued)

- Passes 3–6 (`91b96d1fd`, `4a5e4dd9a`, `3e115d0b6`, `179981e73`, `fc9bcc100`): pilot seeds "X Token" text from the old "X" row when the writer lacks one; `ContentPack::token_noun`; Academy `tokenNoun` and retired-name aliases; `card_faces.name_match(name, request)` behind faces, art and credits; `CopyException::map`; Cadet copy wording; `explicit_token_names.json`; TLA audit. `effect-execution-v8.json` keeps "create 1 Food tokens." as frozen evidence.
- Restack on main `125767c54`: `cargo check -p managym-cards --tests` passes.

## Review decisions (marked for ship-review, questions.md #15, #16, #18)

1. A name-only history link omits disputed rules text rather than borrowing a namesake's.
2. Name-based art URLs carry the request kind and revalidate; the server keeps images by Scryfall ID.
3. New Academy frames carry an optional viewer-visible `object_id` on each stacked spell; old frames join only unambiguous associations (review 5 Q2).

## Pass 7 (done)

- `65d6e1ad1` catalog join by `card_def_id`, grouped by registry label (`definitions_by_label`); `of=card` only for non-fixture cards; art URLs always `?of=`; name-based images `no-cache` with printing-file ETag/304 (back stays immutable); hand cards look up `of=card` (`nameRequest`); `frameColors` uses shared colours without a type line.
- `8d251c9bc` pending create sentence names tapped/attacking/entry counters (`pending_tokens_description`); Revenge of the Rats test.
- `5e0b8d49b` history segments carry `subjects`; `subjectInspection` (inspect.ts) reads them at the shown stop, name-only otherwise; stack hover uses card or source permanent.
- Checked: card_faces/card_art pytest, vitest (board, card-faces), svelte-check 0 errors, cargo card roots fdn/s_z/a_c filters. Not run: e2e (installed-wheel route glob now `*.jpg?of=*`), Cityscape Leveler pending witness, extension rebuild (Rust change touches only summaries).

## Pass 8 (next) — from concept review 5 (`scratch/concept-review.html`, at `263184924`)

1. **Say "attacking" before the defender is chosen.** `Projection::batch` passes the creation binding's attack instruction to `pending_tokens_description`. Witnesses: Suki, Kyoshi Warrior + two Doubling Seasons ("Pending: create 1 tapped Ally token" today; forks end with four tapped attacking Ally Tokens); Gray Ogre beside Fire Navy Trebuchet (Ballistic Boulder). Revenge of the Rats stays the tapped-only control. Check the sentence and the final attackers.
2. **Inspect an ability's source by its reference.** Rail passes the trigger sentence to `subjectInspection`, whose name check returns null; the thumbnail asks art for the sentence; `stackName` turns "You gain 3 life" into a possessive. Keep the ability description as the row text; resolve the visible source (`source_permanent`) once for focus, hover and thumbnail; description alone when the source left. Witness: seed 23, Food Token 83 + Ajani's Pridemate token 85, activate Food, pass; Pridemate trigger names 85, live and restored.
3. **Join a stacked spell to its card by id.** `stackItems` takes the first unused card with a matching name across both seats: two Opts on seed 23 pair stack 85→card 23 and 84→card 73 (native says 85→73, 84→23), and the wrong card supplies object-anchored offers. Carry the spell's viewer-visible `object_id` from `decision_surface_view` into an optional Academy stack-entry field and join by it; keep the native stack id for stack-target offers; old frames use only unambiguous matches. Also Biogenic Upgrade with divided counters (label carries target shares): check the selected row and the Command's actual target. Patch `protocol/*.schema.json` if the frame schema covers the field.

Teaches: whether the stack view needs anything beyond the id join; after this pass, only the release check remains.

Final check (deferred to review/CI; release build): card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load. Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Closed deck tracker counts effective names** (review 5, pre-existing on main: `deck-tracker.ts` unchanged here). Opponent's Clone copying a Beast token counts "1 Beast Token"; copying the Ajani's Pridemate token counts a {1}{W} Pridemate deck card; native deck evidence says 1 Clone. Fix: derive visible-card counts from native physical-card evidence at the shown stop, unknown backing contributes nothing, no spectator information. Own Task (questions.md #17).
- **Face lookup never retries after a transport failure** (`card-faces.svelte.ts::load` caches failures as misses; also ordinary cards on main). Retain definitive misses, retry failed batches with bounded delay. Own Task.

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
