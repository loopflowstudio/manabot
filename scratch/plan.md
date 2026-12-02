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

- Pass 7 (`65d6e1ad1`, `8d251c9bc`, `5e0b8d49b`): catalog join by `card_def_id`; `?of=` art URLs with no-cache/ETag; pending creation names tapped/attacking/counters; history `subjects` + `subjectInspection`.
- Pass 8 (`60c2e9a95`, `378036a2b`): pending "attacking" from `EventBinding::Created` (Suki test); stack entries carry optional viewer-visible `object_id` (six protocol schemas); `StackItem.source`; ability rows read their description. Not run: extension rebuild (installed `.so` predates `StackEntryView.object_id`; review 6 used a rebuilt one).

- Pass 9 (`0029e552d`, `6f70982be`): spell/ability prompt wording, "Pass priority", native `stack_source:<id>` → `StackEntryView.source_object` (seven schemas), Reassembling Skeleton fdn test. Passing then: vitest view+prompt, svelte-check, Rust schema + fdn, Python protocol tests. Extension was not rebuilt in that pass.

## Pass 10 — next (from concept review 7, `f196f8fa3`)

Delivers: a stack row a player can decide from, exact spell sources, and green retained fixtures. Teaches whether the rebuilt producer and the retained Academy fixtures now agree.

1. **Rebuild the extension first** (cp313 `.so`, atomic rename), then refresh fixtures from replay: `choice-navigation-opening-v1.json` gains only `object_id = 4` (Divide by Zero, entry 98, LEARN) and `object_id = 61` (Savannah Lions, entry 133, PAY_OR_NOT); keep the exact-projection assertion in `tests/academy/test_choice_navigation.py::test_retained_choice_position`. Run `scripts/refresh_academy_fixtures.py` for any `source_object` additions.
2. **Stack row keeps the recorded instruction.** `view.ts::stackName`/`stackAccessibleName` currently cut native descriptions at the first em dash, so `token.dragon`/`token.soldier` attack triggers (seed 23, cold restore, entries 87/86) read "Dragon Token's trigger" without "add one/four red mana". Show the committed entry's recorded description; full text on hover/focus when the row truncates; keep the distinct announcement wording while an activation is being paid. Replace the `view.test.ts` fixture "You gain 3 life" with the producer's real format (`<source>'s trigger — <text>`).
3. **Exact source for a visible spell.** Cityscape Leveler (card 8, spell 94, trigger 95; seed 23, 8 Mountains vs Counterspell) and Volcanic Torrent cascade (entry 92 over spell 91, card 18): extend the native exact-source check to stack spells, and have `view.ts::abilitySource` index projected stack cards (one frame-local index, not per-entry zone scans). Independent of `StackItem.card` and target offers. Link ends when the spell leaves the stack (review Q2, recommended; alternative "follow the card to the graveyard" passed over because it names a new object as source, CR 400.7). Ability text stays inspectable after the source is countered (review Q1, recommended).
4. **No title lookups.** `Rail.svelte` hover falls back to the row title, so `Inspect.svelte` asks faces/art for "Cityscape Leveler's trigger"; request card details only for a real card or object label.
5. Live ability witness exercising `source_object` through capture, restore and display (Rust or Academy test).

Checks: vitest view/prompt/inspect, svelte-check, targeted fdn/Leveler Rust test in debug, `tests/academy/test_choice_navigation.py`, Academy protocol tests.

Final check (deferred to review/CI; release build): card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load. Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Ordinary cast triggers described as "delayed ability"** (review 7, pre-existing on main: `agent/ability_description.rs:102`). `cast_triggers` enqueues inline, so `stacked_trigger_rule` has no event and `trigger_description` reads absence as delayed (CR 601.2i vs 603.7). Fix at the producer: use the retained event, else a neutral effect description; keep genuine delayed and modal triggers' instructions. Touches LLM text and recorded labels, so its own Task.

- **Closed deck tracker counts effective names** (reviews 5 and 6, pre-existing on main: `deck-tracker.ts` unchanged here). Opponent's Clone copying a Beast token counts "1 Beast Token"; copying the Ajani's Pridemate token counts a {1}{W} Pridemate deck card; native deck evidence says 1 Clone. Fix: derive visible-card counts from native physical-card evidence at the shown stop, unknown backing contributes nothing, no spectator information. Own Task (questions.md #17).
- **Face lookup never retries after a transport failure** (reviews 5 and 6) (`card-faces.svelte.ts::load` caches failures as misses; also ordinary cards on main). Retain definitive misses, retry failed batches with bounded delay. Own Task.

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
