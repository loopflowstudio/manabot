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

- Pass 10 (`105b631b4`, `4b5da76e1`, `c7a6cc13f`, `0185715ae`): `stack_source` includes stack spells (Leveler bro test, five schema descriptions); cp313 extension rebuilt; navigation fixture gains only `object_id` 4 and 61; stack rows quote the whole native description with a `title`; `abilitySource` reads one frame-local `SourceIndex`; sourceless abilities preview kind + text via `onpreviewability` with no face/art requests; live Leveler witness through GameSession and snapshot restore. Passing: `test_choice_navigation.py`, `test_stack_targets.py`, vitest view/prompt/inspect, svelte-check, bro/fdn source tests and the four Rust schema tests in debug. Finding: the live Leveler label still reads "delayed ability" (deferred finding below).

## Next: pass 11 (review 8, `a42fe60ad`; questions.md #23, #24)

Both findings reproduced in the mounted Board at the Leveler seed-23 position (closed game, seat 1 counters with Counterspell).

1. **Pinned inspection is scoped to game, branch, viewer and selected subject.** Today `Board.svelte::show` saves resolved name/text/card ID and the dock re-looks the ID up in whatever board is shown, with cached text as fallback: after Counterspell resolves the dock still shows the Leveler's 8/8 for entry 95; switching to seat 0's projection still shows seat 1's hand Counterspell. Fix in `Board.svelte::show`, `Rail.svelte::hoverStack`, `inspect.ts::InspectSubject`: keep the selection (a stack row keeps its entry ID), derive the preview from the displayed board at the shown stop (source while `source_object` is live, the entry's own instructions after, cleared when the entry leaves), clear on viewer change or when out of scope; never retain private text. Keep the dock preference itself.
2. **Stack target labels read the drawn board.** `Rail`'s `targetNames` reads the live frame, so revisiting the three-entry stop after the Beast died shows "a spell"/"a card no longer there" instead of "Cityscape Leveler"/"Beast Token". Use the same `boardView(drawn)` projection for target labels and accessible names as for source and target line; the rail keeps the current frame only for its live decision.
3. While there: `view.ts::stackItems` builds the source index lazily on first ability lookup, local to one projection.

Tests: a browser/vitest regression that changes the frame beneath a focused row without a second focus event, then switches closed viewer projections (private name and text disappear even with no replacement selection); a replay regression that visits the stop, returns to now and revisits, asserting both target names each visit. Teaches whether inspection state has one owner per shown stop.

## Remaining (review/CI)

Card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after in release; expected no change since names derive once at catalog load. Known: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load.

## Deferred findings

- **Ordinary cast triggers described as "delayed ability"** (review 7, pre-existing on main: `agent/ability_description.rs:102`). `cast_triggers` enqueues inline, so `stacked_trigger_rule` has no event and `trigger_description` reads absence as delayed (CR 601.2i vs 603.7). Fix at the producer: use the retained event, else a neutral effect description; keep genuine delayed and modal triggers' instructions. Touches LLM text and recorded labels, so its own Task.

- **Closed deck tracker counts effective names** (reviews 5 and 6, pre-existing on main: `deck-tracker.ts` unchanged here). Opponent's Clone copying a Beast token counts "1 Beast Token"; copying the Ajani's Pridemate token counts a {1}{W} Pridemate deck card; native deck evidence says 1 Clone. Fix: derive visible-card counts from native physical-card evidence at the shown stop, unknown backing contributes nothing, no spectator information. Own Task (questions.md #17).
- **Face lookup never retries after a transport failure** (reviews 5 and 6) (`card-faces.svelte.ts::load` caches failures as misses; also ordinary cards on main). Retain definitive misses, retry failed batches with bounded delay. Own Task.

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
