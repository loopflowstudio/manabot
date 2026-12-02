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

## Pass 9 (next) — concept review 6 (`7c28d7bfa`, against main `4433cd324`)

1. **Viewer-relative priority prompt.** Repro: closed-deck seed 23, 40 Plains each; seat 0 controls Food Token, sacrifices it, passes to seat 1. Today seat 1 reads "You gain 3 life is on the stack" and a button "Resolve You gain 3 life" (`promptLine`, `primaryLabel` use controller-relative `StackEntryView.label`). Fix: prompt names a spell by its name, an ability by kind and controller ("Your opponent's activated ability is on the stack"), text quoted on the row under its controller; button reads "Pass priority" (review Q1, recommended; taken). Keep the pass-priority Command. Check visible text and accessible label from both seats and after the source left. Acceptance: after both pass, seat 0 20→23, seat 1 stays 20.
2. **Ability source in its actual zone.** Repro: seed 23, 15 Reassembling Skeletons + 25 Swamps; Skeleton library→battlefield→graveyard, activate with two Swamps; restored projection has graveyard card 16, entry 85 source 16, `stackSubjectName` returns null (Cityscape Leveler: 8 Swamps, card 16, entry 91). Fix: `StackItem.source` resolves the exact source if visible at the shown stop in any public zone (one subject for hover, focus, thumbnail, also while announcing); spell card and source stay distinct, so inspection never moves the graveyard card or takes its offers. Never join by physical card id across zone changes (successor risk); publish only what the viewer has at this stop. Check sacrificed Food, left-and-returned object, opponent hidden card.
3. **Recorded stack has one owner for rows.** Repro: Biogenic Upgrade (2 counters Gray Ogre, 1 Hill Giant), strip `object_id` from the frame: `stackItems` shows entry 122 with division text plus synthetic entry −3 "Biogenic Upgrade". Fix: when a frame has stack entries, draw exactly those rows in native order; a viewer-safe association only enriches an entry; per-seat spell lists become rows only for recordings with no entries (review Q2, recommended; taken). Keep unresolved object-target offers in the tray and list. Tests: divided-share label, two Opts, cards-only recording. No English-prefix parsing, no controller guess.
4. **Drop unrelated formatting hunks** vs base in `agent/heuristic/choices.rs::shared_mana_tap`, `flow/mana/autotapper.rs::authority`, `agent/env.rs`, `python/vector_env_bindings.rs` (`git checkout origin/main -- <file>` if the branch has no semantic change there; check first).

Teaches: whether Academy's stack/prompt derive from one viewer-safe projection. Checks: vitest for prompt/view/stack, svelte-check, Rust fmt on touched crates, cargo card roots only if Rust moves.

Final check (deferred to review/CI; release build): card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load. Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Closed deck tracker counts effective names** (reviews 5 and 6, pre-existing on main: `deck-tracker.ts` unchanged here). Opponent's Clone copying a Beast token counts "1 Beast Token"; copying the Ajani's Pridemate token counts a {1}{W} Pridemate deck card; native deck evidence says 1 Clone. Fix: derive visible-card counts from native physical-card evidence at the shown stop, unknown backing contributes nothing, no spectator information. Own Task (questions.md #17).
- **Face lookup never retries after a transport failure** (reviews 5 and 6) (`card-faces.svelte.ts::load` caches failures as misses; also ordinary cards on main). Retain definitive misses, retry failed batches with bounded delay. Own Task.

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
