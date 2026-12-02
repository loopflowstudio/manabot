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

- Pass 11 (`17044baa3`, review 8 / questions.md #23, #24): `InspectSelection` (stack entry, object id or named line, scoped `match_id:viewer seat`) resolved by `inspect.ts::inspected` against the drawn board for both float and dock; `StackItem.targets` computed in `view.ts::stackItems` from the drawing projection (Rail no longer calls `targetNames`); lazy source index. Passing: vitest view/inspect/recent, svelte-check. Not run: a mounted-Board browser check (no component-mount harness; covered at the `boardView`/`inspected` level).

- Pass 12 (`7de1c1f89`, review 9 / questions.md #27, #28, #29): object pins resolve only against the drawn board (incl. Open hands); Board `branch` prop (Study address/attempt/plan, policy line serial) clears the pin, dock stays open; `recent.ts::targetNamer` names graveyard targets from one lazy per-position index. Passing: vitest view/inspect/recent, svelte-check. Not run: mounted Study branch switch (no component-mount harness).

- Pass 13 (`1600e9a85`, review 10 / questions.md #30, #32): `InspectChoice` `line` (line id + segment, scope `presentation.scope|branch`) and `offered` (label + decision revision; a past board shows none) replace `name`; `inspect.ts::inspected` reads `historyLine` from the rail's history; Rail passes the line, not the label. Passing: vitest view/inspect/recent (rewind, forward, rotate, other-track, other-branch, offered lifetime), svelte-check. Not run: mounted Watch rewind (no component-mount harness). Last planned Academy pass.

- Pass 14 (`905a54af4`, review 11 / questions.md #33, #35): offered pins keep the tray candidate or group item id and resolve against `inspect.ts::offeredCards` of the shown tray/panel (`TrayItem.candidate` carries the sideboard row with `text_box`); Board's `history` prop is `{ turns, scope }`, scope from `replay.ts::historyScope` (presentation track for Watch/Study, whole recording, or move log). Passing: vitest view/inspect/recent/replay (Learn rewind at same revision → empty, forward → text; recorded-viewer change keeps "Island" pin), svelte-check. Not run: mounted Replay (no component-mount harness). All planned passes built.

- Pass 15 (`8404cc587`, review 12 / questions.md #37, #38): open zone lists keep `view.ts::ZoneSelection` (player, zone, game:viewer scope) and read cards each stop via `openZoneCards`/`zoneCards` (Plate shares them); empty zone stays open ("No cards here at this stop"); scope or branch change closes it; unjoined spells preview by recorded label (`stackInspection`). Passing: vitest view/inspect (Learn empty-stop round trip, viewer change drops owner-only exile, twoOpts name-only and exact-id, departed-source ability), svelte-check. Not run: mounted Board (no component-mount harness). All planned passes built.

- Pass 16 (`2ce88dd64`, review 13, questions.md #39): open zone list with no visible cards reads `view.ts::NO_VISIBLE_ZONE_CARDS` ("No cards visible at this stop") in Board; `openZoneCards` comment says empty = none visible. Passing: vitest view (hidden-only exile ↔ face-up Mountain round trip), svelte-check. All planned passes built.

Decision pass 14 (realign after pass 16): review 13 (`0b4054f7a`, against `2512b1208`) had one finding — the empty-list wording — and pass 16 settles it; every other row of that review matched. No implementation work remains; advance to ship-review with the deferred findings below.

## Card performance check (2026-12-02)

Route `clean`. On the same Apple M4 Max with rustc 1.98.1, both uninstrumented release workloads stayed below the 2% regression threshold and reproduced their behavior digests. Base `b593967e8` and candidate `e1fc5f5a8` were built with the locked dependencies. Counts are whole-process retired instructions from `/usr/bin/time -l` on the binaries, run sequentially.

| Default workload | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| `bench_steps`, 512 games, 119,453 steps, 0 capped | 36,880,879,644 | 37,124,059,650 | +0.66% |
| `bench_search`, 40 decisions per seed, 0 cap hits | 641,946,596,755 | 646,442,575,465 | +0.70% |

The steps digest was `9897414478134187774` on both builds. Search also matched every per-decision action count and each seed's full score digest.

| Search seed | Simulations | Digest | BLAKE3 score digest on both builds |
|---:|---:|---:|---|
| 1 | 6,208 | 16432375288198849020 | `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45` |
| 2 | 7,424 | 12945150739141146268 | `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2` |
| 3 | 6,976 | 200128212830785895 | `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c` |

`bench_states` ran both token recipes with the `benchmark` feature and all layers. Counts below are millions of retired instructions for one whole recipe at each size, including setup.

| Shape | Build | 4 | 8 | 16 |
|---|---|---:|---:|---:|
| `duplicate-tokens` | Base | 257.1 | 238.9 | 344.7 |
| | Candidate | 246.1 | 239.0 | 346.2 |
| `collector-food` | Base | 194.7 | 150.2 | 190.1 |
| | Candidate | 194.6 | 151.0 | 191.2 |

Neither shape showed superlinear instruction growth across the measured sizes. All 189 checkpoint/layer work records matched across builds, including zero payment calls and states throughout. Duplicate-token priority observations contained 12, 20 and 36 permanents. Food resolution examined 4, 8 and 16 trigger sources and found one trigger per source. The combined stress digest includes serialized game state for the renamed tokens and differed across builds (base `a41615a16e780c27e4d3f1774eca182d76953a1a65b3f3e4dbfc61053142f76a`, candidate `7ec7f91c411ae1e7c9fdb2b8a855342823b178f46f3acfa454dfa6f7c93c67ce`).

## Remaining (review/CI)

Known: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load.

## Deferred findings

- **Study and policy-line reads can select different continuations** (review 10, pre-existing on main: `routes/replay/+page.svelte::seeLine` and the Study entry keep separate busy checks; this branch only added the `branch` key). A delayed policy-line response lands while Study is open, so controls show the policy line over the Study board. Fix: one current continuation supplies frame, branch, controls and return; the first selection owns the pending read, checks trace and decision on completion, releases on failure (review Q2: first selection wins). Regression: the delayed Hill Giant response. Own Task (questions.md #31).

- **Ordinary cast triggers described as "delayed ability"** (review 7, pre-existing on main: `agent/ability_description.rs:102`). `cast_triggers` enqueues inline, so `stacked_trigger_rule` has no event and `trigger_description` reads absence as delayed (CR 601.2i vs 603.7). Fix at the producer: use the retained event, else a neutral effect description; keep genuine delayed and modal triggers' instructions. Touches LLM text and recorded labels, so its own Task.

- **Closed deck tracker counts effective names** (reviews 5 and 6, pre-existing on main: `deck-tracker.ts` unchanged here). Opponent's Clone copying a Beast token counts "1 Beast Token"; copying the Ajani's Pridemate token counts a {1}{W} Pridemate deck card; native deck evidence says 1 Clone. Fix: derive visible-card counts from native physical-card evidence at the shown stop, unknown backing contributes nothing, no spectator information. Own Task (questions.md #17).
- **Face lookup never retries after a transport failure** (reviews 5 and 6) (`card-faces.svelte.ts::load` caches failures as misses; also ordinary cards on main). Retain definitive misses, retry failed batches with bounded delay. Own Task.

- **Exact face for a shared name.** Resolve the viewer-authorized native definition in its own catalog and retain a stable optional reference for the shown face in future recordings, accounting for copies, exceptions and face-down objects; persisting a hidden backing identity in an exported viewer track would disclose it permanently. Older name-only tracks keep the conservative fallback. Own Task.
- **History jump rows hide their card names from the keyboard** (review 11, pre-existing on main: `Rail.svelte::lineSegments(…, false)` was non-focusable on jump rows before this branch). Fix: each name in a jump row gets its own keyboard-reachable inspect action beside Enter-to-jump; cover a cast row with spell and target. Own Task (questions.md #34).
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.

## Compress (2026-12-02)

Retired token labels share the catalog index used by face and art requests. The board and deck tracker share the face request. An inspection carries the object resolved at the drawn stop through to the floating or docked preview. Replay returns the history scope with its turns. Checkpoint binding fixes the stored program's row before seeding the new spelling.

Focused checks passed for 475 Academy UI tests, 15 face and art tests, three checkpoint binding cases, and Svelte diagnostics. The checkpoint regression also asserted the original program row after seeding.
