# MTG-612 Plan — Derive unnamed token names under CR 111.4

Stacked on MTG-588. Outcome: an unnamed token's name is its subtypes plus "Token" (CR 111.4). 55 of 64 catalog tokens derive it. The other 9 keep the name their creating text specifies or copies: Ajani's Pridemate, Ballistic Boulder, Boo, Cadet, Koma's Coil, Marit Lage, Scion of the Deep, Tarmogoyf, Zeppelin. Jace and Heartwood count as unnamed (questions.md #1). Frozen `v2/manifest.json` packs and frozen evidence stay byte-identical (questions.md #3). No wire, `.pyi` or `public_api.json` change.

## Done

- Pass 1 (`b4fca3f07`): `default_token_name` in `state/src/card.rs`, `face`/`named_face` in `cards/src/tokens.rs`, prose stem in `ContentPack::token_name`, `token_renames.rs` (41 name records, 5 multi-subtype text tokens, `execution/6/<old>` retirements), CR 111.4 #1 `tested`, curated-pack `' Token'` suffix fallback.
- Pass 2 (`dcfbc86bf`, `d0d8afb1c`): extension rebuilt, Python tests and Academy fixtures read `<X> Token`, cr-examples evidence and receipts re-recorded in place (questions.md #8). Passing then: public_api check, the Python list, authored-match parity, all 20 `semantic_conformance_tests`. Not run: curated-pack vitest, `bench_states`.

## Concept review (`scratch/concept-review.html`, at `3410081f1`)

Every finding below is queued for the next passes unless listed under Deferred.

1. **Checkpoint text split.** Loading the v11 pilot leaves `Text("Ally Token")` (also Food, Treasure) at the writer-wide mean, not the old `Text("Ally")` vector; bare `Ally` stays live as a subtype, so no rename applies. `effect_execution.rs::lki` emits the name as text. Fix in `manabot/policy/binding.py::rebind_program_tokens`: for each `token_renames.rs` name transition whose old text key is still live, seed the new name-text row from the writer's old row and keep the old row. If the writer already has both rows, keep both. Test: historical writer without `Text("Ally Token")`, compare the old vector against both current reads; a multi-word rename (Elf Warrior); a writer that learned both. Repro snippet is in the review page.
   - Review choice: seed both spellings from one learned row (review question 1, the recommended direction). Alternative passed over: leave the new row unseen, which drops learned signal for every LKI read of a departed token.
2. **Prose double noun.** `ContentPack::token_name` returns a prose stem under an accessor name. Rename it to a prose-specific operation (e.g. `token_prose_noun`) and handle the zero-subtype default `"Token"` so "Token token" cannot appear. Academy `board/tell.ts::tell` prints "You created a Treasure Token token" / "2 Dwarf Berserker Token tokens": inflect display text only, keep the canonical name as the inspection target, keep Boo, copies, old recorded labels and concealed objects readable; update `tell.test.ts` to current labels.
3. **Historical label lookup.** `card_faces(["Ally"])` is empty and `printings().get("ally")` is None, so retained recordings (`choice-navigation-w17-token-cards.json`) lose face, art and credit. Resolve the 41 old names from `token_renames.rs` as aliases at the Academy lookup boundary (`card_art.py`, `card_faces.py`), exact current identity first; return the input label unchanged.
   - Review choice: show "Ally" as recorded with today's "Ally Token" printing (review question 2, recommended). Alternative passed over: no alias, which blanks inspection on every pre-change recording.
4. **Pack fallback too loose.** `resolveTreatment("Island Token")` resolves to the card Island. In `curated-pack.ts::packIdentity` match exact names first, then admit only the documented legacy token aliases with token identity. Vitest: Ally, Clue, Island Token counterexample.
5. **Payment e2e selector.** `academy/ui/e2e/decision-surface.spec.ts` lines ~78 and 100 select `data-card-name="Treasure"`; Playwright fails at 78, and the absence check at 100 passes vacuously. Select `Treasure Token`, verify the same instance leaves after payment, through reload and duplicate Command delivery.
6. **Explicit-name checks are weak.** `scryfall.rs::unnamed_tokens_are_named_for_their_subtypes` accepts a typo'd Cadet and would reject a real explicit name ending in " Token". `check_scryfall.py::problems` accepts a bare "Dwarf Berserker" and "Boo Token". Pin the 9 explicit names literally; unnamed rows must equal `default_token_name(subtypes)`; the Scryfall check compares the printing title with the definition's proper presentation (named: exact; unnamed: title + " Token" equals name). Add real-card probes: Minsc gives Boo a subtype and the name stays Boo; Rite of Replication copying a token keeps the copied name.
7. **Sync.** MTG-588 is at `57d537d90` (re-recorded the same evidence/receipts for Wall of Tears); main is at `cbcfcdc92` (card sets split into crates). Sync through the stack, keep the parent's rule changes, regenerate cr-examples evidence and receipts from the combined tree. Drop incidental formatting diffs in `agent/heuristic/choices.rs`, `flow/mana/autotapper.rs`, `agent/env.rs`, `python/vector_env_bindings.rs`.

## Next passes

- **Pass 3 — native and checkpoint (findings 7, 1, 2-native, 6).** Sync first (the Graph's sync step), then rebind split, prose rename, exact-name checks and Minsc/Rite probes. Teaches whether the rebind keeps `tests/model/test_pinned_pilot.py` at zero drift and whether conformance needs another re-record after sync. Rebuild the extension once at the end.
- **Pass 4 — Academy (findings 2-tell, 3, 4, 5).** Alias lookup, tell inflection, pack exact-first matching, e2e selector. Needs `npm ci` in `academy/ui` for vitest and the decision-surface Playwright spec (its own config). Teaches whether retained recordings inspect correctly.
- Final check: card-perf `bench_states` (`duplicate-tokens`, `collector-food`) before/after; expected no change since names derive once at catalog load.

Known from earlier runs: 4 smoke tests (`elemental_world_tests`, `random_smoke_*`) and `test_learn_evidence` brush the 300 s limit under machine load; leave to CI.

## Deferred findings

- **Shared-name face ambiguity** (review finding 8, predates this change). Three Beast definitions share "Beast Token"; `card_faces(["Beast Token"])` returns the 3/3, and `Inspect.svelte::ptProvenance` can invent "+1/+1 other effects" on a 4/4. Fix: resolve the face by recorded definition where known; for an ambiguous name-only request omit printed P/T. Own Task.
- Dedicated `cr_111` rules tests for type-changing and `CardPredicate::named` beyond the finding 6 probes; add if review asks.
