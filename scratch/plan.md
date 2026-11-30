# MTG-491 Make replacement-effect order the affected player's choice

Slice 1 (`08b5b0307`): native source traversal, active-player-first simultaneous choices, resumable Manifest Dread; 18 focused debug tests.

Slice 2 (`d8a54ae5c`): replacement offers share public object references with continuation records; live permanent/emblem and Lightning Bolt witnesses pass across native skipping, LLM text, Academy modal/narration and Command replay. Pinned pilot, public API, frozen semantic receipts and frontend prompt test passed on the rebuilt cp313 extension.

## Slice 3 — one member-question queue (next pass)

From the concept review (`08685b711`, `scratch/concept-review.page.html`). `prepare_event_members` in `managym/src/flow/proposed_event.rs` schedules a batch's choices through three channels: early returns for meld order (`flow/zones.rs` `meld_order_choice`) and enter-attacking, a `Vec<EntryDecision>`, and a single `replacement: Option<(usize, Decision)>` slot merged by two branches. Only the latter two follow CR 101.4, so a non-active owner's meld order (CR 712.4) on a lower member is asked before a later member's active-player replacement choice (plausible, untested).

Do:

1. Generalize `EntryDecision` to one member question with `object: Option<ObjectId>` (review recommendation: one type, not a sibling). Push meld order and enter-attacking onto the queue instead of returning early.
2. One `next_question(questions, active)`: keep the active player's questions if any (CR 101.4); a single question needing an entrant pick begins directly; several entry questions become `OrderEntryChoices`; otherwise begin the lowest-member question. Keep the preference that a local replacement order skips the entrant pick. Delete the `replacement` slot, both merge branches and the same-player tie rule (drop it from `scratch/questions.md`).
3. Name the sampling guard predicate in `flow/search.rs` (`EventBatch::evaluated_movers`), e.g. `PendingEvent::retains_choice_state` = `applied`, `copy_chosen` or `entry.chosen`; keep the cursor term only for the paused member. No behavior change.
4. Directed test beside `entry_and_other_replacement_choices_share_apnap_order`: a board wipe with a non-active-owned melded permanent as the lower member and an active-player creature with two competing die replacements; the active player is asked first. Keep the existing test as the control.

Validate: the 16 focused lib tests (`cargo nextest run --lib -E 'test(/replacement|manifest_dread|apnap/)'`, debug, `CARGO_BUILD_JOBS=2 --test-threads 2`) plus the new test; rebuild the extension and rerun the live witness and pinned pilot only if offer order changed for existing fixtures.

Teaches: whether meld/attacking choices interleave cleanly with replacement choices under one rule, closing the scheduler.

Review choice (reversible): non-entry replacements stay out of `OrderEntryChoices`. The alternative adds a "which event first" offer that reveals nothing and changes Academy-pinned offer counts.

Not changing: `Decision::OrderReplacement` keeps its name (picks one, then re-checks per CR 616.1e); renaming touches hashed tokens, frozen stage strings and narration keys.

## Deferred findings

- Engine Budget digests and release benchmarks go to `card-perf` and CI. Removing `SlotOrder` changes damage-offer order when seat 1 owns the lower permanent slot; trace a changed digest to its first affected decision before recording it with a reason.
- `conformance_tests`, `rules_tests`, `scenario_tests` and broad Academy suites run in CI.

## Stress States for `card-perf`

Changes to `for_each_functioning_replacement` and `advance_event_batch` run on every proposed event (damage, death, life gain, counter placement, token creation, battlefield entry). Run these `managym/examples/bench_states.rs` states before and after on one machine:

1. **`entry-cascade`**: `Doubling Season`, `Gratuitous Violence`, `Fog Bank`, and `N` creatures cycling `Ajani's Pridemate`, `Hinterland Sanctifier`, etc. — exercises competing combat damage replacements (`ModifyDamage`: `Fog Bank` vs `Gratuitous Violence`), `Doubling Season` token/counter replacements, and large-board replacement scans with many non-replacement creatures.
2. **`angel-life-gain`**: Food's life gain under `N` copies of `Angel of Vitality` — exercises `N` competing `ModifyLifeGain` choices in `OrderReplacement` (`O(N^2)` replacement collection over sequential picks).
3. **`giada-entry`**: `Rise of the Dark Realms` returning `N` Angels under four Giadas and Sakashima — exercises simultaneous battlefield entry replacements and APNAP scanning across `N` entrants in `advance_event_batch`.
4. **`militant-mill`**: `Dread Summons` milling 8 cards per player with `N` `Dryad Militant`s — exercises `N` competing `GraveyardInstead` replacements per milled instant/sorcery.
5. **`mixed`** (zero/sparse-replacement large-board control): verifies that prefiltering `!replacement_effects.is_empty()` before `layer_views` avoids `O(N)` layer reads when no permanent carries replacement effects, and confirms `bench_steps` / `bench_search` stay within Engine Budget tolerance.
