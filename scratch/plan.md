# MTG-491 Make replacement-effect order the affected player's choice

Slice 1 (`08b5b0307`): native source traversal, active-player-first simultaneous choices, resumable Manifest Dread; 18 focused debug tests.

Slice 2 (`d8a54ae5c`): replacement offers share public object references with continuation records; live permanent/emblem and Lightning Bolt witnesses pass across native skipping, LLM text, Academy modal/narration and Command replay. Pinned pilot, public API, frozen semantic receipts and frontend prompt test passed on the rebuilt cp313 extension.

Slice 3 (`93fdbcf63`): one active-player-first queue for meld, entry and replacement choices, with hidden-move sampling guarded by the paused member and retained replacement or entry state. All 17 focused debug tests passed, including the board wipe that commits after both players choose. The live Bolt witness has a single affected member and the pinned pilot decks cannot reach mixed member questions, so the Python checks were carried forward from Slice 2.

Concept review of Slice 3 (`1f5ee3c8a`): concepts align; one queue applies CR 101.4 to every member question; no implementation pass remains. The review re-ran the 17 focused debug tests at `a9e9d2a08` (all pass).

Chosen for review: when the active player has an entrant question and an earlier non-entry question, `next_question` offers the entrant question first (CR 101.4 lets one player order their own choices). Alternative: follow member order; passed over because both are legal and member order would add a rule.

Settled review notes: `Decision::OrderReplacement` keeps its name (hashed tokens, frozen stage strings, Academy narration keys); `OrderEntryChoices` holding `MemberQuestion` with `entrant()` panicking on a non-entrant is accepted, since `next_question` is the single constructor.

## Deferred findings

- `PendingEvent::retains_choice_state` (`managym/src/flow/proposed_event.rs:589`) omits two answered choices: `second_card_first` (meld order) and `entry.attack_target` (enter attacking). No behavior or digest changes today, because neither move starts in a hidden zone. Fix: add both to the predicate (two lines) so the name is true for future callers.

- Engine Budget digests and release benchmarks go to `card-perf` and CI. Removing `SlotOrder` changes damage-offer order when seat 1 owns the lower permanent slot; trace a changed digest to its first affected decision before recording it with a reason.
- `conformance_tests`, `rules_tests`, `scenario_tests` and broad Academy suites run in CI.

## Stress States for `card-perf`

Changes to `for_each_functioning_replacement` and `advance_event_batch` run on every proposed event (damage, death, life gain, counter placement, token creation, battlefield entry). Run these `managym/examples/bench_states.rs` states before and after on one machine:

1. **`entry-cascade`**: `Doubling Season`, `Gratuitous Violence`, `Fog Bank`, and `N` creatures cycling `Ajani's Pridemate`, `Hinterland Sanctifier`, etc. — exercises competing combat damage replacements (`ModifyDamage`: `Fog Bank` vs `Gratuitous Violence`), `Doubling Season` token/counter replacements, and large-board replacement scans with many non-replacement creatures.
2. **`angel-life-gain`**: Food's life gain under `N` copies of `Angel of Vitality` — exercises `N` competing `ModifyLifeGain` choices in `OrderReplacement` (`O(N^2)` replacement collection over sequential picks).
3. **`giada-entry`**: `Rise of the Dark Realms` returning `N` Angels under four Giadas and Sakashima — exercises simultaneous battlefield entry replacements and APNAP scanning across `N` entrants in `advance_event_batch`.
4. **`militant-mill`**: `Dread Summons` milling 8 cards per player with `N` `Dryad Militant`s — exercises `N` competing `GraveyardInstead` replacements per milled instant/sorcery.
5. **`mixed`** (zero/sparse-replacement large-board control): verifies that prefiltering `!replacement_effects.is_empty()` before `layer_views` avoids `O(N)` layer reads when no permanent carries replacement effects, and confirms `bench_steps` / `bench_search` stay within Engine Budget tolerance.
