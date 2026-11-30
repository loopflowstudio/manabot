# MTG-491 Make replacement-effect order the affected player's choice

Slice 1 was implemented in `08b5b0307`. Native source traversal, active-player-first simultaneous choices, and resumable Manifest Dread passed 18 focused debug tests covering Commands on forks, lifelink, emblems, payment and hidden-move sampling.

Slice 2 was implemented in `d8a54ae5c`. Replacement offers use the same public object references as continuation records, and Academy Review preserves source-name casing. The permanent/emblem witness verifies v11 decision 29, both execution records and their source rows. The live Lightning Bolt game verifies both options under native skipping, LLM instructions and focus, the Academy modal and narration, and agreement after Command replay.

The rebuilt CPython 3.13 extension passed the live witness, named layout, pinned pilot, public API, and focused narration checks. The 16 native replacement tests, six `cr_614_replacement` tests, 14 frozen semantic receipts and their inventory, and the frontend replacement-prompt test passed. Academy fixture regeneration changed only fresh match IDs and their frame hashes, so those rewrites were discarded.

Engine Budget digests and release benchmarks are deferred to `card-perf` and CI. Canonical damage order can change offer indices when seat 1 owns the lower permanent slot. Trace a changed digest to the first affected decision before recording an intended change with its reason. Broad Academy suites remain for CI.

## Stress States for `card-perf`

Changes to `for_each_functioning_replacement` and `advance_event_batch` run on every proposed event (damage, death, life gain, counter placement, token creation, battlefield entry). Run these `managym/examples/bench_states.rs` states before and after on one machine:

1. **`entry-cascade`**: `Doubling Season`, `Gratuitous Violence`, `Fog Bank`, and `N` creatures cycling `Ajani's Pridemate`, `Hinterland Sanctifier`, etc. — exercises competing combat damage replacements (`ModifyDamage`: `Fog Bank` vs `Gratuitous Violence`), `Doubling Season` token/counter replacements, and large-board replacement scans with many non-replacement creatures.
2. **`angel-life-gain`**: Food's life gain under `N` copies of `Angel of Vitality` — exercises `N` competing `ModifyLifeGain` choices in `OrderReplacement` (`O(N^2)` replacement collection over sequential picks).
3. **`giada-entry`**: `Rise of the Dark Realms` returning `N` Angels under four Giadas and Sakashima — exercises simultaneous battlefield entry replacements and APNAP scanning across `N` entrants in `advance_event_batch`.
4. **`militant-mill`**: `Dread Summons` milling 8 cards per player with `N` `Dryad Militant`s — exercises `N` competing `GraveyardInstead` replacements per milled instant/sorcery.
5. **`mixed`** (zero/sparse-replacement large-board control): verifies that prefiltering `!replacement_effects.is_empty()` before `layer_views` avoids `O(N)` layer reads when no permanent carries replacement effects, and confirms `bench_steps` / `bench_search` stay within Engine Budget tolerance.
