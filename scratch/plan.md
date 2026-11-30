# MTG-491 Make replacement-effect order the affected player's choice

Slice 1 was implemented in `08b5b0307`. Native source traversal, active-player-first simultaneous choices, and resumable Manifest Dread passed 18 focused debug tests covering Commands on forks, lifelink, emblems, payment and hidden-move sampling.

## Slice 2 Verify policy input v11, LLM text and Academy

- Preserve card-name casing in replacement narration in
  `managym/academy/recording.py`, as for combat damage assignment.
- Add a native v11 observation witness for a permanent and an emblem
  competing on the same event. Check decision code 29, both candidate
  `effect_execution` records, per-offer public source focus, and
  `order_replacement` in decision context.
- Drive a live position with real cards through the Python engine,
  `manabot/semantic/text_observation.py` and Academy. Twinflame Tyrant
  and Crystal Barricade with noncombat damage to another creature is
  a suitable position. Both modes must remain visible under
  `skip_trivial`, including their source focus and instructions.
  Check v11 batch projection, the Academy modal and narration, and
  agreement after Command replay. Use the scenario setup and recording
  fixtures in `tests/academy/` and the projection patterns in
  `tests/verify/test_native_observation_contract.py`.
- Keep v11 columns, decision codes, serialized keys and learning tokens.
  This Task changes no card definitions or set ledgers.
- Run the focused native observation and live Python checks. Rebuild
  the extension once for the Python check using the root instructions
  in `AGENTS.md`. The engine-only slice did not rebuild the extension.
- The supplemental `cr_614` integration filter, semantic conformance
  receipts, pinned pilot, public API and named layout checks, and Engine
  Budget digests remain unverified. Run focused checks and leave broad
  Academy suites or release benchmark runs to CI and `card-perf` as
  needed. Canonical damage order can change offer indices when seat 1
  owns the lower permanent slot. Trace a changed receipt or digest to the
  first affected decision before recording any intended move. Preserve
  earlier receipts and use the relevant `--reason` recording procedure.
- Refresh Academy fixtures if the change reaches them. Update
  `scratch/tour.yaml` in this final slice.

## Stress States for `card-perf`

Changes to `for_each_functioning_replacement` and `advance_event_batch` run on every proposed event (damage, death, life gain, counter placement, token creation, battlefield entry). Run these `managym/examples/bench_states.rs` states before and after on one machine:

1. **`entry-cascade`**: `Doubling Season`, `Gratuitous Violence`, `Fog Bank`, and `N` creatures cycling `Ajani's Pridemate`, `Hinterland Sanctifier`, etc. — exercises competing combat damage replacements (`ModifyDamage`: `Fog Bank` vs `Gratuitous Violence`), `Doubling Season` token/counter replacements, and large-board replacement scans with many non-replacement creatures.
2. **`angel-life-gain`**: Food's life gain under `N` copies of `Angel of Vitality` — exercises `N` competing `ModifyLifeGain` choices in `OrderReplacement` (`O(N^2)` replacement collection over sequential picks).
3. **`giada-entry`**: `Rise of the Dark Realms` returning `N` Angels under four Giadas and Sakashima — exercises simultaneous battlefield entry replacements and APNAP scanning across `N` entrants in `advance_event_batch`.
4. **`militant-mill`**: `Dread Summons` milling 8 cards per player with `N` `Dryad Militant`s — exercises `N` competing `GraveyardInstead` replacements per milled instant/sorcery.
5. **`mixed`** (zero/sparse-replacement large-board control): verifies that prefiltering `!replacement_effects.is_empty()` before `layer_views` avoids `O(N)` layer reads when no permanent carries replacement effects, and confirms `bench_steps` / `bench_search` stay within Engine Budget tolerance.
