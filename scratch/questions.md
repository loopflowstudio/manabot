# MTG-698 working notes

## MTG-698 kickoff assumptions (2026-12-03, headless)

- **Card-type flags:** Included all 9 CR `CardType` variants (`is_instant`, `is_sorcery`, `is_kindred` in addition to the 6 permanent types) plus `is_legendary`; excluded set-specific subtypes (`is_ally`, `is_lesson`). Reversible before training starts.
- **Sideboard encoding:** Used `zone = 0` + `outside: FLAG` (keeping `ZONE` category size = 8 = `POOL_ZONE`) rather than adding `SIDEBOARD_ZONE = 9`, matching CR 400.11 and v11's `card::OUTSIDE`.
- **Sideboard emission gating:** Gated remaining sideboard inventory on IR-derived `accesses_outside_game(CardDefId)` over viewer-disclosed decks/visible objects (plus unconditional `revealed_outside_game()`), because our CPU probe on `tla-frontier-c5fba4-w64.json` showed all 134 TLA decks carry 12–19 leftover draft-pool sideboard cards and unconditional emission slows `ScenePolicy(64, 4, depth=2)` by +26.9% (+15 nodes) to +79.4% (+30 nodes) while zero TLA cards access outside-game cards.
- **Bloodbending Learn fixture:** Kept `caster`'s own disclosed sideboard visible during `controlled`'s `Decision::Learn` (matching `Observation.agent_sideboard` and CR 100.4) while asserting `controlled`'s sideboard (`hidden`) is strictly absent from `scene.nodes`, `SceneInput` is identical across `hidden` values, and neither sideboard appears in Learn offers.
- **Paired v1 Scene control:** Planned 2 fresh matched v1 Scene seeds at stack base `50dd3c8fa9` (same R14 batched scoring, same L4 window) rather than comparing wall time against pre-R14 unbatched `tla_scene_parity` timings, paired with a temporary read-only v1-layout compatibility adapter (`# compatibility: remove in 0.4.0 (scene-v1-layout)`) that zeroes off-battlefield P/T for v1 weights during head-to-head evaluation on 64 held-out `pools-v2` deals.

## MTG-698 concept-review choices (realign, 2026-12-03, headless)

- **Panel:** took the first 64 deck-disjoint pairs in corpus order (indices 0–73 minus 5, 6, 8, 15, 26, 27, 30, 35, 38, 49), keeping original seeds and seatings. For ship-review.
- **v1 Scene in evaluation:** limited to an evaluator-local v1 reader in the TLA scoring job that rebuilds v1 graph membership; ordinary loader and Academy keep the writer-revision refusal. General cross-version serving is a separate product decision. For ship-review.

## Sync onto main

Kept the MTG-698 plan, both review pages, and this task's notes. Accepted main's cleanup of the inherited MTG-609 scratch files and notes.
