# MTG-712 Slice 1 assumptions

- `LibraryLook` is derived from the live reveal ledger (`was_revealed_in_library`)
  rather than the planned `EffectFrame.this_way_revealed` flag: one source of
  truth, no new frame state. `LibraryTop` private looks keep `look: None` so
  existing decision digests do not move.
- Delivery Moogle's "library and/or graveyard" branch searches the library
  first (may fail to find, CR 701.23b) and then offers the graveyard with
  `min: 0`; the graveyard-only mode keeps `min: 1`. Reversible if review wants
  the fallback mandatory.

## MTG-712 Slice 2 (Opera Love Song)

- XMage's `UntilNextEndStepTest` checks a +1/+1 boost with `Duration.UntilYourNextEndStep`; managym has the duration only for play grants. The eight ledger rows cite the permission test as `tested` because the CR 513.1 timing windows are identical. A continuous-effect duration of the same name waits for a card that needs it.
- `until_your_next_end_step` is a new additive boolean on cast permissions, like `pay_life`, rather than a named duration enum on the view (the deferred cost/duration-by-name reshape stays its own change).

## MTG-712 Slice 3 (The Gold Saucer)

- Coin flips are a verb plus a condition (`Effect::FlipCoin`, `Condition::WonFlip` read through `Effect::If`) instead of the planned `FlipCoin { on_win, on_lose }`: the card guide's "a verb that depends on its result is an `If` composition" rule (like `Condition::Moved`), no new nested-effect walkers, and "if you lose the flip" is `Condition::not(WonFlip)`. The result lives in `EffectFrame.won_flip` (scope-local like `moved`; a bool in existing padding, `size_of` checks pass).
- No forced-flip override hook: tests reseed the rules RNG (`Game::reseed`) over 16 seeds and assert both outcomes occur and replay identically. A CR 705.3 forced-win effect (Edgar) would add its override inside `Game::flip_coin`.
- `GameEvent::CoinFlipped` has no Academy presentation line or policy event row yet (explicit `return vec![]` beside `Proliferated`); the flip's consequence (a Treasure) is visible. Adding a `Flipped` presentation kind touches the experience schema, Python and Academy; left for the final slice or review to decide.

## MTG-712 Slice 6

- Elixir's "diverted by a replacement" subcase has no directed test: no
  catalog card replaces a graveyard-to-library move (Rest in Peace is not
  defined, and it only affects moves into a graveyard). The
  `in_zone: Some(Library)` filter is the same one milled-card counts use.
- `CountersRemovedThisWay` totals every `RemoveCounters` in the scope rather
  than only the latest one, because the kind-choice loop continues as
  further `RemoveCounters { chosen: Some(_) }` instructions. Selection scopes
  start their own count, so Garnet reads only its removals.

## MTG-712 Slice 7

- Qutrub Forayer's test covers noncombat damage (Lightning Bolt) only. The
  predicate reads the same `taken_this_turn` bit that combat damage sets, and
  prevented damage never sets it (`take_damage` records only positive
  amounts), so no separate combat or prevention subcase was added.
- `ObjectSelector::AttachedTo` is unsupported in layer value evaluation (the
  `LayerValueEnv` falls through to `None`); no static ability uses it. Add a
  layer arm and an attachment read dependency when one does.
- The first damage to a permanent each turn now advances `revisions.history`.
  Check the engine-budget run for any cost from evicting history-reading
  layer boards at that point.

## Sync onto `bc31efaaa8`

- Keep these shared scratch paths scoped to FIN 2. The MTG-601 audit plan
  and assumptions remain in the main parent (`bc31efaaa8`), alongside the
  incoming target-provenance changes. Earlier task notes remain in the FIN 2
  parent (`a0c79758e0`).

## MTG-712 Slice 8

- Giott's two printed clauses ("Giott or another Dwarf you control" and
  "an Equipment you control") are one trigger over `ThisOr(another Dwarf or
  Equipment)`, so a Dwarf Equipment triggers it once. No catalog card is a
  Dwarf Equipment, so the test covers Giott, a Dwarf and an Equipment
  separately.
- Phoenix Down's "Choose one" is two activated abilities with the shared
  cost, following `khm.koma_cosmos_serpent` (CR 700.2a). It exiles itself
  as a cost, so no usage cap is needed.
- Aerith's "put a stun counter on one of them" is an untargeted
  `SelectCards` over `ClauseTarget(0)` at resolution. XMage's scenario is
  not recorded in `external_scenarios.jsonl`; the directed test covers the
  already-tapped and zero-target cases.
- Rook Turret's "If you do" reads `CardsDrawnThisWay`. No test replaces the
  draw.
- `cards/tests/cards/definitions.rs` needed `x: None` on a
  `CounterUnlessPays` literal from main (a semantic conflict with the
  `bc31efaaa8` sync). Without it the catalog root did not compile.

## MTG-712 Slice 9

- Clash of the Eikons: two modes that each wrote `Target(saga)` with the
  same spec collapsed into one target, so "remove then add on one Saga"
  chose a single Saga. Each lore mode is now its own `TargetClause` reading
  `Targets(spec)` (CR 115.3). Other catalog cards with several implicit
  targets sharing one spec across modes may have the same collapse; no
  audit was done here.
- Gilgamesh's reflexive attach selects one of the remembered arrivals
  (untargeted) and then a `Chosen` Samurai. The test covers Gilgamesh as
  the only Samurai; a second Samurai choice is untested.
- Eden's "you may sacrifice this land. When you do" follows
  `vow.stensia_uprising`: `choose_one([sacrifice_this, if_you_do(WhenYouDo)], [])`.
  Sandworm's "Its controller may search" follows `tla.price_of_freedom`
  (zero-cost `OptionalPayment` under `ForPlayer(TargetController)`).
- Call the Mountain Chocobo's test fetches a basic Mountain; no catalog
  nonbasic Mountain was used. Random Encounter's test uses a creature-only
  library because the shuffle randomizes the mill; flashback is covered by
  Call the Mountain Chocobo and Resentful Revelation.
- The Sazh + Hardened Scales synergy (plan synergy 7) has no test here; the
  doubling test checks other counter kinds stay untouched.

## Sync onto `6c5e6527ea`

- Keep the shared scratch plan and assumptions scoped to FIN 2. The MTG-631
  pending-ability plan and assumptions remain in the incoming main parent
  (`6c5e6527ea`); its engine changes and frozen receipt are retained.

## MTG-712 handoff checks

- `refresh_printings.py` on Scryfall 2026-12-05 also rewrites 9 non-FIN
  `boosters.tsv` rows (dom/mid/one/rav cards listed only under `fra`) and adds
  57 `pfra` reprint rows. Only the `fin.*` rows were taken; the others belong
  to the sets' own Tasks and would move other Limited pools.
- CoinFlipped stays without a presentation kind (like `Proliferated`): the
  flip leaves no state beyond its Treasure. Review may still want a
  `Flipped` presentation line; it touches the experience schema, Python and
  Academy.
- Clippy `-D warnings` already fails at the plan base on clippy 0.1.98; not
  fixed here because CI does not run it and no lint lands on a changed line.
