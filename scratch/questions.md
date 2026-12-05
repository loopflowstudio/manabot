# Open questions & reversible assumptions (MTG-582)

1. **Four cards needing small extensions to existing rules types (`Boarded Window`, `Screaming Swarm`, `Cartographer's Survey`, `Syncopate`)**:
   - The MTG-582 task description noted "Composes existing engine features only ... stop and split if a card needs a new rules type."
   - Direct inspection of `managym/state/src/` and `managym/src/flow/` found that 38 of the 42 missing cards (plus all 8 already-defined cards) compose cleanly from today's types, while 4 cards hit small gaps in existing enums/structs (none requiring a new major rules authority):
     - `Boarded Window`: `PlayerTurnHistory::damage_taken` / `TurnCount::DamageTaken` (to distinguish damage dealt from life lost under CR 120.3 / 119.7) and `StaticScope::AttackingYou` (to exclude creatures attacking a planeswalker under CR 506.3 / 508.5).
     - `Screaming Swarm` + `Cartographer's Survey`: `LibraryEnd::{FromTop(u8), BottomRandom}` (which also unifies and deletes `Effect::PlaceTargetInLibrary` and `EventBinding::PlaceInLibrary`) plus 1-line `TriggerMember::AttackBatch` handling in `triggers.rs::event_amount`.
     - `Syncopate`: `{X}` mana-cost substitution from `frame.x` and `exile: bool` on `Effect::CounterUnlessPays`.
   - **Assumption taken**: Planned all 4 as isolated Slices 1–3 ahead of the 38 composing cards (Slices 4–6) so MTG-582 delivers the entire 50-card cohort faithfully with zero one-off shortcuts. Because Slices 1–3 are completely isolated, any of them can still be split into a separate PR cleanly if preferred at `ship-review`.

2. **First-printing set placement for 4 reprints (`Syncopate`, `Bramble Armor`, `Crushing Canopy`, `Mulch`)**:
   - The task description says "Each VOW PR adds definitions to `managym/cards/src/vow.rs`", while the catalog invariant (`managym/cards/tests/cards/scryfall.rs`) requires every card to live in the set file of its first printing (`ody.rs`, `mid.rs`, `xln.rs`, `sth.rs`), with `vow` in `reprints.tsv` and `boosters.tsv` (matching `akh.doomed_dissenter` in MTG-580).
   - **Assumption taken**: Authored those 4 in their first-printing set files (`ody.rs`, `mid.rs`, `xln.rs`, `sth.rs`) with `vow` printing rows so `scryfall::` conformance passes.

3. **Slice 1 stores `combat_damage_taken`, not a total `damage_taken`**:
   - `PlayerTurnHistory` already records `noncombat_damage_taken`. A total `damage_taken` beside it would store the same noncombat damage twice in one turn-state row.
   - **Assumption taken**: added the orthogonal `combat_damage_taken` (v11 `player_turn_state` column 28) and made `TurnCount::DamageTaken` read `combat_damage_taken + noncombat_damage_taken`. Both count damage dealt while a life total can't change and skip prevented damage, so the sum is CR 120.3's damage dealt. Renaming later is a one-column change.

4. **Concept review at e07b11726 — `SelectCards` selection domain**: took the recommended single `SelectionDomain { Zone, LibraryTop }` over renaming `inspected` (keeps a duplicate predicate and reader fallback). Reversible until main records snapshots with it.

5. **N1 (open, separate Task)**: rename `ActionSpaceKind::LookAndSelect` / `PromptKind::LookAndSelect` to a generic selection name (keep integer 6), or keep the historical name? Touches Academy's prompt string; not done here.

## MTG-705 Slice 2 (attack tax)

- Attack-tax offers keep each prefix payable, but the CR 506.5 "can't attack
  alone" partner rule can still force the last creature to attack a taxed
  player it can't afford. Taken: no special case (no current card combines
  them). Revisit if a Ghostly Prison-style card meets a "can't attack alone" one.
- Two taxes summing is covered by the code path (`attack_tax` folds every
  functioning `AttackTax` of the defender), not by a test: a second Dáin dies to
  the legend rule. Add the test when a nonlegendary taxing card lands.

## MTG-705 Slice 3a (provenance and restricted dynamic mana)

- `Condition::SpentManaFrom` from the plan is `Condition::TriggeringSpellManaFrom`:
  it reads only the triggering spell, named beside `TriggeringSpellMatches`.
- Slice 3 split: Smaug and Woodland Weavemaster landed first; Bolg's Company's
  chosen-sacrifice mana ability touches the payment search, decisions and
  their projections, so it is its own pass (3b).
- `AddOneColorManaValue.restriction` sits beside `creature_purposes` rather
  than replacing it, to keep existing learning tokens unchanged.

## Slice 3b (Bolg's Company)

- CR 605.1a guard: no new check was added. `is_mana_suffix_effect` already admits only life, damage-to-player and self-counter instructions, and no `PaymentCost` moves library cards, so a draw, mill, search or library put sends the activation to the stack. The doc comment names the rule; the directed test covers draw and mill.
- `mana_parts` rejects an activation with both a chosen tap and a chosen sacrifice (no printed card yet). `ManaActivation.chosen` holds one chosen-object cost.
- Payment search sets `present = false` when it sacrifices a candidate, so it can't tap that candidate for the activation's own fee afterwards. A fee-bearing chosen-sacrifice mana ability whose sacrifice is also a mana source would be under-offered; none exists.

## Slice 4 (equip identity, Kíli, Dwarven Mauler)

- Kíli's {0} is a payment-time choice: `cost_components` leads with
  `AnyOf([printed equip cost, Pay {0}])`, not an announcement-time branch
  like a spell's `additional_cost`. The choice is offered only when both
  branches are payable. Taken because activations have no announcement-time
  branch index; revisit if review wants CR 601.2b timing exactly.
- `equip_abilities_activated` counts equip abilities whose payment completed
  (CR 602.2i), so a declined {0} still uses the first equip of the turn.
- `public_api.py record` also recorded Slice 1's `Keywords.storied` and
  `Player.enduring_story`, which earlier slices had left out.

## Slice 5a (event-history triggers)

- Batch deaths are one trigger-only `GameEvent::DeathBatch` per simultaneous
  event batch (`proposed_event.rs`), built from each committed battlefield
  departure that arrived in a graveyard. Every destroy, sacrifice and
  state-based death runs through an event batch. The observation-only
  `PermanentsDied` (state-based deaths only) is unchanged, so policy history
  does not move.
- `GameEvent::AbilityActivated` is trigger-only and emitted only while the
  `TriggerIndex` watches it, so ordinary payments add no pending events,
  hash input or census marks. A loyalty activation emits it beside the
  ledger's `LoyaltyAbilityActivated`; `ActivatesLoyaltyAbility` stays.
- `PutsCountersOn { kind: None }` fires once per `CountersPut`, which is per
  counter kind. One instruction putting two kinds on one Goblin (none in the
  catalog today) would trigger The Great Goblin twice instead of once.
- Desert Were-Worm (total attack power history, v11 column, schemas) moved to
  the next pass.

## Slice 5b (Desert Were-Worm)

- No `TurnState.attack_batch_powers` log. `AttackersDeclared` is stamped
  with its `total_power` and the player's `earlier_max_power` (the
  `LifeChanged.gain_ordinal` pattern), and `PlayerTurnHistory`
  keeps one `max_attack_batch_power`. "First time with total power >= n" is
  exactly `earlier_max_power < n <= total_power`, for every n. One stored
  fact serves rules, the v11 column and the wire. Limit: `TotalPowerAtLeast`
  supports `nth: Some(1)` only (debug-asserted); a "second time" card would
  need the per-declaration log.
- Total power sums each attacker's layered power at declaration; a negative
  total reads 0. Thresholds and the history are `u32`.
- The text observation says "attacked with up to N total power at once".

## Slice 6 (parity, namesake discard, threshold graveyards, two-player targets)

- "Same name as a legendary permanent you control" is
  `SourceRelation::NamesakeOfLegendaryYouControl`, not a new
  `CardPredicate.same_name_as_controlled` field: it relates the candidate to
  the asking source's controller, like the other source relations, and
  `PredicateSource.legendary_name_you_control` supplies the board read the
  way `exiled_name` supplies linked exile. Card-only matching has no source
  board, so a reader without an asking permanent answers false.
- `EffectValue::GraveyardsAtLeast { cards }` has no `who`: "each graveyard"
  always means every player's. It reads the game directly in
  `read_bound_value`, so every environment answers it.
- The entry choice kind is `EntryChoiceKind::Parity` (not `OddOrEven`) to
  match `EntryChoice::Parity`, like the other kind/answer pairs. Offers are
  "Choose odd" then "Choose even".
- `TargetClause(n)` now yields every legal player slot of the clause in
  APNAP order instead of the first one. Every earlier caller used a
  one-player clause, so their behavior is unchanged.

## Slice 7 (26 composing cards, ledger)

- Uncover the Moon-Letters is a two-mode choice at resolution (draw X and
  discard two, or nothing). The discard keys on `CardsDrawnThisWay >= 1`,
  so choosing to draw with X = 0 discards nothing. Review should confirm
  that reading of "If you do" for a zero-card draw.
- Desolation of Smaug adds its four mana as four sequential one-color
  choices (`Effect::Repeat` of `Effect::one_mana_of_any_color`), not one
  70-mode choice. The TLA helper moved to that state constructor.
- `token.bear_2_2_g` uses the C15 Bear token printing the plan named; it is
  not verified as the earliest 2/2 green Bear token printing.
- The hob ledger records implementation for this Task's 48 cards only. The
  41 HOB 2 cards merged from main still have no `implementation` rows; that
  belongs to MTG-706's ledger pass.
- Untested edges: a countered Queen of Dale recruit under Necrodominance,
  Uncover's mana-spent reading under a cost reduction or free cast, and the
  Goblin-town/Iron Hills/Lake-town/Elvenking's Halls sacrifice targets (only
  Mirkwood's is directed; all five share `hob_tapped_dual`).

## Concept review 1

- Finding 1 (one-color mana has two restriction fields) is recommended as a
  separate Task because the fold moves chosen-type cards' learning tokens.
  `ship-review` decides whether to file it.
- `.lf/scratch/plan.md` is MTG-706's plan from `main`; this Task's plan stays
  in `scratch/plan.md`.

## Pass 8

- `trigger_descriptions_fill_one_template_per_event` expected "a Goblin or
  Orc you control" but the shared predicate renderer has always written a
  subtype alternation as "(Goblin or Orc) permanent" for the 12 cards that
  use it. The test now matches the renderer; dropping the parentheses and
  the "permanent" noun would move those cards' LLM text and is left for a
  text-polish pass.
