# Open questions (MTG-578)

Slice 5 choices, each reversible:

- Bloodvial Purveyor's "Blood token defending player controls" counts the
  Blood tokens of the attacking player's opponents. The engine plays exactly
  two players (`setup.rs`), where the defending player is the nonactive
  player (CR 506.2). A multiplayer engine would need a defending-player scope.
- Voldaren Bloodcaster's "Whenever you create a Blood token" is a Blood token
  entering under your control: a token comes into being only by entering
  (CR 111.1) and cannot re-enter.
- Bloodcaster's "this creature or another nontoken creature you control dies"
  is two death triggers (`This`, and another nontoken creature), so a token
  copy of Bloodcaster still bleeds.

Slice 6 choices, each reversible:

- Skulking Killer's "if that opponent controls no other creatures" counts
  creatures your opponents control other than the target; with two players
  that opponent is the only one.
- `token.insect_1_1_g` takes the first plain 1/1 green Insect token printing
  on Scryfall (`p03`, aa47df37…), not VOW's own token printing.
- Old Rutstein's land-creature case (Treasure and Insect) is covered by the
  composition (independent `CardsThisWayMatch` checks) but not tested: no land
  creature card is defined yet.

Concept-review choices (realign, decision pass 1), each reversible:

- Remaining sacrifice count rides the continuation fact counter payments use
  for their remainder, not a new sacrifice-specific field.
- Markov Retribution keeps its enumeration order and filters modes by a
  first-witness distinct-target completeness check.
- State-trigger timing within one resolution, announced-X target bounds and
  damage-trigger role binding are deferred (plan, Deferred findings).

Sync choices:

- Kept main's Academy fixture scenarios and replayed their recorded commands
  against the merged engine to refresh the derived fields.
- Circle's linked name check composes through `SourceRelation`. The two-Circle
  regression stays in Pass 7.
- Granted state triggers use main's inline program and separate intervening-if
  condition. Inherited grants carry their slot index through placement.
