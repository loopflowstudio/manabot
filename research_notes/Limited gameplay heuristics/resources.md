# Hand, land and selection decisions

## Which decisions change the quality of the opening hand?

### Takeaway

Three decisions use different evidence. Are the spells castable on schedule? Does a cheap dig spell buy extra looks? What coherent hand survives bottoming two cards?

### Cited Findings

1. **Keep an opener with an early play its mana can actually cast.** Reid Duke considers both available colors and turns one through three when evaluating Limited hands. Alex Nikolic would often keep a hand missing a color when it still has castable plays. Their advice leaves room for a close keep when the missing color affects only late cards. [Duke, *Mulligans*, Limited section](https://magic.wizards.com/en/news/feature/mulligans-2015-01-26). [Nikolic, *How to Handle Mulligans in Limited*](https://www.tcgplayer.com/content/article/how-to-handle-mulligans-in-limited-aka-dont-do-it/7e26ec93-0cb4-4348-aacb-539bfed53e19/).
2. **Count a castable cheap dig spell toward finding the next land.** Nikolic explicitly considers keeping Island plus six spells with a cantrip that digs for land. The extra look is valuable even when the current hand is short a land. [Nikolic, *How to Handle Mulligans in Limited*](https://www.tcgplayer.com/content/article/how-to-handle-mulligans-in-limited-aka-dont-do-it/7e26ec93-0cb4-4348-aacb-539bfed53e19/).
3. **Choose London bottoms as a set.** PVDDR describes keeping a self-sufficient threat on five that he would bottom on six. In another example a two-card win condition earns two slots together, while a standalone threat is better when only one slot remains. [Paulo Vitor Damo da Rosa, *The Mulligan Decision Nobody Talks About*, principle 3](https://articles.starcitygames.com/magic-the-gathering/select/the-mulligan-decision-nobody-talks-about/).

### Inferences

- 1, partial. Native-v4's `choices::opening_keep` checks 2–5 lands and a nonland costing three or less on the initial seven. Proposed refinement: score early sequences from the actual land color outputs and printed pips, and relax thresholds with mulligan depth. Fixture: three Mountains plus exclusively WW/WW/WW/4WW spells gets the same native keep decision as three Plains and those spells. Candidate prefers a mulligan on the first hand and keeps the second. A playable red two-drop in place of a WW spell should soften the penalty. [choices.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/choices.rs:18)
- 2, new. Same function rejects every initial one-land seven. Recognize a one-mana, castable source of card selection or land search (from the visible hand and registered card text) and evaluate the resulting early curve. Island + Consider + several castable-on-two blue plays can merit a keep. Swap Island for Mountain or Consider for a vanilla one-drop and this allowance disappears. The number of looks and the value of the six-card alternative need calibration. [choices.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/choices.rs:18)
- 3, new. `choices::opening_bottom` sets a land target and independently ranks spells by card value and mana value. Score possible surviving hand subsets once (only seven cards at this prompt) and choose a bottom belonging to the best subset, recomputing from the current hand when prompted again. Fixture: compare a cheap enabler + dependent payoff with a self-contained threat when one vs two cards must go. Also reject a subset that removes the sole source of a required color. Synergy recognition is more expensive than checking lands and early curve. [choices.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/choices.rs:32)

### Gaps

Duke’s article predates the London mulligan. Use its decision criteria only. PVDDR's examples are Constructed positions, so the transferable Limited claim is about evaluating the retained hand jointly. Nikolic's cantrip is a concrete example rather than a keep-every-one-lander rule.

## Which land should the player commit now?

### Takeaway

Look at what this turn's untapped mana buys, what next turn requires and whether a spare land already has value in hand.

### Cited Findings

4. **Spend a quiet turn playing the tapland.** Gavin Verhey gives a turn-one Island versus Submerged Boneyard decision, and compares a compelling one-drop with securing an on-curve two-drop when the early plays compete. [Verhey, *Real Estate Management 101*, Maximize Your Mana and Casting Trouble](https://magic.wizards.com/en/news/feature/real-estate-management-101-2017-09-28).
5. **Make land drops for activated abilities as well as spells.** Verhey uses Crypt Ripper's repeated black activation to explain why Swamps can be preferable even when either land covers the spells. [Verhey, *Real Estate Management 101*, Color Matters](https://magic.wizards.com/en/news/feature/real-estate-management-101-2017-09-28).
6. **Keep a spare land as fuel for a visible discard outlet.** Verhey discusses reserving lands for jump-start in Guilds of Ravnica Limited or for a looter, and explains why extra mana can still matter for X-spells and follow-up plays after drawing cards. [Verhey, *Do(n't) Play Lands*](https://magic.wizards.com/en/news/feature/dont-play-lands-2018-10-11).
7. **Save a cycling land when a plain land serves just as well.** Verhey describes holding cycling lands in Amonkhet/Hour of Devastation Limited when the hand already contains ample lands. The cycling option can exceed the usual incentive to play taplands early. [Verhey, *Real Estate Management 101*, Holding Back](https://magic.wizards.com/en/news/feature/real-estate-management-101-2017-09-28).

### Inferences

- 4, partial. `priority::land` checks color deficits and subtracts 1.15 from an early tapland independent of the cost this turn. Score a candidate land by the best spells it enables today and next turn, using only own hand/board and visible land text. Positive: turn one with Island, tapped blue source, and blue two-drops, play the tapland then Island. Counterexample: choose Island when an immediately valuable one-drop is available and there is no competing two-drop. [priority.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/priority.rs:216)
- 5, partial. `visible_payment_probe` already looks at battlefield abilities for paying mana, but `priority::land` computes pip demand from spells in hand. Include the colored cost of an actually useful activated ability. Positive: two lands give competing colors with equivalent spell coverage, only one color improves repeated pump on an unblocked attacker. Negative: the wrong-color basic is best if it unlocks an important immediate spell and no attack is profitable. [priority.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/priority.rs:216). [choices.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/choices.rs:419)
- 6, new. `priority::select` takes an offered land before considering spells and abilities. Compare its immediate marginal mana/fixing/trigger value with a currently visible discard-for-value option (own hand, graveyard or board and its costs). Example: five lands in play, a sixth basic and an otherwise unusable discard-to-draw activation, no spend for six mana → retain/discard the land. Flip to play the land when it casts a decisive six-drop. This is mechanical value even against an opponent indifferent to bluffs. [priority.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/priority.rs:29)
- 7, new. At `priority::land`, rank interchangeable sources by the value of their available in-hand abilities. With five lands and a basic plus an equivalent cycling land, play the basic and preserve the redraw. Reverse if the cycling land supplies the only missing color for a spell whose timing matters. Distinct from #6 because the alternative option belongs to the candidate land itself. [priority.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/priority.rs:216)

### Gaps

The named examples establish sensible decision fixtures. The frequency of supported taplands, cycling and discard payoffs in TLA trophy decks needs a roster/replay count before choosing a large trial.

## What should the next draw accomplish?

### Takeaway

Actual color shortages and gaps in the curve can matter more than whether the top card is traditionally considered a good draw.

### Cited Findings

8. **Scry away a land of the wrong color when it does not unlock a play.** Verhey’s Plains/Plains example already covers Selfless Spirit, while another Plains leaves key blue spells uncastable. He would send it away looking for Island. [Verhey, *Scry 1*, Plains example](https://magic.wizards.com/en/news/feature/scry-1-2016-08-05).
9. **Scry for the missing turn of your curve.** Verhey bottoms a redundant two-drop when he already holds a two- and three-drop; he would keep a comparable four-drop in that position. A bomb that can rescue the game is an explicit reason to depart from ordinary gap filling. [Verhey, *Scry 1*, Think Through the Game](https://magic.wizards.com/en/news/feature/scry-1-2016-08-05).

### Inferences

- 8, partial and a decisive witness. `choices::next_draw` checks new colors but gives *every* land positive five with fewer than four projected land drops. A third Plains with Plains, Plains, an on-color two-drop and blue three-drops always receives the keep score; compare a scry revealing Island. Estimate which spells each candidate land unlocks on time against the alternatives. Keep the third Plains when it instead enables the strongest play regardless of drawing blue. Public inputs are the candidate, owned hand/lands and costs. [choices.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/choices.rs:113)
- 9, partial. `choices::next_draw` scores a nonland by standalone value, arrival delay and the empty creature board, without comparing its mana slot to the other spells in hand. Estimate the best next-two-turn schedule with the prospective draw. Scry down an interchangeable two-drop when turn two and three are spoken for; keep a two-drop when that turn is empty or a second cheap creature enables a double-spell or stabilizes against an immediate attack. [choices.rs](/Users/jack/src/manabot.heuristic-5/managym/src/agent/heuristic/choices.rs:145)

### Gaps

The source illustrates scry under the old Vancouver opening procedure. These examples transfer to an actual in-game Scry prompt; they do not add a pregame scry to a London mulligan. Board roles and available draw steps change the marginal value.
