# Winning plans and conditional tactics

## Which resource wins this game?

### Takeaway

The same creature can be the winning clock, an expendable blocker or an irrelevant threat. Define what action gets a player from here to a win before giving another point of damage or another card a fixed value.

### Cited Findings

- **1. Trade when trading buys the winning long game.** Mike Flores shows one red deck using removal and blocks to exhaust the other red deck before its own repeatable damage takes over. Both decks could have raced. The controlling player's relative staying power justified playing for exchanges. [Mike Flores, Who’s the Beatdown?](https://articles.starcitygames.com/articles/whos-the-beatdown/)
- **2. Spend a replaceable defender to preserve the winning clock.** Brian Braun-Duin works through a Limited game in which his flyer can finish the race. Blocking now with a powerful ground creature insures against losing the chance to block to a subsequent removal spell. Elsewhere in the article he shows that trading flyers becomes desirable when the original air race will fail. [Brian Braun-Duin, We Have a Plan, steps 2 and 4](https://articles.starcitygames.com/articles/we-have-a-plan/)
- **3. Protect the lead against decking.** Reid Duke identifies running out of library as a way for the apparent late-game favorite to lose and explicitly includes deck size in assessing inevitability. [Reid Duke, Inevitability](https://magic.wizards.com/en/news/feature/inevitability-2014-12-08)
- **4. Play toward a live draw when the ordinary line has no winning continuation.** Matt Severa counts several draws that turn an aggressive line into a win, then explains separately why it can be right to expose a play to an answer when the slow line loses against the same answer anyway. He cautions against generalizing this to normal games. [Matt Severa, Learning to Truly Play to Your Outs](https://articles.starcitygames.com/articles/learning-to-truly-play-to-your-outs/)

### Inferences

Our executable interpretations and counterfactual fixtures follow. They have not been playtested.

1. At creature trades, compare the estimated turns to die and the recurring material each side would retain after a trade. With our 3/3 plus a usable repeatable token maker against their 3/3, favor trading the vanilla creatures to stabilize. Swap control of the engine with clocks otherwise equal and see if preserving pressure becomes better. A tapped, unaffordable engine must not count as an imminent payoff. Native-v4 already models attack/block exchanges, one counterattack and some permanent bonuses, but has no side-by-side estimate of future recurring value at the exchange.
2. Compare turns of survival after losing each blocker with turns to deal lethal via unblocked attackers. Paired fixture: own flyer deals lethal in two swings and cannot be blocked; choose the ground chump this turn if that banks the survival turn needed. Lower our life such that only trading the flyer prevents death; concede the air plan. Existing combat evaluates material, damage and one counterattack, not a two-swing protected route.
3. At draw-spell and draw-activation priority, admit an optional draw only if it can resolve without an attempted draw from an empty library, unless a visible replacement or alternate win changes the outcome. Example: draw two with one card remaining on a stable board, opponent draws out first if both pass; decline. With three cards left, immediate enemy lethal, and an answer in the viewer-known top two, take the draw. v4 values draw largely by card count/creature presence and ignores depletion in that term. Public library size is sufficient for the self-loss guard.
4. In a losing position compare viable outs for a short list of lines from the actor’s deck multisets, never the actual next card. Example: impossible to survive the opponent’s evasive clock without drawing removal; taking one attack now puts them into our burn range next turn, whereas holding the unqualified blockers back adds no turn of life. Compare a companion position in which a blocker really does buy a draw step. If an unknown card is needed use the actor’s own remaining counts; treat a known top card separately. v4’s attack simulation values the next counterattack but does not count post-action outs. Higher effort than a sequencing rule.

### Gaps

A picture of the battlefield is evidence about a role, not proof of it. In closed decklists an unknown deck cannot be assumed to lack reach, a sweeper or a long-game engine. Role and probability features need action-disagreement counts and matched games in addition to constructed positions.

## Which spells are worth an answer?

### Takeaway

Treat the scarce counterspell, sweeper insurance or protection activation as a resource whose value depends on what can beat the current plan.

### Cited Findings

- **5. Let a covered threat resolve.** Gavin Verhey’s Wind Drake and Consulate Skygate example distinguishes a 3/3 haste creature held off by the 0/4 from one that could actually race or block the flyer. He assesses immediate impact on the current plan rather than the spell’s isolated strength. [Gavin Verhey, No Thanks](https://magic.wizards.com/en/news/feature/no-thanks-2016-11-18)
- **6. Stop an engine you cannot beat after resolution.** Verhey separately describes countering Mobilization in a control matchup because repeated token production invalidates one-for-one answers over time. [Gavin Verhey, No Thanks, long-term impact](https://magic.wizards.com/en/news/feature/no-thanks-2016-11-18)
- **7. Keep a rebuilding threat when adding it cannot improve the clock.** Braun-Duin describes a position with lethal already on board where a sweeper is the opponent’s remaining way back. Holding another creature wins the same games against no answer and leaves a recovery after the sweeper. [Brian Braun-Duin, We Have a Plan, step 4](https://articles.starcitygames.com/articles/we-have-a-plan/)
- **8. Remove the protection source when it can already absorb the removal.** Paulo Vitor Damo da Rosa compares using Doom Blade on Selfless Spirit with targeting its 5/5 companion. Targeting the Spirit guarantees the exchange the opponent can select in the other line. His exception is immediate defeat if you take the guaranteed branch. [Paulo Vitor Damo da Rosa, PV’s Rule](https://www.tcgplayer.com/content/article/PV-s-Rule/0d7fbcf6-570b-458a-bf02-ae46f097d515/)

### Inferences

5. At a legal counter, discount a vanilla ground threat safely blocked by the visible wall while a flyer clocks them. Replace the ground creature with a reach creature or remove the wall at low friendly life and the counter should become desirable. Bounded test includes whether the wall already has another attacker to stop. Native-v4 scores the counter target from its card profile and mana value, largely independently of this board.
6. Score future uses of a public token/draw engine on the stack when we can afford to play long, it will be online, and our hand has counters and one-for-one answers but no clean answer after resolution. Control: if a cheap visible in-hand answer covers it after it resolves, or we can win before the first activation, save the counter. v4’s stack scorer lacks the engine-versus-hand comparison.
7. At creature-cast priority after combat, compare next-attack lethal with and without the new body. If adding it gives no haste, ETB value, protection against a plausible blocker/single removal or further clock improvement, and a sweeper is publicly known castable before that attack, hold. Control: if the extra body guarantees lethal through a single blocker, recalculate. v4 sometimes delays development to second main, then still wants to cast. Start with an actually revealed sweeper or disclosed decklist and enough colored mana, not all decks of a certain color.
8. In target ranking, compare plausible replies to a destroy spell against each legal candidate using the public protection permanent and its actual payable activation. For a single untapped protector and another threat, prefer destroying the protector if every other line lets it take the same hit. Exile that bypasses indestructible defeats this assumption. If killing the protector leaves certain lethal, try the other target. v4 prices current indestructibility and ward and values permanent abilities, but its target evaluation does not credit another permanent’s prospective protective sacrifice. Profile coverage of such activations is a prerequisite; the source cards are examples, not a claim that Selfless Spirit is in the TLA pool.

### Gaps

The narrow safe target cases can be proven on a fixture; how often these board arrangements occur on trophy decks remains unknown. PDF reprints or a whole hidden list are unnecessary for any of these four examples.

## When does the order change the decision?

### Takeaway

Patrick Chapin provides contrasting cases in which going first reveals more to us or less to the opponent. The keeper of the information matters.

### Cited Findings

- **9. Attack before tapping out for an irrelevant creature.** With our 3/3 against their 2/2, Chapin argues that the creature spell that leaves us tapped out usually belongs after the attack. The opponent should have to block while combat tricks are still plausible. [Patrick Chapin, Making and Modifying Plans, Deny Your Opponent Information](https://articles.starcitygames.com/articles/making-and-modifying-plans/)
- **10. Take a planned draw before committing a flexible land drop.** Chapin describes drawing first when a new land might change the turn’s color access or let a tapped land enter cheaply. [Patrick Chapin, Making and Modifying Plans, Sequencing](https://articles.starcitygames.com/articles/making-and-modifying-plans/)

### Inferences

9. Fixture: own lone ready 3/3 against an untapped 2/2, a vanilla 4/4 in hand and exactly its mana available. Pass main-one priority, attack, cast the 4/4 in main two. Replace the 4/4 with a haste creature or a creature whose ETB turns combat and compare. v4’s ordinary development delay already recognizes haste/ETB effects, but generally requires two friendly creatures for the delay. The declaration scorer can already consider one attacker, so testing expansion to one profitable attacker is relatively cheap.
10. Permit a castable card-draw play before the otherwise unconditional land offer if spending mana now does not close off planned follow-ups and new cards can alter the land choice. Fixture: a basic in hand, an already castable low-cost draw, possible tapped fixing land; draw first and decide from the actual new observation. Control: if only the land enables the draw or immediate defense takes priority, play land. v4 returns a legal land before considering spells. This row can be omitted if covered by the resource researcher.

### Gaps

Code audit was read-only at revision 865fe8975. Paths for the writer: managym/src/agent/heuristic/combat.rs (Exchange::score, attacks, best_blocks), impact.rs (impact_part, stack_target, harm), value.rs (permanent, life_loss), priority.rs (select and cast); managym/src/agent/observation.rs (PlayerData has known hand/known library plus main_counts and unseen_counts when the viewer knows the deck). v4 strength relative to any of these proposals has not been measured.
