# Limited podcast gameplay decisions

## Which plays do the sources actually recommend?

### Takeaway

Alex Nikolic's publisher supplies full timestamped transcripts for the episodes below. These examples distinguish plays that look superficially similar but call for different decisions.

### Cited findings

1. **Cast the creature that can repeatedly block the opposing attackers.** Nikolic's explicit example contrasts a 2/4 and a 4/3 against multiple 3/2s. He gives the smaller creature the nod even though it costs less and leaves mana unused. [LLU 240, 13:42](https://www.youtube.com/watch?v=B7wUbGJOpR8&t=822s)
2. **Avoid spending a combat trick on a routine trade if it costs your next play.** In Avatar, Nikolic prefers letting two 2/2s trade and deploying The Cave of Two Lovers over spending turn four on Twin Blades. The combat win gains no face damage, while the permanent advances the next turn. [LLU 230, 6:38–8:49](https://www.youtube.com/watch?v=WcdASowPfIk&t=398s)
3. **Count lethal over two attacks.** An attack that sacrifices a body can secure lethal next turn. Nikolic counts survivors and checks the opposing counterattack. In his example he keeps Earth Kingdom Jailer home because losing it returns the creature it exiled. [LLU 230, 19:48–24:17](https://www.youtube.com/watch?v=WcdASowPfIk&t=1188s)
4. **Leave up protection when more development barely changes a winning clock.** Nikolic discusses a TLA board with good attacks where losing the best creature is the opponent’s route back. Octopus Form is a plausible one-mana reserve. [LLU 230, 36:20–37:12](https://www.youtube.com/watch?v=WcdASowPfIk&t=2180s)
5. **Play around a soft counter when the alternative spends your mana productively.** Against possible It'll Quench Ya!, Nikolic likes the two-two-drop line or paying the tax; he dislikes leaving two mana unused to land an ordinary two-drop while behind. A game-winning threat that can wait is an exception. [LLU 230, 28:18–32:27](https://www.youtube.com/watch?v=WcdASowPfIk&t=1698s)
6. **Overblock to kill an attacker through a plausible trick.** Nikolic illustrates a 5/5 menace attack where four blockers cover outcomes that the nominally sufficient pair leaves open. Choose only as many as improve the exchange. Indestructibility changes the calculation. [LLU, Common Gameplay Mistakes, 25:03–27:25](https://www.youtube.com/watch?v=nLYpZi936ZU&t=1503s)
7. **Buy immediate value from a fragile engine.** Nikolic's Tarkir examples are Eshki Dragonclaw with a same-turn trigger and Wingblade Disciple alongside another spell. He weighs the guaranteed return against leaving the piece exposed for a full turn. [LLU 208, 35:58–37:21](https://www.youtube.com/watch?v=PfKG67g-xVI&t=2158s)
8. **Ask what the opponent surrendered to leave mana open.** Neal Oliver and Nikolic contrast declining to activate a visible sorcery-speed removal artifact with passing on a mediocre target or passing up an instant-speed activation that can wait. Skipping a genuinely rewarding line carries more information. [LLU with Neal Oliver, 26:22–30:13](https://www.youtube.com/watch?v=wTmgCF5bW1c&t=1582s)
9. **When considering killing a mana creature, count the colors lost.** In Tarkir, a Devotee is a more attractive removal target when it supplies a missing color; redundant fixing and having only one answer argue for waiting. [LLU 208, 34:27–35:32](https://www.youtube.com/watch?v=PfKG67g-xVI&t=2067s)
10. **In a ground stall, spend the next play on a way through.** Marshall Sutcliffe's published explanation of Brian Wong's Quadrant Theory rates cards by how they perform while developing, stalled, winning or losing. In-game use is our adaptation of a card-evaluation framework. Nikolic uses a similar shift midgame in his Merfolk example. [Limited Resources 248](https://www.youtube.com/watch?v=QppFhbih9NY) · [Sutcliffe's original column](https://magic.wizards.com/en/news/feature/quadrant-theory-2014-08-20) · [LLU 240, 16:37](https://www.youtube.com/watch?v=B7wUbGJOpR8&t=997s)

### Inferences

All rankings, candidate logic, test positions and exceptions beyond the stated examples below are proposals, with no strength evidence yet.

## Where does native-v4 already do this?

### Cited findings

- Creature selection uses printed stats, keywords, bonuses, ramp and a bonus when the player has fewer than two creatures. The damage breakpoints of specific opposing creatures do not enter this function. [impact.rs](../../managym/src/agent/heuristic/impact.rs#L26)
- Main-phase selection pairs casts on an empty stack. This does not charge a combat trick for the main-phase development opportunity it displaces, reserve protection, or evaluate interaction between the text of the paired casts. [priority.rs](../../managym/src/agent/heuristic/priority.rs#L24)
- Combat already prices the current exchange, evasive lanes, material, and an immediate enemy counterattack. The attack selector ends before projecting a second friendly attack. The blocker planner bounds each lane at three blockers. Its trick adjustment is a scalar risk, not another damage calculation with a likely pump. [combat.rs](../../managym/src/agent/heuristic/combat.rs#L465) · [attack scoring](../../managym/src/agent/heuristic/combat.rs#L955)
- Opponent trick risk is a binary test for a nonempty hand and mana in pool or an untapped land. The test does not consider whether a productive public line was declined or a particular response is affordable. [mod.rs](../../managym/src/agent/heuristic/mod.rs#L108)
- Removal scoring already charges a scarcity penalty on small bodies in some positions and has tempo adjustments; it does not count how many answers the chooser actually holds. Native mana calculation already reads the colors of visible sources. [impact.rs](../../managym/src/agent/heuristic/impact.rs#L696) · [mana.rs](../../managym/src/agent/heuristic/mana.rs#L14)

## How would we encode and test the decisions?

### Inferences

| # | Proposed change to the legal-offer ranking | Discriminating fixtures |
|---|---|---|
| 1 | Add the marginal defensive value of a cast body against visible, eligible next-turn attackers. Reuse combat math and discount extra blockers if existing defenders cover those lanes. | A 2/4 survives a 3/2 it kills while a 4/3 trades. Replace the 3/2s with flying attackers neither body can block; the special defensive bonus should disappear. |
| 2 | At post-block priority, compare the improvement from the trick with the best valuable main-two cast that becomes unaffordable. | Routine trade with a four-drop in hand versus identical board with enough mana for both, or a trick producing lethal now. |
| 3 | For the strongest current attack masks, carry survivors through the opponent’s best return swing and estimate our second attack. Include disappear/return effects where modeled. | Six small attackers against two blockers, two swings are lethal despite a bad trade. Add one blocker or give the opponent lethal on the return; the preference should recede. |
| 4 | Estimate the difference between losing the one threat that sustains a short clock and spending its protection mana on another body. Use actual own hand and payable colored cost. | A sole evasive finisher and Octopus Form with a spare interchangeable ground creature; reverse when under pressure and the new creature is a necessary blocker. |
| 5 | Compare a four-drop with two two-drops that still use the whole turn. Include a scenario where visible opposing mana can cast a plausible tax counter and consider whether we can pay its tax. | Four mana and a choice of a four-drop or two two-drops against untapped blue plus a hand. Remove the second two-drop and make us behind; letting two mana lapse should be less attractive. |
| 6 | Add a bounded stress test for the cheap pump or removal the visible colors and a nonempty hand can represent. Include one candidate lane with a fourth blocker when it changes the outcome. | Menace with a plausible single pump against four defenders; retest with tapped-out opponent, additional attackers that need those defenders, and a trick that grants indestructible. |
| 7 | Give the first card in a payable pair credit for triggered value from the second. Look ahead only for an enabler actually in hand; reduce value of postponing if the body itself stabilizes. | Same turn allows engine plus enabler versus first trigger a turn away with a safe alternative play. Facing lethal without its body should force development. |
| 8 | From the acting viewer’s observed history, discount attacks reliant on an opponent having nothing only after a valuable *visible* timing-limited play was declined. No reconstruction of private opponent options. | Identical blue or black mana, unknown hand and present board reached after a skipped, lucrative sorcery-window activation versus a turn with no useful target. Requires history-aware inference, not a safe assumption about their hand. |
| 9 | Compare opposing public color capacity with and without the mana creature and whether the own hand contains multiple alternative answers. Resolve color-production restrictions before claiming a color is denied. | Several own removals plus opponent's mana creature as sole visible source of a color versus identical creature among redundant duals; confirmed absence from hidden hand is never required. |
| 10 | Detect a durable ground stall using projected safe damage in both directions and rank a castable evasive threat or repeatable engine by the clock it introduces. | Symmetric large blockers favor a flyer over another vanilla creature; change the board so the ground creature is the only way to survive the next attack. |

### Gaps

The original publisher transcripts confirm the examples; they offer no estimate of the rules' effects in Manabot. Every proposed ranking needs positive and reverse fixtures, an observed selection change and a paired score. In particular #8 needs viewer-history availability checked at the selector boundary and #3 needs cost measured. The Limited Resources episode description confirms the framework, while Sutcliffe's column gives the details used in #10.
