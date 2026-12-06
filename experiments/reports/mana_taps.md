# Priority mana floats add decisions the learner has to unlearn

Offering every legal priority float made early TLA self-play slower and
weaker. By update 100, raw policies had learned to skip most of those taps
and nearly caught up against the heuristic, but still trailed head-to-head.
A narrower `usable` rule reduced the extra decisions in random play.
Automatic payment reduced them further. Whether corrected `usable` helps
a learned policy is still open.

## Separate floating from paying

The policy can tap at priority to float mana, or it can choose how to pay
for an action it has already committed to. Turning priority floats off
still lets two-color lands pay costs. The corrected `usable` mode offers
a float when a legal cast or activation spends mana, or the mana ability
has a side effect such as a tap trigger or sacrifice. `All` offers every
legal priority float.

On the same 40 TLA deals per setting, both seats chose uniformly from their
surfaced actions. All 200 games finished.

| Payment | Priority floats | Surfaced decisions/game | Skipped share | Windows offering a float / floats chosen |
| --- | --- | ---: | ---: | ---: |
| Manual | Off | 217.53 | 74.2% | 0 / 0 |
| Manual | Usable | 346.93 | 66.9% | 5,270 / 2,999 |
| Manual | All | 501.70 | 60.4% | 12,548 / 8,197 |
| Automatic | Off | 164.03 | 80.3% | 0 / 0 |
| Automatic | Usable | 224.08 | 74.3% | 5,108 / 2,846 |

With manual payment, usable floats raised decisions per game by **59%**
versus off, and all floats raised them by **131%**. Automatic payment
removed **35%** of surfaced decisions with usable floats and **25%** with
floats off. Even with automatic payment, usable floats added **37%**
more decisions than off.

A narrow offer filter doesn't necessarily make a game or search cheaper.
In the corrected deal panel, usable minus all changed median refresh time
by −0.63 µs without a spend and +0.06 µs with a spend. In a separate,
earlier benchmark with the superseded off control, usable took 182.84 s
of search versus 88.84 s off. Search spent 64 rollouts per legal action
and explored different trees, so that 2.06× gap is a cost to the player
in that benchmark, not the cost of computing the filter.

## What happened when every float was offered in training

The historical comparison paired three `w64` seeds across the same 1,000
TLA trophy decks. Evaluations crossed seats and decks on 16 fixed pairs
per seed. The policy and heuristic saw at most the first 64 legal actions.
Through update 50, all floats raised the median decisions per game by 89%
and seconds per update by 55%, even as decisions per second rose 13%.
The complete-games collector retained more decisions per update in the
on arm. Equal updates did not mean equal time or equal exposure.

| Update | Raw off vs heuristic | Raw on vs heuristic | EMA off vs heuristic | EMA on vs heuristic |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 70/192 | 34/192 | 4/64 each seed | 0/192 |
| 50 | 88/188 | 80/188 | 14/192 | 0/192 |
| 75 | 93/192 | 89/192 | 16/192 | 0/192 |
| 100 | 97/192 | 93/192 | 15/192 | 0/192 |

The raw update-50 heuristic row uses only legs scored in both arms.
The early penalty held at similar elapsed time. Around 0.7–0.85 active
hours, the raw on learners scored 11, 16, and 7 against the heuristic.
The nearest off checkpoints scored 29, 24, and 29. At update 100 the
raw on arm scored 80/188 head-to-head against off, tying one seed and
losing two. A stale-object failure excluded one whole four-leg deal
from that head-to-head. The narrower heuristic gap by update 100 does
not establish that the policy had fully caught up.

## The raw policy and its average told different stories

On the four crossed legs of one fixed deck pair against the heuristic,
float offers stayed common while raw learners chose them less often.

| Update | Raw float offered / surfaced | Raw float chosen / surfaced | Priority-floated mana expired / produced |
| ---: | ---: | ---: | ---: |
| 0 | 234/322 (72.7%) | 128/322 (39.8%) | 118–119/128 (92.2–93.0%) |
| 25 | 1,376/1,968 (69.9%) | 244/1,968 (12.4%) | 221–224/244 (90.6–91.8%) |
| 50 | 1,818/2,683 (67.8%) | 239/2,683 (8.9%) | 214–222/239 (89.5–92.9%) |

At update 100 the raw policies chose floats on 9.9% of surfaced decisions
(233/2,348). The EMA policies still chose them on 39.8%. The EMA decay
was 0.999 per collection update, leaving initialization with 95.1% of the
weight at update 50. The checkpoint audit found that both exports had
changed, but EMA probabilities moved much less on the probed decision.
The raw export is the useful early read on whether the learner stopped
floating mana that it wouldn't spend.

## Recommendation

Keep all-floats out of the training default. Keep automatic payment and
priority floats as separate controls, and use corrected off as the
reference for deciding whether usable floats are worth it. The earlier
usable comparison was canceled because its off arm still offered
choice-output mana abilities at priority. Its initialization scores
don't answer the corrected question. The corrected learner comparison
keeps manual payment in both arms and does not have scored results in
this report.

Revisit usable floats when paired raw and EMA checkpoints show whether
they buy strength at matched updates and matched active time. Check
whether the floats are spent or expire, and measure search cost under
the same rules. The random deal counts show how much decision load
automatic payment can save, not what it does to trained strength.

*Provenance. [Historical raw training and game audit](../data/mtg385/raw-audit) ·
[Update-100 raw game rows](../data/mtg385/continuation/u100/raw-games.csv) ·
[Corrected Engine Budget recording](https://github.com/loopflowstudio/manabot/actions/runs/44382949690).*
