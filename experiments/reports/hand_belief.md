# What is the opponent still holding?

Even with the true deck in hand, a random deal is a poor model of what an
opponent is still holding late in a game. On held-out TLA heuristic games, a
learned hand model improved on the physical deal by **0.2367 nats per unknown
card**. Most of that gain survived shuffling the public observations within
turn buckets. The actual observation added a smaller but measurable gain of
**0.0138 nats per card** over shuffled observations.

## Isolating the hand problem

The [deck belief experiment](deck_belief.md) asked which cards are in the
opponent's deck at all. Here the deck was given to all three arms. They also
shared the known cards and physical availability, so the comparison asks
which remaining cards are in hand rather than library. The physical arm
dealt from the remaining cards. The learned arm saw viewer-safe pre-action
observations. Its shuffled control got an observation from a different game
in the same turn bucket when available.

The pilot fit one seed for 2,000 updates on 18,545 roots from 1,200 completed
games. Both seats used the heuristic, with disjoint training and evaluation
trophy pools. Held-out scoring used 1,478 roots from 96 games and 4,683 unknown
hand cards. It summed over card orders to score the unordered hand. Every
likelihood was exact, and all 1,478 sampled hands materialized and matched
the branch's native hand.

## The gain arrived late

| Turns | Unknown cards | Physical | Learned | Shuffled | Learned minus physical (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 4,683 | 2.2233 | **1.9866** | 2.0003 | −0.2367 [−0.2867, −0.1839] |
| 1–3 | 454 | 1.7173 | 1.7324 | 1.7338 | +0.0151 [−0.0025, +0.0333] |
| 4–6 | 619 | 2.0456 | 1.9892 | 2.0045 | −0.0564 [−0.1215, +0.0017] |
| 7+ | 3,610 | 2.3174 | **2.0181** | 2.0331 | −0.2993 [−0.3513, −0.2410] |

Loss is in nats per unknown hand card, with lower better. The paired
intervals resample whole games. For learned minus shuffled the overall
interval was [−0.0211, −0.0077]. In each of the first two turn buckets,
the intervals against both controls still included zero.

The physical deal's late-game loss is consistent with a simple gameplay
effect. Players choose what to use and what to leave in hand, so the
remaining hidden cards aren't equally likely to be there. The shuffled
comparison says the predictor captured much of that late-game structure
without an observation from that particular game. The smaller unshuffled
edge is evidence for position-specific information, not evidence for any
specific tell such as a missed land drop. This pilot had no decision memory.

## Did a different hand change search?

In one authored TLA opening all three predicted hands materialized. With two
playouts per deck and action and a 120-step cap, changing the hand model
changed the score for passing but left the land scores unchanged.

| Action | Physical | Learned |
| --- | ---: | ---: |
| Play Plains | 0.583 | 0.583 |
| Play Forest | 0.500 | 0.500 |
| Pass priority | 0.500 | 0.667 |

That is a demonstration that hand beliefs can change action values, not a
win-rate result. It is one position with a very small rollout budget.

## What to do with it

Keep the predictor as an opt-in component when the deck is known. Use the
physical deal as a serious early-game reference and the shuffled observation
as a control for claims about reading the opponent. Before changing search
defaults, repeat the paired comparison across training seeds and against a
learned policy, then score action choices or playing strength with both
deck and hand beliefs in the loop. Decision memory is worth testing if it
improves on the shuffled control outside the late-game-heavy aggregate.

*Provenance. [Local CPU pilot and fixed-world demo](../hand_belief.py),
with no rental cost. Two training roots exceeded observation capacity.
None of the held-out roots did.*
