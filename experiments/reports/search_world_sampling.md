# Sample physical deals and share library order across moves

The cheapest improvement here was already in flat mirror search. **Use the
same sampled library order when comparing root moves.** That cut the
variance of the gap between the two highest-prior offers by **21%** at the
same measured cost. The finalist, exact hand strata, scored **51.6%** on
32 fresh deals but made those value gaps noisier where it was meant to help.

## What was compared

Could better guesses about hidden cards improve open-deck TLA play for a
fixed width-64 policy at the same decision time? Flat search started from
16 uniform physical deals, one library order per world shared across
offers, depth 12, a 1% floor, `alpha = 0.02`, and `beta = 1`. The two-ply
tree control used four worlds with frozen library order and full support.
The four candidates changed which hands were drawn, how libraries were
paired across offers, when libraries were refreshed, or how worlds were
weighted after an opponent passed.

Calibration used shared raw-policy positions to separate changes in value
estimates from changes in games. Screening had only four deals per
contrast. The strata finalist played 32 fresh deals with decks and seats
crossed in four games per deal. All 208 calibration, screening, and
confirmation games were replay-verified with none missing.

| Candidate vs its own control | Stage | Score | Lift over even [95% deal CI], pp | Mean s/decision, candidate / control |
| --- | --- | ---: | ---: | ---: |
| Exact hand strata vs uniform deals | Screen | 10–6 · 62.5% | +12.5 [−12.5, +37.5] | 0.117 / 0.124 |
| Exact hand strata vs uniform deals | Confirmation | 66–62 · **51.6%** | +1.6 [−7.0, +10.2] | 0.060 / 0.057 |
| Independent vs shared library order | Screen | 9–7 · 56.2% | +6.2 [−25.0, +37.5] | 0.116 / 0.120 |
| Refreshed vs frozen interior library order | Screen | 8–8 · 50.0% | 0.0 [−18.8, +18.8] | 0.039 / 0.041 |
| One-pass behavioral weights vs uniform deals | Screen | 10–6 · 62.5% | +12.5 [−12.5, +37.5] | 0.112 / 0.127 |

## Where the estimators worked and where they failed

**Exact hand strata traded repeat hands for a fragile tail estimate.**
At two or three unknown cards, the hand support exceeded 16. The sampler
used 15 slots for the most likely hands and one draw for almost all the
remaining probability mass. Effective sample size fell to **2.62** and
**1.42** out of 16 for two and three unknown cards, respectively. Across 84
calibration roots with zero to three unknown cards, Q-gap variance was
**5.91×** uniform deals. Action disagreement was 2.2% vs 1.8% across all
121 paired roots. In confirmation, the targeted hand sizes occurred on
64.1% of searched moves. The score left room for a useful gain, but
p95 also rose from 0.137 to 0.150 s at 326 games/hour on one worker.

**Shared library order makes the comparison fairer within a world.**
Holding future draws fixed across root moves keeps the comparison from
being driven by which offer happened to get the better shuffle. Mean
calibration time was **0.118 s** either way. Shared order cut Q-gap variance
by **34%** at zero to three unknown cards, where future draws matter most.
Across all 121 roots the two samplers had nearly the same action
disagreement (1.7% vs 1.8%). Four deals could not settle strength.

**Interior refresh traded away root breadth.** Averaging two conditional
library orders *before* choosing the interior move cut Q-gap variance by
18% at four worlds, but cost **1.56×** mean time and **1.73×** p95.
Most of the gain came with four or more unknown cards. On turn seven or
later with zero or one unknown card, variance was 0.97× and neither arm
showed action disagreement. Cutting the refreshed tree to two worlds
restored mean time in live play but tied the four-world frozen tree and
still had a higher p95 (0.092 vs 0.078 s). The two implementations differ
in how they evaluate cutoffs, so the timing isn't a pure shuffle cost.

**One pass was weak evidence about the hand.** The method could try to
reweight worlds at only 121 of 1,444 searched calibration decisions
(**8.4%**). Of those, 110 retained compatible worlds. Their effective
sample size was still 15.2 out of 16, with a mean absolute Q-gap shift of
0.0049 after weighting. The screen's faster mean came from searching
fewer moves (42.9% vs 49.7%), not from cheaper searched moves (1.02×).
The pass likelihood also came from raw policy even though the opponent
used search. The small screen win doesn't establish a matched-time gain.

## What to keep and what to retest

Keep uniform physical deals with shared order in flat mirror search and
frozen order in the two-ply tree. Try hand strata again only if several
tail draws or capped weights first fix the variance problem. Revisit
refresh if it can be limited to draw-inducing actions or deeper branches
without giving up root worlds at the same time budget. Reweighting is
worth another look when a multi-action or learned belief model produces a
calibrated shift on more decisions.

## Evidence

The [declaration](../search_world_sampling.py) uses one width-64 training
seed at update 1,000. Calibration and screening ran on MLX float32 on
`mini-r2`. Confirmation timed both arms together on shared eager CUDA
float32 on Colab G4. The stored Etude tables are under
`r2://manabot/jobs/search_world_sampling/`. Rental spend was about USD 0.25.
