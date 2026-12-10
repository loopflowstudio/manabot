# The first uniform Elemental baseline stopped before scoring

Could uniform self-play produce a useful baseline across all ten Elemental
decks? The run covered every ordered deck pairing in its first four updates,
then the native engine rejected a mana activation during collection. Only
the initialization checkpoint survived. The run tells us about early deck
exposure and where training stopped, but gives no estimate of playing
strength or whether uniform sampling was a good training choice.

## What the run covered

Each game drew both decks independently and uniformly from the authored
ten-deck roster, including mirrors. The run used 256 streams and one learner
seat per stream. The intended comparison was strength across the full grid,
with both seats represented, rather than a score on one favored deck or
matchup.

| Through the last complete update | Observed |
| --- | ---: |
| Collection and update iterations | 4 |
| Learner / environment decisions | 65,536 / 131,593 |
| Retained optimizer exposures / optimizer steps | 16,384 / 256 |
| Game roots / terminal games / truncations | 773 / 517 / 0 |
| Distinct decks / ordered pairs / mirror pairs | 10 / 100 / 10 |
| Pair and learner-seat cells | 197 / 200 |
| Training run elapsed time | 34.927 seconds |
| Recorded learner decisions per second | 1,876.36 |

Uniform root sampling gave broad matchup coverage quickly. It does not
guarantee balanced exposure to decisions. Games can contribute different
numbers of transitions, and the counters stop at the last successful
update. This startup sample also does not establish steady-state throughput.

## The failure was action legality

The first four optimizer iterations completed, and CUDA numerical checks
passed. The next collection failed with `PyAgentError: illegal mana activation`.
Passing numerical checks didn't establish that the native engine would accept
each action. The log gives the error but does not identify a scalar action
prefix that reproduces it.

The initialization checkpoint was reloadable. There was no updated raw or
EMA checkpoint, and Etude accepted no scientific evaluation jobs for the
run. With zero evaluated games there's no learning curve, win rate, interval,
or trained replay to interpret. The retained training page records the
failure, not a strength measurement. The run's conservative lifetime cost
estimate was $0.051831584, with no replacement or paid evaluation.

## The older result isn't a substitute

The earlier [scale-ladder baseline](scale-ladder.md) reached update 9,250
and 151,552,000 learner decisions for $9.88 in pod time, excluding
separately charged calibration and evaluation. Its heuristic score went
from 0.11 to 0.69 [0.64, 0.735], with 200 games at that checkpoint. It used
a different world and heuristic, and none of its weights were imported
here. That result provides context for what a completed baseline can
measure. It cannot supply a cross-world Elo or a learning-per-dollar
estimate for this run.

## When to try again

Keep uniform sampling as the clean comparison for curriculum or adaptive
sampling, without treating it as validated by this run. Revisit once the
native legality failure is understood and a repaired run can produce and
reload a trained checkpoint. Then score it across the deck grid and both
seats. Repeat across training seeds before attributing a strength
difference to the sampling rule.

*Provenance. [Run summary](../data/mtg174/paid-run-v1/summary.json) ·
[Training log](../data/mtg174/paid-run-v1/remote/training.log) ·
[Exposure counters](../data/mtg174/paid-run-v1/exposure.json) ·
[Etude training page](../data/mtg174/paid-run-v1/training-report.html).*
