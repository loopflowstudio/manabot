# A larger TLA model won per update, not per hour

At roughly the same L4 budget, the larger TLA policy didn't show a clear
strength advantage. It beat the smaller policy at equal updates, scoring
0.62–0.66 at updates 600 and 800, but each Large update took about 2.5× as
long. When matched by training time, Large was behind early and roughly
level later. That late trend is a reason to test a longer run, not to
switch model sizes yet.

The comparison used damped self-play on the same 134-deck 17Lands TLA
trophy corpus. Small was `w64`. Large was `w160l8`, about 17× larger in
compute parameters. Both ran in FP32, with one training seed and about
54 hours on one L4 per size. Small finished at update 1,952. Large lost
its rental after the last stored update, 931, with its last checkpoint
at update 925.

## Three ways to compare strength

Each comparison has 64 games from 16 fixed deck pairs with seats and
decks crossed. Draws count as half a win. The 95% intervals resample
whole pairs, and scores are for the first-named policy.

| Comparison | Score | 95% interval |
| --- | ---: | ---: |
| Equal time, Large u600 vs Small u1200 | 0.50 | 0.42–0.59 |
| Equal time, Large u800 vs Small u1525 | 0.53 | 0.45–0.61 |
| Equal time, Large u925 vs Small u1700 | 0.53 | 0.44–0.61 |
| Final vs final, Large u925 vs Small u1952 | 0.52 | 0.41–0.63 |
| Equal updates, Large u600 vs Small u600 | 0.62 | 0.53–0.72 |
| Equal updates, Large u800 vs Small u800 | 0.66 | 0.55–0.77 |
| Large u925 vs heuristic | 0.70 | 0.61–0.80 |
| Small u1952 vs heuristic | 0.72 | 0.61–0.81 |

Equal time pairs Large with Small's latest checkpoint at or before Large's
elapsed training time. By this measure Large scored 0.39–0.48 through
update 400, then 0.50–0.53 from update 600 onward. Neither the last
equal-time result nor the endpoint comparison rules out an even match.
The equal-update results answer a different question because they give
Large more time per update and compare different positions in the two
learning schedules.

## The heuristic plateau didn't settle the question

Both policies started at 0.11 against the heuristic, and both endpoints
scored 1.00 [1.00, 1.00] against their own initialization. Large led
against the heuristic from update 300 to 600, then flattened at 0.70.
Small reached 0.72 by update 1,600. Yet the final policies both scored
0.56 against their own half-time checkpoint.

| Final vs half-time checkpoint | Score | 95% interval |
| --- | ---: | ---: |
| Large u925 vs Large u450 | 0.56 | 0.47–0.66 |
| Small u1952 vs Small u1125 | 0.56 | 0.50–0.64 |

Those imprecise edges are compatible with continued improvement even
when the heuristic score is flat. This study didn't measure specific
changes in gameplay choices or evaluate on held-out decks. What changed
was how the checkpoints played against these particular opponents,
including their own earlier selves.

## What to run next

Keep Small as the reference at this time budget. Revisit at a longer
matched budget, with more seeds and held-out decks. Large was gaining
relative ground by wall time, but its stored endpoint was still short
of its fitted 999-update damping horizon. Small was also short of its
2,474-update horizon. With one seed per size and intervals roughly a
tenth of a score point on either side, this run leaves room for a real
late advantage in either direction.

Training cost was USD31.45 for Small and USD32.91 for Large. The whole
study cost about USD71.7 including evaluation and preflight. The retained
evaluation contains 4,480 games.

*Provenance. [Published Etude charts](../data/tla-frontier-c5fba4/report/tla_frontier.html).
The historical runs used the retired executor at revision `ab2b757d9`.
The current [experiment declaration](../tla_frontier.py) restates the
settings. Large's endpoint is the last stored checkpoint, not the last
update executed on its rental.*
