# Counting turns changed which decisions the actor learned from

On the early TLA runs, counting trace decay by own turns raised
pass-priority retention from **16.8% to 27.5%**. More passes fit into the
same actor budget, but fewer blockers and game-ending decisions made the
cut. No held-out games had scored at this snapshot, so we do not yet
know whether the policy waits for better casts or plays stronger Magic.

## Why change the clock?

With the control's policy λ of 0.50 per decision, eight mechanical
decisions attenuate a later surprise to 1/256 of its weight. Own-turn
decay at 0.50 keeps that weight within a round, from the player's own
turn through the opponent's reply, then halves it on the next own-turn
start. The higher per-decision arm (λ = 0.85) asks whether a longer
horizon is enough without changing how time is counted.

The three arms below share the stabilized `w384l8` TLA trophy recipe
and a single training seed. All keep the critic at 0.80 per decision,
use policy-only kickstarting with a 200-update fade, and give the actor
the global top quartile of absolute advantages. The critic trains on
all rows.

## Where the actor budget went

| Rows retained, updates 11–20 | Decision λ 0.50 | Decision λ 0.85 | Own-turn λ 0.50 |
| --- | ---: | ---: | ---: |
| Pass priority | 16.8% (25,665 / 152,807) | 16.9% (23,104 / 136,855) | 27.5% (31,270 / 113,878) |
| Cast spell | 25.3% | 27.9% | 27.0% |
| Declare attacker | 32.3% | 29.5% | 22.9% |
| Declare blocker | 43.3% | 34.3% | 18.6% |
| Last decision of the game | 73.1% | 31.5% | 12.9% |
| Decisions at least five steps from game end | 23.7% | 24.7% | 25.7% |

Higher per-decision λ kept more passes on the identical first rollout
(16.9% vs 12.6% in the control), but that difference was gone by updates
11–20. Own-turn decay still kept 27.0% of passes in updates 21–24.

The own-turn sums lifted the absolute-advantage cutoff to 0.365 at
update 20, against 0.074 for the control and 0.208 for higher
per-decision λ. With a fixed row budget, accumulated surprises earlier
in a game compete with single terminal errors. Only 8.9% of terminal
blocker declarations made the cut in the own-turn arm, compared with
66.5% in the control. More pass examples may help spell timing, but
the loss of combat examples is a reason to measure play directly.

## What happened in self-play

Over updates 11–20, own-turn self-play games averaged 149.0 decisions
against 174.8 for the control and 166.2 for higher per-decision λ.
Entropy was higher (0.684 vs 0.585 and 0.587), and the attack log-odds
gap at update 20 widened to 2.21 from 1.54 and 1.58. Full-batch critic
explained variance was 0.920, 0.914 and 0.912 for own-turn, control
and higher per-decision respectively. These are training diagnostics.
Shorter games and more retained passes do not establish better held-out
cast timing or better critic calibration.

| L4 pace, updates 1–20 | Seconds/update | Games/hour | Milliseconds/decision | Teacher seconds/update |
| --- | ---: | ---: | ---: | ---: |
| Control | 297.3 | 3,200 | 6.19 | 159.8 |
| Decision λ 0.85 | 185.3 | 5,133 | 3.97 | 42.1 |
| Own-turn λ 0.50 | 178.4 | 5,364 | 4.01 | 40.8 |

The candidate revisions skipped teacher forwards on rows excluded from
actor loss. The control predates that optimization, so the measured
37.7–40.0% drop in active time per update does not establish a speedup
from changing λ. No numerical faults were recorded. At this snapshot
the launcher showed $12.60 committed against a $25.00 cap, not final
spend.

## What would change the default?

Keep per-decision traces and the existing filter for now. Start with
equal-update head-to-head at update 100 on the same 32 crossed TLA
deals. Measure casting when both cast and pass are legal in Main 1,
Main 2 and the opponent's turn, and read those rates alongside critic
calibration and combat play. Lower own-turn λ (0.30) or a softer actor
filter are useful follow-ups if lost combat examples appear to matter.

Revisit the default after matched-hardware, same-revision runs on
fresh seeds at update 400. Look for better play, or similar strength
with better cast timing and no loss of calibration at acceptable cost.

## Evidence

[Experiment declaration](../tla_turn_lambda.py) ·
[Own-turn clock PR](https://github.com/loopflowstudio/manabot/pull/706).
The readout uses sealed control, higher-decision and own-turn runs
through updates 68, 22 and 24 respectively.
