# Joint self-play kept TLA in the game

Adding The Last Airbender (TLA) to Foundations (FDN) self-play made a large
difference on TLA and a small one on Foundations. At update 800 the joint
policy scored **80.3%** head-to-head on TLA against the FDN-only policy and
**47.0%** on FDN. The trade was time as well as strength. Joint training
took 22.27 active hours on the shared L4, compared with 14.87 for FDN only.

## The comparison

Could one policy learn Foundations without giving up its teacher's TLA
coverage? Both `w160l8` students trained for 800 updates with policy-only
kickstarting from the same TLA teacher. The teacher loss started at 0.2 and
was off from update 401. The FDN-only arm drew from 14,374 playable
Foundations trophy pools. The joint arm added 7,859 TLA pools without
reweighting, so 64.64% of its seats were FDN and 99,696 games were cross-set.

Held-out games used raw policies, no search, and crossed decks and seats
within each deal. The endpoint used 160 deals and 640 scheduled games per
matchup. These 95% intervals cover variation across deals for a single pair
of trained policies, not variation across training seeds.

| Update 800 matchup | Foundations score [95% CI] | TLA score [95% CI] |
| --- | ---: | ---: |
| Joint vs FDN only | 47.0% [44.4%, 49.6%] | 80.3% [77.6%, 83.1%] |
| FDN only vs native-v4 | 65.2% [62.0%, 68.3%] | 26.9–27.0% [23.9%, 30.1%] |
| Joint vs native-v4 | 64.4% [61.1%, 67.6%] | 62.3% [59.0%, 65.7%] |
| FDN only vs TLA teacher | 70.6% [67.7%, 73.5%] | 17.7% [14.8%, 20.5%] |
| Joint vs TLA teacher | 68.3% [65.4%, 71.2%] | 42.3% [39.3%, 45.4%] |
| TLA teacher vs native-v4 | 45.5% [42.1%, 48.9%] | 65.6% [62.0%, 69.3%] |

One TLA game in FDN-only vs native-v4 exceeded the continuation-relation
limit. The range keeps it in the 640-game denominator and bounds both
possible outcomes. Against the heuristic, the joint arm gained 35.3–35.5
paired points on TLA (outer 95% CI [+31.2, +39.5]) and gave up 0.8 points
on FDN (95% CI [−3.9, +2.4]).

## What changed in training

Both students cleared 60% against the FDN heuristic by update 400, with
roughly 36% fewer FDN seat-games for the joint arm. The joint endpoint beat
its own halfway checkpoint on FDN at 64.1% (95% CI [57.2%, 70.9%]), so
learning continued after the teacher loss went away. The FDN-only estimate
was 57.0% (95% CI [49.7%, 64.4%]). On TLA, FDN-only never cleared 27.0%
against the heuristic, while joint went from 35.2% at update 100 to 47.7%
at 400 and 62.3% at 800. Even so, the joint policy still lost directly to
the TLA teacher. A near-match against the heuristic did not establish parity.

| Arm | Seconds/update | Games/hour | Decisions/second | Decisions/game | Active hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| FDN only | 66.9 | 14,885 | 592 | 143.2 | 14.87 |
| Joint | 100.2 | 9,792 | 427 | 157.1 | 22.27 |

Joint games took more decisions and collection slowed to 89–124
decisions/second during three episodes with no isolated cause. Both arms
sped up once kickstarting ended. The shared two-slot L4 cost $14.86 in
launcher charges, and the owned Mini added $0.00 in evaluation rental cost.

## What Foundations exposed

Across 439,396 completed training games and 16,128 scheduled evaluation
games there were no native panics, replay-hash divergences, or numerical
faults. All 102 recovered training failures and the one unscored evaluation
game replayed to the same observation-capacity error.

| Limit or coverage gap | What triggered it |
| --- | --- |
| 96 permanents per side | Krenko Goblin swarms reached 178 permanents on one side. [MTG-548](loopflow://manabot/task/MTG-548) |
| 64 continuation relations | Stacked triggers such as Phoenix Fleet Airship's abilities. The unscored TLA game reached 73. [MTG-548](loopflow://manabot/task/MTG-548) |
| 32 stack objects | Authority of the Consuls triggers from a mass of Goblins. [MTG-584](loopflow://manabot/task/MTG-584) |
| 512 fact rows | Continuation programs reached 551–599 fact rows. [MTG-584](loopflow://manabot/task/MTG-584) |
| Replay CLI and deck coverage | Direct engine replay worked, but the CLI expected missing ledger metadata. Ten unsupported Special Guests excluded 596 trophy pools. [MTG-583](loopflow://manabot/task/MTG-583) · [MTG-544](loopflow://manabot/task/MTG-544) |

## What to try next

Use joint training as the baseline for a single policy covering both sets,
with 50/50 set sampling instead of concatenated pools. Carry the capacity,
replay and Special Guests fixes into the next campaign. Match per-set
exposure over 1,500–2,000 updates and at least three independent seeds per
arm before drawing a general conclusion. Add an un-kickstarted FDN arm only
if the goal is to isolate how much the teacher helped.

Revisit a shared model if balanced training still trails single-set
specialists by more than 3–5 points across seeds, or if the wall-clock
premium stays at 1.5× after the collection slowdowns are resolved.

## Evidence

[Experiment declaration](../fdn_vs_fdn_tla.py) · [Artifact manifest](../data.manifest.json)
(checkpoints, training health, replay receipts, and game scores under
`experiments/data/mtg540/`).
