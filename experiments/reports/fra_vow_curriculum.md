# A four-set curriculum exposed where transfer ran out

Foundations (FDN), Crimson Vow (VOW) and Reality Fracture (FRA) showed
some zero-shot transfer. The Last Airbender (TLA) was different. In the
expanding curriculum its score against native-v4 stayed below 20%
until TLA entered the mix, then reached **36.1%**. The FRA+VOW
specialist, which never saw TLA, finished at **16.9%** there. The run
also exposed two vocabulary bugs in the newly playable decks.

## What we compared

One from-scratch `w384l8` policy played a 50/50 FRA and VOW mixture for
400 updates. The other started on FDN, then added VOW, FRA and TLA
in 100-update stages. At each handoff it kept Adam and balanced the
expanded deck mix by set. By the last stage, a quarter of seat draws
were TLA, equivalent to 25 TLA updates by mix share.

We compared both policies across all four held-out sets using crossed
deck and seat deals. The headline endpoint scores pool the base and
extra native-v4 deals. Intervals are the original 95% normal-approximation
half-widths in percentage points, not estimates of training-seed variance.

| Set | FRA+VOW vs native-v4 | Curriculum vs native-v4 | FRA+VOW head-to-head vs curriculum |
| --- | ---: | ---: | ---: |
| FRA | 49.0% ± 5.7 (147/300) | 44.8% ± 3.9 (287/640) | 61.8% ± 10.9 |
| VOW | 48.4% ± 5.1 (180/372) | 44.4% ± 3.8 (284/640) | 51.3% ± 11.2 |
| FDN | 40.6% ± 5.1 (143/352) | 46.3% ± 3.9 (296/639) | 44.6% ± 13.0 |
| TLA | 16.9% ± 4.0 (56/332) | 36.1% ± 3.7 (231/640) | 29.4% ± 10.8 |
| Four-set mean vs native-v4 | 38.7% | 42.9% | — |

Head-to-head used 14–19 deals per set. A failed FRA+VOW attempt and its
successful replacement shared a job name across two seeds. Etude
assigned some evaluation deals to the failed line, leaving fewer
games for the surviving policy. The curriculum played the full
160 native-v4 deals per set, except for one truncated FDN game.

## Transfer and combat posture

FDN-only training reached 28.9% zero-shot on VOW at update 100. After
VOW joined, the policy reached 23.4% on the still-unseen FRA at update
200. FRA+VOW went the other way and reached 40.6% on FDN without
training there. TLA stayed at 11.7%, 19.5% and 18.0% through the first
three curriculum stages. Once TLA entered, the curriculum beat FRA+VOW
head-to-head at 70.6% on TLA, with no clear sign of large losses on
earlier sets. That does not establish that the order of stages mattered.

| Set | Mean turns, curriculum / FRA+VOW | Attack rate, curriculum / FRA+VOW | Block rate, curriculum / FRA+VOW |
| --- | ---: | ---: | ---: |
| FDN | 18.6 / 20.7 | 77.1% / 53.0% | 53.9% / 76.2% |
| FRA | 20.3 / 21.9 | 70.9% / 54.0% | 66.1% / 83.3% |
| TLA | 19.0 / 19.6 | 69.3% / 43.6% | 60.9% / 84.6% |
| VOW | 19.9 / 22.0 | 70.4% / 43.7% | 65.2% / 78.7% |

The curriculum attacked more, blocked less and ended games sooner
against native-v4 on every set. FRA+VOW also took cast opportunities
more often (97.3–98.6% vs 94.4–96.2%). The curriculum's FDN start
and its stagewise learning-rate and damping schedule both could have
shaped that divergence. Each arm ran on one seed, and there was no
simultaneous four-set arm to separate deck exposure from ordering.

## What broke in the new sets

- By Invitation Only exposed missing observation-vocabulary entries
  for a numeric choice. [PR #763](https://github.com/loopflowstudio/manabot/pull/763)
- Mirrorhall Mimic copying Stitched Assistant emitted an unregistered
  definition reference when it exploited itself. [PR #764](https://github.com/loopflowstudio/manabot/pull/764)

The five completed runs recorded 216,555 self-play attempts with no
rules, engine or vocabulary errors in the audit after the fixes.
Pure FRA+VOW completed all 107,623 games. The 25 recovered capacity
failures and the one truncation among 8,336 evaluation games all
involved an FDN deck. Launcher spend was about $4.73, including
$2.89 on RunPod and about $1.84 on Colab. Evaluation ran on the owned
Mini at $0.00 rental cost.

## What to compare next

Give TLA direct exposure when the goal is a four-set policy, and keep
capacity recovery enabled with FDN. To find out whether staging helps,
compare against a 25%-per-set mixture from update zero over 800–1,200
updates with two or three seeds per arm. Use a continuous schedule so
learning rate and damping anneal the same way in all arms. Try earlier
TLA exposure to see whether the gap closes sooner without costing
play on FDN, FRA or VOW. Single-set specialists can show how much the
generalist gives up as the runs get stronger.

## Evidence

[Experiment declaration](../fra_vow_curriculum.py). Scores come from
the post-fix `fvc2-*` evaluation tournaments.
