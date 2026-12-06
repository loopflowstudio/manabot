# TLA trophy self-play learns fast and locks into combat

Training on human trophy decks took three small policies from 5.5% to 69.3%
against the held-out heuristic in 400 updates. They learned to make land
drops, spend mana earlier and make fewer chump attacks. They also started
attacking almost every time they could. Two seeds ended up blocking every
time they could, while the third learned to pass up blocks.

## A deck pool worth holding out

We wanted enough variety to train on real Limited decks and enough unseen
decks to test whether the policy could play them. The 17Lands Premier Draft
dump contained 562,924 distinct draft/match pairs across 101,496 drafts.
Of the 8,763 drafts with at least seven observed wins, 8,732 passed a check
of the entire draft record. A trophy had exactly seven wins, no more than
two losses, and ended with a win by match nine. Stopping at the seventh win
would have missed some anomalous records.

We kept the main deck and sideboard from the last win. The split put 7,859
pools in training and 873 in held-out evaluation. Every pool and human build
in both splits passed the playability check.

## Packing paid for more decisions

On the original rental setup, two seeds yielded 4.69 million decisions per
dollar, versus 1.73 solo and 4.12 with three. At three slots, collection rose
from 16–17 to 39–47 seconds per seed. Native game stepping itself took only
about two seconds of a 32–43 second update on the six-vCPU host, making
collection overhead a better target than more GPU memory.

| L4 calibration | Streams / execution rows | Aggregate decisions/s | Million decisions/USD |
| --- | ---: | ---: | ---: |
| Two seeds, three threads each | 64 / 64 | 562 | 2.93 |
| Two seeds, three threads each | 256 / 512 | 1,307 | 6.82 |
| Three seeds, two threads each | 256 / 512 | 1,979 | 10.33 |

At $0.69 per L4 hour, increasing streams and batch size bought 2.33× the
decisions per dollar at two slots. Adding the third seed bought another 51%.
These were six-update calibrations on separate hosts, not a controlled
comparison of slot count alone. Three packed seeds reserved about 1.05 GiB
of CUDA memory combined, even as one-minute host load reached 35.6.

## Three-seed training run

All three float32 `w64` seeds finished 400 updates on one L4 for an estimated
$3.63. The policy learned from both seats with closed decklists and
independently drawn decks. Unlike the short pilot, this run evaluated raw
checkpoints.

### Held-out evaluation through update 400

Each raw checkpoint played 32 fixed unseen deals against the first-64
heuristic, crossing both decks and both seats. That's 128 replay-verified
games per checkpoint and 1,920 in all.

| Mean across seeds | Init | Update 100 | Update 400 |
| --- | ---: | ---: | ---: |
| Score against the heuristic | 5.5% | 58.3% | 69.3% |
| Land played when able | 84.85% | 100% | 100% |
| Spell cast when able | 84.1% | 95.9% | 95.7% |
| Mana spent, turns 1–3 | 35.3% | 49.5% | 52.1% |
| Attackers declared | 43.3% | 99.4% | 96.8% |
| Blockers declared | 60.0% | 99.7% | 88.0% |
| Chump attacks | 18.3% | 9.5% | 7.3% |
| Chump blocks | 41.9% | 32.7% | 20.9% |

The attack preference wasn't entirely blind. Making its own creatures 9/9
moved every seed's attack gap upward, by 3.52 to 5.92 log-odds at update 400.
An opposing untapped 9/9 moved it by −4.25 in one seed and +0.57 in another.
The mean block rate hides a sharper split. Two seeds declared every offered
block and had probe gaps of 17.64 and 21.19. The third declared 64.1% and
had a gap of only 0.76. The combat probes cost just 0.28–0.31% of active
wall time.

The 30-update pilot had looked flatter. All eight EMA checkpoints played
identical action sequences on each of eight fixed games and scored 0/8,
even while the raw learner's combat probes changed. That's a narrow read
on skill, and it mixes raw training diagnostics with a slowly averaged
export. Compare raw and EMA policies at matched checkpoints on more deals
before using the pilot to judge how early learning starts.

## What to carry forward

Use the full trophy split and crossed deals as a baseline. Retain combat
probes alongside win rate, especially when a policy seems to be improving
quickly. The next question was whether stronger damping could keep combat
choices open without giving up strength. The
[follow-up on tau and forward KL](tla_trophies_floor.md) separates those
effects. Recheck the packing choice if preparation gets cheaper or the CPU
budget per GPU changes.

The pilot, calibrations, long training run and final CPU pass account for
$4.59 in launcher estimates. Earlier evaluation charges weren't verifiable,
so this is not a full experiment bill.
[Final Etude report](../data/mtg409/report/raw-400/tla_trophies.html) ·
[Combat probes](../data/mtg409/report/raw-400/combat-probe.png)
