# A small teacher gives TLA self-play a head start

A frozen `w64` teacher sped up early learning for both `w64` and the larger
`w160l8` student. The leads lasted through update 400 after teacher
supervision stopped. The small student's lead narrowed as ordinary
self-play caught up, and the large result is from one training seed.
That makes kickstarting a useful option to test, not a new default.

## How the handoff worked

The students played their own games on the 7,859 TLA trophy training
pools. The teacher, a `w64` policy from update 800 of the doubled-tau run,
scored 82.4% against the heuristic. It contributed a forward-KL loss on
the roughly 25% of rows selected for the actor, without choosing moves or
teaching the value head. The loss weight faded linearly over 200 updates
and the teacher was removed at update 201.

The screen used six training runs and 32 unseen deals, with both decks
played in both seats. All evaluations were policy-only. The intervals
below are 95% intervals across deals, not across training seeds.

## The head start survived the fade

| Student and initial teacher weight | Seeds | Update 100 vs self-play control | Update 400 vs self-play control | Update 400 vs heuristic |
| --- | ---: | ---: | ---: | ---: |
| `w64`, 0.2 | 2 | 64.8% ± 4.8 | 55.9% ± 4.7 | 77.7% ± 5.8 |
| `w64`, 0.5 | 2 | 64.8% ± 5.1 | 54.5% ± 5.1 | 78.5% ± 5.6 |
| `w160l8`, 0.2 | 1 | 59.4% ± 7.2 | 60.9% ± 6.0 | 84.4% ± 6.8 |

The stored `w64` self-play control scored 72.7% against the heuristic at
update 400. Both kickstarted small students opened 14.8 points ahead
head-to-head, but by update 400 the 0.2 and 0.5 leads had shrunk to 5.9 and
4.5 points. The weights weren't clearly separated. The larger student
led its fresh control at every matched milestone, finishing at 60.9%
(95% interval 54.9–67.0%). The 84.4% heuristic score was 13.3 points above
fresh `w160l8` (paired difference ±7.2 points), helped by a dip in the
fresh run from 77.3% at update 350 to 71.1% at update 400.

Against the frozen teacher, the students scored 50.8% to 55.5% at update
400. Every interval crossed 50%, so the result is consistent with
matching the teacher in half the updates, without showing a clear win.

## What changed in play

The large kickstarted student declared 73.8% of offered attackers versus
81.1% for fresh training. It chump-attacked less (2.9% versus 4.6%) and cast
more on the opponent's turn (4.4% versus 2.2%). That wasn't a blanket
increase in exploration. Its late attack gap was lower (1.79 versus 2.48)
but more probe attacks were saturated (5.7% versus 0.9%). Land play stayed
between 97.0% and 99.9% across all runs.

On `w64`, the 0.2 weight left fewer attacks saturated in both seeds
(24% / 15%, versus 32% / 18% at 0.5). It scored 56.3% ± 4.0 against its own
update-200 checkpoint, compared with 53.9% ± 5.4 for 0.5. The large
kickstarted model's own half-training comparisons stayed near even
(49.6–53.1%). It got strong early, but one seed doesn't establish the
post-fade pace. No non-finite losses occurred in 2,400 training updates.

## What the teacher costs

Teacher forwards added 7.0–7.5 seconds per update on the A40 (about 8–11%
of update time) during the fade, and zero afterward. Early large-model
updates took 91.0 seconds with the teacher and 73.7 without. The teacher
accounts for 7.5 seconds of that gap, and the kickstarted run also recorded
more decisions over about the same number of completed games. After the
fade on the shared A40, the two large runs were virtually even at 71.1
and 71.9 seconds per update. The last part of kickstarted `w160l8` ran on a
different GPU, so its full-run timing isn't a clean comparison.

The launcher estimated $13.16 across the six runs. All 15,232 scheduled
evaluation games ran on owned hardware, with one timeout. The teacher
already existed. Its 800 updates belong in the cost comparison if a new
teacher would have to be trained just for this job.

## When to use it again

For a follow-up, use weight 0.2, no value loss and a fade over half the
target horizon. Give it contemporary fresh controls, at least three
independent seeds per arm and 1,000 or more updates. A stronger teacher
is worth trying if it is already available. What would change the recipe
is a lasting gain in wall-clock time to strength or in final strength.

The [teacher and historical small control](tla_trophies_floor.md) share a
training lineage. Run and evaluation records are under
`tla_trophies_kickstart` in the Etude job store.
