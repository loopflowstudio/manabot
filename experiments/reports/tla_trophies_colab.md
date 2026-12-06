# A wider TLA trophy policy pays off on a Colab L4

The larger `w160l8` policy won 61.2% head-to-head against `w64` at update
2,000. At about 42.5 active hours each, it still won 58.1%. Width cost
throughput, but it bought more playing strength even when both runs had
the same time budget. That made `w160l8` the first standing trophy control.

## Two models, one rented GPU

Could a cheap Colab L4 train two trophy policies, and would the larger one
get strong quickly enough to justify the extra time per update? The trial
ran one seed per model on the same two-slot L4, with the same 7,859 training
pools, closed decklists, float32 and the doubled-tau recipe. It changed
the architecture as a bundle: `w64` had 552,770 parameters, two layers and
four heads. `w160l8` had 6,033,122 parameters, eight layers and eight heads.

| Run | Updates | Learner transitions | Active training | Launcher cost |
| --- | ---: | ---: | ---: | ---: |
| `w64` | 2,000 | 95.73M | 42.55 h | $5.13 |
| `w160l8` | 2,000 | 95.49M | 57.46 h | $7.76 |

Both reached the roughly 500,000-game target. The total was $12.89 across
three Colab sessions, or 14.8 million learner transitions per dollar.
Both finished without manual restarts, resuming across Colab's 24-hour
runtime cap. The larger run finished its last 11 h 17 min solo, at about
32–36 rather than 26–29 updates per hour when packed. All 68,836 held-out
games ran on owned hardware at no rental cost.

## Where the larger model pulled away

Checkpoints played both decks in both seats on pairs drawn from 873 held-out
pools. Early points used 32 pairs (128 games), with the main later
comparisons using 160 pairs (634–640 games per point, about ±3.8 percentage
points at 50% for a 95% interval). That describes game uncertainty for one
trained pair, not training-seed variance.

| Comparison | Larger policy | Smaller policy | Larger policy's score |
| --- | --- | --- | ---: |
| Early matched active time | Update 600, 15.30 h | Update 800, 15.28 h | 50.3% |
| Next matched active-time point | Update 700, 18.12 h | Update 900, 17.54 h | 57.7% |
| Matched active time near the smaller run's finish | Update 1,500, 42.36 h | Update 2,000, 42.55 h | 58.1% |
| Matched final updates | Update 2,000, 57.46 h | Update 2,000, 42.55 h | 61.2% |

The near-equal-time comparisons started favoring the larger model around
15–18 hours. At 42.36 h it also scored 88.4% against the heuristic, versus
84.7% for the finished small model. Its best heuristic point was 90.3%
at update 1,900, and it finished at 89.0%.

The more telling signal was each policy against its own recent checkpoints.
From update 1,000 onward, the small policy averaged 50.8% against itself
200 updates earlier. The larger model averaged 52.9% and still scored
53.1% on that comparison at the end. At update 2,000 versus its own
update 1,000 checkpoint, the larger scored 57.8% and the smaller 53.4%.
The small model was still improving over a long window, but its recent
gains had mostly flattened. This comparison measures training progress,
not which individual play choices gave the larger policy its edge.

## What the cheap GPU did and didn't solve

With four environment workers instead of one, native stepping and encoding
fell from about 21–23 to 10–12 seconds per update. Observation preparation
still took about 36–45 seconds in that early benchmark. The two processes
used about 31.5 GiB of host RAM combined, putting the packing limit on the
host side. In a later pilot window, as games shortened, the small model
ran at about 11,900 games per hour and the large one at 9,500.

The early mixed-width Colab bench delivered about 15.8–17.8 million
decisions per dollar at $0.194/h, versus 10.33 million for three small
models on a $0.69/h RunPod L4. Those are different hosts and workloads.
The comparison shows why this Colab run was cheap, not what the same
model would do on an otherwise identical machine.

## What to carry forward

Use the larger recipe as the historical control and keep checking strength
at matched active time. The run changed width, depth and head count
together, so it doesn't show which part of scaling paid off. Repeat with
independent seeds or faster collection and learning before placing the
15–18 hour crossover on a different stack.

Run records are under `tla_trophies_colab_500k_v2` in the Etude job store.
