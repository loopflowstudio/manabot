# Scene and v11 on the TLA frontier

Exploratory. This run checks training and paired replay on the TLA frontier
using one training seed and two evaluation deals.

## Mixed-input replay

Commit `29e18e0e8` trained the two w64 policies to update 10 with seed
`40902`, two streams, two native workers and float32 on CPU. Scene trained
on 3,893 learner decisions in 781 Adam steps. V11 trained on 4,830 learner
decisions in 920 Adam steps. The policies used the same population and
collection procedure. Game length and eligible learner rows varied with play.

Etude played deals `21591000` and `21591001` through the frontier callback.
Both deals crossed the policies over deck and seat. All eight games ended and
replayed with their committed offers intact. Scene won three legs on each
deal. A separate fixture agreed on the selected offers and state digests
between scalar and mixed vector play, checked singleton versus batched
logits, and loaded both families from disk in the native game child.

| Scene input on 952 acting decisions | p50 | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Nodes after stacking | 58 | 65 | 118 |
| Nodes with physical stacks expanded | 70.5 | 84 | 124 |
| Runtime program or edge-literal tokens | 1 | 15 | 119 |
| Legal offers | 2 | 5 | 9 |

The replay count expands physically interchangeable objects and keeps the
disclosed deck pool, anonymous backs and remembered opponent hand aggregates
as single rows. Runtime text lengths count each nonempty node program and
edge literal and exclude the static printed catalog. No Scene decision
exceeded the experiment's 64-offer cap.

On a fresh CPU inference load, the first decision of deal `21591000` leg 0
filled 36 printed-card cache entries. Over 79 Scene decisions, 77 added no
new printing. The game ended with 37 printings and 76 distinct cached
programs. This cache reading holds weights fixed.

The CPU checkpoints and traces are in `.runs/mtg-609-r5/` in the Task checkout.
The saved evaluation-policy SHA-256 values are
`5199e0f45aca6fc98f9a67529e6521b0f5c84bb083ee6281703432e6d9b8ccd0` for Scene and
`cb05d325001e245e906cb596acb562a3512904514a5495c9a09dfc4f9d5b9cfc` for v11.

To repeat the local check, run the following from the recorded revision.

```sh
export ETUDE_TRACK_DIR="$PWD/.runs/scene-v11-repeat/track"
export ETUDE_OUTPUT_DIR="$PWD/.runs/scene-v11-repeat"
export MANABOT_EVAL_DEVICE=cpu
export OMP_NUM_THREADS=1
uv run etude train experiments/tla_frontier.py --experiment mtg-609-scene-v11-small \
  --config '{"device":"cpu","workers":2,"streams":2}'
uv run --extra evaluation etude eval experiments/tla_frontier.py \
  --experiment mtg-609-scene-v11-small
```

## CUDA admission

Etude run `mtg-609-r5-cuda/scene-small@40902` at `f1d1c9e38` completed 10
BF16 updates on the existing Colab L4 lease `colab-l4-4x-s2-6cbfb10af1ab`.
The w64 run used 16 streams, four native workers and 16-row execution chunks.
It finished 160 games, used 32,391 learner decisions in 1,918 Adam steps and
dropped zero actions. The launcher reported approximately USD 0.04 at
completion under the stored USD 0.50 cap. The run's raw checkpoint
`b723577a49c52159a8ce2df0d02bc0d8ac4ee56da87a3d9696f3294760c4f7f3`
reopened on CPU and committed its chosen native offer.

## Matched L4 timings

The v11 control, `mtg-609-scene-v11-small/v11-small@40902` at `29e18e0e8`,
followed Scene on the same lease. Both used seed `40902`, BF16 live-token
attention, the TLA frontier population, 16 streams, four native workers,
16-row collection and learner chunks, and capacities of 128 cards per player
and 64 offers. V11 completed 160 games, 33,086 learner decisions and 1,829
Adam steps, with zero dropped actions. Etude reported approximately USD 0.03
for the control.

| Median over updates 2–10 | Scene | v11 |
| --- | ---: | ---: |
| Active update, seconds | 44.22 | 28.49 |
| Active update per learner row, ms | 13.21 | 8.38 |
| Collection, seconds | 20.08 | 11.26 |
| Native observation encoding, seconds | 0.25 | 0.08 |
| Observation preparation, seconds | 5.25 | 1.62 |
| Collection inference and sampling, seconds | 13.62 | 8.56 |
| Learning, seconds | 23.27 | 17.22 |
| Forward and loss, seconds | 10.92 | 7.67 |
| Backward and clipping, seconds | 11.22 | 8.30 |

Scene took 1.55 times as long per active update and 1.58 times as long per
learner row. Collection preparation and inference account for most of the
collection gap. Etude reported 110 MiB peak VRAM at update 10 for Scene and
364 MiB for v11. Timings use the retained training profiler, exclude setup,
and reflect each policy's own trajectories. The revisions differ by the
mixed-policy integration and the comparison recipe. The trials ran
sequentially on a lease with two scheduler slots.

## CUDA checkpoint replay

The update-10 EMA checkpoints from the two L4 runs played the same eight
crossed legs through the frontier callback on CPU. Each game ended and
replayed. Scene won two legs on deal `21591000` and four on `21591001`.
The EMA SHA-256 values are
`f9aef27bfbb9ad75715d19dfb0138bb76af016d410ddaf73eba0684dfb7579a3` for Scene and
`4be78161fe6d703641513466bd04e10979c2b80c4e517b95585f11a50a71252a` for v11.
