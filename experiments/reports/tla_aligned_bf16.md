# Aligned bf16 made a second learner pass pay on L4

Switching precision barely moved learner time until the optimizer stopped
taking hundreds of tiny steps. With aligned attention heads, fused Adam
and batches of 256 active rows, one-epoch training reached update 400 in
7.15 active hours instead of 10.23 on float32. Two epochs took 8.85 hours
and produced the stronger policy in this `w160l8` screen.

## Alignment makes bf16 work, batching makes it fast

The float32 recipe used eight 20-wide heads. In bf16, that shape fell back
to math attention in all eight layers and crashed on the first backward
pass. The 8-aligned bf16 arms, including five 32-wide heads at width 160
and the larger widths, all dispatched Flash Attention and finished their
bench runs without rejected steps. The width-160 comparison held parameter
count at 6,557,442 by pinning the feedforward width.

| L4 bench arm | Seconds per update | Learner seconds | Adam seconds / steps per update |
| --- | ---: | ---: | ---: |
| Float32, 20-wide heads | 135.6 | 65.4 | 6.89 / 220 |
| Aligned bf16 | 128.5 | 63.9 | 6.35 / 218 |
| Aligned bf16 + fused Adam | 134.0 | 57.5 | 0.59 / 215 |
| Aligned bf16 + fused Adam + 256 rows | 98.6 | 18.3 | 0.16 / 56 |
| Aligned bf16 + fused Adam + 512 rows | 94.1 | 13.6 | 0.08 / 28 |

Fusing Adam cut its time 10.8×, although collection variance hid that
gain in total update time. Packing 256 active rows did more by cutting
the number of steps. Packing 512 saved another 4.7 learner seconds but
raised peak CUDA allocation from 2.22 to 3.41 GB and lagged on short-run
critic explained variance (0.399 versus 0.570 at update 8). The screen
used 256 rows as the better tradeoff. The 98.6 s benchmark point includes
a co-tenant startup spike.

## A second epoch helped even after charging for time

Two paired seeds per arm trained to update 400 on packed Colab L4s. The
float32 controls were retained from the
[learning utilization screen](tla_learning_utilization.md), so the
comparison spans hosts. Use direct games against those controls, not
heuristic scores across reports. This screen used the stronger
`native-v4` heuristic, whereas the earlier screen used `native-v3`.

| Recipe | Active time to update 400 | Games/h | Learner seconds per update | vs float32 at update 400 | vs `native-v4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32, one epoch | 10.23 h | 10,430 | 42.5 | — | — |
| Aligned bf16, one epoch | 7.15 h | 15,210 | 13.5 | 51.41% ± 2.95 | 44.38% ± 2.71 |
| Aligned bf16, two epochs | 8.85 h | 12,299 | 26.6 | 54.69% ± 3.23 | 50.55% ± 2.93 |

Two epochs scored 53.01% ± 1.78 against one at update 400 over 2,560
games. At the nearest active-time match (7.64 h versus 7.15 h), it scored
53.12% ± 2.87 over 640 games. That last pairing gives two epochs an extra
0.49 h, but it also led at the earlier 5.34 h versus 5.35 h comparison
(53.9%). The second pass added 23.8% active time, versus 52.3% on float32.
Intervals are 95% across deals. Two training seeds don't tell us how the
gain varies across independent runs.

## The stronger policy was more selective

From updates 201–400, two epochs cut saturated probe attacks from 16.9%
to 6.4%. Against the heuristic, it declared 64.8% of attackers instead of
81.4%, chump-attacked less (8.1% versus 10.1%) and used more late mana
(75.4% versus 68.0%). Lower attack rates accompanied a 6.17 ± 2.69 point
gain on the paired heuristic deals.

None of the four screen runs rejected a step or recorded non-finite
gradients. As entropy fell from about 0.68 to 0.30–0.38, the largest
bf16 log-ratio deviations across all legal actions got worse, peaking
at 0.249–0.375. The selected actions stayed below the 0.2 clip on every
update (peaks 0.105–0.177). A guard on the largest deviation over every
action would also be measuring rounding on actions the policy rarely takes.

## What stayed in the recipe

Aligned bf16, fused Adam and 256-row packed minibatches went into the
trophy recipe. Two epochs were used in the width-160 `tla-v2` control.
Recheck the epoch tradeoff at larger widths and longer horizons before
generalizing it. The bench-only compiled arm cut collection inference
to 13.8 s and ran at 72.4 s/update with the narrow minibatches. Try it
with 256 rows before assuming the gains stack.

Launcher estimates were about $0.43 for the bench and $4.28 for the whole
experiment. Evaluation ran on owned Apple Silicon, with one missing
game out of 18,304 and none missing in the headline comparisons.
[Bench summary](../data/tla_aligned_bf16/bench_summary.json) ·
[Evaluation summary](../data/tla_aligned_bf16/eval_summary.json)
