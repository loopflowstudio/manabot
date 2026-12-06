## search_ladder/evals-a407fb4a0444

| Comparison | Target (s) | Budget | Mean / Median / p95 (s) | Target met | Deals | Score (95% CI) | Candidate − opponent (95% CI, paired/scheduled) | Incumbent mean / p95 (s) | Time ratio |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- | ---: |
| raw vs raw (raw) | — | — | 0.1826 / 0.0068 / 0.0110 | — | 1/1 preliminary | 50.0% [50.0%, 50.0%] | +0.0 pp [+0.0, +0.0] (1/1) | — | — |
| raw vs native-v4 (raw / heuristic) | — | — | 0.0071 / 0.0067 / 0.0113 | — | 1/1 preliminary | 50.0% [50.0%, 50.0%] | +0.0 pp [+0.0, +0.0] (1/1) | — | — |
| flat_mirror vs raw (flat-20) | — | 20 | 0.1317 / 0.0110 / 0.2720 | — | 1/1 preliminary | 50.0% [50.0%, 50.0%] | +0.0 pp [+0.0, +0.0] (1/1) | — | — |
| flat_mirror vs native-v4 (flat-20 / heuristic) | — | 20 | 0.0667 / 0.0101 / 0.1892 | — | 1/1 preliminary | 25.0% [25.0%, 25.0%] | -50.0 pp [-50.0, -50.0] (1/1) | — | — |
| mirror_tree vs raw (tree-128) | — | 128 | 0.1123 / 0.1124 / 0.1506 | — | 1/1 preliminary | 25.0% [25.0%, 25.0%] | -50.0 pp [-50.0, -50.0] (1/1) | — | — |
| mirror_tree vs native-v4 (tree-128 / heuristic) | — | 128 | 0.1143 / 0.1164 / 0.1495 | — | 1/1 preliminary | 75.0% [75.0%, 75.0%] | +50.0 pp [+50.0, +50.0] (1/1) | — | — |

| Work per candidate decision | Depth | Leaf ply | Root branches | Commands | Skip rate | Truncated root / sim (count) | Verified legs / observed job h | Actual inference | Peak RSS / CUDA reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| raw | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 0 / 0 | 76 | torch cuda bf16 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.13 / 1.28 |
| raw / heuristic | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 0 / 0 | 1658 | torch cuda bf16 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.13 / 1.28 |
| flat-20 | 5.08 | 5.06 | 8.64 | 102.74 | 57.5% | 0 / 0 | 122 | torch cuda bf16 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.66 / 1.29 |
| flat-20 / heuristic | 4.96 | 4.91 | 8.51 | 99.92 | 58.2% | 0 / 0 | 350 | torch cuda bf16 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.69 / 1.29 |
| tree-128 | 3.90 | 3.49 | 5.88 | 127.35 | 0.0% | 0 / 0 | 177 | torch cuda bf16 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.75 / 1.29 |
| tree-128 / heuristic | 3.90 | 3.43 | 6.34 | 127.16 | 0.0% | 0 / 0 | 224 | torch cuda bf16 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.76 / 1.29 |

Observed job hours sum the first-start to last-delivery windows per supplying run. They exclude gaps between retries, provisioning, and teardown.

| Candidate | Heuristic | Complete / shared deals | vs raw (95% CI) | vs heuristic (95% CI) |
| --- | --- | ---: | --- | --- |
| raw | native-v4 | 1/1 | 50.0% [50.0%, 50.0%] | 50.0% [50.0%, 50.0%] |
| flat-20 | native-v4 | 1/1 | 50.0% [50.0%, 50.0%] | 25.0% [25.0%, 25.0%] |
| tree-128 | native-v4 | 1/1 | 25.0% [25.0%, 25.0%] | 75.0% [75.0%, 75.0%] |

| Comparison against the same opponent | Difference (95% CI, paired/scheduled) |
| --- | --- |
| flat-20 − raw | +0.0 pp [+0.0, +0.0] (1/1) preliminary |
| flat-20 / heuristic − raw / heuristic | -25.0 pp [-25.0, -25.0] (1/1) preliminary |
| tree-128 − raw | -25.0 pp [-25.0, -25.0] (1/1) preliminary |
| tree-128 − flat-20 | -25.0 pp [-25.0, -25.0] (1/1) preliminary |
| tree-128 / heuristic − raw / heuristic | +25.0 pp [+25.0, +25.0] (1/1) preliminary |
| tree-128 / heuristic − flat-20 / heuristic | +50.0 pp [+50.0, +50.0] (1/1) preliminary |

Deliveries: `w384l8-screen-colab-g4-probe-flat-20-flat_mirror-vs-heuristic-4c816e1caf34`, `w384l8-screen-colab-g4-probe-flat-20-flat_mirror-vs-raw-59c6ab723efc`, `w384l8-screen-colab-g4-probe-raw-raw-vs-heuristic-196228cb7b33`, `w384l8-screen-colab-g4-probe-raw-raw-vs-raw-a2a1c06c4b3f`, `w384l8-screen-colab-g4-probe-tree-128-mirror_tree-vs-heuristic-06c208bde9f4`, `w384l8-screen-colab-g4-probe-tree-128-mirror_tree-vs-raw-f61b346e60e4`
