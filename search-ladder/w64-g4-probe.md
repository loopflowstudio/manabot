## search_ladder/evals-fbb46d19b6af

| Comparison | Target (s) | Budget | Mean / Median / p95 (s) | Target met | Deals | Score (95% CI) | Candidate − opponent (95% CI, paired/scheduled) | Incumbent mean / p95 (s) | Time ratio |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- | ---: |
| raw vs raw (raw) | — | — | 0.0319 / 0.0074 / 0.0109 | — | 1/1 preliminary | 50.0% [50.0%, 50.0%] | +0.0 pp [+0.0, +0.0] (1/1) | — | — |
| raw vs native-v4 (raw / heuristic) | — | — | 0.0076 / 0.0056 / 0.0110 | — | 1/1 preliminary | 50.0% [50.0%, 50.0%] | +0.0 pp [+0.0, +0.0] (1/1) | — | — |
| flat_mirror vs raw (flat-32) | — | 32 | 0.1420 / 0.0076 / 0.1647 | — | 1/1 preliminary | 75.0% [75.0%, 75.0%] | +50.0 pp [+50.0, +50.0] (1/1) | — | — |
| flat_mirror vs native-v4 (flat-32 / heuristic) | — | 32 | 0.0649 / 0.0095 / 0.1548 | — | 1/1 preliminary | 75.0% [75.0%, 75.0%] | +50.0 pp [+50.0, +50.0] (1/1) | — | — |
| mirror_tree vs raw (tree-128) | — | 128 | 0.0892 / 0.0890 / 0.1250 | — | 1/1 preliminary | 50.0% [50.0%, 50.0%] | +0.0 pp [+0.0, +0.0] (1/1) | — | — |
| mirror_tree vs native-v4 (tree-128 / heuristic) | — | 128 | 0.0728 / 0.0730 / 0.0957 | — | 1/1 preliminary | 75.0% [75.0%, 75.0%] | +50.0 pp [+50.0, +50.0] (1/1) | — | — |

| Work per candidate decision | Depth | Leaf ply | Root branches | Commands | Skip rate | Truncated root / sim (count) | Verified legs / observed job h | Actual inference | Peak RSS / CUDA reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| raw | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 0 / 0 | 131 | torch cuda float32 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 1.75 / 0.37 |
| raw / heuristic | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 0 / 0 | 2453 | torch cuda float32 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 1.78 / 0.37 |
| flat-32 | 4.11 | 4.06 | 11.15 | 132.38 | 65.8% | 0 / 0 | 137 | torch cuda float32 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 1.93 / 0.38 |
| flat-32 / heuristic | 4.79 | 4.72 | 13.02 | 153.09 | 59.9% | 0 / 0 | 441 | torch cuda float32 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 1.97 / 0.38 |
| tree-128 | 4.15 | 3.71 | 6.23 | 127.47 | 0.0% | 0 / 0 | 214 | torch cuda float32 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.03 / 0.38 |
| tree-128 / heuristic | 3.93 | 3.50 | 6.74 | 127.65 | 0.0% | 0 / 0 | 444 | torch cuda float32 live_tokens/padded/bucketed compiled, colab-g4-s8 / 1 native thread(s) | 2.03 / 0.38 |

Observed job hours sum the first-start to last-delivery windows per supplying run. They exclude gaps between retries, provisioning, and teardown.

| Candidate | Heuristic | Complete / shared deals | vs raw (95% CI) | vs heuristic (95% CI) |
| --- | --- | ---: | --- | --- |
| raw | native-v4 | 1/1 | 50.0% [50.0%, 50.0%] | 50.0% [50.0%, 50.0%] |
| flat-32 | native-v4 | 1/1 | 75.0% [75.0%, 75.0%] | 75.0% [75.0%, 75.0%] |
| tree-128 | native-v4 | 1/1 | 50.0% [50.0%, 50.0%] | 75.0% [75.0%, 75.0%] |

| Comparison against the same opponent | Difference (95% CI, paired/scheduled) |
| --- | --- |
| flat-32 − raw | +25.0 pp [+25.0, +25.0] (1/1) preliminary |
| flat-32 / heuristic − raw / heuristic | +25.0 pp [+25.0, +25.0] (1/1) preliminary |
| tree-128 − raw | +0.0 pp [+0.0, +0.0] (1/1) preliminary |
| tree-128 − flat-32 | -25.0 pp [-25.0, -25.0] (1/1) preliminary |
| tree-128 / heuristic − raw / heuristic | +25.0 pp [+25.0, +25.0] (1/1) preliminary |
| tree-128 / heuristic − flat-32 / heuristic | +0.0 pp [+0.0, +0.0] (1/1) preliminary |

Deliveries: `w64-screen-colab-g4-probe-flat-32-flat_mirror-vs-heuristic-04b93d873aec`, `w64-screen-colab-g4-probe-flat-32-flat_mirror-vs-raw-fa3e282870d5`, `w64-screen-colab-g4-probe-raw-raw-vs-heuristic-06ac9eca8911`, `w64-screen-colab-g4-probe-raw-raw-vs-raw-4d3a6a022ef5`, `w64-screen-colab-g4-probe-tree-128-mirror_tree-vs-heuristic-516e7ce61fca`, `w64-screen-colab-g4-probe-tree-128-mirror_tree-vs-raw-b96be3958dbd`
