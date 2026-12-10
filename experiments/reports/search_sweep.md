# Interactive mirror search fit on a laptop, and compact CUDA made deep search practical

The width-64 policy could run Academy's **16-world Quick** and
**128-world Thorough** locally. On an L4, packing only the live parts of the
observation made a much larger search **5.1–6.1× faster** at width 64 with an
identical Command trace. The same layout also helped the width-384 champion,
though its traces did change. Looser beta looked promising in games against
raw policy, but this sweep alone didn't settle the preset.

## What fit the laptop

On the M4 Max, an authored UR Lessons vs GW Allies set supplied 12
positions across turns 3, 6, and 9. The frozen width-64 policy ran in MLX
float32 with eight native threads. Both presets used depth 12, a 1% prior
floor, `alpha = 0.02`, and the then-current `beta = 1`. The world budget is
per retained offer, so four offers give 64 Quick or 512 Thorough rollouts.

| Academy Play stage | Repeated samples | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Confidence skip | 24 | 2.9 ms | 3.7 ms | 3.7 ms |
| Quick, 16 worlds | 12 | 0.098 s | 0.260 s | 0.264 s |
| Thorough, 128 worlds including probe | 12 | 0.506 s | 1.777 s | 1.792 s |

Eight positions kept only one offer and skipped rollouts. The p95 comes
from repeats of just four searched positions. Peak process RSS was
1.18 GiB. These timings establish neither wider-model nor other-laptop
latency.

## The largest CUDA cost was empty input

At roughly 1,000 rollouts and depth 40, the first L4 benchmark averaged
16.79 s per decision and the heavily loaded laptop averaged 22.13 s.
The Ataraxos reference was 1.26 s on an H100 in Stratego. That's a nominal
budget comparison across games and hardware, with physical deals here
instead of a learned belief sampler.

On a captured turn-three batch, dense CUDA attention ran over 482 object
slots with only 14 live, and each ply prepared and copied about 493 MB.
Bucketed shapes plus live tokens brought that captured forward from
333.1 to 18.5 ms. Across full width-64 decisions, forward time fell from
13.8–14.0 s to 0.96–1.06 s. Readback wasn't the bottleneck.

| L4 checkpoint and layout comparison | Padded median range | Compact median range | Paired speedup |
| --- | ---: | ---: | ---: |
| Width 64, float32, 1,000-row frontier | 20.87–24.93 s | **3.77–4.18 s** | **5.1–6.1×** |
| Width 384, bf16, both capped at 256 rows/forward | 98.90–100.94 s | **9.15–9.71 s** | **10.3–10.8×** |

The width-64 comparison matched all **120,080** simulated Commands.
The champion couldn't fit padded inference at the full frontier on
the L4. At the shared cap, 476 of 120,080 Command indices differed,
but all three sampled root offers agreed. That's useful parity evidence,
not proof of equivalent play. Separately, full-frontier compact
champion runs took **6.99–8.48 s** across the three position medians.

After compaction the width-64 profile was spread across forward
(0.99 s), sampling (0.96 s), host preparation (0.85 s), and native
stepping plus encoding (0.85 s). The wider champion still spent most of
its time in forward. The next bottleneck depends on which model is running.

## More worlds bought precision more clearly than different moves

A common 512-world, depth-40 recording supported 2,240 offline budget
combinations. At depth 12, a 1% floor, and `beta = 1`, increasing from 16
to 128 worlds lowered paired standard error from **0.0588 to 0.0250**,
without changing any of the 12 top offers relative to the deep reference.
A 3% floor removed more prior mass without skipping more positions.
Deeper wasn't automatically closer either. At 128 worlds, depth 20
had slightly higher paired error (0.0260) and larger total variation
from the deep reference (0.0071 vs 0.0044).

At `beta = 0.02`, the top offer agreed with the deep reference on
**11/12** positions at 16 worlds and **12/12** at 128. The old
`beta = 0.01` agreed on **10/12** at both budgets. This is a small,
concentrated policy sample. A stable top move can still hide a
meaningfully different distribution over moves.

## What happened in games

Each beta arm played the same raw width-64 policy on 12 held-out
open-deck TLA deals, crossing decks and seats. Both used 16 worlds,
depth 12, a 1% floor and `alpha = 0.02`. All 96 games replayed.

| Search vs raw | Wins–losses | Score [95% deal CI] |
| --- | ---: | ---: |
| `beta = 0.02` | 34–14 | **70.8%** [60.4, 81.3] |
| `beta = 1` | 30–18 | **62.5%** [47.9, 77.1] |

The paired gap was **+8.3 points** [−6.3, +25.0]. That was enough to
justify direct equal-time duels and a heuristic check, not to change beta
on this panel alone. The [later beta study](search_beta_and_heuristic.md)
ran those comparisons. These games didn't measure playing strength
at the depth-40 budget.

## What to keep and what to retest

Keep the interactive world counts. For offline L4 search, use compact
CUDA with the measured 1,000-rollout, depth-40, no-floor setup
(`alpha = 0.002`, `beta = 0.02`). Don't treat that as a serving preset.
Revisit it with wider-model latency on the target hardware and live
high-budget games that test whether the extra depth pays for itself.
Check rollout and game behavior as well as root parity when changing
the CUDA layout, especially at bf16.

## Evidence

The [declaration](../search_sweep.py) and [artifact manifest](../data.manifest.json)
retain the position recordings, Etude profiles, and paired runs. Etude
recorded about USD 0.91 committed for the high-budget GPU studies and
about USD 0.32 total for the paired strength runs.
