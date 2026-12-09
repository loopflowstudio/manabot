# Scaling Scene on TLA

**Build on the Transformer program encoder at w160l8.** It scored 52.25%
against packed GRU at update 300 (u300), with a 95% whole-deal interval of
50.00–54.49%. The clearer difference was memory. The Transformer reserved
2.10–2.23 GiB, while one GRU seed reached 13.48 GiB. The win-rate edge is
small, and varying occupancy on the shared Blackwell rules out a fair
equal-time comparison. The width and depth strength comparisons remain open.

We wanted to know which encoder to scale and whether wider or shallower
Scene trunks earned their cost. The main experiment trained two seeds per
encoder on 7,859 TLA trophy pools, using the same w160l8 trunk, 256 streams,
256 physical rows and CUDA BF16 with fused Adam. At that width the packed
GRU has 5.05M parameters and the sinusoidal Transformer has 5.31M. The
later [rotary Transformer study](tla_scene_encoder_2x2.md#endpoint-readout)
tested a faster implementation and chose it as the frames-off default.

## Encoder strength at u300

All four seed pairings completed 64 held-out deals apiece, crossing both
seats and deck assignments for 1,024 replay-verified games. The pooled
interval resamples whole deals after averaging across the seed pairings.
It describes these trained policies, not variation over future seeds.

| Transformer seed | GRU seed | Transformer score (95% CI) |
| --- | --- | ---: |
| 40901 | 40901 | 53.12% [48.83, 57.42] |
| 40901 | 40902 | 50.00% [45.70, 54.30] |
| 40902 | 40901 | 55.47% [51.17, 60.16] |
| 40902 | 40902 | 50.39% [46.48, 54.30] |
| Pooled | Pooled | 52.25% [50.00, 54.49] |

## Strength against the controls

The direct edge did not carry over to the common heuristic. All four runs
trailed `native-v4`, and both GRU point estimates were higher than both
Transformer estimates. Against the archived v11 recipe, the only complete
pairing was GRU 40901 against `screen-ep1@40901` at u300, scoring 42.58%
[37.89, 47.27]. Earlier checkpoints and archived opponents still account for
2,175 outstanding deal pairings, so this is not a full learning-curve or
recipe comparison.

| u300 writer | vs native-v4 (95% CI) | Active training s | Reserved VRAM (GiB) | Menus over 64 |
| --- | ---: | ---: | ---: | ---: |
| GRU 40901 | 41.02% [35.55, 46.48] | 18,281.15 | 4.13 | 1,250 |
| GRU 40902 | 41.80% [36.72, 46.48] | 20,977.55 | 13.48 | 8,639 |
| Transformer 40901 | 36.33% [30.86, 41.80] | 23,655.95 | 2.23 | 2 |
| Transformer 40902 | 40.23% [34.38, 46.09] | 23,387.63 | 2.10 | 376 |

The GRU saw more oversized action menus in these trajectories. Seed 40902
alone dropped 2,368,929 alternatives, though only 0.056% of its decisions
exceeded 64 choices. Those are whole-run counts and cannot explain the u166
memory spike. Attack and block saturation were not measured. All writers
finished without rejected steps, nonfinite gradients or unreadable games.
Etude recorded USD 3.59 per writer and USD 16.56 committed for the study.

## Four-writer pace probe

The older Transformer was slower in the matched throughput probes. On one
shared L4 at 256 physical rows, the first five updates averaged 68.25 s for
GRU and 97.01 s for Transformer. On the four-writer Blackwell probe, complete
warm intervals averaged 62.15 and 82.81 wall seconds per update, respectively.
Those are short-probe rates. The longer u300 cohort peaked at seven writers
and its active times are descriptive.

## Printing-independent CUDA gate

Fixed-input tracing found the first drift in the runtime program pool.
CUDA atomic additions changed summation order across repeated forwards.
Pooling each span in token order made the pools agree exactly on equal token
states and brought the same-preparation critic gap to at most 2.38e-7 after
Adam. Keep token-order pooling.

Encoding each printing in its own layout narrowed the critic gap further
across cache-hit patterns (at most 4.77e-7 after Adam in the four-writer
gate), but was expensive. On 45 matched printings GRU took 37.213 vs 1.406 ms
and Transformer took 70.807 vs 4.431 ms, per-printing versus grouped.
That buys a useful diagnostic, not a fast printing path.

## What wider runs still need to prove

The w160l4 and w256l8 GRU probes completed eight L4 updates at 87.58 and
103.34 active seconds per update. The w384l4 GRU stopped in setup with
a warm-cache critic gap of 0.002025843 against a 0.002 tolerance. The
w384l8 Transformer passed parity and peaked at 2.080 GiB across six solo
L4 updates, but collection stalled on the next update. The retained prefix
included a native action that took 47.44 s on replay. A sampled stack pointed
to recursive mana-payment planning, so the stall is not evidence of a slow
Transformer kernel. No wide policy reached a scored endpoint.

Keep w160l8 as the measured starting point. Revisit wider and shallower
variants after the CUDA parity and native collection bottlenecks are resolved.
Use fixed GPU occupancy and price the paired runs before training them. Close
the archive comparisons before making any claim against the standing v11
recipe, and measure whether the large-menu pattern repeats on new seeds.

The [declaration](../tla_scene_scale.py) retains the comparison grid. Run the
read-only scorer from the historical checkout at `e7b6dc71b` with its matching
native build.

```sh
doppler run -p manabot -c prd -- uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  python -c 'from experiments.tla_scene_scale import main; main()' \
  --source r2://manabot/jobs
```
