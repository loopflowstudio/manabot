# Scene program encoders and card frames on Blackwell

**Use the packed rotary Transformer with card frames off.** At equal training
time it played the frames-off GRU almost even on held-out TLA (49.61%,
95% CI 46.48–52.54) and had a higher score against the common heuristic in
both seeds. Turning frames on put both encoders below 50% in both of their
equal-time duels with frames off. The Transformer is a reasonable default at
comparable throughput, with no claim of a general playing-strength win.

The experiment crossed two choices in a w160l8 Scene policy with five
32-wide heads. The program encoder was either a packed GRU or a packed rotary
Transformer. The observation either included explicit card frames or left them
off. Each arm trained twice from scratch on 7,859 closed-decklist TLA trophy
pools, with 32 streams and CUDA BF16 on a shared Blackwell. All eight runs in
the corrected cohort reached update 300 (u300).

## Endpoint readout

The tables report pooled scores for the first policy with 95% whole-deal
intervals. Each deal crosses both seats and deck assignments. For equal time,
the fastest arm in each seed sets the budget (3,061.11 s and 2,776.34 s).
The latest saved checkpoint within that budget was u250 in six runs and u300
in two. Equal time measures what fits within the budget, including that
checkpoint spacing. Equal updates compare everyone at u300.

| TLA head-to-head | Equal time | Equal updates (u300) |
| --- | ---: | ---: |
| Transformer vs GRU, frames off | 49.61% [46.48, 52.54] | 51.76% [48.44, 54.88] |
| Transformer vs GRU, frames on | 52.93% [49.41, 56.45] | 48.05% [44.92, 51.17] |
| GRU frames on vs off | 46.68% [43.16, 50.00] | 51.76% [48.05, 55.86] |
| Transformer frames on vs off | 47.46% [44.53, 50.40] | 46.48% [42.97, 49.80] |

Against `native-v4`, the frames-off Transformer scored 21.48% at equal time
versus 17.97% for GRU, a paired gain of 3.52 percentage points (95% CI
−0.20 to +7.43). That advantage can coexist with a near-even direct duel.
At u200 neither encoder had a clear heuristic gain from adding frames
(GRU −0.20 pp [−3.91, +3.71], Transformer +0.98 pp [−2.54, +4.49]).
At u300 the interaction against the heuristic was −7.81 pp [−14.84, −1.56]
in seed 73701. There is no pooled estimate of that interaction.

TLA deal 40939 timed out for the frames-on GRU against the heuristic in the
other seed, even with the 300-second limit. The same deal supplies both TLA
endpoint panels. Its interrupted leg replayed but did not score. Across
all five panels, 4,862 of 4,864 entries scored, with zero failed Command
replays. The separate FDN arena was complete.

### Transfer to FDN

| FDN at u300 | Pooled score or paired delta (95% CI) |
| --- | ---: |
| Transformer vs GRU, frames off | 52.54% [49.02, 56.05] |
| Transformer vs GRU, frames on | 46.88% [43.75, 50.00] |
| Transformer minus GRU vs native-v4, frames off | +2.34 pp [−1.56, +6.05] |
| Transformer minus GRU vs native-v4, frames on | −5.27 pp [−9.18, −1.56] |

All eight policies could score FDN without zeroing any vocabulary keys. Each
arm also improved against its own u50 checkpoint on TLA, with pooled scores
of 62.50–72.66%. Those are progress checks against different early opponents,
so they do not rank the arms. The transfer result depends on the observation
layout, and the games do not isolate which decisions drove that interaction.

<a name="corrected-cohort"></a>

## What it took to train

| Layout | Transformer / GRU warm seconds per update | Transformer / GRU warm ms per learner row | Reserved VRAM, Transformer vs GRU |
| --- | ---: | ---: | ---: |
| Frames off | 1.045× | 1.056× | 1.24–1.61 vs 0.80–1.17 GiB |
| Frames on | 1.075× | 1.086× | 1.05–1.34 vs 0.89–1.04 GiB |

The original writer mishandled 31 granted-flashback offers and one exile-from-
hand payment. Pricing the chosen cast route and recognizing that exile payment
made those actions representable. All four arms passed the Blackwell BF16
gate across cache patterns, with a maximum critic gap of 0.00185013.
The corrected cohort logged 80,360 completed
games with no unreadable attempts, rejected optimizer steps, or nonfinite
counts. The largest selected-action log-ratio was 0.039094. The settled study
cost was USD 5.31, with no rental spend for CPU scoring. Warm timing came
from a shared GPU whose occupancy fell as workers finished.

## What to keep and when to revisit

Keep fresh Scene policies on the frames-off Transformer and retain GRU
checkpoint support. Keep card frames opt-in. The GRU's frames-on result
changed direction when we matched updates instead of time, but its equal-time
loss and the mixed heuristic results give little reason to turn frames on
broadly. The earlier [small-GRU frame study](tla-scene-object-stats.md) also
saw an early lift fade at the endpoint.

Revisit with more training seeds, tighter checkpoint spacing and stable
occupancy if the two encoders separate at equal time. Before promoting frames,
look for a repeatable gain on decisions where their added fields matter and
check that it survives a matched time budget and cross-set play.

The [declaration](../tla_scene_encoder_2x2.py) supplies the training curves.
The sealed complete-deal readout is available from the artifact store.

```sh
uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/tla-scene-encoder-2x2/readout-300s.json
```
