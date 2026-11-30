# Native heuristic v4 on TLA trophy decks

Can a viewer-safe native heuristic beat sampled `w160l8` on held-out TLA trophy
deals? The target is a score above 50% over 160 four-leg deals (640 games) with
closed decklists, counting a draw as half a win. A score of 50% or less refutes
the prediction, and any invalid game leaves the acceptance check incomplete.
The performance targets on the M4 Max are a mean selector time below 50 µs,
a maximum below 1 ms, and 128 self-play games in under 5 seconds. All scoring
runs locally with a USD 0 rental cap.

## Setup

The selector was frozen at `aaf9c251b` before opening the held-out split. The
checkpoint is `tla_trophies_colab_500k_v2/w160l8@40902`,
`policies/00002000-raw.safetensors` with SHA-256
`26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`. It plays its
sampled float32 policy on MLX. Each deal crosses the two decks and both seats.
The heuristic considers the first 64 legal choices. The vector arena runs the
scalar heuristic adapter to retain both seats' decisions for replay and
behaviour counts. The 95% intervals resample whole four-game deals.

## Against w160l8

| Held-out deals | Games | Wins | Losses | Draws | Invalid | v4 score (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 128 | 48 | 80 | 0 | 0 | 37.5% (30.5–44.5%) |
| 160 | 640 | 211 | 429 | 0 | 0 | 33.0% (29.5–36.4%) |

The 160-deal run reproduced all 128 outcomes from the initial batch and passed
replay checks for 145,846 decisions. The full result missed the strength target
by 17.0 percentage points.

| Behaviour over 640 games | native-v4 | w160l8 |
| --- | ---: | ---: |
| Played a land on an eligible turn | 100.0% | 98.8% |
| Cast a spell on an eligible turn | 91.3% | 94.6% |
| Declared an offered attacker | 43.1% | 59.5% |
| Declared an offered blocker | 59.3% | 60.1% |
| Lost a committed attacker without a trade | 1.9% | 3.2% |

On 64 matched training deals, the audit fixes and priority tuning lifted the
score from 17.2% to 29.7%, a paired gain of 12.5 points (95% interval 6.6–18.8).
The tuned selector still attacked less often on held-out deals. On the
training replay sample, priority accounted for 80.1% of positive one-step
critic loss, with main priority accounting for 45.8%. The critic ranks
immediate alternatives, and the behaviour rates describe surfaced choices.
The measured playing strength applies to this checkpoint and TLA trophy pool.

## Against native-v3

With the decks and seeds of the first 32 held-out deals, `native-v4` won 105 of
128 games against `native-v3` (82.0%). All four legs of every deal completed with
closed decklists and the same 64-action cap for both selectors. The original v3
checkpoint baseline in the plan was 13 wins in 128 games (10.2%). Its per-game
receipts were unavailable for a paired analysis.

## Selector latency

On the M4 Max, 128 self-play games from the first 32 held-out deals finished in
0.79 s. The first priority call took 502 µs, and a repeat at the same position
took 3.1 µs. Across 34,159 warm calls through the Python binding, the mean was
4.50 µs, p99 was 44.29 µs, and the maximum was 144 µs (147 µs of thread CPU) on
an attack declaration with 44 permanents. This sample met all three speed
targets.

The repeat on 32 training deals finished in 1.34 s and had a 7.11 µs mean and
54.53 µs p99. Its 1.67 ms wall-time maximum used 294 µs of thread CPU. The
highest thread CPU sample was 571 µs on an attack declaration with 47
permanents. The first training run also had a 19.09 ms wall-time sample at
scry, without CPU timing. The 1 ms wall-time ceiling remains unverified across
runs.

## Evidence and reproduction

The scoring revision was `83cf2c76e`. The corpus SHA-256 was
`fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`. After
scoring, removal of the test-only v3 code changed the heuristic source digest.
The evaluation derives policy sampling seeds from that digest, so use the
scoring revision to reproduce the recorded sample.

```bash
uv run python -m experiments.native_heuristic_v4 --split held_out --deals 160 \
  --checkpoint .runs/mtg529/policy/00002000-raw.safetensors \
  --device mlx --timing-deals 0 --output-dir .runs/mtg529/reproduce-held-out-160
```

Local receipts are under `.runs/mtg529/held-out-160/` and
`.runs/mtg529/held-out-32/`. Each contains `summary.json`, the four-leg arena
records, and 16 retained losses. The 32-deal directory also holds the
head-to-head log `v4-v3.log` and the self-play receipt `self-play.json`.
