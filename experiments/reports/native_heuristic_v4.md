# Native heuristic v4 on TLA trophy decks

Can a viewer-safe native heuristic beat sampled `w160l8` on held-out TLA trophy
deals? The target is a score above 50% over 160 four-leg deals (640 games) with
closed decklists, counting a draw as half a win. A score of 50% or less refutes
the prediction, and any invalid game leaves the acceptance check incomplete.
The performance targets on the M4 Max are a mean selector time below 50 µs,
a maximum below 1 ms, and 128 self-play games in under 5 seconds. All scoring
runs locally with a USD 0 rental cap.

## Setup

The initial selector was frozen at `aaf9c251b` before opening the held-out
split. Code review and directed tests led to the prompt and payment fixes at
`3194a6635` and the per-clause targeting and source identity fixes at
`adabd641c`. The checkpoint is `tla_trophies_colab_500k_v2/w160l8@40902`,
`policies/00002000-raw.safetensors` with SHA-256
`26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`. It plays its
sampled float32 policy on MLX. Each deal crosses the two decks and both seats.
The heuristic considers the first 64 legal choices. The vector arena runs the
scalar heuristic adapter to retain both seats' decisions for replay and
behaviour counts. The 95% intervals resample whole four-game deals.

## Against w160l8

| Held-out deals | Games | Wins | Losses | Draws | Invalid | v4 score (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 128 | 48 | 80 | 0 | 0 | 37.5% (28.9–46.1%) |
| 160 | 640 | 217 | 423 | 0 | 0 | 33.9% (30.5–37.3%) |

The 160-deal run reproduced all 128 outcomes from the initial batch and passed
replay checks for 143,994 decisions. The full result missed the strength target
by 16.1 percentage points.

| Behaviour over 640 games | native-v4 | w160l8 |
| --- | ---: | ---: |
| Played a land on an eligible turn | 100.0% | 98.7% |
| Cast a spell on an eligible turn | 91.3% | 94.8% |
| Declared an offered attacker | 44.1% | 59.4% |
| Declared an offered blocker | 60.4% | 60.0% |
| Lost a committed attacker without a trade | 2.1% | 3.3% |

Before review, the screen was 48W–80L and the full run was 211W–429L (33.0%).
The prompt and payment revision went 47W–81L in the screen and 210W–430L
(32.8%) in the full run. The per-clause revision changed 25 of the 128 game
outcomes from that screen. Its source digest changed the checkpoint sampling
seed for every game in the screen, so the change in score includes sampling
variation.

Replaying the original screen's commands compared the prompt and payment
revision with its predecessor at identical positions. They differed on 27
of 514 target choices and two of 148 Waterbend choices. They agreed on all
42 resolution payments and 14 ChooseObject decisions. Mana-upfront tap
prompts were absent in this sample.

On 64 matched training deals, the audit fixes and priority tuning lifted the
score from 17.2% to 29.7%, a paired gain of 12.5 points (95% interval 6.6–18.8).
The tuned selector still attacked less often on held-out deals. On the
training replay sample, priority accounted for 80.1% of positive one-step
critic loss, with main priority accounting for 45.8%. The critic ranks
immediate alternatives, and the behaviour rates describe surfaced choices.
The measured playing strength applies to this checkpoint and TLA trophy pool.

## Against native-v3

The pre-review `native-v4` selector at `83cf2c76e` won 105 of 128 games against
`native-v3` (82.0%) on the first 32 held-out deals. Every leg finished with
closed decklists and a 64-action cap for both selectors. The original v3
checkpoint baseline in the plan was 13 wins in 128 games (10.2%). Its per-game
receipts were unavailable for a paired analysis.

## Selector latency

The per-clause selector finished 128 self-play games on the first 32 held-out
deals in 0.74 s on the M4 Max. Across 34,792 calls through the Python binding,
the mean was 4.37 µs, p99 was 41.77 µs, and the maximum was 515 µs. All three
speed targets held in this sample. The prompt and payment revision completed
the same 128 setups in 0.77 s with a 4.61 µs mean and a 496 µs maximum.

Before the review fixes, the same 128 self-play setups finished in 0.79 s.
The first priority call took 502 µs, and a repeat at the same position took
3.1 µs. Across 34,159 warm calls through the Python binding, the mean was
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

The per-clause scoring revision is `adabd641c`. The corpus SHA-256 is
`fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`.
Use `3194a6635` to reproduce the prompt and payment scores and `83cf2c76e`
for the pre-review scores and v3 comparison.

The refactor reproduced all 77,634 heuristic choices in the 640 retained
per-clause games. Its source digest gave the checkpoint new sampling seeds.
The release screen scored 39 wins in 128 games and reproduced each outcome
after syncing with `main` at `5ab123f4c`. All 128 games passed replay. On the
synced revision, 128 self-play games finished in 0.71 s with a 4.22 µs mean
and 488 µs maximum selection time across 34,792 calls.

Build the native extension from the scoring revision, then fetch the corpus
and the checkpoint before running the benchmark.

```bash
doppler run -p manabot -c prd -- \
  uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- \
  uv run --extra reports etude fetch 'tla_trophies_colab_500k_v2/w160l8@40902' \
  policies/00002000-raw.safetensors .runs/mtg529/policy

uv run --extra evaluation --extra mlx python -m experiments.native_heuristic_v4 \
  --split held_out --deals 160 \
  --checkpoint .runs/mtg529/policy/00002000-raw.safetensors \
  --device mlx --timing-deals 0 --output-dir .runs/mtg529/reproduce-held-out-160

uv run --extra evaluation --extra mlx python -m experiments.native_heuristic_v4 \
  --split held_out --deals 32 \
  --checkpoint .runs/mtg529/policy/00002000-raw.safetensors \
  --device mlx --timing-deals 32 --output-dir .runs/mtg529/reproduce-held-out-32
```

The per-clause receipts are in `.runs/mtg529/held-out-160-pass6/` and
`.runs/mtg529/held-out-32-pass6/`. Each contains `summary.json`, the four-leg
arena records, and 16 retained losses. The 32-deal summary includes timing.
The corresponding prompt and payment runs use the `-pass5` suffix. The
original `.runs/mtg529/held-out-32/` also holds `v4-v3.log` and
`self-play.json`.
