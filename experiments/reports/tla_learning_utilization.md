# Learning utilization per collected transition on TLA trophy `w160l8`

Exploratory. Screen three single-factor increases to optimizer transition
utilization (`advantage_quantile=0.50`, `advantage_quantile=0.0` / no filtering,
and `epochs=2` under damped-KL) against the incumbent `tla_trophies_colab`
`w160l8` recipe across two paired training seeds to see whether higher
utilization improves held-out TLA trophy playing strength per collected
transition, per active wall-clock hour, and per USD without destabilizing
training.

**Status, 2026-11-28: final.** All 8 training runs (`4 arms × 2 seeds`) reached
update `400` from committed revision `c7209b4711a0ea0b7b8baa81e22c81250ab6e3af`.
All 47 held-out evaluation tournaments completed (`8,249` unique succeeded
matches, `32,995` valid games, `1` deterministic stack-capacity match failure).
All Colab rentals for this experiment ended and were deleted.

## Answer

**Higher update depth (`epochs=2`) clearly improves playing strength per
collected transition, while dropping advantage filtering (`keep-all`) clearly
hurts both sample and wall-clock efficiency. At equal active wall-clock time on
`w160l8`, none of the three single-factor changes clearly beats `control` yet.**

- **`epochs-2` (`epochs=2`, 2× optimizer steps on the top-25% rows):** Clear
  winner per collected transition (~18M transitions at `u400`). It reaches
  **`80.08% ± 2.49%`** vs the first-64 heuristic at `u400` (`+4.14 pp` over
  `control`'s `75.94% ± 2.58%`, both seeds cleanly ahead) and beats `control`
  head-to-head at every milestone, finishing **`55.43% ± 1.76%`** across 160
  deals (`2,560` games; all four seed pairs `> 52%`). Training stays numerically
  clean (`0` rejected steps, `collection_kl = 0.018–0.026`, highest critic
  explained variance `0.940–0.942`, lower combat saturation and fewer chump
  attacks than `control`). However, because learning is ~46% of `w160l8` update
  time on float32 L4, doubling learning time (`42.5s → 88.1s/update`) adds
  **`+52.3%`** total active wall time (`10.23h → 15.59h`), leaving `epochs-2`
  roughly level with `control` at equal active training time (`50.78%` at
  `5.1h` and `7.6h`; `48.44% ± 3.15%` pooled at `~10.2h`, where `epochs-2` is
  at `u250`/`u300`).
- **`keep-50` (`advantage_quantile=0.50`, 2× retained rows / larger effective
  batch):** Nearly free in wall-clock time (**`+3.2%`**, `10.23h → 10.56h`,
  because doubling rows per step from ~64 to ~128 barely increases L4 kernel
  time: `42.5s → 45.9s/update`). It shows a modest head-to-head edge at equal
  updates (`53.71% ± 3.43%` at `u300`, **`51.41% ± 1.57%`** at `u400` across
  `2,560` games, all four seed pairs `> 50.7%`), matches `control` vs the
  heuristic (`75.16% ± 2.52%`) and at equal active time (`55.08% ± 4.90%` at
  `7.6h`, `49.90% ± 2.55%` at `~10.2h`), and virtually eliminates combat-probe
  attack saturation (`0.04–0.12%` vs `6.4–15.1%` in `control`).
- **`keep-all` (`advantage_quantile=0.0, min_advantage=0.0`, 100% rows):**
  Clear negative result over `u0..u400`. Mixing the bottom 75% low-advantage
  rows into the same ~173 Adam steps cuts pre-clip gradient norms in half
  (`1.08 → 0.44`) and halves `collection_kl` (`0.013 → 0.006`), slowing early
  learning sharply (`42.2%`, `40.6%`, `44.5%` vs `control` at `u100–u300`,
  reaching `49.77% ± 1.70%` at `u400`). Combined with `+19.9%` active wall time
  (`12.27h`), it loses decisively at equal active training time at every
  milestone (**`41.72% ± 3.41%`** at `~10.2h`).

**Recommendation:** Keep the incumbent `control` (`advantage_quantile=0.75,
epochs=1`) as the recommended default for `w160l8` float32 L4 runs for now, and
keep `DampedPolicyLearning.epochs` as an opt-in switch. Because `epochs=2`
delivers `+5.4 pp` head-to-head per collected transition cleanly and only broke
even on wall time due to `w160l8`'s 54/46 collection/learning split, test
`epochs=2` (and `epochs=2` + `advantage_quantile=0.50`) on larger models or
bf16/compiled learning where collection dominates wall time, or extend `epochs-2`
vs `control` if sample-limited asymptotics at `u2000` are the goal.

| Arm | Active h to `u400` (mean, 2 seeds) | vs heuristic `u400` (160d, 1,280g) | vs `control` equal updates `u400` (160d, 2,560g) | vs `control` equal time `~10.2h` (pooled) | Self `u400` vs `u200` (32d) | Attack sat. `u351–400` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `control` | `10.23 h` (`1.00×`) | `75.94% ± 2.58` | — | — | `55.08% ± 5.48` | `6.4% / 15.1%` |
| `keep-50` | `10.56 h` (`1.03×`) | `75.16% ± 2.52` | **`51.41% ± 1.57`** | `49.90% ± 2.55` *(250d)* | `55.86% ± 4.67` | **`0.1% / 0.0%`** |
| `keep-all` | `12.27 h` (`1.20×`) | `73.52% ± 2.83` | `49.77% ± 1.70` | `41.72% ± 3.41` *(160d)* | `67.58% ± 4.52` | `0.0% / 0.1%` |
| `epochs-2` | `15.59 h` (`1.52×`) | **`80.08% ± 2.49`** | **`55.43% ± 1.76`** | `48.44% ± 3.15` *(160d)* | **`59.38% ± 4.26`** | `2.7% / 1.8%` |

Intervals are 95% deal-clustered (`± 1.96 × SE` over paired deals). Every deal
plays 4 games (both seats × both decks, closed decklists).

## Held-out playing strength

### Against the first-64 heuristic

Base 32-deal curve (`128g/seed = 256g/arm` per point) plus full 160-deal
endpoint at `u400` (`640g/seed = 1,280g/arm`):

| Update | `control` | `keep-50` | `keep-all` | `epochs-2` |
| --- | ---: | ---: | ---: | ---: |
| `u0` (32d) | `7.03% ± 5.03` | `7.03% ± 5.03` | `7.03% ± 5.03` | `7.03% ± 5.03` |
| `u50` (32d) | `50.39% ± 4.60` | `49.22% ± 6.02` | `42.58% ± 4.90` | **`62.11% ± 5.97`** |
| `u100` (32d) | `62.11% ± 4.73` | `60.55% ± 6.79` | `49.61% ± 6.46` | **`64.45% ± 5.51`** |
| `u150` (32d) | `67.58% ± 5.14` | `64.84% ± 5.76` | `60.16% ± 7.08` | **`69.53% ± 5.49`** |
| `u200` (32d) | `70.70% ± 6.09` | `69.53% ± 6.22` | `62.89% ± 5.66` | **`73.83% ± 6.16`** |
| `u250` (32d) | `73.44% ± 5.80` | **`76.56% ± 5.58`** | `67.58% ± 6.01` | `75.78% ± 6.41` |
| `u300` (32d) | `73.44% ± 5.58` | `73.44% ± 6.20` | `68.75% ± 7.13` | **`75.78% ± 6.22`** |
| `u350` (32d) | `75.39% ± 6.55` | `76.95% ± 6.23` | `70.31% ± 5.80` | **`80.08% ± 5.70`** |
| `u400` (32d) | `78.12% ± 5.82` | `75.78% ± 5.15` | `75.78% ± 6.41` | **`80.86% ± 5.16`** |
| **`u400` (160d)** | `75.94% ± 2.58` | `75.16% ± 2.52` | `73.52% ± 2.83` | **`80.08% ± 2.49`** |
| *`u400` per seed (160d)* | `75.78% / 76.09%` | `76.72% / 73.59%` | `73.59% / 73.44%` | `79.53% / 80.62%` |

### Head-to-head against `control` at equal updates

All four `(treated seed, control seed)` pairs per deal (`512g/arm` at
`u100–u300`, `2,560g/arm` at `u400`):

| Update | `keep-50` vs `control` | `keep-all` vs `control` | `epochs-2` vs `control` |
| --- | ---: | ---: | ---: |
| `u100` (32d, 512g) | `49.02% ± 4.01` | `42.19% ± 4.00` | **`56.25% ± 3.77`** |
| `u200` (32d, 512g) | `50.39% ± 3.69` | `40.62% ± 4.57` | **`53.32% ± 4.37`** |
| `u300` (32d, 512g) | `53.71% ± 3.43` | `44.53% ± 4.43` | `53.12% ± 4.22` |
| **`u400` (160d, 2,560g)** | **`51.41% ± 1.57`** | `49.77% ± 1.70` | **`55.43% ± 1.76`** |
| *`u400` seed pairs (`1v1 / 1v2 / 2v1 / 2v2`)* | `51.25 / 52.50 / 50.78 / 51.09%` | `50.47 / 50.31 / 50.31 / 47.97%` | `56.56 / 52.19 / 57.81 / 55.16%` |

### Head-to-head against `control` at equal active training time

Each treated seed's nearest checkpoint in `training_seconds` matched against
same-seed `control` at `u100, u200, u300, u400`:

| Control milestone (`s40901 / s40902` active h) | `keep-50` vs `control` | `keep-all` vs `control` | `epochs-2` vs `control` |
| --- | --- | --- | --- |
| `ctrl u100` (`2.63h / 2.68h`) | `46.09% ± 4.66` (`64d`) — `u100(2.57h): 51.6%`, `u100(2.94h): 40.6%` | `42.19% ± 5.22` (`64d`) — `u100(3.09h): 46.1%`, `u100(3.36h): 38.3%` | `43.75% ± 5.82` (`32d`) — `u50(1.76h): 39.7%`, `u50(2.02h): 48.3%` |
| `ctrl u200` (`5.13h / 5.12h`) | `51.17% ± 5.17` (`64d`) — `u200(5.11h): 51.6%`, `u200(5.23h): 50.8%` | `38.28% ± 6.95` (`32d`) — `u150(4.53h): 40.5%`, `u150(4.82h): 34.1%` | `50.78% ± 6.02` (`32d`) — `u150(5.31h): 48.5%`, `u150(5.99h): 53.3%` |
| `ctrl u300` (`7.67h / 7.50h`) | `55.08% ± 4.90` (`64d`) — `u300(7.71h): 55.5%`, `u300(7.93h): 54.7%` | `42.50% ± 3.44` (`160d`) — `u250(7.59h): 41.7%`, `u250(7.91h): 43.6%` | `50.78% ± 3.02` (`160d`) — `u200(7.12h): 48.2%`, `u200(7.87h): 53.7%` |
| **`ctrl u400` (`10.50h / 9.97h`)** | `49.90% ± 2.55` (`250d`) — `u400(10.43h): 51.3% (160d)`, `u350(9.25h): 47.5% (90d)` | `41.72% ± 3.41` (`160d`) — `u350(10.54h): 42.8% (90d)`, `u300(9.36h): 40.4% (70d)` | `48.44% ± 3.15` (`160d`) — `u300(11.20h): 51.8% (85d)`, `u250(9.82h): 44.7% (75d)` |

*(Note: on `epochs-2`, `s40901@u300` had `0.70h` more active time than
`ctrl@u400` and scored `51.8%`, while `s40902@u250` had `0.15h` less and scored
`44.7%`, reflecting the `50`-update checkpoint granularity; interpolating between
`u250` and `u300` places `epochs-2` right near `~49–50%` at exact equal time.)*

### Against itself at half updates (32 deals / seed)

| Milestone | `control` | `keep-50` | `keep-all` | `epochs-2` |
| --- | ---: | ---: | ---: | ---: |
| `u100` vs `u50` | `60.94% ± 4.89` | `61.72% ± 5.81` | `59.38% ± 4.54` *(63/64m)* | `55.86% ± 6.12` |
| `u200` vs `u100` | `58.20% ± 5.11` | `56.25% ± 3.65` | `59.77% ± 4.22` | `54.69% ± 5.25` |
| `u300` vs `u150` | `56.64% ± 4.26` | `58.20% ± 4.99` | `57.81% ± 4.50` | `57.42% ± 3.94` |
| `u400` vs `u200` | `55.08% ± 5.48` | `55.86% ± 4.67` | `67.58% ± 4.52` | `59.38% ± 4.26` |

## Training throughput, numerical health, and behaviour

### Per-update timing & optimization diagnostics (mean over `u1..u400`, `40901 / 40902`)

| Metric | `control` | `keep-50` | `keep-all` | `epochs-2` |
| --- | ---: | ---: | ---: | ---: |
| Active time to `u400` | `10.50h / 9.97h` | `10.43h / 10.69h` | `12.10h / 12.45h` | `15.31h / 15.86h` |
| Transitions collected (`M`) | `18.10 / 17.37` | `17.25 / 17.60` | `17.40 / 18.00` | `17.81 / 18.50` |
| `time/collection` (s/upd) | `51.2 / 47.9` | `48.5 / 49.8` | `50.1 / 51.4` | `50.9 / 53.5` |
| `time/learning` (s/upd) | `43.2 / 41.8` | `45.3 / 46.4` | `58.8 / 60.7` | `86.9 / 89.3` |
| Retained rows / update | `11,314 / 10,858` | `21,566 / 21,997` | `43,491 / 44,999` | `11,129 / 11,564` |
| Optimizer exposures / update | `11,314 / 10,858` | `21,566 / 21,997` | `43,491 / 44,999` | `22,258 / 23,127` |
| Optimizer steps / update | `177.2 / 170.1` | `169.0 / 172.3` | `170.4 / 176.3` | `348.7 / 362.3` |
| `collection_kl` (`u351–400`) | `0.0150 / 0.0154` | `0.0120 / 0.0106` | `0.0066 / 0.0073` | `0.0258 / 0.0175` |
| `reference_kl` (`u351–400`) | `0.679 / 0.694` | `0.666 / 0.673` | `0.413 / 0.365` | `0.623 / 0.651` |
| `clip_fraction` (`u351–400`) | `0.087 / 0.084` | `0.087 / 0.068` | `0.057 / 0.052` | `0.136 / 0.129` |
| `gradient_norm_before` (mean) | `1.18 / 0.99` | `0.79 / 0.67` | `0.43 / 0.45` | `1.33 / 0.87` |
| `explained_variance` (`u351–400`) | `0.932 / 0.940` | `0.932 / 0.939` | `0.929 / 0.939` | `0.940 / 0.942` |
| `entropy` (`u351–400`) | `0.353 / 0.376` | `0.386 / 0.389` | `0.628 / 0.681` | `0.429 / 0.452` |
| `combat/attack/gap` (`u351–400`) | `3.89 / 4.22` | `2.89 / 2.38` | `1.33 / 1.05` | `2.06 / 1.84` |
| `combat/block/gap` (`u351–400`) | `-0.84 / 0.86` | `0.33 / 0.53` | `0.65 / 0.71` | `0.40 / 0.67` |
| `combat/attack/saturated` (`u351–400`) | `6.4% / 15.1%` | `0.12% / 0.04%` | `0.00% / 0.08%` | `2.70% / 1.84%` |
| `combat/block/saturated` (`u351–400`) | `11.1% / 7.8%` | `3.12% / 3.05%` | `4.30% / 2.58%` | `1.91% / 3.67%` |
| Rejected steps / non-finite | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |

### Held-out play-rate behaviour at `u400` (160 deals × 2 seeds = 1,280 games / arm)

| Arm | Attackers decl. | Blockers decl. | Lands played | Casts made | Mana use (E / M / L) | Chump (atk / blk) | Off-turn casts | Turns / game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `control` | `83.5%` | `73.6%` | `99.6%` | `97.1%` | `55.6 / 83.1 / 73.8%` | `5.5 / 19.0%` | `2.6%` | `17.7` |
| `keep-50` | `81.4%` | `61.8%` | `97.6%` | `95.6%` | `55.0 / 82.2 / 72.8%` | `5.5 / 19.0%` | `2.8%` | `17.8` |
| `keep-all` | `70.6%` | `61.7%` | `96.0%` | `93.8%` | `56.3 / 81.5 / 74.0%` | `6.6 / 15.0%` | `2.2%` | `18.6` |
| `epochs-2` | `77.6%` | `70.3%` | `98.0%` | `94.8%` | `57.0 / 81.7 / 75.0%` | `3.7 / 20.6%` | `3.0%` | `18.1` |

## Verified baseline accounting

Inspection of `experiments/tla_trophies_colab.py`, `experiments/tla_trophies.py`,
`manabot/training/loops/self_play.py`, and `manabot/training/updates/targets.py`
confirmed two codebase facts before designing arms:

1. **Both seats are already trained in `control`.** `SelfPlay.learning_seats`
   defaults to `"both"`, and `tla_trophies.py` does not override it. In
   `tla_trophies_colab_500k_v2`, `w160l8@40902` collected 95.49M learner
   transitions across 2,000 updates (~47.7k transitions/update from ~257
   complete games/update ≈ 186 decisions/game across both seats). No separate
   both-seats arm is needed.
2. **The 25% utilization comes from `advantage_quantile=0.75` +
   `filter_scope="actor_critic"` + single-epoch updates.**
   `DampedPolicyLearning` retains the top `1 - advantage_quantile = 25%` of
   `|advantage|` rows (~11–12k / 45k) for both actor and critic and makes one
   pass (`width = streams = 256`, ~64 retained rows per Adam step). Adding an
   optional `epochs` field (default `1`, excluded when `1`) to
   `DampedPolicyLearning` and `update_damped_iteration` enables multi-epoch
   damped-KL passes guarded by the existing collection-time `behavior_logs`,
   `collection_kl=0.1`, and `clip=0.2`.

## Design

- **Module:** [`experiments/tla_learning_utilization.py`](../tla_learning_utilization.py).
- **Frozen commit:** `c7209b4711a0ea0b7b8baa81e22c81250ab6e3af` (clean smoke
  passed locally across all 4 training jobs, 4 eval jobs, and report before
  launch).
- **Base recipe:** `tla_trophies_colab` `w160l8` (`d=160`, 8 layers, 8 heads,
  6.03M params, `focus_film=True`, `stream_norm=True`), complete 7,859-pool TLA
  trophy training split with closed decklists, policy input v11,
  `learning_seats="both"`, `streams=256`, `transitions=64`, `rows=512`,
  `workers=4`, `threads=2`, float32 CUDA, bucketed shapes, live tokens, raw
  checkpoints, `tau_scale=0.1`, `IterationSchedule(steps=2000, reference_steps=10000)`.
- **Horizon & checkpoints:** `400` updates (~103k games, ~17.3–18.5M collected
  learner transitions per run), checkpointing every `50` updates (`u0..u400`, 9
  checkpoints per run = 72 checkpoints total).
- **Seeds:** two independent paired seeds per arm (`40901`, `40902`).

| Arm | Change from `control` | Retained rows / update | Optimizer steps / update | Exposures / collected row | Mechanism |
| --- | --- | ---: | ---: | ---: | --- |
| `control` | None (`q=0.75, min=0.01, epochs=1`) | ~25% (~11k) | ~174 | 0.25× | Incumbent baseline |
| `keep-50` | `advantage_quantile=0.50` | ~50% (~22k) | ~171 | 0.50× | 2× breadth (larger effective minibatch ~128 rows/step) |
| `keep-all` | `advantage_quantile=0.0, min_advantage=0.0` | 100% (~44k) | ~173 | 1.00× | Remove advantage filtering (4× breadth, ~256 rows/step) |
| `epochs-2` | `epochs=2` | ~25% (~11k) | ~355 | 0.50× | 2× depth (2 damped-KL passes over top-25% rows) |

## Runs, cost, and operational log

- **Authority & cap:** Launched under `--max-usd 24` (≤ `$25` exploratory
  authority) on dedicated two-slot Colab L4 on-demand `mtg498-colab-l4-s2`
  (`--provider colab --gpu L4 --max 2 --slots 2 --startup-seconds 900 --delivery-seconds 600`,
  `--hours 28 --attempts 6`), with both seeds of each arm paired on the same
  two-slot L4.
- **Total launcher-reported cost:** **`~132.62 CU (~$13.27)`** across all 8
  training runs + **`$0.00`** for held-out evaluation on owned machines. All
  `tla_learning_utilization` Colab rentals confirmed ended and deleted on
  2026-11-28. *(Per-run launcher CU figures below reflect Etude's shared-machine
  attribution across the Wave-1→Wave-2 warm handoff and overnight host sleep;
  at steady-state `$0.097/active-hr/run` on a two-slot Colab L4, active compute
  cost scales directly with `training_seconds`: ~$0.99/run for `control`,
  ~$1.02/run for `keep-50`, ~$1.19/run for `keep-all`, ~$1.51/run for
  `epochs-2`.)*

| Etude run ID | Status | Updates | Active hours | Attempts | Launcher cost |
| --- | --- | ---: | ---: | ---: | ---: |
| `tla_learning_utilization/control@40901` | succeeded | 400 | 10.50 h | 1 / 6 | ~12.37 CU (~$1.24) |
| `tla_learning_utilization/control@40902` | succeeded | 400 | 9.97 h | 1 / 6 | ~12.37 CU (~$1.24) |
| `tla_learning_utilization/keep-50@40901` | succeeded | 400 | 10.43 h | 1 / 6 | ~21.23 CU (~$2.12) |
| `tla_learning_utilization/keep-50@40902` | succeeded | 400 | 10.69 h | 1 / 6 | ~21.23 CU (~$2.12) |
| `tla_learning_utilization/keep-all@40901` | succeeded | 400 | 12.10 h | 1 / 6 | ~15.01 CU (~$1.50) |
| `tla_learning_utilization/keep-all@40902` | succeeded | 400 | 12.45 h | 2 / 6 | ~22.85 CU (~$2.29) |
| `tla_learning_utilization/epochs-2@40901` | succeeded | 400 | 15.31 h | 2 / 6 | ~13.29 CU (~$1.33) |
| `tla_learning_utilization/epochs-2@40902` | succeeded | 400 | 15.86 h | 4 / 6 | ~14.27 CU (~$1.43) |
| `tla_learning_utilization/evals-94165c1185b8` | succeeded (`mini-r2`) | 256/256 m | — | 1 / 1 | $0.00 |
| `tla_learning_utilization/evals-a6dbae121760` | succeeded (`mini-r2`) | 768/768 m | — | 1 / 1 | $0.00 |
| `tla_learning_utilization/evals-95adc4cf403a` | succeeded (`mini-r2`) | 2,394/2,394 m | — | 1 / 1 | $0.00 |
| `tla_learning_utilization/evals-7142cce6313b` | failed (`mini-r2`, disk full) | 955/2,048 m | — | 1 / 1 | $0.00 |
| Local `etude eval --retry-failed` (18 tournaments) | completed (`local`) | 3,876/3,877 m | — | — | $0.00 |

### Operational log (question & protocol unchanged)

- **2026-11-27:** Queued all 8 runs at `c7209b4711a0ea0b7b8baa81e22c81250ab6e3af`
  on `mtg498-colab-l4-s2` (`--max-usd 24 --hours 28 --attempts 6`) after local
  `etude smoke` passed. Wave 1 (`control` ×2, `keep-50` ×2) completed `u400` on
  attempt 1 and handed off cleanly onto the warm Colab L4s to Wave 2 (`keep-all`
  ×2, `epochs-2` ×2).
- **2026-11-28:** Host sleep stalled `etude wait` across the Wave-2 machine
  window; restarting `etude wait` cleanly reconciled `keep-all@40901` (completed
  at `u400`) and resumed `keep-all@40902` and `epochs-2@40901`/`40902` on
  attempt 2. `epochs-2@40902` hit its 28-hour cumulative deadline (`exit 75`) at
  `u394` and was resumed with `--resume --hours 40` to finish `u400` (~15 min).
- **2026-11-28:** `evals-7142cce6313b` stopped at `955/2,048` matches due to
  `OSError: [Errno 28] No space left on device` on `mini-r2` (including one
  aborted match on `keep-all@40902@u200 vs control@40902@u200`, deal `40905`).
  All remaining and retried matches ran locally to `r2://manabot/jobs` via
  `etude eval --retry-failed` (`3,876/3,877` succeeded).

## Coverage, failed games, and limits

- **Coverage:** All 72 checkpoints (`u0..u400` × 8 runs) and all 47 declared
  tournaments are complete (`etude eval` reports `0 new, 0 running` across all
  47 tournaments; `8,249` unique succeeded matches = `32,995` valid games).
- **Failed games:**
  - *Evaluation:* Exactly 1 match failed deterministically:
    `keep-all@40902@u100` vs `keep-all@40902@u50`, held-out deal
    `(first=16, second=17, seed=40908)`, raising
    `ValueError: ObservationCapacity: observation capacity exceeded: stack 33 > 32`
    (known 32-slot observation-space stack bound, matching the same class noted
    in `tla_trophies_floor.md`; not an engine defect).
  - *Training:* Retained `out/failures/action-cutoff-*.json` artifacts in R2
    (`4` each for `control@40901/40902`, `keep-50@40901/40902`,
    `keep-all@40901`, `epochs-2@40901`; `5` for `keep-all@40902`; `8` for
    `epochs-2@40902`). Zero native panics and zero numerical rejections; no new
    engine bug Tasks required.
- **Limits:**
  - *Two seeds & 400-update horizon:* Measures early-to-mid learning
    acceleration (`u0..u400`), not `u2000` asymptotics. Both `epochs-2` and
    `control` are still climbing steeply at `u400` (`59.4%` and `55.1%` vs their
    own `u200` checkpoints).
  - *Equal-time checkpoint resolution & `seeds="one"` split:* Checkpointing
    every 50 updates leaves up to ~0.7h mismatch at the nearest equal-time
    partner (e.g., `keep-50@40902@u350` at `9.25h` vs `control@40902@u400` at
    `9.97h`, and `epochs-2@40901@u300` at `11.20h` vs `control@40901@u400` at
    `10.50h`). Equal-time `Seating(seeds="one", games=1)` splits the 160 deals
    across the two seeds (`160d` total when partner update differs from control
    update) rather than running 160 deals per seed.
  - *No `epochs=2 + keep-50` interaction arm or larger-model (`w384+`) arm:*
    Since `keep-50` added only `+3.2%` wall time and `epochs=2` gained
    `+5.4 pp` per transition, testing their combination — and testing `epochs=2`
    when bf16 or larger model width shifts the wall-clock ratio further toward
    collection — is the highest-leverage follow-up.
