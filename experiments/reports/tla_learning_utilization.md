# Learning utilization per collected transition on TLA trophy `w160l8`

**Exploratory.** This study screens three single-factor increases to how much of
each collected rollout enters optimizer updates on the `w160l8` (6.03M
parameter) TLA trophy self-play recipe across two paired training seeds. Its
numbers are directional and are not cited as findings.

**Short answer:** Taking two damped-KL passes over the top 25% highest-advantage
rows clearly improves playing strength per collected transition (`+5.43 pp ±
1.76` head-to-head over the incumbent across 2,560 games at update 400; `+4.14
pp ± 2.27` paired against the heuristic) with clean numerical stability, while
dropping advantage filtering altogether clearly hurts both per-transition and
per-hour strength (`41.7% ± 3.4` vs the incumbent at ~10.2 active hours). At
equal active training time on float32 Colab L4, however, none of the three
single-factor changes clearly beats the incumbent yet: doubling optimizer steps
adds `+52.3%` active wall time because learning already takes 46% of each
`w160l8` update, leaving two-epoch training roughly level with the incumbent
per hour (`48.4% ± 3.2` pooled, ~49–50% interpolated). Keeping the top 50% of
rows adds only `+3.2%` active time, sits roughly level with the incumbent
(`51.4% ± 1.6` at equal updates, `49.9% ± 2.7` at equal time), and nearly
eliminates combat-probe attack saturation. **Next:** keep the incumbent as the
float32 L4 default, keep `epochs` as an opt-in switch, and test two epochs
(alone and combined with keeping the top 50%) where collection dominates wall
time (bf16/compiled learning or larger widths) or where collected transitions
are the binding budget.

## Question

On the `tla_trophies_colab` `w160l8` self-play recipe, each update collects
roughly 45,000 learner transitions across both seats, yet only the top 25% of
`|advantage|` rows enter a single optimizer pass. Can we gain more held-out TLA
trophy playing strength per collected transition, per active training hour, and
per dollar—without breaking damped-KL stability or locking combat choices—by:

1. **Keeping more rows per pass** (`Keep top 50%`, doubling minibatch breadth
   from ~64 to ~128 rows per Adam step),
2. **Removing advantage filtering altogether** (`Keep all rows`, ~256 rows per
   Adam step), or
3. **Taking two damped-KL passes over the top 25% rows** (`Two epochs on top
   25%`, doubling optimizer steps per update from ~174 to ~355 under the same
   collection-policy KL and clipping guards)?

Code inspection before designing the arms confirmed that `control` already
trains on both seats (`SelfPlay.learning_seats="both"`), so no separate
both-seats arm was needed. Because this is an exploratory screen, it makes no
pre-committed threshold or finding claim.

## Method

All four arms ran from one frozen commit (`c7209b4711a0`) on the complete
7,859-pool TLA trophy training split (policy input v11, closed decklists,
`w160l8` with `d=160`, 8 layers, 8 heads, `focus_film=True`, `stream_norm=True`,
`streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32
CUDA, bucketed shapes, live-token attention, `tau_scale=0.1`,
`IterationSchedule(steps=2000, reference_steps=10000)`). Keeping
`schedule_steps=2000` matches the production `tla_trophies_colab` schedule over
updates `0–400` and lets any winning run resume directly to `u2000`.

Each arm trained two independent paired seeds (`40901`, `40902`) to `400`
updates (~103,000 games and ~17.3–18.5M collected transitions per run),
checkpointing raw weights every `50` updates (`u0..u400`, 72 checkpoints total).
Both seeds of each arm shared one two-slot Colab L4 (`$0.194/hr` machine rate,
`~$0.097/active-hr/run`).

| Arm | Setting change from incumbent | Retained rows / update | Optimizer steps / update | Optimizer exposures / collected row |
| --- | --- | ---: | ---: | ---: |
| Incumbent (top 25%, 1 epoch) | Baseline (`advantage_quantile=0.75, min=0.01, epochs=1`) | 25% (~11.1k) | ~174 | 0.25× |
| Keep top 50% (1 epoch) | `advantage_quantile=0.50` | 50% (~21.8k) | ~171 | 0.50× |
| Keep all rows (1 epoch) | `advantage_quantile=0.0, min_advantage=0.0` | 100% (~44.2k) | ~173 | 1.00× |
| Two epochs on top 25% | `epochs=2` (re-passes top 25% under collection-KL guard) | 25% (~11.3k) | ~355 | 0.50× |

**Measurement and separation of confounds:**

- *Policy-only play, zero search:* every evaluation plays raw checkpoints with
  no search, so playing strength reflects policy compute only.
- *Deck strength and seat bias cancelled:* every held-out deal draws two
  disjoint pools from the 873-pool held-out TLA split and plays all four
  deck × seat legs (closed decklists).
- *Rules and input fixed:* all training and evaluation runs pin commit
  `c7209b4711a0` and policy input v11.
- *Exposures separated from transitions and time:* we score treated arms
  against the incumbent at **equal updates** (~18M collected transitions,
  measuring sample utilization) and separately at **equal active training time**
  (nearest `training_seconds` checkpoint per seed, measuring wall-clock and
  dollar efficiency), alongside held-out scores against the first-64 heuristic
  and each arm against itself at half its updates.
- *Uncertainty and missing games:* intervals are 95% deal-clustered (`± 1.96 ×
  SE` across paired deals). Because two training seeds cannot support a
  cross-seed confidence interval, both individual seeds are reported beside
  pooled totals. Missing games stay in every denominator as missing—never zero,
  never dropped.

## Results

### Summary: strength beside plain-unit cost

At 400 updates (~18M collected transitions), **Two epochs on top 25%** is the
strongest policy per collected transition (`80.1%` vs the heuristic; `55.4% ±
1.8` head-to-head against the incumbent), **Keep top 50%** edges the incumbent
slightly at equal updates (`51.4% ± 1.6`) for almost no extra wall time
(`+3.2%`), and **Keep all rows** slows learning while adding `+19.9%` wall time.
Once matched at equal active hours (`~10.2h`, where `Incumbent` reaches `u400`),
`Two epochs` is roughly level (`48.4% ± 3.2`), `Keep top 50%` is level (`49.9%
± 2.7`), and `Keep all rows` trails by `-8.3 pp` (`41.7% ± 3.4`).

![Held-out playing strength against the heuristic and head-to-head against the incumbent](../data/tla_learning_utilization/strength_by_updates_and_time.svg)

| Arm | Active time to `u400` | Speed (`games/h`, `s/upd`, `ms/trans`) | Steady-state cost / run | vs heuristic at `u400` (160 deals, 1,280g) | vs incumbent at equal updates `u400` (160 deals, 2,560g) | vs incumbent at equal time `~10.2h` (160 deals) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incumbent (top 25%, 1 epoch) | `10.23 h` (`1.00×`) | `10,430` g/h · `92.1` s · `2.08` ms | `~$0.99` | `75.94% ± 2.58` *(75.8 / 76.1)* | — | — |
| Keep top 50% (1 epoch) | `10.56 h` (`1.03×`) | `10,132` g/h · `95.0` s · `2.18` ms | `~$1.02` | `75.16% ± 2.52` *(76.7 / 73.6)* | **`51.41% ± 1.57`** *(all 4 pairs > 50.7%)* | `49.90% ± 2.70` *(eq-seed `49.38%`, 1,000g)* |
| Keep all rows (1 epoch) | `12.27 h` (`1.20×`) | `8,567` g/h · `110.5` s · `2.50` ms | `~$1.19` | `73.52% ± 2.83` *(73.6 / 73.4)* | `49.77% ± 1.70` *(48.0–50.5%)* | `41.72% ± 3.41` *(eq-seed `41.57%`, 640g)* |
| Two epochs on top 25% | `15.58 h` (`1.52×`) | `6,850` g/h · `140.3` s · `3.09` ms | `~$1.51` | **`80.08% ± 2.49`** *(79.5 / 80.6)* | **`55.43% ± 1.76`** *(all 4 pairs > 52.1%)* | `48.44% ± 3.15` *(eq-seed `48.22%`, 640g)* |

*Zero missing games in any cell above (`100%` valid). Steady-state cost uses
`$0.097/active-hr/run` (half of the `$0.194/hr` two-slot Colab L4 rate);
launcher-attributed session costs are in the appendix.*

### 1. Playing strength per collected transition (equal updates)

**Two epochs on top 25% clearly beats the incumbent per collected transition by
`+5.43 pp ± 1.76` head-to-head and `+4.14 pp ± 2.27` paired against the
heuristic at `u400`, with both seeds ahead.** It jumps out to a `+11.7 pp` lead
against the heuristic by `u50` (`62.1%` vs `50.4%`) and beats the incumbent
head-to-head at every measured milestone (`56.3%` at `u100`, `53.3%` at `u200`,
`53.1%` at `u300`, `55.4%` at `u400`; all four seed pairings `52.2%–57.8%`).

**Keep top 50%** is slightly ahead of the incumbent head-to-head at `u300`
(`53.7% ± 3.4`) and `u400` (`51.4% ± 1.6`, all four seed pairings
`50.8%–52.5%`), while indistinguishable against the heuristic (`-0.78 pp ± 1.99`
paired at `u400`; seed `40901` `+0.94 pp`, seed `40902` `-2.50 pp`).

**Keep all rows** lags badly through `u300` (`42.2%`, `40.6%`, `44.5%`
head-to-head against the incumbent) before partially catching up to `49.8% ±
1.7` head-to-head at `u400`, while remaining `-2.42 pp ± 2.29` behind the
incumbent against the heuristic (`73.5%` vs `75.9%`).

| Milestone | Incumbent vs heuristic | Keep top 50% vs heuristic / vs incumbent | Keep all rows vs heuristic / vs incumbent | Two epochs vs heuristic / vs incumbent |
| --- | ---: | ---: | ---: | ---: |
| `u0` (32d) | `7.03% ± 5.03` | `7.03%` / — | `7.03%` / — | `7.03%` / — |
| `u50` (32d) | `50.39% ± 4.60` | `49.22%` / — | `42.58%` / — | **`62.11%`** / — |
| `u100` (32d; 512g H2H) | `62.11% ± 4.73` | `60.55%` / `49.02% ± 4.01` | `49.61%` / `42.19% ± 4.00` | **`64.45%`** / **`56.25% ± 3.77`** |
| `u200` (32d; 512g H2H) | `70.70% ± 6.09` | `69.53%` / `50.39% ± 3.69` | `62.89%` / `40.62% ± 4.57` | **`73.83%`** / **`53.32% ± 4.37`** |
| `u300` (32d; 512g H2H) | `73.44% ± 5.58` | `73.44%` / `53.71% ± 3.43` | `68.75%` / `44.53% ± 4.43` | **`75.78%`** / `53.12% ± 4.22` |
| **`u400` (160d; 2,560g H2H)** | `75.94% ± 2.58` | `75.16%` / **`51.41% ± 1.57`** | `73.52%` / `49.77% ± 1.70` | **`80.08%`** / **`55.43% ± 1.76`** |
| *`u400` paired diff vs incumbent (heur, 160d)* | — | `-0.78 pp ± 1.99` | `-2.42 pp ± 2.29` | **`+4.14 pp ± 2.27`** |
| *`u400` H2H seed pairs (`1v1 / 1v2 / 2v1 / 2v2`)* | — | `51.3 / 52.5 / 50.8 / 51.1%` | `50.5 / 50.3 / 50.3 / 48.0%` | `56.6 / 52.2 / 57.8 / 55.2%` |

Every arm is still climbing rapidly at `u400` against its own `u200` checkpoint
over 32 paired deals (256 scheduled games/arm): `Incumbent` scores `55.08% ±
5.48`, `Keep top 50%` scores `55.86% ± 4.67`, `Two epochs` scores `59.38% ±
4.26`, and `Keep all rows` scores `67.58% ± 4.52` (reflecting how weak its
`u200` checkpoint still was). The only missing games in the entire experiment
occurred in `Keep all rows` half-training self-play (`u100 vs u50`: `252/256`
valid, `4` missing from one deterministic stack-capacity failure, `59.13%`
played, `[58.20%, 59.77%]` keeping missing in the denominator; `u200 vs u100`:
`255/256` valid, `1` missing from a timeout, `60.00%` played, `[59.77%,
60.16%]` keeping missing in the denominator).

### 2. Playing strength per active training hour (equal time)

**At equal active training time (`~10.2h`), none of the three treatments
clearly beats the incumbent.** `Two epochs` stays within noise of 50% once its
extra wall time is charged (`50.8%` at `5.1h`, `50.8%` at `7.6h`, and `48.4% ±
3.2` at `~10.2h`, where seed `40901` matched `u300` at `+0.70h` extra time and
scored `51.8%`, while seed `40902` matched `u250` at `-0.15h` less time and
scored `44.7%`; interpolating places exact equal time around `~49–50%`). `Keep
top 50%` is likewise level (`55.1% ± 5.1` at `7.6h`, `49.9% ± 2.7` pooled /
`49.4%` equal-seed at `~10.2h`, where seed `40902` had to step back to `u350` at
`9.25h` vs `9.97h`). `Keep all rows` loses decisively at every equal-time
milestone (`42.2%`, `38.3%`, `42.5%`, `41.7% ± 3.4`).

| Incumbent milestone (`s40901 / s40902` active h) | Keep top 50% vs incumbent (same-seed nearest time) | Keep all rows vs incumbent (same-seed nearest time) | Two epochs vs incumbent (same-seed nearest time) |
| --- | --- | --- | --- |
| `u100` (`2.63h / 2.68h`) | `46.09% ± 5.09` *(256g)* — `u100(2.57h): 51.6%`, `u100(2.94h): 40.6%` | `42.19% ± 4.08` *(256g)* — `u100(3.09h): 46.1%`, `u100(3.36h): 38.3%` | `43.75% ± 5.82` *(128g)* — `u50(1.76h): 39.7%`, `u50(2.02h): 48.3%` |
| `u200` (`5.13h / 5.12h`) | `51.17% ± 4.58` *(256g)* — `u200(5.11h): 51.6%`, `u200(5.23h): 50.8%` | `38.28% ± 6.95` *(128g)* — `u150(4.53h): 40.5%`, `u150(4.82h): 34.1%` | `50.78% ± 6.02` *(128g)* — `u150(5.31h): 48.5%`, `u150(5.99h): 53.3%` |
| `u300` (`7.67h / 7.50h`) | `55.08% ± 5.14` *(256g)* — `u300(7.71h): 55.5%`, `u300(7.93h): 54.7%` | `42.50% ± 3.44` *(640g)* — `u250(7.59h): 41.7%`, `u250(7.91h): 43.6%` | `50.78% ± 3.02` *(640g)* — `u200(7.12h): 48.2%`, `u200(7.87h): 53.7%` |
| **`u400` (`10.50h / 9.97h`)** | `49.90% ± 2.70` *(1,000g, 160d)* — `u400(10.43h): 51.3%`, `u350(9.25h): 47.5%` | `41.72% ± 3.41` *(640g, 160d)* — `u350(10.54h): 42.8%`, `u300(9.36h): 40.4%` | `48.44% ± 3.15` *(640g, 160d)* — `u300(11.20h): 51.8%`, `u250(9.82h): 44.7%` |

### 3. Why wall-clock cost split the two mechanisms

**Doubling minibatch width (`Keep top 50%`) is nearly free on an L4 (`+3.4s/upd`,
`+3.2%` total active time), whereas doubling optimizer steps (`Two epochs`)
doubles learning time linearly (`+45.6s/upd`, `+52.3%` total active time).** In
the incumbent `w160l8` float32 L4 run, active time per update (`92.1s`) splits
**53.8% collection (`49.6s`) / 46.2% learning (`42.5s`)**—with GPU collection
inference (`28.0s`) and GPU learning (`42.5s`) accounting for 76.5% of active
time combined, while host observation preparation (`11.4s`) and native stepping
(`4.8s`) take 17.6%. Because the incumbent's ~64-row learning minibatches
under-utilize the L4, doubling batch width to ~128 rows (`Keep top 50%`) barely
moves learning time (`42.5s → 45.9s`), and quadrupling to ~256 rows (`Keep all
rows`) adds only `+17.2s/upd` (`+40.5%` learning, `+19.9%` total). By contrast,
`Two epochs` doubles the number of forward/backward/Adam steps (`174 → 355`),
scaling learning time almost exactly 2.07× (`42.5s → 88.1s`).

![Active time per update by training phase across arms](../data/tla_learning_utilization/cost_and_utilization_breakdown.svg)

### 4. Optimization health, combat probes, and held-out play behaviour

**All three utilization increases stay numerically clean (`0` rejected steps,
`0` non-finite values across 3,200 total updates) and reduce combat saturation
relative to the incumbent, but `Keep all rows` starves policy updates by
diluting gradients with low-advantage rows.**

![Collection KL divergence and combat probe attack saturation across updates](../data/tla_learning_utilization/training_health_and_combat.svg)

- **Why `Keep all rows` failed:** Mixing the bottom 75% near-zero-advantage rows
  into the same ~173 Adam steps cuts mean pre-clip gradient norm by more than
  half (`1.08 → 0.44`) and halves `collection_kl` (`0.0152 → 0.0069` over
  `u351–400`). Entropy stays inflated (`0.65` vs `0.36`), combat shifts toward
  a friendly 9/9 drop sharply (`+1.1` vs `+4.1`), and held-out play becomes
  timid (declaring `70.6%` of offered attackers vs `83.5%`, playing `96.0%` of
  offered lands vs `99.6%`, longer `18.6`-turn games).
- **Why `Two epochs` worked cleanly:** Running a second pass over the top-25%
  rows under the existing collection-time `behavior_logs` and `collection_kl =
  0.10` guard keeps `collection_kl` comfortably bounded (`0.0175–0.0258` at
  `u351–400`, `clip_fraction = 0.13`), achieves the highest critic explained
  variance (`0.940–0.942`), cuts combat attack saturation sharply (`2.7% / 1.8%`
  vs `6.4% / 15.1%` in the incumbent), and cuts held-out chump attacks from
  `5.5%` down to `3.7%` while improving early and late mana use (`57.0% / 75.0%`
  vs `55.6% / 73.8%`).
- **What `Keep top 50%` changed:** Doubling minibatch breadth trims gradient
  norm moderately (`1.08 → 0.73`), lowers `collection_kl` slightly (`0.0152 →
  0.0113`), matches critic explained variance (`0.932–0.939`), and virtually
  eliminates combat-probe attack saturation (`0.12% / 0.04%` vs `6.4% / 15.1%`,
  and block saturation `3.1% / 3.1%` vs `11.1% / 7.8%`).

| Diagnostic (`s40901 / s40902`) | Incumbent (top 25%, 1ep) | Keep top 50% (1ep) | Keep all rows (1ep) | Two epochs (top 25%) |
| --- | ---: | ---: | ---: | ---: |
| `collection_kl` (`u351–400`) | `0.0150 / 0.0154` | `0.0120 / 0.0106` | `0.0066 / 0.0073` | `0.0258 / 0.0175` |
| `reference_kl` (`u351–400`) | `0.679 / 0.694` | `0.666 / 0.673` | `0.413 / 0.365` | `0.623 / 0.651` |
| `clip_fraction` (`u351–400`) | `0.087 / 0.084` | `0.087 / 0.068` | `0.057 / 0.052` | `0.136 / 0.129` |
| Pre-clip gradient norm (mean `u1–400`) | `1.18 / 0.99` | `0.79 / 0.67` | `0.43 / 0.45` | `1.33 / 0.87` |
| Critic `explained_variance` (`u351–400`) | `0.932 / 0.940` | `0.932 / 0.939` | `0.929 / 0.939` | **`0.940 / 0.942`** |
| Policy `entropy` (`u351–400`) | `0.353 / 0.376` | `0.386 / 0.389` | `0.628 / 0.681` | `0.429 / 0.452` |
| Combat attack saturated (`u351–400`) | `6.4% / 15.1%` | **`0.1% / 0.0%`** | `0.0% / 0.1%` | `2.7% / 1.8%` |
| Combat block saturated (`u351–400`) | `11.1% / 7.8%` | `3.1% / 3.1%` | `4.3% / 2.6%` | **`1.9% / 3.7%`** |
| Held-out `u400` chump attacks / blocks | `5.5% / 18.8%` | `5.5% / 18.9%` | `6.6% / 14.9%` | **`3.7% / 20.6%`** |
| Held-out `u400` attackers / blockers decl. | `83.5% / 73.6%` | `81.4% / 61.8%` | `70.6% / 61.7%` | `77.6% / 70.3%` |
| Held-out `u400` lands / casts / turns | `99.6% / 97.1% / 17.7` | `97.6% / 95.6% / 17.8` | `96.0% / 93.8% / 18.6` | `98.0% / 94.8% / 18.1` |

## What the results support

Because this is an exploratory two-seed screen over `u0..u400`, it supports
directional engineering decisions rather than final method claims:

- **Refutation (`Keep all rows`):** Dropping advantage filtering on this recipe
  clearly slows early-to-mid learning (`-8.3 pp` at equal active time) by
  diluting gradients with low-advantage rows, without improving critic
  explained variance. It should not be adopted.
- **Sample-efficiency signal (`Two epochs on top 25%`):** Multi-epoch damped-KL
  training works cleanly under the existing `behavior_logs` and
  `collection_kl` guards and gains `+5.43 pp ± 1.76` head-to-head per collected
  transition across all four seed pairings—demonstrating that `w160l8` is not
  yet saturated on its collected rollouts at one epoch.
- **Wall-clock bottleneck diagnosis:** On float32 L4 `w160l8`, learning is
  already 46% of active wall time, so paying 2.07× learning time erases the
  per-transition gain at equal active hours. Conversely, doubling minibatch
  width (`Keep top 50%`) costs only `+3.2%` active time and removes combat
  saturation, hinting that larger effective batch width has unused L4
  headroom.
- **What the numbers cannot settle:** Whether `Two epochs` pulls ahead at equal
  time when learning is faster relative to collection (e.g. bf16/compiled
  learning or larger widths where host prep and collection inference dominate),
  whether `Two epochs` + `Keep top 50%` compounds their gains, or whether
  `epochs=2` raises the `u2000` asymptotic ceiling.

## Recommendation

1. **Keep the incumbent (`advantage_quantile=0.75, epochs=1`) as the default
   for `w160l8` float32 L4 runs.** None of the three single-factor changes
   justified replacing the default at equal active hours or dollars on this
   hardware.
2. **Keep `DampedPolicyLearning.epochs` as an opt-in switch** (default `1`,
   excluded from serialized configs when `1`). The implementation is small,
   numerically clean, and clearly improves per-transition learning.
3. **What would change this recommendation:** A follow-up experiment showing
   equal-time and equal-dollar gains under one of two higher-leverage setups:
   - **Larger-batch + two-epoch or bf16/compiled learning:** combine
     `epochs=2` with `advantage_quantile=0.50` (or faster bf16/compiled
     learning where learning shrinks from 46% to ~20–25% of update time), so a
     second epoch costs `+20–25%` wall time instead of `+52%`.
   - **Asymptotic / sample-limited test:** extend `Two epochs` vs `Incumbent`
     toward `u2000` (or on `w384+`) if total collected transitions become the
     primary bottleneck.

## Caveats

- **Exploratory two-seed screen (strongest confound for method claims):** Two
  training seeds per arm (`40901`, `40902`) cannot establish a cross-seed
  confidence interval. Deal-clustered intervals quantify evaluation variance
  for these trained checkpoints, not full seed-to-seed variance (for example,
  `Keep top 50%` seeds differed by `3.1 pp` against the heuristic at `u400`:
  `76.7%` vs `73.6%`).
- **50-update checkpoint quantization on equal-time matching:** Checkpointing
  every 50 updates left up to `0.72h` wall-time mismatch at the nearest partner
  (`Two epochs@40901@u300` had `+0.70h` extra time vs `Incumbent@u400`, while
  `Two epochs@40902@u250` had `-0.15h` less; `Keep top 50%@40902@u350` had
  `-0.72h` less). In addition, `Seating(seeds="one", games=1)` splits the 160
  equal-time deals unevenly between the two seeds when partner updates differ
  from `control` (`85d / 75d` for `Two epochs`, `90d / 70d` for `Keep all`,
  `160d / 90d` overlapping on 90 deals for `Keep top 50%`).
- **Two-slot Colab L4 co-tenant variance:** Pairing two runs per L4 adds small
  wall-clock noise across sessions (~3–6% difference between seeds of the same
  arm), though `time/collection` stayed tightly matched across all four arms
  (`48.5–53.5s/upd`).
- **Early-to-mid horizon (`u0..u400`):** Every arm is still improving rapidly
  at `u400` (`55%–68%` vs its own `u200` checkpoint); these results measure
  early-to-mid acceleration, not `u2000` asymptotics.
- **Missing games (`5 / 33,000` scheduled, `0.015%`):** Strictly confined to
  `Keep all rows` half-training self-play (`4` from one deterministic 32-slot
  observation stack-capacity failure, `1` from one timeout). All headline
  heuristic, equal-updates, and equal-time comparisons have `0` missing games.

---

## Appendix: runs, costs, operational log, and evidence

### Run ledger

All 8 training runs and all evaluation passes ran from frozen commit
`c7209b4711a0ea0b7b8baa81e22c81250ab6e3af` (launched under `--max-usd 24`,
within the `$25` exploratory cap, on dedicated two-slot Colab L4 on-demand
`mtg498-colab-l4-s2`). Total launcher-reported cost across all 8 training runs
is **`~132.62 CU (~$13.27)`**, plus **`$0.00`** for held-out evaluation on
owned machines. All Colab rentals ended and were deleted on 2026-11-28.
*(Per-run launcher CU numbers are recorded once as reported by `etude runs`;
they reflect Etude's shared-machine session attribution across Wave-1→Wave-2
warm handoffs and host sleep, whereas active compute scales linearly with
`training_seconds` at `$0.097/active-hr/run`.)*

| Etude run ID | Commit | Machine | State | Updates / matches | Attempts | Active hours | Launcher cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `tla_learning_utilization/control@40901` | `c7209b4711a0` | `mtg498-colab-l4-s2-704cc09b7a0e` (L4) | succeeded | 400 / 400 | 1 / 6 | 10.50 h | ~12.37 CU (~$1.24) |
| `tla_learning_utilization/control@40902` | `c7209b4711a0` | `mtg498-colab-l4-s2-704cc09b7a0e` (L4) | succeeded | 400 / 400 | 1 / 6 | 9.97 h | ~12.37 CU (~$1.24) |
| `tla_learning_utilization/keep-50@40901` | `c7209b4711a0` | `mtg498-colab-l4-s2-caa1367e7c8c` (L4) | succeeded | 400 / 400 | 1 / 6 | 10.43 h | ~21.23 CU (~$2.12) |
| `tla_learning_utilization/keep-50@40902` | `c7209b4711a0` | `mtg498-colab-l4-s2-caa1367e7c8c` (L4) | succeeded | 400 / 400 | 1 / 6 | 10.69 h | ~21.23 CU (~$2.12) |
| `tla_learning_utilization/keep-all@40901` | `c7209b4711a0` | `mtg498-colab-l4-s2-704cc09b7a0e` (L4) | succeeded | 400 / 400 | 1 / 6 | 12.10 h | ~15.01 CU (~$1.50) |
| `tla_learning_utilization/keep-all@40902` | `c7209b4711a0` | `mtg498-colab-l4-s2-8354ff427b00` (L4) | succeeded | 400 / 400 | 2 / 6 | 12.45 h | ~22.85 CU (~$2.29) |
| `tla_learning_utilization/epochs-2@40901` | `c7209b4711a0` | `mtg498-colab-l4-s2-56a79454da39` (L4) | succeeded | 400 / 400 | 2 / 6 | 15.31 h | ~13.29 CU (~$1.33) |
| `tla_learning_utilization/epochs-2@40902` | `c7209b4711a0` | `mtg498-colab-l4-s2-6efdfd6d1eb8` (L4) | succeeded | 400 / 400 | 4 / 6 | 15.86 h | ~14.27 CU (~$1.43) |
| `tla_learning_utilization/evals-94165c1185b8` | `c7209b4711a0` | `mini-r2` | succeeded | 256 / 256 m | 1 / 1 | — | $0.00 |
| `tla_learning_utilization/evals-a6dbae121760` | `c7209b4711a0` | `mini-r2` | succeeded | 768 / 768 m | 1 / 1 | — | $0.00 |
| `tla_learning_utilization/evals-95adc4cf403a` | `c7209b4711a0` | `mini-r2` | succeeded | 2,394 / 2,394 m | 1 / 1 | — | $0.00 |
| `tla_learning_utilization/evals-7142cce6313b` | `c7209b4711a0` | `mini-r2` | failed (disk full) | 955 / 2,048 m | 1 / 1 | — | $0.00 |
| Local `etude eval --retry-failed` (18 tournaments) | `c7209b4711a0` | local Mac | completed | 3,876 / 3,877 m | — | — | $0.00 |
| **Total** | | | **All 47 tournaments complete** | **8,249 / 8,250 unique m** | | **97.31 h** | **~132.62 CU (~$13.27)** |

### Dated change and operational log (question unchanged)

- **2026-11-26 (`c7209b4711a0`):** Added [`experiments/tla_learning_utilization.py`](../tla_learning_utilization.py), added optional `DampedPolicyLearning.epochs` support in `manabot/training/learning.py` and `manabot/training/updates/damped_policy.py` with unit tests, and passed local `etude smoke` across all 4 training jobs, 4 eval jobs, and report.
- **2026-11-27:** Queued all 8 runs at `c7209b4711a0` on `mtg498-colab-l4-s2` (`--max-usd 24 --hours 28 --attempts 6`). Wave 1 (`control` ×2, `keep-50` ×2) completed `u400` on attempt 1 and handed off cleanly onto the warm Colab L4s to Wave 2 (`keep-all` ×2, `epochs-2` ×2).
- **2026-11-28:** Host sleep paused `etude wait` across the Wave-2 machine window; restarting `etude wait` reconciled `keep-all@40901` (completed at `u400`) and resumed `keep-all@40902` and `epochs-2@40901`/`40902` on attempt 2. `epochs-2@40902` hit its 28-hour cumulative deadline (`exit 75`) at `u394` and was resumed with `--resume --hours 40` to finish `u400` (~15 min).
- **2026-11-28:** `evals-7142cce6313b` stopped at `955/2,048` matches due to `OSError: [Errno 28] No space left on device` on `mini-r2` (including one aborted match on `keep-all@40902@u200 vs control@40902@u200`, deal `40905`). All remaining and retried matches ran locally to `r2://manabot/jobs` via `etude eval --retry-failed` (`3,876/3,877` succeeded).
- **2026-11-28:** Independently verified all 8 training runs and 8,250 unique evaluation matches (`32,995` valid / `33,000` scheduled games) directly from `r2://manabot/jobs/tla_learning_utilization`, published summaries and SVG charts to the artifact store (`experiments/data.manifest.json`), and finalized this report.

### Admission checks, missing games, and training failures

- **Evaluation coverage (`8,250` unique matches, `33,000` scheduled games):**
  - `8,249` matches succeeded (`32,995` valid games, `1` timeout game), `1` match failed deterministically (`4` missing games):
    1. *Failed match (4 missing games):* `tla-util-half-training-32-keep-all`, `keep-all@40902@u100` vs `keep-all@40902@u50`, deal `(first=16, second=17, seed=40908)` — `ValueError: ObservationCapacity: observation capacity exceeded: stack 33 > 32` (known 32-slot observation-space stack bound, not an engine defect).
    2. *Timeout game (1 missing game):* `tla-util-half-training-32-keep-all`, `keep-all@40902@u200` vs `keep-all@40902@u100`, deal `(first=20, second=21, seed=40910)` — 3 valid games + 1 `timeout` (`valid=False`, `eligible=False`).
- **Training failures:** Retained `out/failures/action-cutoff-*.json` artifacts in R2 (`4` each for `control@40901`, `control@40902`, `keep-50@40901`, `keep-50@40902`, `keep-all@40901`, `epochs-2@40901`; `5` for `keep-all@40902`; `8` for `epochs-2@40902`). Zero native panics, zero rejected optimizer steps, and zero non-finite gradients across all 8 runs.

### Evidence artifacts (published to `experiments/data.manifest.json`)

Raw runs and sealed match blocks live in `r2://manabot/jobs/tla_learning_utilization/`. Aggregated summaries and charts are published in `experiments/data.manifest.json` under `experiments/data/tla_learning_utilization/`:

- `experiments/data/tla_learning_utilization/training_summary.json` — per-run checkpoints, timing breakdowns, throughput, numerical health, and combat probes across `u1..u400`.
- `experiments/data/tla_learning_utilization/eval_summary.json` — verified match totals, paired-deal CIs, per-seed breakdowns, equal-time matching, missing-game bounds, and `u400` play-rate behaviour.
- `experiments/data/tla_learning_utilization/strength_by_updates_and_time.svg` — heuristic curves (`u0..u400`) and head-to-head vs incumbent (equal updates vs equal time).
- `experiments/data/tla_learning_utilization/cost_and_utilization_breakdown.svg` — stacked active seconds per update by phase with games/hour.
- `experiments/data/tla_learning_utilization/training_health_and_combat.svg` — collection KL and combat-probe attack saturation across `u1..u400`.
