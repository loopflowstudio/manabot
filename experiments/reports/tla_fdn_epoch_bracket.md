# Epochs and learning rate on 50/50 TLA+FDN w384l8

**Exploratory.** This single-seed screen (seed `40902`) tests whether taking more optimizer passes per rollout (`epochs`) or scaling the learning rate speeds up a freshly trained `w384l8` (`tla-v3`) on 50/50 TLA+FDN self-play. These numbers are directional and are not cited as findings.

Two epochs at the baseline learning rate beat the one-epoch control head-to-head at equal updates 200 and 300 on this seed. Pooled across FDN and TLA, the scores were **56.6% ± 4.9 percentage points** and **54.7% ± 4.6**. At update 400 the score returned to **50.4% ± 3.1**, after 7.97 active hours for two epochs and 5.70 for one. The two matched-time comparisons also landed near parity at **49.6% ± 4.9** and **50.4% ± 5.2**. Keep one epoch at the baseline rate on this packed L40S. All intervals describe variation across held-out deals from one training seed.

## Question

Does increasing optimizer epochs per rollout, scaling the learning rate, or combining both let a freshly trained `w384l8` (`tla-v3`) beat the 1-epoch baseline sooner on held-out TLA and FDN — per collected rollout and at comparable active training time on the shared GPU — when each seat trains on a 50/50 mixture of both sets?

Packing `tla-v3` updates into `minibatch_rows=256` reduces Adam steps per rollout from about `215` in smaller-minibatch runs to about `40` in this control. Taking more passes (`epochs`) recovers optimizer steps at the cost of extra learner time per update; raising the learning rate changes the step size without adding optimizer passes. The combined arms test whether the larger updates help.

## Method

All six arms are defined in [`experiments/tla_fdn_epoch_bracket.py`](../tla_fdn_epoch_bracket.py) (validated at `5786ee7f22`, launched at `4c4535ddb4`). Every arm trained from scratch on shared seed `40902` targeting 400 updates (`~108,500–109,000` completed games per 400-update arm) using the stabilized `tla-v3` stack: `w384l8` (`hidden_dim=384`, 8 attention layers, 6 heads, FFN 1536, `focus_film=True`, `stream_norm=True`, `attention_qk_norm=True`, `value_aggregation="masked_mean"`), `bf16` CUDA precision, observation v11 (`max_facts=2048`), `DampedPolicyLearning` (`tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`, `logit_z_loss=1e-4`, `IterationSchedule(steps=2000, reference_steps=10000)`), `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, and raw checkpoints every 100 updates.

Scaling `learning_rate_max` alone would decay back toward `0.0001` by update 400 under `min(lr_max, lr_scale / pos^1.1)`. Every rate multiplier therefore scales both the cap and the decaying numerator proportionally so each arm holds its target rate through update 400.

| Arm | Epochs | Learning rate (updates 1–400) | Decaying numerator | Nominal displacement vs baseline |
| --- | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | 1 | `0.0001` | `0.5` | `1×` |
| 2 epochs, 1× rate | 2 | `0.0001` | `0.5` | `2×` |
| 4 epochs, 1× rate | 4 | `0.0001` | `0.5` | `4×` |
| 1 epoch, 4× rate | 1 | `0.0004` | `2.0` | `4×` |
| 2 epochs, 3× rate | 2 | `0.0003` | `1.5` | `6×` |
| 4 epochs, 3× rate | 4 | `0.0003` | `1.5` | `12×` |

### Training and evaluation controls

- *Learned skill vs deck strength and seat order:* held-out evaluation draws disjoint deck pools from 873 playable held-out TLA pools and 1,655 playable held-out FDN pools with closed decklists. Every deal plays all four crossed games (both decks × both seats), using the same 32 deals (128 games) per set at updates 100–300 and 64 deals (256 games) per set at update 400. Intervals are two-sided 95% deal-clustered t-intervals with degrees of freedom equal to the number of deals minus one.
- *Rules changes and exposure:* all six arms share one engine and training commit (`4c4535ddb4`), v11 observation layout, seed `40902`, from-scratch initialization, and a 50/50 per-seat group-balanced training roster (7,859 playable TLA pools and 14,899 playable FDN pools). Head-to-head matches separate rollout efficiency (**equal updates**) from wall-clock efficiency (**matched active time**, pairing each candidate milestone with the nearest baseline milestone within 15% relative active time, `abs(a - b) / max(a, b) <= 0.15`). Active time is elapsed training time per learner sharing the GPU.
- *Policy-only compute vs search:* every evaluation plays raw policy checkpoints in `bf16` with zero search on owned `mini-r2` (`USD 0.00` evaluation spend), against `native-v4` and head-to-head against the baseline.
- *Missing games and cost beside strength:* missing or undelivered games stay in every full-schedule denominator as missing (bounding scores between `[points / scheduled, (points + missing) / scheduled]`) — never zero, never dropped. Training ran across six concurrent slots on one RunPod L40S under the `USD 15` cap. See the run ledger for the launcher estimate.

## Results

Five arms reached update 400. A CUDA out-of-memory error stopped the one-epoch, 4×-rate arm at update 107, after it delivered its update-100 checkpoint. The owned Mini delivered all **3,456 scheduled deals** across the 21 available checkpoints. Of 13,824 games, **13,821 scored**. Two games exceeded observation capacity and one timed out. Every unscored leg stays in its comparison’s denominator. All eight matched-time comparisons have 64 deals and 256 scored games.

The figure shows pooled head-to-head scores and 95% deal-clustered intervals. An asterisk marks a comparison with an unscored game. The two score bounds and their outer interval limits are plotted there. Fetch `experiments/data/mtg696/epochs_lr_bracket.svg` to view it locally. [Artifact download instructions](../README.md#data)

### 1. Does taking more epochs or raising learning rate beat the baseline per rollout (equal updates)?

The two-epoch arms gained ground per rollout at the middle checkpoints. At update 200, the baseline-rate and 3×-rate arms scored **56.6% ± 4.9** (`+6.6 pts`) and **54.3% ± 4.7** (`+4.3 pts`) against the control. At update 300 they scored **54.7% ± 4.6** (`+4.7 pts`) and **55.1% ± 5.1** (`+5.1 pts`). FDN contributed the larger advantage at both milestones. By update 400 the baseline-rate arm returned to parity at **50.4% ± 3.1** (`+0.4 pts`; 48.8% FDN, 52.0% TLA), and the 3×-rate arm scored **48.2% ± 3.6** (`−1.8 pts`; 48.0% FDN, 48.4% TLA). Each endpoint covers 128 crossed deals and 512 games. At four epochs, both rates trailed the control on FDN and TLA at update 400: pooled scores were **43.2% ± 3.2** (`−6.8 pts`) at the baseline rate and **37.7% ± 3.2** (`−12.3 pts`) at 3× rate, after 10.42 and 10.34 active hours.

| Arm | Active speed (mean; 6-slot phase) | Active time to update 400 | Head-to-head vs baseline, update 100 (FDN / TLA · pooled) | Head-to-head vs baseline, update 200 (FDN / TLA · pooled) | Head-to-head vs baseline, update 300 (FDN / TLA · pooled) | Head-to-head vs baseline, update 400 (FDN / TLA · pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | `19.0k g/h` · `51.3 s/upd` (`59.2 s`) | `5.70 h` | `50.0%` (ref) | `50.0%` (ref) | `50.0%` (ref) | `50.0%` (ref) |
| 2 epochs, 1× rate | `13.6k g/h` · `71.7 s/upd` (`83.0 s`) | `7.97 h` | `53.9 / 52.3` · **`53.1% ± 4.4`** | `60.9 / 52.3` · **`56.6% ± 4.9`** | `58.6 / 50.8` · **`54.7% ± 4.6`** | `48.8 / 52.0` · **`50.4% ± 3.1`** |
| 2 epochs, 3× rate | `13.8k g/h` · `70.9 s/upd` (`83.6 s`) | `7.88 h` | `55.5 / 53.1` · **`54.3% ± 4.7`** | `56.2 / 52.3` · **`54.3% ± 4.7`** | `58.6 / 51.6` · **`55.1% ± 5.1`** | `48.0 / 48.4` · **`48.2% ± 3.6`** |
| 1 epoch, 4× rate | `16.3k g/h` · `60.9 s/upd` (`61.0 s`) | stopped update 107 (`1.79 h`) | `41.4 / 48.4` · **`44.9% ± 4.5`** | — | — | — |
| 4 epochs, 1× rate | `10.5k g/h` · `93.8 s/upd` (`137.3 s`) | `10.42 h` | `42.2 / 44.5` · **`43.4% ± 5.0`** | `50.8 / 46.9–47.7` · **`48.8–49.2%`**\* | `44.5 / 45.3` · **`44.9% ± 4.5`** | `43.0 / 43.4` · **`43.2% ± 3.2`** |
| 4 epochs, 3× rate | `10.5k g/h` · `93.0 s/upd` (`136.8 s`) | `10.34 h` | `45.3 / 44.5` · **`44.9% ± 4.9`** | `42.2 / 39.1` · **`40.6% ± 5.0`** | `50.0 / 39.8` · **`44.9% ± 4.6`** | `41.8 / 33.6` · **`37.7% ± 3.2`** |

*Scores are percentages. Each set contributes 32 deals at updates 100–300 and 64 at update 400. The pooled intervals use 64 and 128 deal clusters, respectively. \*One timed-out TLA leg (deal 40921, leg 3) stays in the denominator, giving full-schedule pooled bounds `48.8–49.2%` with outer 95% interval `[44.5%, 53.7%]` (TLA outer `[39.7%, 55.0%]`).*

### 2. Does any arm beat the baseline at matched active training time?

**No candidate showed a strength advantage at matched active training time.** Once extra optimizer time is priced in, `2 epochs, 1× rate` sat right on the 50% parity line: **`49.6% ± 4.9`** (`−0.4 pts`, 95% CI `[44.7%, 54.5%]`) at update 200 (`4.37 h`) against baseline update 300 (`4.21 h`), and **`50.4% ± 5.2`** (`+0.4 pts`, `[45.2%, 55.5%]`) at update 300 (`6.32 h`) against baseline update 400 (`5.70 h`) — even though `2 epochs, 1× rate` had spent `+11.0%` more active hours at that point. Adding `3×` learning rate on top of 2 epochs dropped matched-time play below parity (**`45.7% ± 4.4`**, `−4.3 pts` at ~6.0 h), `1 epoch, 4× rate` lost by `−5.1 ± 4.5 pts` at ~1.7 h, and 4 epochs fell steeply behind (**`43.8% ± 5.5`** for `1×` rate at ~3.5 h; **`37.9% ± 5.8`** and **`32.0% ± 4.8`** for `3×` rate at ~3.4 h and ~6.3 h).

Separating the shared-GPU run by concurrent slot count explains why 2 epochs could not keep its equal-update lead per hour: during the **6-slot phase** (first `1.65 h`, all six learners active), `2 epochs` took `83.0–83.6 s/update` (`1.40×–1.41×` the baseline's `59.2 s/update`) and `4 epochs` took `136.8–137.3 s/update` (`2.31×–2.32×`); during the **5-slot phase** (`1.75–5.6 h`), `2 epochs, 1× rate` took `75.5 s/update` (`1.56×` the baseline's `48.4 s/update`). The two-epoch arm's update-300 checkpoint was comparable in strength to the baseline at update 400, with 11% more active training time.

| Arm | Candidate milestone (active time) | Matched baseline (active time, Δt) | FDN head-to-head (32 deals) | TLA head-to-head (32 deals) | Pooled head-to-head (64 deals, 256 games) |
| --- | --- | --- | ---: | ---: | ---: |
| 1 epoch, 4× rate | Update 100 (`1.69 h`) | Update 100 (`1.65 h`, `+2.9%`) | `41.4% ± 6.3` | `48.4% ± 6.5` | **`44.9% ± 4.5`** (`−5.1 pts`) |
| 2 epochs, 1× rate | Update 200 (`4.37 h`) | Update 300 (`4.21 h`, `+3.9%`) | `53.9% ± 6.9` | `45.3% ± 7.0` | **`49.6% ± 4.9`** (`−0.4 pts`) |
| 2 epochs, 1× rate | Update 300 (`6.32 h`) | Update 400 (`5.70 h`, `+11.0%`) | `51.6% ± 7.6` | `49.2% ± 7.4` | **`50.4% ± 5.2`** (`+0.4 pts`) |
| 2 epochs, 3× rate | Update 200 (`4.14 h`) | Update 300 (`4.21 h`, `−1.6%`) | `47.7% ± 7.0` | `46.9% ± 8.2` | **`47.3% ± 5.2`** (`−2.7 pts`) |
| 2 epochs, 3× rate | Update 300 (`6.12 h`) | Update 400 (`5.70 h`, `+7.4%`) | `45.3% ± 5.8` | `46.1% ± 6.9` | **`45.7% ± 4.4`** (`−4.3 pts`) |
| 4 epochs, 1× rate | Update 100 (`3.50 h`) | Update 200 (`2.99 h`, `+17.1%`) | `49.2% ± 7.1` | `38.3% ± 8.2` | **`43.8% ± 5.5`** (`−6.2 pts`) |
| 4 epochs, 3× rate | Update 100 (`3.41 h`) | Update 200 (`2.99 h`, `+14.1%`) | `39.8% ± 8.5` | `35.9% ± 8.2` | **`37.9% ± 5.8`** (`−12.1 pts`) |
| 4 epochs, 3× rate | Update 200 (`6.31 h`) | Update 400 (`5.70 h`, `+10.8%`) | `34.4% ± 6.4` | `29.7% ± 7.4` | **`32.0% ± 4.8`** (`−18.0 pts`) |

*All eight matched-time pairs are complete. The table reports signed time differences relative to the baseline. Eligibility divides by the longer time, so the 4-epoch, 1× pair with +17.1% in the table falls within the 15% tolerance (14.6% of the longer run).*

### 3. How did each arm progress against the `native-v4` heuristic?

**The two-epoch baseline-rate arm also scored ahead of the one-epoch baseline against the heuristic at updates 200 and 300, then converged within noise by update 400.** The 1-epoch baseline climbed steadily from `24.6% ± 5.2` pooled at update 100 to **`44.3% ± 3.8`** at update 400 (`48.0% ± 4.9` on FDN, `40.6% ± 5.9` on TLA; `123` and `104` points out of `256`). At equal updates, `2 epochs, 1× rate` pulled ahead by **`+9.4 ± 5.5 pts`** paired at update 200 (`41.8%` vs `32.4%` pooled) and **`+8.6` to `+9.0 ± 6.4 pts`** paired at update 300 (`44.5–44.9%` vs `35.9%` pooled, keeping one failed FDN leg in the denominator) — reaching baseline update-400 heuristic strength (`44.3%`) at update 300, again at `6.32 h` vs `5.70 h`. By update 400, the paired gap narrowed to **`+2.9 ± 4.0 pts`** (`47.3% ± 4.1` pooled; `53.1%` FDN, `41.4%` TLA) for `2 epochs, 1× rate` and **`−0.8 ± 4.5 pts`** (`43.6% ± 4.2`) for `2 epochs, 3× rate`. Both four-epoch arms lagged at update 400: **`−4.7 ± 4.0 pts`** (`39.6% ± 3.6`) at `1×` rate and **`−9.4` to `−9.2 ± 4.6 pts`** (`35.0–35.2%`) at `3×` rate, which had already trailed the baseline by `−5.9 ± 5.3 pts` at update 100 and `−5.5 ± 4.8 pts` at update 200.

| Arm | Update 100 (FDN / TLA) | Update 200 (FDN / TLA) | Update 300 (FDN / TLA) | Update 400 (FDN / TLA) |
| --- | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | `28.1 ± 6.8` / `21.1 ± 8.0` | `34.4 ± 7.1` / `30.5 ± 8.5` | `41.4 ± 8.4` / `30.5 ± 8.2` | `48.0 ± 4.9` / `40.6 ± 5.9` |
| 2 epochs, 1× rate | `30.5 ± 8.5` / `26.6 ± 7.9` | `46.9 ± 7.1` / `36.7 ± 7.2` | `46.9–47.7`\* / `42.2 ± 7.7` | `53.1 ± 5.6` / `41.4 ± 5.8` |
| 2 epochs, 3× rate | `32.0 ± 8.9` / `25.0 ± 7.6` | `45.3 ± 9.0` / `30.5 ± 7.1` | `43.0 ± 8.0` / `37.5 ± 9.2` | `47.3 ± 6.1` / `39.8 ± 5.9` |
| 1 epoch, 4× rate | `24.2 ± 7.1` / `20.3 ± 7.0` | — | — | — |
| 4 epochs, 1× rate | `31.2 ± 8.6` / `19.5 ± 7.5` | `31.2 ± 7.6` / `33.6 ± 7.8` | `40.6 ± 7.8` / `41.4 ± 8.1` | `42.2 ± 5.1` / `37.1 ± 5.1` |
| 4 epochs, 3× rate | `25.0 ± 7.2` / `12.5 ± 6.5` | `31.2 ± 8.3` / `22.7 ± 6.2` | `32.0 ± 8.6` / `32.0 ± 9.2` | `38.3–38.7`\* / `31.6 ± 4.9` |

*\*FDN deal 54008, leg 1, exceeded the 96-permanent limit in two heuristic comparisons. At update 300, the two-epoch baseline-rate arm earned 60 points in 127 scored games (`60–61` of `128`, FDN outer 95% interval `[38.4%, 56.0%]`). At update 400, the four-epoch 3×-rate arm earned 98 points in 255 scored games (`98–99` of `256`, FDN outer 95% interval `[32.7%, 44.3%]`).*

### 4. How did training metrics change with more epochs?

**Four epochs increased policy drift from the collection policy.** Across all `2,106` delivered updates in all six arms, there were **zero** rejected steps, skipped steps, nonfinite values, legal-probability underflows, or empty actor batches. The RMS log-partition fell from `2.89` at 1 epoch to `1.64–1.80` at 4 epochs, and critic explained variance ranged from `0.917` to `0.929`. Increasing epochs from `1 → 2 → 4` increased Adam steps (`40 → 82 → 160/update`), quadrupled collection KL (`0.014 → 0.028 → 0.055–0.057`), and pushed PPO clip fraction from `8.1%` to `15.5–17.4%` to **`37.0–37.2%`**. At four epochs, roughly 37% of sampled rows fell outside the clipping interval. Policy entropy was higher (`0.528–0.564` vs `0.341` for the baseline) and reference KL was lower (`0.45–0.48` vs `0.64`). These metrics describe how the policy changed during the runs. The sweep does not isolate which change accounted for the lower scores.

| Arm | Policy and critic metrics window | Adam steps / upd | Mean s / upd (6-slot s / upd) | Entropy | Collection KL | Critic EV | Logit z RMS | Clip fraction | Rejected steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | Updates 381–400 | `40.4` | `51.3` (`59.2`) | `0.341` | `0.0140` | `0.928` | `2.89` | `0.081` | `0` |
| 2 epochs, 1× rate | Updates 381–400 | `82.4` | `71.7` (`83.0`) | `0.386` | `0.0287` | `0.923` | `2.16` | `0.155` | `0` |
| 2 epochs, 3× rate | Updates 381–400 | `80.9` | `70.9` (`83.6`) | `0.418` | `0.0273` | `0.929` | `2.16` | `0.174` | `0` |
| 4 epochs, 1× rate | Updates 381–400 | `158.7` | `93.8` (`137.3`) | `0.528` | `0.0548` | `0.917` | `1.80` | `0.372` | `0` |
| 4 epochs, 3× rate | Updates 381–400 | `161.4` | `93.0` (`136.8`) | `0.564` | `0.0570` | `0.923` | `1.64` | `0.370` | `0` |
| 1 epoch, 4× rate\* | Updates 87–106 | `41.4` | `60.9` (`61.0`) | `0.510` | `0.0129` | `0.925` | `2.23` | `0.113` | `0` |

*Adam steps, active pace and rejected steps summarize all 400 logged updates (106 for `1 epoch, 4× rate`). The policy and critic metrics use the last 20 updates.*

*\*`1 epoch, 4× rate` stopped at update 107, so its tail window (updates 87–106) is earlier than the other five arms (updates 381–400). At matched updates 81–100, the baseline had entropy `0.416`, collection KL `0.0111`, clip fraction `0.073`, and logit z RMS `2.54` (vs `1 epoch, 4× rate` at updates 81–100: entropy `0.535`, collection KL `0.0131`, clip fraction `0.106`, logit z RMS `2.09`).*

## What they support

Because all six arms trained on a single seed (`40902`) while sharing one GPU, these results are directional evidence for prioritizing follow-up work rather than findings.

- **Four epochs degrade strength at both tested rates.** Taking four passes per rollout slowed 6-slot training by `2.3×`, drove collection KL to `4×` baseline and PPO clipping to `~37%`, and lost clearly at both equal updates (`43.2% ± 3.2` and `37.7% ± 3.2` at update 400) and matched active time (`32.0%–43.8%`).
- **Large learning-rate jumps (`3×–4×`) did not improve matched-time or endpoint play.** Combining `3×` rate with two epochs scored below parity at matched time (`47.3% ± 5.2`, `45.7% ± 4.4`) and update 400 (`48.2% ± 3.6`), and `1 epoch, 4× rate` trailed by `−5.1 ± 4.5` points at update 100 before stopping on OOM.
- **Two epochs at the baseline rate traded wall time for mid-training rollout efficiency.** It beat the baseline per rollout at updates 200 and 300 in both head-to-head and paired heuristic play, but its `1.40×–1.56×` extra learner time on this packed L40S erased that gain at matched active time (`49.6% ± 4.9`, `50.4% ± 5.2`), and the equal-update lead disappeared by update 400 (`50.4% ± 3.1`).
- **Stabilized `w384l8` (`tla-v3`) remained numerically clean across the full sweep.** Zero rejected, skipped, or nonfinite updates occurred across `2,106` delivered updates even at 4 epochs and `3×–4×` learning rates.
- **What the numbers cannot settle:** training-seed variance (only one seed ran); whether two epochs would win at matched time on less-contended or compiled CUDA hardware where learner passes take a smaller share of update time; whether an equal-update gap would reopen past update 400; whether a smaller rate bump (such as `1.5×–2×` at one epoch) helps; or which metric shift caused the 4-epoch drop.

## Recommendation

Keep one epoch at the baseline learning rate (`epochs=1`, `learning_rate_max=0.0001`, `learning_rate_scale=0.5`) as the default for freshly trained `w384l8` (`tla-v3`) self-play. Two epochs bought a mid-training advantage per rollout on one seed, but the baseline-rate arm took 40% longer to reach update 400, where its head-to-head interval spanned parity, and its scores at both comparable training times also spanned parity.

**What changes next:** drop four epochs and `3×–4×` learning-rate multipliers from future `w384l8` sweeps, and record two epochs at the baseline rate as inconclusive and four epochs and `3×–4×` rates as rejected for this regime in [`experiments/ledger.tsv`](../ledger.tsv). **What would change this recommendation:** an independently seeded multi-seed comparison showing a matched-time head-to-head advantage on the target training hardware (such as compiled CUDA with lower learner overhead), or evidence that a modest rate increase (`1.5×–2×` at one epoch) beats the baseline without adding optimizer passes.

## Caveats

- **Strongest confound — shared-GPU contention across asynchronously finishing arms:** All six arms shared one RunPod L40S. `1 epoch, 4× rate` stopped at `1.79 h`, the baseline finished at `5.70 h`, both 2-epoch arms finished at `7.88–7.97 h`, and both 4-epoch arms finished alone in a 2-slot phase (`57.2–61.2 s/update` vs `136.8–137.3 s/update` in the 6-slot phase). Whole-run pace and matched-time scores reflect changing levels of GPU contention. The six-slot phase gives the comparison with all arms sharing the GPU.
- **Single training seed:** All six arms used seed `40902`. Deal-clustered intervals describe variability across held-out deals for each checkpoint comparison. Training-seed variance remains unmeasured.
- **Repeatability of endpoint scores.** The evaluator restart produced two recorded attempts on 216 two-epoch endpoint deals. The four-game point total agreed on 206 deals and differed by one point on 10. Using the earliest completed attempt on every deal gives pooled head-to-head scores of 50.6% and 48.0% for the baseline-rate and 3×-rate arms. The reported latest-attempt scores are 50.4% and 48.2%. The largest change across these two head-to-head and two heuristic comparisons was one point in 512 games. Both attempts are recorded in `evaluation/repeated-deals.csv`.
- **Early OOM on `1 epoch, 4× rate`:** A shared-GPU memory spike (`768 MiB` requested vs `680.69 MiB` free) stopped `1 epoch, 4× rate` at update 107, restricting its evaluation to update 100.
- **Unscored games.** During training, 58 of 573,102 settled games hit the v11 permanent or stack limit and recovered through `GameErrorPolicy`. The two held-out capacity failures both occurred on FDN deal 54008, leg 1. Command replay reproduced all 60 capacity failures. A third held-out game reached its wall-clock deadline on TLA deal 40921, leg 3. Replaying its 318 committed actions reproduced the saved state digest. All three held-out games remain in the score bounds. [Permanent capacity](loopflow://manabot/task/MTG-548) · [Stack capacity](loopflow://manabot/task/MTG-584)

## Appendix

### Run ledger

Etude launched all six training runs at commit `4c4535ddb4c5839786d3f7d219eb91be1249de25` (UTC 2026-12-04). Etude confirmed that rental `rp-l40s-s6-6e4cb9c80e7d` ended at 12:04 UTC. The 12:08 UTC launcher read estimated USD 10.84 against the USD 15 cap and attributed the following cost to each run. All 105 evaluation runs ran from the same commit (`4c4535ddb4c5839786d3f7d219eb91be1249de25`) on owned `mini-r2` at `USD 0.00` rental cost (enumerated in `evaluation/evaluation-runs.csv`).

| Etude run ID | Commit | Arm | Status | Completed training games (recovered) | Launcher cost (USD) |
| --- | --- | --- | --- | ---: | ---: |
| `tla_fdn_epoch_bracket/ep1-lr1@40902` | `4c4535ddb4` | 1 epoch, 1× rate (baseline) | Succeeded, u400 | `108,447` (`6`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep2-lr1@40902` | `4c4535ddb4` | 2 epochs, 1× rate | Succeeded, u400 | `108,477` (`15`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep4-lr1@40902` | `4c4535ddb4` | 4 epochs, 1× rate | Succeeded, u400 | `109,011` (`4`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep1-lr4@40902` | `4c4535ddb4` | 1 epoch, 4× rate | Failed at u107 (CUDA OOM), u100 available | `29,156` (`3`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep2-lr3@40902` | `4c4535ddb4` | 2 epochs, 3× rate | Succeeded, u400 | `109,014` (`6`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep4-lr3@40902` | `4c4535ddb4` | 4 epochs, 3× rate | Succeeded, u400 | `108,939` (`24`) | `~1.8073` |

### Evaluation delivery and artifact summary

- **Coverage.** The 21 checkpoints supplied 3,456 unique deals across 92 benchmark schedules. Sixty-four deals from the one-epoch, 4×-rate arm at update 100 appear in both equal-update and matched-time comparisons, giving 3,520 rows in `deals.csv`. All four legs have a recorded outcome on every deal. All four legs scored on 3,453 deals. The remaining three deals each had one unscored leg. The evaluation ledger lists 105 Etude evaluation runs, including 101 that supply the counted deals. Each evaluation run ID is the experiment prefix `tla_fdn_epoch_bracket/` followed by the `run` column in `evaluation/evaluation-runs.csv`.
- **Published artifacts (`experiments/data/mtg696/`):** Endpoint checkpoints (`00000400-raw.safetensors`, plus `00000100-raw.safetensors` for `ep1-lr4`), per-update training health (`training-health.csv`), game counts (`training-game-counts.json`), non-completed attempts and Command replay receipts (`noncompleted-attempts.jsonl`, `replay-results.jsonl`, `replayed-commands.jsonl.gz`), evaluation tables (`evaluation/deals.csv`, `evaluation/evaluation-runs.csv`, `evaluation/game-outcomes.csv`, `evaluation/repeated-deals.csv`), held-out game records, Commands and replay receipts (`evaluation-failures/`), and the summary chart (`epochs_lr_bracket.svg`). Indexed in [Artifact manifest](../data.manifest.json).

### Pinned commits and inputs

- Branch base commit: `6e4efc10a81ff04e11ec97bc6a387b9dffc752bc`
- Validated design commit: `5786ee7f229b5a410d45f5686722ca151ed76071`
- Budget-hold commit: `ab22b0c599b5d6c41a7ec349b045324f76075377`
- Launched training and evaluation commit: `4c4535ddb4c5839786d3f7d219eb91be1249de25`
- TLA trophy corpus (`experiments/data/mtg409/pools-v2/corpus.json`, 17,321,701 bytes; 7,859 playable train / 873 playable held-out): SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`
- FDN trophy corpus (`experiments/data/mtg540/pools-v1/corpus.json`, 30,594,096 bytes; 14,899 playable train / 1,655 playable held-out): SHA-256 `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`

### Dated change log

**2026-12-04 UTC — launch held before rental.** Etude validated all six arms at `5786ee7f229b5a410d45f5686722ca151ed76071` and listed no existing runs for `tla_fdn_epoch_bracket`. The mini-heart launcher database was compatible with SDK 0.5.3. MTG-696 omits the amount of the weekly RunPod cap, and the launcher's spending limits are per experiment. The remaining weekly allowance could not be verified. At that point no rental had started, and Etude had assigned no run IDs or incurred any spend.

**2026-12-04 UTC — evaluation scheduling verified offline.** Equal-update and matched-time evaluations now enter the schedule independently as their checkpoint pairs become available. Both comparisons reuse the same crossed-deal results when their checkpoints coincide.

**2026-12-04 UTC — rental window shortened.** The six-slot target was registered and the USD 15 experiment ceiling set. Etude quoted the L40S at USD 1.09/hour and refused 14 hours under the per-arm caps. The next quote uses 13 hours with the same update target and comparisons.

**2026-12-04 UTC — all six arms admitted.** Etude quoted USD 14.44 for one shared rental. The first submission expired during Git source preparation, before any run was recorded. The second submission reused local Git objects and admitted the same commit on all six slots. [Etude source-preparation defect](loopflow://etude/task/4b04c7)

**2026-12-04 UTC — first failure replays.** The first ledger read covered updates 8–21, depending on arm. All 18 recovered games replayed to the recorded decision and error using semantic Commands. Four exceeded 32 stack rows and 14 exceeded 96 permanent rows. [Stack capacity](loopflow://manabot/task/MTG-584) · [Permanent capacity](loopflow://manabot/task/MTG-548)

**2026-12-04 03:24 UTC — one-epoch, 4× rate arm stopped.** The learner requested 768 MiB while the shared GPU had 680.69 MiB free in the fact encoder. This limits the arm’s comparison to update 100. The launcher recorded update 107. Delivered metrics through update 106 and all three recovered games in its delivered ledger are available under `experiments/data/mtg696/ep1-lr4/`. The three Command replays matched the original errors (two permanent overflows and one stack overflow).

**2026-12-04 03:30 UTC — evaluation resumed on the owned mini.** Disk exhaustion interrupted the two-worker pass. R2 retained all 32 control FDN deals and 15 of 32 control TLA deals at update 100. Etude resumed outstanding evaluations with one Metal worker from the launch checkout.

**2026-12-04 07:21 UTC — control reached update 400.** The training ledger contains 108,447 completed games and six recovered observation-capacity failures. All six Command replays reproduced the recorded decision and error. Across 400 delivered updates, the control averaged 51.3 active seconds per update and recorded zero rejected steps, skipped steps or nonfinite values. The endpoint policy, health rows, counts and failure evidence are published under `experiments/data/mtg696/ep1-lr1/`.

**2026-12-04 09:37 UTC — both two-epoch arms reached update 400.** The baseline-rate arm averaged 71.7 active seconds per update and completed 108,477 games. The 3× rate arm averaged 70.9 seconds and completed 109,014 games. All 21 recovered failures reproduced on Command replay (19 permanent overflows and two stack overflows). Neither arm recorded a rejected step or nonfinite value. Endpoint policies and per-update health are published under `experiments/data/mtg696/`.

**2026-12-04 UTC — first held-out game failure.** At update 300, `ep2-lr1` earned 60 points in 127 scored FDN games against native-v4. One scheduled game failed, leaving the score bounded by 60–61 points out of 128 (46.9–47.7%). On deal 54008, leg 1, the Command replay matched the decision at action index 209 and reproduced 129 permanents against a limit of 96. The original game, Commands and replay receipt are published under `experiments/data/mtg696/evaluation-failures/`. [Permanent capacity](loopflow://manabot/task/MTG-548)

**2026-12-04 12:04 UTC — training ended.** Both four-epoch arms reached update 400. Across the six original attempts, 573,044 training games completed. All 58 recovered failures reproduced at the recorded decision with the same error (47 permanent overflows, 11 stack overflows). Etude reported the shared rental deleted at 12:04 UTC, and RunPod inventory confirmed its pod was absent. Held-out scoring continued on the owned mini.

**2026-12-04 14:00 UTC — evaluation delivery interrupted.** The owned mini became unreachable over its LAN and Tailscale addresses during endpoint scoring. R2 retained the run ledger, per-game outcomes and comparisons through the last delivered blocks. Per-deal coverage and scores, per-game evidence references, and all evaluation run IDs are published under `experiments/data/mtg696/evaluation/`. [Artifact manifest](../data.manifest.json)

**2026-12-04 18:23 UTC — evaluation resumed on mini-r2.** The restored launch checkout recovered 64 four-epoch update-200 deals from the Mini’s local Etude records. Etude assigned the other 999 deals to one Metal worker. After 40 more deals, the worker and a concurrent evaluation each occupied 10.4 GiB on the 16 GiB host. Etude saved the pass and resumed the remaining 959 deals with the worker’s MLX buffer cache capped at 128 MiB.

**2026-12-04 UTC — original deal records recovered.** Ten partially delivered tournaments also held 231 completed deals in local Etude blocks that the reboot left unsealed. Resuming from R2 assigned new evaluation run IDs to the outstanding subsets. Etude recovered the original records and evidence from the old run directories. The resumed passes played 216 two-epoch endpoint deals twice. The remaining 15 four-epoch update-200 deals were recovered before their next pass. Its latest completed record per environment and match determines the reported score. [Etude evaluation recovery](loopflow://etude/task/a3689f)

**2026-12-04 UTC — held-out deadline.** The four-epoch baseline-rate arm against control at equal update 200 timed out on TLA deal 40921, leg 3. All 318 committed actions replayed as Commands to the saved state digest. The wall-clock deadline left the game unscored.

**2026-12-04 UTC — SSH disconnect during four-epoch scoring.** Etude retained 176 of the 640 remaining deals. Syncing the saved blocks brought R2 coverage to 2,992 of 3,456. The Mini resumed the last 464 deals from the same commit with a local log and the same MLX cache limit.

**2026-12-04 23:56 UTC — evaluation complete.** R2 holds all 13,824 scheduled game outcomes. The final pass delivered 464 four-epoch deals on mini-r2 at USD 0 additional rental cost. On FDN deal 54008, leg 1, the four-epoch 3×-rate endpoint reached 136 permanents against a limit of 96 at action index 118. Its Command replay reproduced the decision frame and error. [Permanent capacity](loopflow://manabot/task/MTG-548)
