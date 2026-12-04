# Epochs and learning rate on 50/50 TLA+FDN w384l8

**Exploratory.** This single-seed screen (seed `40902`) tests whether taking more optimizer passes per rollout (`epochs`) or scaling the learning rate speeds up a freshly trained `w384l8` (`tla-v3`) on 50/50 TLA+FDN self-play. These numbers are directional and are not cited as findings.

**What was learned:** Doubling optimizer passes at the baseline learning rate (`2 epochs, 1× rate`) clearly improved playing strength per rollout through update 300 — winning **`56.6% ± 4.9`** (`+6.6 pts`) at update 200 and **`54.7% ± 4.6`** (`+4.7 pts`) at update 300 head-to-head against the 1-epoch baseline across both sets pooled (64 crossed deals, 256 games per point), and gaining `+8.6` to `+9.4 pts` paired against `native-v4`. However, doubling passes added `+40%` to `+56%` active wall time under matched GPU contention (`83.0 s` vs `59.2 s/update` with 6 slots active; `13,600` vs `19,000 games/hour` overall), erasing the advantage per GPU-hour: at matched active time, `2 epochs, 1× rate` broke even against the baseline (`49.6% ± 4.9` at ~4.3 h; `50.4% ± 5.2` at ~6.0 h). Raising the learning rate (`3×`–`4×`) did not improve on `1×` and trailed at matched time (`44.9% ± 4.5` for `1 epoch, 4× rate` at update 100 before a CUDA OOM stopped it at update 107; `45.7% ± 4.4` for `2 epochs, 3× rate` at ~6.0 h). Pushing to **4 epochs** clearly bracketed the stability ceiling: both 4-epoch arms stayed numerically finite (zero rejected steps across all 2,106 logged updates), but quadrupled per-rollout KL (`0.055–0.057` vs `0.014`) and PPO clip fraction (`37%` vs `8.1%`) and lost head-to-head even at equal updates (`43.4% ± 5.0` and `44.9% ± 4.9` at update 100; `40.6% ± 5.0` for `4 epochs, 3× rate` at update 200). **What changes next:** Keep `1 epoch, 1× rate` as the standing shared-GPU default, drop 4 epochs and `3×`–`4×` learning rates, and only revisit `2 epochs, 1× rate` in a multi-seed check after finishing the interrupted update-400 evaluations or on hardware where collection dominates update time.

## Question

Does increasing optimizer epochs per rollout, scaling the learning rate, or combining both let a freshly trained `w384l8` (`tla-v3`) beat the 1-epoch baseline sooner on held-out TLA and FDN — per collected rollout and per active GPU-hour — when each seat trains on a 50/50 mixture of both sets?

Packing `tla-v3` updates into `minibatch_rows=256` cuts Adam steps per rollout roughly `4.8×` (`~40` steps/update vs `~215` in smaller-minibatch runs). Taking more passes (`epochs`) recovers optimizer steps at the cost of extra learner time per update; raising the learning rate increases step size at zero extra wall time; combining both brackets where learning accelerates versus where damped-KL updates over-step. Because this is an exploratory single-seed screen, it declares no pre-committed threshold or finding claim.

## Method

All six arms are defined in [`experiments/tla_fdn_epoch_bracket.py`](../tla_fdn_epoch_bracket.py) (validated at `5786ee7f22`, launched at `4c4535ddb4`). Every arm trained from scratch on shared seed `40902` targeting 400 updates (`~108,500–109,000` completed games per 400-update arm) using the stabilized `tla-v3` stack: `w384l8` (`hidden_dim=384`, 8 attention layers, 6 heads, FFN 1536, `focus_film=True`, `stream_norm=True`, `attention_qk_norm=True`, `value_aggregation="masked_mean"`), `bf16` CUDA precision, observation v11 (`max_facts=2048`), `DampedPolicyLearning` (`tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`, `logit_z_loss=1e-4`, `IterationSchedule(steps=2000, reference_steps=10000)`), `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, and raw checkpoints every 100 updates.

Scaling `learning_rate_max` alone would decay back toward `0.0001` by update 400 under `min(lr_max, lr_scale / pos^1.1)`. Every rate multiplier therefore scales both the cap and the decaying numerator proportionally so each arm holds its target rate through update 400.

| Arm | Epochs | Learning rate (u1–u400) | Decaying numerator | Nominal displacement vs baseline |
| --- | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | 1 | `0.0001` | `0.5` | `1×` |
| 2 epochs, 1× rate | 2 | `0.0001` | `0.5` | `2×` |
| 4 epochs, 1× rate | 4 | `0.0001` | `0.5` | `4×` |
| 1 epoch, 4× rate | 1 | `0.0004` | `2.0` | `4×` |
| 2 epochs, 3× rate | 2 | `0.0003` | `1.5` | `6×` |
| 4 epochs, 3× rate | 4 | `0.0003` | `1.5` | `12×` |

**Confound separation and cost accounting:**

- *Learned skill vs deck strength and seat order:* held-out evaluation draws disjoint deck pools from 873 playable held-out TLA pools and 1,655 playable held-out FDN pools with closed decklists. Every deal plays all four crossed games (both decks × both seats), using the same 32 deals (128 games) per set at updates 100–300 and 64 deals (256 games) per set at update 400. Intervals are two-sided 95% deal-clustered t-intervals (`df = 31` per set, `df = 63` pooled across FDN+TLA).
- *Rules changes and exposure:* all six arms share one engine and training commit (`4c4535ddb4`), v11 observation layout, seed `40902`, from-scratch initialization, and a 50/50 per-seat group-balanced training roster (7,859 playable TLA pools and 14,899 playable FDN pools). Head-to-head matches separate rollout efficiency (**equal updates**) from wall-clock efficiency (**matched active time**, pairing each candidate milestone with the nearest baseline milestone within 15% relative active time, `abs(a - b) / max(a, b) <= 0.15`).
- *Policy-only compute vs search:* every evaluation plays raw policy checkpoints in `bf16` with zero search on owned `mini-r2` (`USD 0.00` evaluation spend), against `native-v4` and head-to-head against the baseline.
- *Missing games and cost beside strength:* missing or undelivered games stay in every full-schedule denominator as missing (bounding scores between `[points / scheduled, (points + missing) / scheduled]`) — never zero, never dropped. Training ran across six concurrent slots on one RunPod L40S (`USD 10.84` launcher-estimated total across the six arms, `~$1.81` attributed per arm, under the `USD 15` cap).

## Results

Five arms completed all 400 updates; `1 epoch, 4× rate` delivered its update-100 checkpoint before a CUDA OOM stopped it at update 107. Evaluation delivery from the owned mini was interrupted at 14:00 UTC after delivering `2,393` of `3,456` unique scheduled deals (`9,571` valid scored games and `1` reproduced observation-capacity crash; `1,063` deals remain pending, mostly update-400 and later 4-epoch milestones). All eight eligible matched-time comparisons are **100% complete** (`64/64` deals, `256` games each).

![Held-out head-to-head vs 1-epoch baseline at equal updates and matched active time](../data/mtg696/epochs_lr_bracket.svg)

### 1. Does taking more epochs or raising learning rate beat the baseline per rollout (equal updates)?

**Yes for 2 epochs; no for 4 epochs or 4× learning rate.** Through update 300, both two-epoch arms consistently beat the 1-epoch baseline head-to-head on both sets, with the clearest edge on FDN: `2 epochs, 1× rate` scored **`56.6% ± 4.9`** (`+6.6 pts`, 95% CI `[51.8%, 61.5%]`) at update 200 and **`54.7% ± 4.6`** (`+4.7 pts`, `[50.1%, 59.3%]`) at update 300 pooled across both sets, while `2 epochs, 3× rate` scored **`54.3% ± 4.7`** at update 200 and **`55.1% ± 5.1`** (`+5.1 pts`, `[50.0%, 60.2%]`) at update 300. By contrast, `1 epoch, 4× rate` lost at update 100 (**`44.9% ± 4.5`**, `−5.1 pts`), `4 epochs, 1× rate` lost at update 100 (**`43.4% ± 5.0`**, `−6.6 pts`), and `4 epochs, 3× rate` fell from **`44.9% ± 4.9`** at update 100 to **`40.6% ± 5.0`** (`−9.4 pts`) at update 200. Update-400 head-to-head coverage for the two-epoch arms was interrupted mid-pass, leaving full-schedule bounds spanning 50% (observed delivered deals were near parity: `52.0%` FDN / `49.3%` TLA for `2 epochs, 1× rate`; `47.0%` FDN / `48.2%` TLA for `2 epochs, 3× rate`).

| Arm | Active speed (mean; 6-slot phase) | Active time to u400 | H2H vs baseline, u100 (FDN / TLA · pooled) | H2H vs baseline, u200 (FDN / TLA · pooled) | H2H vs baseline, u300 (FDN / TLA · pooled) | H2H vs baseline, u400 (delivered · full-schedule bounds) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | `19.0k g/h` · `51.3 s/upd` (`59.2 s`) | `5.70 h` | `50.0%` (ref) | `50.0%` (ref) | `50.0%` (ref) | `50.0%` (ref) |
| 2 epochs, 1× rate | `13.6k g/h` · `71.7 s/upd` (`83.0 s`) | `7.97 h` | `53.9 / 52.3` · **`53.1% ± 4.4`** | `60.9 / 52.3` · **`56.6% ± 4.9`** | `58.6 / 50.8` · **`54.7% ± 4.6`** | FDN `50/64d` (`[40.6, 62.5%]`) · TLA `37/64d` (`[28.5, 70.7%]`) |
| 2 epochs, 3× rate | `13.8k g/h` · `70.9 s/upd` (`83.6 s`) | `7.88 h` | `55.5 / 53.1` · **`54.3% ± 4.7`** | `56.2 / 52.3` · **`54.3% ± 4.7`** | `58.6 / 51.6` · **`55.1% ± 5.1`** | FDN `33/64d` (`[24.2, 72.7%]`) · TLA `56/64d` (`[42.2, 54.7%]`) |
| 1 epoch, 4× rate | `16.3k g/h` · `60.9 s/upd` (`61.0 s`) | stopped u107 (`1.79 h`) | `41.4 / 48.4` · **`44.9% ± 4.5`** | — | — | — |
| 4 epochs, 1× rate | `10.5k g/h` · `93.8 s/upd` (`137.3 s`) | `10.42 h` | `42.2 / 44.5` · **`43.4% ± 5.0`** | FDN `22/32d` (`[33.6, 64.8%]`) · TLA `27/32d` (`[39.1, 54.7%]`) | pending | pending |
| 4 epochs, 3× rate | `10.5k g/h` · `93.0 s/upd` (`136.8 s`) | `10.34 h` | `45.3 / 44.5` · **`44.9% ± 4.9`** | `42.2 / 39.1` · **`40.6% ± 5.0`** | pending | pending |

*Complete cells use 32 deals (128 games) per set and 64 deals (256 games) pooled (`±` is 95% deal-clustered half-width; zero missing games in all complete cells). Partial cells report delivered deals and exact `[min, max]` bounds over the full 32- or 64-deal schedule.*

### 2. Does any arm beat the baseline per active GPU-hour (matched active time)?

**No — none of the five candidates beat the 1-epoch baseline at matched active training time.** Once extra optimizer time is priced in, `2 epochs, 1× rate` sat right on the 50% parity line: **`49.6% ± 4.9`** (`−0.4 pts`, 95% CI `[44.7%, 54.5%]`) at update 200 (`4.37 h`) against baseline update 300 (`4.21 h`), and **`50.4% ± 5.2`** (`+0.4 pts`, `[45.2%, 55.5%]`) at update 300 (`6.32 h`) against baseline update 400 (`5.70 h`) — even though `2 epochs, 1× rate` had spent `+11.0%` more active hours at that point. Adding `3×` learning rate on top of 2 epochs dropped matched-time play below parity (**`45.7% ± 4.4`**, `−4.3 pts` at ~6.0 h), `1 epoch, 4× rate` lost by `−5.1 ± 4.5 pts` at ~1.7 h, and 4 epochs fell steeply behind (**`43.8% ± 5.5`** for `1×` rate at ~3.5 h; **`37.9% ± 5.8`** and **`32.0% ± 4.8`** for `3×` rate at ~3.4 h and ~6.3 h).

Separating the shared-GPU run by concurrent slot count explains why 2 epochs could not keep its equal-update lead per hour: during the **6-slot phase** (first `1.65 h`, all six learners active), `2 epochs` took `83.0–83.6 s/update` (`1.40×–1.41×` the baseline's `59.2 s/update`) and `4 epochs` took `136.8–137.3 s/update` (`2.31×–2.32×`); during the **5-slot phase** (`1.75–5.6 h`), `2 epochs, 1× rate` took `75.5 s/update` (`1.56×` the baseline's `48.4 s/update`). That `~40%–56%` wall-time surcharge matched the `~1.33×` update speedup (u300 matching baseline u400).

| Arm | Candidate milestone (active time) | Matched baseline (active time, Δt) | FDN H2H (32 deals) | TLA H2H (32 deals) | Pooled H2H (64 deals, 256 games) |
| --- | --- | --- | ---: | ---: | ---: |
| 1 epoch, 4× rate | u100 (`1.69 h`) | u100 (`1.65 h`, `+2.9%`) | `41.4% ± 6.3` | `48.4% ± 6.5` | **`44.9% ± 4.5`** (`−5.1 pts`) |
| 2 epochs, 1× rate | u200 (`4.37 h`) | u300 (`4.21 h`, `+3.9%`) | `53.9% ± 6.9` | `45.3% ± 7.0` | **`49.6% ± 4.9`** (`−0.4 pts`) |
| 2 epochs, 1× rate | u300 (`6.32 h`) | u400 (`5.70 h`, `+11.0%`) | `51.6% ± 7.6` | `49.2% ± 7.4` | **`50.4% ± 5.2`** (`+0.4 pts`) |
| 2 epochs, 3× rate | u200 (`4.14 h`) | u300 (`4.21 h`, `−1.6%`) | `47.7% ± 7.0` | `46.9% ± 8.2` | **`47.3% ± 5.2`** (`−2.7 pts`) |
| 2 epochs, 3× rate | u300 (`6.12 h`) | u400 (`5.70 h`, `+7.4%`) | `45.3% ± 5.8` | `46.1% ± 6.9` | **`45.7% ± 4.4`** (`−4.3 pts`) |
| 4 epochs, 1× rate | u100 (`3.50 h`) | u200 (`2.99 h`, `+17.1%`) | `49.2% ± 7.1` | `38.3% ± 8.2` | **`43.8% ± 5.5`** (`−6.2 pts`) |
| 4 epochs, 3× rate | u100 (`3.41 h`) | u200 (`2.99 h`, `+14.1%`) | `39.8% ± 8.5` | `35.9% ± 8.2` | **`37.9% ± 5.8`** (`−12.1 pts`) |
| 4 epochs, 3× rate | u200 (`6.31 h`) | u400 (`5.70 h`, `+10.8%`) | `34.4% ± 6.4` | `29.7% ± 7.4` | **`32.0% ± 4.8`** (`−18.0 pts`) |

*All eight eligible matched-time pairs within the 15% relative-time rule (`abs(a - b) / max(a, b) <= 0.15`) are 100% complete with zero missing games.*

### 3. How did each arm progress against the `native-v4` heuristic?

**Heuristic scores confirm the exact same ranking as head-to-head play.** The 1-epoch baseline climbed steadily from `24.6% ± 5.2` pooled at update 100 to **`44.3% ± 3.8`** at update 400 (`48.0% ± 4.9` on FDN, `40.6% ± 5.9` on TLA; `123` and `104` points out of `256`). At equal updates, `2 epochs, 1× rate` pulled ahead by **`+9.4 ± 5.5 pts`** paired at update 200 (`41.8%` vs `32.4%` pooled) and **`+8.6` to `+9.0 ± 6.4 pts`** paired at update 300 (`44.5–44.9%` vs `35.9%` pooled, keeping one crashed FDN leg in the denominator) — reaching baseline update-400 heuristic strength (`44.3%`) at update 300, again at `6.32 h` vs `5.70 h`. Meanwhile `4 epochs, 3× rate` trailed the baseline by `−5.9 ± 5.3 pts` at update 100 and `−5.5 ± 4.8 pts` at update 200.

| Arm | Update 100 (FDN / TLA) | Update 200 (FDN / TLA) | Update 300 (FDN / TLA) | Update 400 (FDN / TLA) |
| --- | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | `28.1 ± 6.8` / `21.1 ± 8.0` | `34.4 ± 7.1` / `30.5 ± 8.5` | `41.4 ± 8.4` / `30.5 ± 8.2` | `48.0 ± 4.9` / `40.6 ± 5.9` |
| 2 epochs, 1× rate | `30.5 ± 8.5` / `26.6 ± 7.9` | `46.9 ± 7.1` / `36.7 ± 7.2` | `46.9–47.7`\* / `42.2 ± 7.7` | `27/64d` (`[21.9, 79.7%]`) / `34/64d` (`[21.9, 68.8%]`) |
| 2 epochs, 3× rate | `32.0 ± 8.9` / `25.0 ± 7.6` | `45.3 ± 9.0` / `30.5 ± 7.1` | `43.0 ± 8.0` / `37.5 ± 9.2` | `28/64d` (`[24.6, 80.9%]`) / `31/64d` (`[19.1, 70.7%]`) |
| 1 epoch, 4× rate | `24.2 ± 7.1` / `20.3 ± 7.0` | — | — | — |
| 4 epochs, 1× rate | `31.2 ± 8.6` / `19.5 ± 7.5` | pending / pending | pending / pending | pending / pending |
| 4 epochs, 3× rate | `25.0 ± 7.2` / `12.5 ± 6.5` | `31.2 ± 8.3` / `22.7 ± 6.2` | pending / pending | pending / pending |

*\*At update 300, `2 epochs, 1× rate` scored `60` points in `127` valid FDN games with `1` crashed game (deal `54008`, leg `1`, permanent overflow `129 > 96`), bounding its full 128-game score to `[46.9%, 47.7%]` (`± 8.4–8.5` deal-clustered).*

### 4. Why did four epochs degrade while staying numerically stable?

**Four epochs over-stepped the damped-KL trust region without triggering numerical faults.** Across all `2,106` delivered updates in all six arms, there were **zero** rejected steps, skipped steps, nonfinite values, legal-probability underflows, or empty actor batches. `attention_qk_norm` and `logit_z_loss=1e-4` kept logits bounded (logit z RMS fell from `2.89` at 1 epoch to `1.64–1.80` at 4 epochs) and critic explained variance stayed high (`0.917–0.929`). Instead, increasing epochs from `1 → 2 → 4` scaled Adam steps (`40 → 82 → 160/update`), quadrupled collection KL (`0.014 → 0.028 → 0.055–0.057`), and pushed PPO clip fraction from `8.1%` to `15.5–17.4%` to **`37.0–37.2%`**. With more than a third of updates clipped, policy entropy stayed elevated (`0.528–0.564` vs `0.341` for baseline) and reference KL stayed lower (`0.45–0.48` vs `0.64`), matching the drop in playing strength. Raising the learning rate `3×` barely moved KL or clip fraction at a fixed epoch count — epoch count dominated trust-region pressure.

| Arm | Metrics window | Adam steps / upd | Mean s / upd (6-slot s / upd) | Entropy | Collection KL | Critic EV | Logit z RMS | Clip fraction | Rejected steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (baseline) | u381–400 (`400` rows) | `40.4` | `51.3` (`59.2`) | `0.341` | `0.0140` | `0.928` | `2.89` | `0.081` | `0` |
| 2 epochs, 1× rate | u381–400 (`400` rows) | `82.4` | `71.7` (`83.0`) | `0.386` | `0.0287` | `0.923` | `2.16` | `0.155` | `0` |
| 2 epochs, 3× rate | u381–400 (`400` rows) | `80.9` | `70.9` (`83.6`) | `0.418` | `0.0273` | `0.929` | `2.16` | `0.174` | `0` |
| 4 epochs, 1× rate | u381–400 (`400` rows) | `158.7` | `93.8` (`137.3`) | `0.528` | `0.0548` | `0.917` | `1.80` | `0.372` | `0` |
| 4 epochs, 3× rate | u381–400 (`400` rows) | `161.4` | `93.0` (`136.8`) | `0.564` | `0.0570` | `0.923` | `1.64` | `0.370` | `0` |
| 1 epoch, 4× rate\* | u87–106 (`106` rows) | `41.4` | `60.9` (`61.0`) | `0.510` | `0.0129` | `0.925` | `2.23` | `0.113` | `0` |

*\*`1 epoch, 4× rate` stopped at update 107, so its tail window (`u87–106`) is earlier than the other five arms (`u381–400`). At matched updates `u81–100`, the baseline had entropy `0.416`, collection KL `0.0111`, clip fraction `0.073`, and logit z RMS `2.54` (vs `1 epoch, 4× rate` at `u81–100`: entropy `0.535`, collection KL `0.0131`, clip fraction `0.106`, logit z RMS `2.09`).*

## What this supports

- **Directional rollout-efficiency gain at 2 epochs (exploratory):** Taking `2 epochs` at the baseline learning rate improved equal-update head-to-head play (`+4.7` to `+6.6 pts` pooled across updates 200–300) and heuristic play (`+8.6` to `+9.4 pts` paired) without numerical instability — echoing the earlier float32 `w160l8` screen ([tla_learning_utilization.md](tla_learning_utilization.md)).
- **No wall-clock win on a packed L40S:** Even with `minibatch_rows=256` cutting Adam steps to `~40/update`, learner passes remain expensive enough on a 6-slot L40S that `2 epochs` adds `+40%–56%` active time per update and lands at parity (`49.6%`, `50.4%`) per GPU-hour.
- **Clear upper bracket at 4 epochs and `3×`–`4×` learning rate:** Pushing to 4 epochs saturates clipping (`37%`) and degrades strength both per rollout and per hour; scaling the learning rate `3×`–`4×` offered no gain over `1×` and hurt at matched time.
- **What these runs cannot settle:** Cross-seed variance (only seed `40902` ran), full update-400 equal-update separation for `2 epochs` (`1,063` deals still pending from the interrupted mini pass), whether `2 epochs` pulls ahead per hour on hardware with much higher learner-to-collector speed ratio, or whether `1 epoch, 4× rate` recovers after update 100 (stopped by OOM at update 107).

## Recommendation

1. **Keep `1 epoch, 1× rate` (`learning_rate_max=1e-4`, `learning_rate_scale=0.5`) as the standing `tla-v3` default.** None of the five alternatives beat it per active GPU-hour, and `2 epochs, 1× rate` needed `+40%–56%` more wall time per update under matched GPU contention just to break even.
2. **Drop `4 epochs` and `3×`–`4×` learning-rate scaling.** Both were cleanly bracketed below baseline at equal time (`32.0%–45.7%`), and `4 epochs` lost even at equal updates (`40.6%–44.9%`).
3. **What would change this recommendation:** Keep `2 epochs, 1× rate` as the sole candidate for follow-up if (a) finishing the pending update-400 deals after the owned mini reconnects reveals a widening equal-update margin, or (b) a future backend/hardware profile cuts learner step share so a second pass costs well under `+40%` wall time. Any promotion check should use at least three independent training seeds and measure contention-free step time.

## Caveats

- **Strongest confound — shared-GPU contention across asynchronously finishing arms:** All six arms shared one RunPod L40S. `1 epoch, 4× rate` stopped at `1.79 h`, the baseline finished at `5.70 h`, both 2-epoch arms finished at `7.88–7.97 h`, and both 4-epoch arms finished alone in a 2-slot phase (`57.2–61.2 s/update` vs `136.8–137.3 s/update` in the 6-slot phase). Whole-run mean `s/update` therefore understates the true packed-GPU cost of slower arms, and matched-time comparisons reflect mixed contention regimes (which makes `2 epochs, 1× rate` breaking even despite slightly favorable late-run contention even less likely to hide a wall-clock win).
- **Single training seed:** All six arms used seed `40902`. Deal-clustered intervals capture held-out game variance for these six checkpoints, not seed-to-seed training variance.
- **Interrupted evaluation delivery:** The owned mini went unreachable at `14:00 UTC`, leaving `1,063` of `3,456` unique scheduled deals pending (`u400` for both 2-epoch arms and `u200–u400` for the 4-epoch arms). All eight matched-time comparisons are complete.
- **Early OOM on `1 epoch, 4× rate`:** A shared-GPU memory spike (`768 MiB` requested vs `680.69 MiB` free) stopped `1 epoch, 4× rate` at update 107, restricting its evaluation to update 100.
- **Observation-capacity failures:** `58` of `573,102` settled training games (`0.01%`, recovered via `GameErrorPolicy`) and `1` of `9,572` delivered held-out evaluation games (`2 epochs, 1× rate` u300 FDN deal `54008`, leg `1`, kept in the denominator above) hit v11 permanent (`>96`) or stack (`>32`) limits. All `59` failures reproduced on Command replay.

## Appendix

### Run ledger

Etude launched these run IDs at commit `4c4535ddb4c5839786d3f7d219eb91be1249de25` (UTC 2026-12-04). Etude confirmed that rental `rp-l40s-s6-6e4cb9c80e7d` ended at 12:04 UTC. The 12:08 UTC launcher read estimated USD 10.84 against the USD 15 cap and attributed the following cost to each run.

| Etude run ID | Arm | Status | Completed training games (recovered) | Launcher cost (USD) |
| --- | --- | --- | ---: | ---: |
| `tla_fdn_epoch_bracket/ep1-lr1@40902` | 1 epoch, 1× rate (baseline) | Succeeded, u400 | `108,447` (`6`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep2-lr1@40902` | 2 epochs, 1× rate | Succeeded, u400 | `108,477` (`15`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep4-lr1@40902` | 4 epochs, 1× rate | Succeeded, u400 | `109,011` (`4`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep1-lr4@40902` | 1 epoch, 4× rate | Failed at u107 (CUDA OOM), u100 available | `29,156` (`3`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep2-lr3@40902` | 2 epochs, 3× rate | Succeeded, u400 | `109,014` (`6`) | `~1.8073` |
| `tla_fdn_epoch_bracket/ep4-lr3@40902` | 4 epochs, 3× rate | Succeeded, u400 | `108,939` (`24`) | `~1.8073` |

### Evaluation delivery and artifact summary

- **Scheduled vs delivered:** `21` available checkpoints schedule `3,456` unique crossed deals (`13,824` games; `64` deals for `ep1-lr4` u100 satisfy both equal-update and matched-time comparisons, giving `3,520` rows in `deals.csv`). The latest R2 delivery at `13:58 UTC` covers `2,393` unique deals (`2,392` complete + `1` partial), `9,571` valid scored games, and `1` reproduced crash; `1,063` unique deals await delivery.
- **Published artifacts (`experiments/data/mtg696/`):** Endpoint checkpoints (`00000400-raw.safetensors`, plus `00000100-raw.safetensors` for `ep1-lr4`), per-update training health (`training-health.csv`), game counts (`training-game-counts.json`), non-completed attempts and Command replay receipts (`noncompleted-attempts.jsonl`, `replay-results.jsonl`, `replayed-commands.jsonl.gz`), evaluation tables (`evaluation/deals.csv`, `evaluation/evaluation-runs.csv`, `evaluation/game-outcomes.csv`), the held-out failure receipt (`evaluation-failures/`), and the summary chart (`epochs_lr_bracket.svg`). Indexed in [Artifact manifest](../data.manifest.json).

### Pinned commits and inputs

- Branch base commit: `6e4efc10a81ff04e11ec97bc6a387b9dffc752bc`
- Validated design commit: `5786ee7f229b5a410d45f5686722ca151ed76071`
- Budget-hold commit: `ab22b0c599b5d6c41a7ec349b045324f76075377`
- Launched training and evaluation commit: `4c4535ddb4c5839786d3f7d219eb91be1249de25`
- TLA trophy corpus (`experiments/data/mtg409/pools-v2/corpus.json`, 17,321,701 bytes; 7,859 playable train / 873 playable held-out): SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`
- FDN trophy corpus (`experiments/data/mtg540/pools-v1/corpus.json`, 30,594,096 bytes; 14,899 playable train / 1,655 playable held-out): SHA-256 `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`

### Dated change log

**2026-12-04 UTC — launch held before rental.** Etude validated all six arms at `5786ee7f229b5a410d45f5686722ca151ed76071` and listed no existing runs for `tla_fdn_epoch_bracket`. The mini-heart launcher database was compatible with SDK 0.5.3. MTG-696 omits the amount of the weekly RunPod cap, and the launcher's spending limits are per experiment. The remaining weekly allowance could not be verified. No rental started, no run IDs were assigned, and all checkpoint evaluations remain pending. Experiment spend was USD 0.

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
