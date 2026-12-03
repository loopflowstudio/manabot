# Value-Head ($V$) Calibration, Variance Decomposition, and Impatience Diagnostics

Exploratory local diagnostic on **`tla_trophies_colab_500k_v2/w160l8@40902`**
(`policies/00002000-raw.safetensors`, SHA-256 `26ff27b7…`, `value_kind="scalar"`,
`value_semantic="signed_outcome"`, sampled policy, MLX `bfloat16`; mean
$|\Delta V| = 0.0013$ vs. `float32` on a 16-state parity check), run at commit
`9afccfbde` with `$0.00` rental cost.

**Summary.** `w160l8 @ u2000` is tightly calibrated *marginally* across all
held-out self-play decisions (`ECE = 2.44 pp`, Murphy reliability `0.00087`,
`Brier = 0.1415`, `AUC = 0.880`), yet **32-rollout decomposition on Turns 0–7
exposes substantial state-specific error inside uncertain mid-game states**:
while **76–80%** of single-game Brier is irreducible future-draw and policy
variance, inside uncertain states (`15% ≤ p32 ≤ 85%`) correlation with true win
rate drops to **`r = 0.426`** with **19.0 pp** de-noised RMSE and **1 in 3
states off by >20 pp** (roughly half pure reducible $V(o)$ error, half
opponent's hidden hand). Separately, inspecting actor advantage filtering shows
that **`pass_priority` is retained 1.6× less often than `cast_spell` (`19.5%`
vs. `30.0%`)**, and `policy_lambda = 0.5` attenuates Main 1→Main 2 and
opponent-turn passing credit by 3–25×, matching the policy's extreme Main 1
impatience (**99.4%** of own-turn spells cast in Main 1).

## Reproduction

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run --extra mlx python -m experiments.value_calibration run \
  --checkpoint /path/to/00002000-raw.safetensors \
  --held-out-deals 320 --train-deals 160 --heuristic-deals 160 \
  --roots-early 30 --roots-mid 130 --rollouts 32 \
  --out-dir .runs/value-calibration
uv run --with matplotlib python -m experiments.value_calibration plot \
  --data-dir .runs/value-calibration --out-dir .runs/value-calibration/plots
```

---

## 1. Marginal Reliability & Phase Calibration (2,560 Games)

Estimated win probability is $\hat{p}(s) = \operatorname{clip}\bigl((V(s) + 1)/2,\, 0,\, 1\bigr)$ across 20 equal-width 5 pp bins with 95% deal-clustered bootstrap CIs. Zero draws and zero truncations occurred across all 2,560 games.

| Track | Games (Deals) | Decisions | Mean Pred | Mean True | Bias (`true−pred`) | ECE (95% CI) | Brier (BSS) | ROC-AUC | Slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out self-play** | 1,280 (320) | 256,072 | 52.26% | 53.91% | +1.66 pp | **2.44 pp** (2.08–3.49) | **0.1415** (0.431) | **0.8803** | 1.047 |
| Held-out self-play (game-weighted) | 1,280 (320) | 256,072 | 53.80% | 55.76% | +1.96 pp | 3.40 pp | 0.1205 (0.511) | 0.9133 | 1.091 |
| Train-split self-play | 640 (160) | 129,531 | 52.80% | 53.71% | +0.90 pp | 2.93 pp | 0.1469 (0.409) | 0.8702 | 1.037 |
| Held-out vs. Heuristic v4 | 640 (160) | 66,478 | 57.26% | 66.34% | +9.08 pp | 9.31 pp | 0.1420 (0.364) | 0.8759 | 0.991 |

Mean true win rate in self-play is 53.9% because the eventual winner takes more non-trivial decisions. Only 0.65% of scalar $V$ outputs overshoot $[-1, +1]$.

### By game phase (held-out self-play, 1,280 games)

| Game phase | Decisions | Mean Pred | Mean True | ECE | Brier | ROC-AUC | Slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mulligans (Turn 0) | 2,560 | 46.20% | 50.00% | 4.42 pp | 0.2381 | 0.6261 | 0.919 |
| Early Game (Turns 1–3 each) | 23,700 | 48.47% | 50.84% | 3.46 pp | 0.2183 | 0.7020 | 1.009 |
| Mid Game (Turns 4–7 each) | 110,856 | 50.99% | 52.55% | 2.51 pp | 0.1582 | 0.8505 | 1.026 |
| Late Game (Turns 8+ each) | 118,956 | 54.32% | 55.88% | 2.78 pp | 0.1084 | 0.9282 | 1.064 |

- **Early pessimistic offset:** At Turn 0 mulligans, $V$ averages **46.2%** against an exact 50.0% self-play base rate (−3.8 pp; on the play: 49.5% pred vs. 54.4% actual; on the draw: 42.9% pred vs. 45.6% actual). Across the 20–50% bins overall, true win rate sits **+2.4 to +4.4 pp above** $V$'s prediction.
- **Mild tail underconfidence:** At 90–95% predicted (mean 92.5%), true win rate is **98.3%** (+5.7 pp); at 5–10% predicted (mean 7.6%), true win rate is **4.5%** (−3.0 pp).
- **Opponent shift:** Against `native-v4` (where `w160l8` wins 65.9%), the curve bows +9 to +18 pp above the diagonal while preserving ranking (`AUC 0.876` vs. `0.880`).

### Distance to game end & comeback selection

Aligned by elapsed turn, short ($\le 7$ turns), medium (8–10 turns), and long (11+ turns) games fan apart (at Turn 6, Brier is `0.035` in short games vs. `0.251` in long games). Aligned by **full turns remaining**, all length strata collapse onto a single accuracy curve down to `0.033` Brier (95.7% sign accuracy, `0.992` AUC) on the final turn.

Normalizing each game to $[0\%, 100\%]$ of its decisions (equal weight per game across all 1,280 games) removes hindsight-survival selection from the aggregate curve:

| Elapsed progress | Brier | Sign accuracy (`V > 0`) | ROC-AUC | Mean $\|V\|$ |
| --- | ---: | ---: | ---: | ---: |
| 0–10% | 0.2252 | 62.1% | 0.682 | 0.281 |
| 20–30% | 0.1766 | 73.8% | 0.813 | 0.454 |
| 40–50% | 0.1299 | 82.0% | 0.899 | 0.556 |
| 60–70% | 0.0830 | 89.0% | 0.961 | 0.672 |
| 90–100% | 0.0252 | 96.6% | 0.994 | 0.884 |

Conditioning on early leads ($|V| \ge 0.30$, i.e., $\ge 65\%$ estimated win probability, in the first 30% of the game), the rate at which that early favorite loses rises monotonically with total game length: **3.9%** ($\le 6$ turns) → **17.9%** (8 turns) → **26.7%** (10 turns) → **35.9%** (11 turns) → **45.1%** (13+ turns). In the first 20% of the game folded to the favored side, $V$ averages **66.4%** against **62.0%** actual wins (+4.4 pp early favorite overconfidence).

---

## 2. 32-Rollout Variance Decomposition (160 Independent Roots × 32 Rollouts)

Single-game binary outcomes cannot separate irreducible draw randomness from $V$'s own error, and marginal reliability averages away opposite misses at the same $V(s)$. To separate them, we sampled 160 independent root snapshots (1 per game across Turns 0–7) and played 32 `RestoreOptions.shuffle_libraries` continuations from each root (5,120 rollouts, 927,090 decisions) under `w160l8 @ u2000`.

Splitting each root's 32 rollouts into independent halves $\hat{p}_A, \hat{p}_B$ gives an **exact unbiased decomposition** of single-game Brier:

$$\underbrace{\mathbb{E}\bigl[(\hat{p} - Y)^2\bigr]}_{\text{Total Brier}} = \underbrace{\mathbb{E}\bigl[\hat{p}_A(1 - \hat{p}_B)\bigr]}_{\text{Irreducible draw + policy var}} + \underbrace{\mathbb{E}\bigl[(\hat{p} - \hat{p}_A)(\hat{p} - \hat{p}_B)\bigr]}_{\text{Gap MSE to } p^*(s_{\text{both hands}})}$$

| Slice | $N$ | Total Brier | Irreducible draw + policy var | Gap MSE to $p^*(\text{both hands})$ | Gap RMSE | $\|V - \hat{p}_{32}\| > 20\text{pp}$ | $> 25\text{pp}$ | Sign flip (`<35` vs `>65`) | Corr $r$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All roots (T0–7)** | 160 | 0.1911 | 0.1475 (77.2%) | **0.0436 (22.8%)** | **20.9 pp** | 35.0% | 27.5% | 2.5% | 0.744 |
| Turn 0–1 (opening) | 23 | 0.2371 | 0.1907 (80.4%) | 0.0464 (19.6%) | 21.5 pp | 43.5% | 26.1% | 0.0% | 0.546 |
| Turns 2–4 (early-mid) | 79 | 0.2052 | 0.1580 (77.0%) | 0.0472 (23.0%) | 21.7 pp | 34.2% | 30.4% | 2.5% | 0.680 |
| Turns 5–7 (mid) | 58 | 0.1536 | 0.1160 (75.5%) | 0.0377 (24.5%) | 19.4 pp | 32.8% | 24.1% | 3.4% | 0.844 |
| **Uncertain (`15% ≤ p32 ≤ 85%`)** | 97 | 0.2476 | 0.2115 (85.4%) | **0.0361 (14.6%)** | **19.0 pp** | **34.0%** | **23.7%** | **4.1%** | **0.426** |
| Opp hand 0–1 cards (T2–7) | 7 | 0.1382 | 0.1138 (82.3%) | **0.0244 (17.7%)** | **15.6 pp** | 28.6% | 14.3% | 0.0% | 0.909 |
| Opp hand 2–3 cards (T2–7) | 22 | 0.1957 | 0.1491 (76.2%) | 0.0466 (23.8%) | 21.6 pp | 36.4% | 27.3% | 9.1% | 0.709 |
| Opp hand 4+ cards (T2–7) | 108 | 0.1838 | 0.1401 (76.2%) | 0.0437 (23.8%) | 20.9 pp | 33.3% | 28.7% | 1.9% | 0.767 |
| Behind board + Ahead hand (T2–7) | 32 | 0.1659 | 0.1263 (76.2%) | 0.0395 (23.8%) | 19.9 pp | 28.1% | 25.0% | 6.3% | 0.767 |

**Key readings:**
1. **Irreducible floor vs. reducible error:** 76–80% of early/mid-game single-game Brier is irreducible future-draw and policy variance (`0.191` at T0–1, `0.158` at T2–4, `0.116` at T5–7).
2. **Weak mid-game discrimination on uncertain positions:** Restricting to `15% ≤ p32 ≤ 85%` drops correlation from `0.744` to **`0.426`** with **19.0 pp** RMSE and **34.0%** of states off by >20 pp.
3. **Pure $V(o)$ error vs. opponent hidden hand:** When opponent holds 0–1 cards (minimal hidden-hand variance), `GapMSE = 0.0244` (RMSE `15.6 pp`), versus `0.0437–0.0466` (RMSE `20.9–21.6 pp`) when opponent holds 2+ cards—indicating roughly **half of the gap MSE (~14–16 pp RMSE) is pure reducible $V(o)$ error** and **half (~14 pp RMSE) is opponent's hidden hand**.

### Qualitative patterns in the top-12 biggest $|V - \hat{p}_{32}|$ misses (Turns 2–7)

- **Pure $V(o)$ blind spots (already visible in $o$):**
  - *Flooded / dead hands overrated:* Game 54 (T6, `V=69.4%` vs. `p32=18.8%`): opponent at 9 life with empty board, viewer holds 4 cards—**3 of them are `Plains`** plus `Firebending Lesson`. Game 141 (T4, `V=51.3%` vs. `p32=3.1%`): viewer hand is `Mountain, Island, Sozin's Comet`.
  - *Bombs in hand underrated under board clutter:* Game 72 (T6, `V=54.2%` vs. `p32=96.9%`): viewer leads 4 creatures (8 power) to 2 (4 power) with **`Ran and Shaw` + `Teo, Spirited Glider`** in hand while opponent has only 2 cards (`Sold Out, Mountain`), but opponent has 3 Clue tokens + `Obsessive Pursuit` + 5 lands on board (diluting `masked_mean`). Game 68 (T2, `V=41.9%` vs. `p32=87.5%`): Turn 2 holding **`Aang, at the Crossroads` + `Spirit Water Revival` + `Lost Days` + 3 lands**.
  - *Mana/color-screwed hands overrated:* Game 127 (T7, `V=45.1%` vs. `p32=3.1%`): Turn 7, 0 creatures on board on 4 lands with 6 uncast spells in hand.
- **Irreducible hidden-hand misses:** Opponent secretly holding top-tier bombs or multi-removal (`The Legend of Yangchen` + `Lost Days` in Game 36; double `Combustion Technique` + `Firebending Lesson` in Game 53; `Combustion Technique` + `Twin Blades` + `Iroh's Demonstration` in Game 101; opponent stuck on 1 land in Game 100).

---

## 3. Conditional Calibration Bias (640 Held-Out Games, 130,648 Decisions)

| Slice | Decisions | Mean Pred | True Win % | Bias (`true − pred`) | 95% Deal CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ALL decisions** | 130,648 | 51.8% | 54.4% | **+2.56 pp** | [+1.9, +3.3] |
| Turn 0 (mulligan) | 1,280 | 46.1% | 50.0% | **+3.90 pp** | [+2.9, +5.1] |
| Early (T1–3) | 11,383 | 48.0% | 52.1% | **+4.13 pp** | [+2.0, +6.2] |
| Behind board (`oc−mc≥2`) & Ahead hand (`mh−oh≥2`) | 8,340 | 23.3% | 22.5% | −0.73 pp | [−4.1, +2.8] |
| Behind board & Holding unplayable `MV≥4` | 4,832 | 26.9% | 27.1% | +0.24 pp | [−3.5, +4.1] |
| Behind board & Small hand (`mh≤1`) | 1,740 | 23.1% | 18.9% | −4.15 pp | [−10.4, +2.7] |
| Ahead power (`mpw−opw≥4`) & Behind hand (`oh−mh≥2`) | 9,020 | 78.3% | 83.4% | **+5.12 pp** | [+1.0, +9.3] |
| **Ahead board (`mc−oc≥2`) & Opp empty hand (`oh≤1`)** | 2,705 | 77.9% | **87.4%** | **+9.49 pp** | **[+5.6, +13.4]** |
| Opp low life (`≤6`) & Opp big hand (`≥4`) | 2,842 | 84.4% | 88.7% | +4.25 pp | [−0.6, +9.6] |
| Opp low life (`≤6`) & Opp small hand (`≤1`) | 7,219 | 81.9% | 83.8% | +1.88 pp | [−2.0, +5.3] |
| Even board (T3–8), Hand diff `−2..−1` | 12,655 | 51.8% | 56.6% | **+4.80 pp** | [+1.2, +8.8] |
| Even board (T3–8), Hand diff `0` | 9,878 | 49.1% | 49.9% | +0.80 pp | [−1.2, +3.0] |
| Even board (T3–8), Hand diff `+1..+2` | 14,162 | 47.1% | 48.3% | +1.18 pp | [−1.6, +4.1] |

- **Resolution, not average hand-count bias:** `Behind board + Ahead hand` averages near-zero bias (−0.7 pp) because flooded/screwed hands cancel bomb/sweeper hands in the mean while still carrying 19.9 pp RMSE and 6.3% sign flips.
- **Hellbent / board-lock underconfidence:** When ahead on board against a nearly empty-handed opponent (`oh ≤ 1`), $V$ underrates win probability by **+9.5 pp** (`77.9%` vs. `87.4%`), and symmetrically overrates survival when behind on board and hellbent (`23.1%` vs. `18.9%`).

---

## 4. Actor Advantage Filtering & Impatience (64 Held-Out Games, 13,401 Decisions)

Across 64 held-out self-play games when both `cast_spell` and `pass_priority` are legal on the active player's turn, `w160l8 @ u2000` casts **1,200 spells in Main 1** (55.4% of offers) vs. **7 spells in Main 2** (8.1% of 86 offers) — **99.4% of own-turn spells are cast in Main 1**.

Computing the training rule's GAE filter (`top 25% |A|`, `q75 = 0.0639` at `policy_lambda = 0.5`) on those same trajectories shows two reinforcing mechanisms behind impatience:

| Decision group (64 games, 13,401 decisions) | $N$ | Retention rate ($\lambda=0.5$) | Mean $\|A\|$ ($\lambda=0.5$) | Mean $A$ kept ($\lambda=0.5$) | Mean $A$ kept ($\lambda=0.95$) | Mean $A$ kept ($\lambda=1.0$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `play_land` | 969 | **31.3%** | 0.0735 | +0.0133 | — | — |
| `declare_blocker` / `declare_attacker` | 444 / 1,677 | **31.8% / 27.8%** | 0.070 / 0.072 | +0.0175 / +0.0174 | — | — |
| `cast_spell` (all) | 1,342 | **30.0%** | 0.0643 | −0.0016 | +0.0522 | +0.0959 |
| `pass_priority` (all) | 5,584 | **19.5%** | 0.0467 | +0.0024 | −0.0341 | −0.1933 |
| **Main 1 (`cast`+`pass`): chose `CAST`** | 1,200 | **30.9%** | 0.0655 | −0.0093 | +0.0312 | +0.0677 |
| **Main 1 (`cast`+`pass`): chose `PASS`** | 479 | **19.4%** | 0.0437 | **+0.0197** | **+0.0652** | **+0.3225** |
| **Opp turn (`cast`+`pass`): chose `PASS`** | 496 | **16.9%** | 0.0435 | **+0.0002** | **+0.1436** | **+0.8686** |
| **Opp turn (`cast`+`pass`): chose `CAST`** | 70 | **27.1%** | 0.0750 | +0.1469 | +0.2536 | +0.6632 |

1. **Selection-rate starvation:** `pass_priority` is kept **~1.6× less often** than `cast_spell` (`19.4%` vs. `30.9%` in Main 1; `16.9%` on opponent's turn), because passing preserves optionality without moving $V_{t+1} - V_t$ immediately. Dropped rows also lose their `tau * KL(π ‖ magnet)` exploration pull.
2. **Horizon attenuation at `policy_lambda = 0.5`:** Even at `u2000`, passing in Main 1 carries positive advantage, yet passing Main 1 → combat → Main 2 cast spans 4–6 same-player decisions ($0.5^5 = 3\%$). Raising `policy_lambda` to `0.95` amplifies `Main 1: PASS` kept advantage 3–5× (`+0.065`) and lifts `Opp turn: PASS` from `+0.0002` (flat zero) to `+0.144`.

---

## 5. Mechanisms in the Current Recipe & Follow-Up Queue

In the current TLA self-play recipe (`experiments/tla_frontier.py`, `experiments/tla_trophies_colab.py`), games average ~87 same-player decisions per seat (~18 turns):
- `value_lambda = 0.8` decays terminal outcome weight to $0.8^{20} = 1.2\%$ four turns out and $\sim 6 \times 10^{-9}$ at Turn 0, even though `batch_closure="complete-games"` already supplies exact outcomes on every row.
- `filter_scope = "actor_critic"` + top-25% `|A|` (`policy_lambda = 0.5`) drops quiet early/mid-game states from critic training and biases critic updates toward high-surprise tails.
- `value_aggregation = "masked_mean"` averages every valid object equally, diluting a single bomb in hand beside lands, tokens, and graveyard cards.

Filed follow-up Tasks (all using the kickstarting-on SOP with `value_weight = 0.0` so students learn critics cleanly from their own targets):
- **MTG-566 (highest priority):** Higher `value_lambda` (`0.95`, `1.0`) × unfiltered critic (`filter_scope="actor"`).
- **MTG-567:** Alternative value readouts (`attention_readout`, `value_token`, multi-query / zone pooling) vs. `masked_mean` on top of MTG-566.
- **MTG-570:** KataGo-style auxiliary value targets (future board/life delta, turns remaining, per-hand-card cast prediction).
- **MTG-571:** Privileged / hindsight critic distillation (asymmetric actor-critic) to remove the ~14 pp hidden-hand target variance without leaking hidden inputs to serving policy/$V$.
- **MTG-572:** Higher `policy_lambda` (`0.8`–`0.9`) and action-type-balanced or softer actor filtering to address Main 1 / passing impatience.
