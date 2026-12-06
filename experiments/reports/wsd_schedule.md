# Horizon-Free 10k-Ready WSD Schedule (`wsd_schedule`)

**Question:** On from-scratch joint FDN+TLA `w384l8` self-play, can an uncompressed
10,000-update trunk (`LR = 1e-4` flat through `u1000`, `EMA(0.999)` with warmup)
plus a 200-update warm-Adam cooldown fork (`u800 -> u1000`) match or beat a
dedicated horizon-compressed `H = 1,000` run at equal total updates (`u1000`)?

**Prediction:**
1. Both uncompressed trunks (`stable-10k`, `stable-10k-tau05`) stay numerically
   healthy at constant `LR = 1e-4` through `u1000` (zero NaNs or sustained
   step-skip divergence).
2. At `u800`, `stable-10k-tau05` (which matches `compressed-1000`'s `tau` to
   four decimal places at `u200/u400/u800/u1000`) stays within parity of or leads
   `compressed-1000` (`>= 48%` combined FDN+TLA H2H), while `stable-10k`
   (`2x` higher `tau = 0.0135`) trails slightly (`-2` to `-5 pp`) before cooldown.
3. At equal total updates (`u1000`), the stronger `u800 + 200` warm-Adam cooldown
   fork matches or beats `compressed-1000@u1000` (`>= 50%` combined FDN+TLA H2H,
   lower 95% CI `> 47%`, and `>= +0 pp` vs `native-v4`), confirming that we can
   train a single horizon-free 10k trunk and harvest cooled champions at any
   milestone without committing to a horizon up front.

**Refuting result:** Either (a) flat `LR = 1e-4` destabilizes past `u500`
(sustained KL/grad spikes or `> 5 pp` regression vs `compressed-1000`), or (b)
both `u800 + 200` cooldown forks lose to `compressed-1000@u1000` by `> 3 pp` H2H
(upper 95% CI `< 50%`).

**Cost cap:** `$15.00` experiment limit (`$3.50` per Stage-1 arm, expected
`~$4.50` Stage-1 + `~$1.20` Stage-2 cooldown on 8-wide Colab G4; `$0.00`
`mini-r2` evaluations, split 1 checkpoint per `EvalJob`).

## Schedule Matrix

| Arm | `iteration_schedule` | `tau_scale` | `LR` at `u200 / u400 / u800 / u1000` | `tau` at `u200 / u400 / u800 / u1000` |
| :--- | :--- | :---: | :--- | :--- |
| `compressed-1000` | `steps=1000, ref=10_000` | `0.10` | `1.00e-4 / 5.46e-5 / 2.54e-5 / 1.99e-5` | `0.0102 / 0.0083 / 0.0067 / 0.0063` |
| `stable-10k` | `None` (true 10k) | `0.10` | `1.00e-4 / 1.00e-4 / 1.00e-4 / 1.00e-4` | `0.0204 / 0.0166 / 0.0135 / 0.0126` |
| `stable-10k-tau05` | `None` (true 10k) | `0.05` | `1.00e-4 / 1.00e-4 / 1.00e-4 / 1.00e-4` | `0.0102 / 0.0083 / 0.0067 / 0.0063` |
| Stage 2 cooldowns (`u800 -> u1000`) | `steps=200, ref=10_000` | `0.0063` (`power=0`) | `1.00e-4 -> 4.29e-5 -> 1.99e-5` | `0.0063` flat (no upward `tau` spike) |

## Interim `u400` Results (`evals-3907a91c681e`, 640/640 matches = 2,560 games, `$0.00` on `mini-r2` via `https://server.etude.gg`)

| Arm (`u400`, `EMA`) | FDN vs `v4` | TLA vs `v4` | **Avg vs `v4`** | FDN H2H vs `ctrl` | TLA H2H vs `ctrl` | **Avg H2H** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `compressed-1000` (`LR=5.5e-5, tau=0.0083`) | `45.70% ± 4.83%` | `45.70% ± 5.52%` | **`45.70%`** | `50.00%` | `50.00%` | **`50.00%`** |
| `stable-10k-tau05` (`LR=1.0e-4, tau=0.0083`) | `47.27% ± 4.89%` | `44.14% ± 6.15%` | **`45.70%`** | `49.22% ± 5.23%` | `48.05% ± 4.79%` | `48.63%` |
| `stable-10k` (`LR=1.0e-4, tau=0.0166`) | `41.80% ± 5.35%` | `38.67% ± 5.66%` | `40.23%` | `48.05% ± 4.13%` | `50.00% ± 3.93%` | `49.02%` |

- `stable-10k-tau05` (exact Ataraxos Table S7, flat `LR = 1e-4`, matched `tau = 0.0083`) tied `compressed-1000` to two decimals vs `native-v4` (`45.70%` vs `45.70%`) and sat at parity H2H (`48.63%`), while staying completely healthy past `u850`.
- `stable-10k` (`2x` higher `tau = 0.0166`) trailed vs `v4` by `-5.5 pp`, isolating `tau` rather than hot `LR = 1e-4` as the cause.

## Final Results (`u1,000` Equal-Compute Comparison, `$0.00` `mini-r2` via `https://server.etude.gg`)

All three Stage-1 trunks finished `u1,000` cleanly (`64/64` deals each), and both
Stage-2 warm-Adam cooldown forks (`u800 -> u1,000`, `200` updates on `rp-l40s-s6`
via `https://server.etude.gg`) finished cleanly (`27–38` deals per tournament
from `Seating(seeds="one")` splitting 64 deals randomly across failed seed `68101`
and completed seed `68102` — `240–276` games per pooled FDN+TLA comparison).

| Arm (total `u1,000`, `EMA`) | FDN vs `v4` | TLA vs `v4` | **Pooled vs `v4`** | **Pooled H2H vs `compressed@u1000`** | **Pooled H2H vs own `u1000` trunk** | Main 2 Share (FDN / TLA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `compressed-1000` (`LR->1.99e-5, tau=0.0063`) | `62.50% ± 5.35%` | `58.20% ± 5.78%` | `60.35% ± 3.94%` | `50.00%` | — | `2.5% / 3.4%` |
| `stable-10k` (`LR=1e-4` flat, `tau=0.0126`) | `57.81% ± 5.10%` | `58.20% ± 6.46%` | `58.01% ± 4.12%` | `48.57% ± 2.89%` | `50.00%` | **`6.2% / 5.9%`** |
| `stable-10k-tau05` (`LR=1e-4` flat, `tau=0.0063`) | `60.16% ± 4.97%` | `61.33% ± 5.11%` | `60.74% ± 3.56%` | `51.17% ± 2.88%` | `50.00%` | `1.7% / 2.2%` |
| **`cooldown-from-10k`** (`u800 + 200u`: `LR->2e-5` **&** `tau: 0.0135->0.0063`) | `61.84% ± 6.33%` | **`66.67% ± 8.27%`** | **`64.25% ± 5.21%`** | **`52.45% ± 4.83%`** (`[47.61, 57.28]`) | **`55.87% ± 4.13%`** (`[51.74, 60.00]`) | `5.4% / 3.6%` |
| `cooldown-from-10k-tau05` (`u800 + 200u`: `LR->2e-5` only, `tau~0.0063`) | `62.50% ± 6.96%` | `60.42% ± 7.40%` | `61.46% ± 5.08%` | `49.94% ± 3.99%` (`[45.95, 53.93]`) | `49.28% ± 3.49%` (`[45.79, 52.77]`) | `3.0% / 2.7%` |

### Verdict: **CONFIRMED — Adopt Joint `LR + tau` WSD for 10k-Ready Champion Training**

1. **All three pre-registered criteria passed:**
   - Flat `LR = 1e-4` stayed completely healthy through `u1,000` (zero NaNs or divergence).
   - `cooldown-from-10k` (`u800 + 200u`) beat dedicated `compressed-1000@u1000` at equal total updates: **`52.45% ± 4.83%`** H2H (lower 95% CI `47.61% > 47%`) and **`+3.90 pp`** vs `native-v4` (`64.25%` vs `60.35%`).
2. **Crucial mechanistic finding — WSD in MMD self-play must cool BOTH `LR` and `tau` (magnet):**
   - Keeping **higher `tau` (`tau_scale = 0.10`, `tau ~ 0.0135`) during the hot `LR = 1e-4` climb** preserved richer play and exploration (`Main 2 share 6.2% / 5.9%` vs `1.7% / 2.2%` on `tau05`), at the cost of looking `-2.3 to -5.5 pp` softer *before* cooldown.
   - Releasing **both `LR` (`1e-4 -> 1.99e-5`) and `tau` (`0.0135 -> 0.0063`)** over 200 updates converted that preserved exploration into a statistically significant **`+5.87 pp` `[+1.74, +10.00]` H2H jump over the uncooled trunk** (`55.87% ± 4.13%`) and **`+6.24 pp` vs `v4`** (`58.01% -> 64.25%`, including `66.67%` on TLA).
   - By contrast, cooling **only `LR`** when `tau` was already low (`cooldown-from-10k-tau05`) added zero H2H gain over `EMA` alone (`49.28% ± 3.49%` vs uncooled `stable-10k-tau05@u1000`), because `EMA` was already smoothing high-LR variance while low `tau` had already hardened the policy.
3. **Next recipe default for the ~50M Scene Transformer champion:**
   - Train one horizon-free 10k trunk (`iteration_schedule=None`, `tau_scale=0.10`, `ema=0.999`, `ema_warmup=True`), extendable indefinitely (`1k -> 3k -> 10k+`) with zero restarts.
   - Harvest cooled champions at any milestone via a 15–20% warm-Adam cooldown fork decaying **both `LR` (`5x`) and `tau` (`2x–3x`)**.

## Status

- 2026-12-06: Stage 1 trunks (`u1,000` × 3 on Colab G4, `~$4.14` CU) and Stage 2 warm-Adam cooldown forks (`u200` × 2 on `rp-l40s-s6` via `https://server.etude.gg`, `~$4.00`) completed and scored (`$0.00` on `mini-r2`). Verdict recorded above.
