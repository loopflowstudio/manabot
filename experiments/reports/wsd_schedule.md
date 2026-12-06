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

## Status

- 2026-12-06: Stage 1 trunks running past `u776–u854` on Colab G4 (`dce40ffef541`), with `00000800-learner.safetensors` published for `stable-10k` and `stable-10k-tau05`.
- 2026-12-06: Stage 2 warm-Adam cooldown forks (`cooldown-from-10k`, `cooldown-from-10k-tau05`, 200 updates each, `LR: 1e-4 -> 1.99e-5`, flat `tau = 0.0063`) added and launched on `https://server.etude.gg`.
