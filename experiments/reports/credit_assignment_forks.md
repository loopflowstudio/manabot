# Scene credit assignment when both casting and passing are legal

**Recommendation: keep the standing default (`policy_lambda_clock="decision"`,
$\lambda_\pi = 0.50$, $\lambda_V = 0.80$, global quantile filter).** Across nine
warm-Adam Scene (`w160l8-p4`, RMSNorm + SwiGLU, `ema=0.99`) forks trained for
`+400` updates (`u400 -> u800`, ~21.5M transitions/arm) on TLA trophy pools and
scored locally at $0 on M4 Max MLX (128 crossed deals / 512 games per endpoint
pair, 0 failed matches), none of the seven alternative credit clocks,
action-type stratification, or $\lambda_V = 0.95$ beat the standing control.
Two arms matched the control within the A/A noise floor (`w160-segment-070` and
`w160-strat`, both `50.00% ± 1.59 pp` H2H), while uncoupled `own-turn-0.50`
(`w160-round-raw`, `45.12%` H2H, `57.81%` vs `native-v4`) collapsed Main 2
casting to `11.2%` and longer critic traces (`w160-v095`, `46.88%` H2H) doubled
value loss and inflated gradient norms 1.7×. Total Colab G4 training cost was
`~$2.94` (`$0.00` evaluation).

## Main results

All nine arms forked from the same warm-Adam Scene `u400` anchor
(`small_exit/anchor-u400@81002`, restoring raw weights, `ema_updates=400`, and
Adam moments) at constant `u401` standing rates (`lr=1e-4`, `tau=0.01259`) with
EMA export (`checkpoint_weights="ema"`). Every arm completed 400 updates with
zero numerical incidents (`nonfinite = 0`, `rejected_steps = 0`,
`skipped_steps = 0`).

| Arm | Credit / selection / critic | `native-v4` u200 (64d) | `native-v4` u400 (128d) | H2H vs `control-a` u200 (64d) | H2H vs `control-a` u400 (128d) | u400 H2H 95% CI | Cost |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: |
| **`w160-control-a`** | `decision-0.50`, $\lambda_V=0.80$ (seed 67901) | 58.20% | **67.19% ± 1.88 pp** | — | — | — | ~$0.27 |
| **`w160-segment-070`** | `phase-segment-0.70`, decoupled `dec-0.50`, scale `0.6196` | 53.91% | 65.62% ± 1.66 pp | 51.95% ± 2.51 pp | **50.00% ± 1.59 pp** | `[46.88, 53.12]` | ~$0.28 |
| **`w160-control-b`** (A/A) | `decision-0.50`, $\lambda_V=0.80$ (seed 67902) | 58.59% | 64.84% ± 1.97 pp | 49.61% ± 2.46 pp | 48.24% ± 1.57 pp | `[45.16, 51.33]` | ~$0.26 |
| **`w160-strat`** | `decision-0.50`, `filter_stratify="action_type"` | 53.12% | 64.65% ± 1.74 pp | 49.22% ± 2.23 pp | **50.00% ± 1.59 pp** | `[46.88, 53.12]` | ~$0.37 |
| **`w160-round-010`** | `own-turn-0.10`, decoupled `dec-0.50`, scale `0.5783` | 57.03% | 64.06% ± 1.81 pp | 46.88% ± 2.39 pp | 49.80% ± 1.74 pp | `[46.39, 53.22]` | ~$0.37 |
| **`w160-round-000`** | `own-turn-0.00`, decoupled `dec-0.50`, scale `0.5899` | 58.20% | 60.35% ± 1.91 pp | 48.83% ± 2.45 pp | 49.61% ± 1.84 pp | `[46.00, 53.21]` | ~$0.35 |
| **`w160-round-fixed`** | `own-turn-0.50`, decoupled `dec-0.50`, scale `0.4731` | 56.64% | 61.91% ± 1.88 pp | 49.22% ± 2.61 pp | 47.85% ± 1.66 pp | `[44.59, 51.11]` | ~$0.30 |
| **`w160-v095`** | `decision-0.50`, $\lambda_V = 0.95$ | 53.12% | 62.11% ± 1.96 pp | 48.05% ± 2.63 pp | 46.88% ± 1.66 pp | `[43.61, 50.14]` | ~$0.37 |
| **`w160-round-raw`** | `own-turn-0.50` (**uncoupled selection**, scale `1.0`) | 49.22% | **57.81% ± 1.83 pp** | 46.88% ± 2.52 pp | **45.12% ± 1.78 pp** | **`[41.63, 48.60]`** | ~$0.31 |

Key readouts from the 128-deal endpoint:

- **Controls lead against `native-v4`** (`67.19%` and `64.84%`, mean `66.02%`),
  with an empirical A/A H2H spread of `48.24% ± 1.57 pp` (`[45.16, 51.33]`).
- **`w160-segment-070` and `w160-strat` tie `w160-control-a` head-to-head**
  (`50.00% ± 1.59 pp` each) and sit just below the control mean against
  `native-v4` (`65.62%` and `64.65%`). Neither justifies adding extra
  hyperparameters (`selection_lambda`, offline `advantage_scale` calibration,
  or stratified quantiles).
- **All `own-turn` variants trail the controls:** `w160-round-010` (`49.80%`
  H2H, `64.06%` vs `native-v4`) and `w160-round-000` (`49.61%`, `60.35%`) fade
  against `native-v4`, `w160-round-fixed` (`47.85%`, `61.91%`) trails despite
  winning the offline MSE probe, and uncoupled `w160-round-raw` (`45.12%`,
  `57.81%`) is significantly worse (`95% CI` strictly below `50%`).
- **Longer critic trace (`w160-v095`, $\lambda_V = 0.95$) regresses**
  (`46.88% ± 1.66 pp` H2H, `62.11%` vs `native-v4`, `−3.91 pp` vs control mean).

## How gameplay and cast timing changed

Before training, the offline causal branch probe on Scene `u400` showed that
the anchor **under-cast in Main 2** (`+6.25 pp ± 2.08 pp` win-rate gain from
forcing a cast over a pass in Main 2), while Main 1 (`−1.41 ± 1.75 pp`) and
Opponent turn (`+1.09 ± 1.60 pp`) were near parity.

Over the next 400 updates, the controls and every decoupled/stratified fork
corrected that Main 2 deficit on their own — whereas uncoupled
`w160-round-raw` went in the exact opposite direction:

| Arm (u400) | Live M1 cast | Live M2 cast | Live Opp cast | Fixed-parent $\Delta P(\text{cast})$ M1 / M2 / Opp | Fixed-parent KL M1 / M2 / Opp | Chump atk / blk |
| --- | ---: | ---: | ---: | :---: | :---: | :---: |
| `w160-control-a` | 51.3% | 43.3% | 10.5% | −1.17 / +6.69 / +6.35 pp | 0.212 / 0.289 / 0.408 | 5.0% / 22.0% |
| `w160-control-b` | 49.5% | 57.2% | 11.6% | −3.55 / +6.62 / +4.63 pp | 0.278 / 0.295 / 0.419 | 5.9% / 26.7% |
| `w160-segment-070` | 50.0% | 47.4% | 10.0% | −2.59 / +3.32 / +0.71 pp | 0.257 / 0.156 / 0.263 | 6.0% / 23.5% |
| `w160-strat` | 50.4% | 55.5% | 11.9% | −1.75 / +5.85 / +8.07 pp | 0.207 / 0.244 / 0.431 | 5.5% / 23.2% |
| `w160-round-010` | 49.9% | 58.7% | 13.4% | −2.85 / +8.38 / +5.68 pp | 0.231 / 0.292 / 0.360 | 5.3% / 25.3% |
| `w160-round-000` | 49.0% | 53.2% | 11.1% | −3.82 / +5.24 / +1.66 pp | 0.230 / 0.186 / 0.286 | 5.9% / 28.4% |
| `w160-round-fixed` | 50.7% | 58.8% | 11.2% | −2.14 / +8.55 / +5.45 pp | 0.227 / 0.389 / 0.426 | 6.1% / 25.6% |
| `w160-v095` | 51.3% | 51.9% | 12.6% | −0.89 / +6.39 / +3.61 pp | 0.155 / 0.200 / 0.237 | 6.0% / 24.7% |
| **`w160-round-raw`** | **55.8%** | **11.2%** | 11.2% | **+2.03 / +0.14 / −3.20 pp** | 0.153 / 0.062 / 0.283 | **7.7% / 30.3%** |

- **Main 2 collapse in `w160-round-raw`:** While controls and decoupled forks
  shifted fixed-parent Main 2 cast probability up by `+3.3 to +8.6 pp` (and
  live Main 2 cast-when-able to `43–59%`), `w160-round-raw` froze Main 2 cast
  probability (`+0.14 pp`), collapsed live Main 2 cast-when-able to **`11.2%`**,
  pushed more spells prematurely into Main 1 (`55.8%`, `+2.03 pp`), cut
  opponent-turn casts (`−3.20 pp`), and committed noticeably more chump attacks
  (`7.7%`) and chump blocks (`30.3%`).
- **Low-variance timing in controls:** `w160-control-a` had the lowest chump
  attack (`5.0%`) and chump block (`22.0%`) rates of all nine arms while
  maintaining strong early/mid/late mana utilization (`56.0% / 81.8% / 69.2%`).

## Why things worked or didn't

Final-50-update training telemetry from R2 explains all three effects cleanly:

| Arm (u351–u400 mean) | `value_loss` | `entropy` | `collection_kl` | `actor_adv_abs` | `grad_norm` | `clip_frac` | M1 pass retention | M1 pass `adv_mean` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w160-control-a` | 0.0707 | 0.3368 | 0.0135 | 0.1493 | 1.432 | 0.0717 | 19.4% | −0.0033 |
| `w160-control-b` | 0.0759 | 0.3302 | 0.0158 | 0.1605 | 1.241 | 0.0814 | 16.6% | −0.0018 |
| `w160-segment-070` | 0.0608 | 0.3085 | 0.0122 | 0.1629 | 1.197 | 0.0701 | 18.2% | +0.0064 |
| `w160-strat` | 0.0718 | 0.3303 | 0.0129 | 0.1516 | 1.193 | 0.0749 | 23.8% | −0.0012 |
| `w160-round-010` | 0.0614 | 0.3342 | 0.0104 | 0.1560 | 1.279 | 0.0587 | 20.7% | +0.0114 |
| `w160-round-000` | 0.0567 | 0.3101 | 0.0086 | 0.1565 | 1.209 | 0.0627 | 21.6% | +0.0096 |
| `w160-round-fixed` | 0.0712 | 0.3429 | 0.0097 | 0.1659 | 1.387 | 0.0636 | 19.8% | +0.0151 |
| **`w160-v095`** | **0.1465** | 0.3191 | 0.0124 | 0.1640 | **2.282** | 0.0744 | 17.0% | −0.0027 |
| **`w160-round-raw`** | 0.0488 | 0.3133 | 0.0098 | **0.5004** | 1.441 | 0.0459 | **27.3%** | **+0.0457** |

1. **The selection confound is real and large (`round-raw` vs `round-fixed`).**
   Our Scene `advantage_scale` calibration matched `actor_advantage_abs_mean`
   across all decoupled arms (`0.152–0.166` vs `0.149–0.161` for controls). By
   contrast, letting unscaled `own-turn-0.50` drive row selection in
   `w160-round-raw` inflated `actor_advantage_abs_mean` to `0.5004`, boosted
   Main 1 pass retention to `27.3%` (with `+0.0457` mean advantage), and
   starved the learner of Main 2 tactical cast rows — costing `−2.73 pp` H2H
   and `−4.10 pp` vs `native-v4` relative to `w160-round-fixed` alone.
2. **Offline trace MSE does not predict online damped-RL strength.** On the
   frozen `u400` checkpoint, `own-turn-0.50` cut branch-probe MSE by `27.8%`
   (`0.1008` vs `0.1396`) and lifted sign agreement by `+14.2 pp` (`50.0%` vs
   `35.8%`). Online, however, `own-turn-0.50` has `6.5×` higher trace variance
   (`0.0369` vs `0.0057`) across long rounds (row-weighted mean `19.5`
   decisions/round) and drove the largest Main 2 policy KL (`0.389`) without
   beating control (`47.85%` H2H, `61.91%` vs `native-v4`). As the Scene critic
   keeps improving from `u400 -> u800`, `decision-0.50`'s low-variance critic
   bootstrapping wins out over lower-bias, higher-variance multi-decision traces.
3. **$\lambda_V = 0.95$ destabilizes the shared trunk's gradient budget.**
   Pushing `value_lambda` from `0.80` to `0.95` doubled `value_loss` (`0.1465`
   vs `0.0707–0.0759`) and lifted pre-clip gradient norm by `1.7×` (`2.282` vs
   `1.24–1.43`) against the fixed `max_grad_norm = 0.267`, crowding out actor
   updates and costing `−3.91 pp` vs control mean against `native-v4`.

## Recommendation and revisit triggers

- **Keep standing defaults unchanged** in `DampedPolicyLearning` and
  `manabot/recipes/tla_trophy.py`: `policy_lambda_clock="decision"`,
  `policy_lambda=0.50`, `value_lambda=0.80`, global 75% quantile filtering
  (`filter_stratify="none"`).
- **Keep credit-clock and selection knobs opt-in** for diagnostics, and never
  let a turn-aligned trace drive row selection without decoupling
  `selection_lambda_clock="decision"`.
- **Revisit if:** a wider Scene backbone (`W384L12_P6`) or a multi-set /
  instant-heavy format exhibits persistent cast-timing errors in an offline
  branch probe at late training (`>= u2000`), or if critic-trunk separation
  removes the gradient-norm competition that hurt `value_lambda=0.95`.

## Scene offline probe (2026-12-12, `small_exit/anchor-u400@81002` raw)

Before queuing the nine warm-Adam forks, both offline probes ran locally on M4
Max MPS (`float32`, seed `67901`) against the Scene `u400` raw collection
policy (`00000400-raw.safetensors`, matching self-play collection weights):

- **Causal cast-vs-pass branch probe (120 balanced TLA roots, 1,920 paired
  continuations, 0 failures / 0 dropped pairs):** Unlike the earlier v11
  champion (which over-cast on the opponent's turn by −4.53 pp), Scene `u400`
  under-cast in Main 2: forcing a cast beat forcing a pass by **+6.25 pp**
  (paired SE `2.08 pp`, `Q(cast) - Q(pass) = +0.1250 ± 0.0415`), while Main 1
  (`−1.41 ± 1.75 pp`) and Opponent turn (`+1.09 ± 1.60 pp`) were within 1 SE of
  zero (overall `+1.98 ± 1.08 pp`).
- **Filter replay (20,814 complete-game rows across 2,058 rounds, mean round
  size `10.11` / row-weighted `19.50`):**

| Trace | `adv_std` | `advantage_scale` | MSE | `bias^2` | Var | Sign agree | Global pass / cast retention | Pass timing (M1 / M2 / Opp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `decision-0.50` | 0.1079 | 1.0000 | 0.1396 | 0.1339 | 0.0057 | 35.8% | 18.8% / 42.7% | 19.1% / 17.7% / 18.0% |
| `own-turn-0.00` | 0.2724 | 0.5899 | 0.1212 | 0.0994 | 0.0218 | 46.7% | 24.8% / 27.3% | 27.0% / 21.5% / 10.3% |
| `own-turn-0.10` | 0.2772 | 0.5783 | 0.1163 | 0.0942 | 0.0221 | 47.5% | 25.0% / 26.8% | 24.7% / 24.1% / 10.3% |
| `own-turn-0.50` | 0.3423 | 0.4731 | **0.1008** | **0.0639** | 0.0369 | **50.0%** | 26.0% / 25.2% | 24.7% / 22.8% / 16.5% |
| `phase-segment-0.70` | 0.2430 | 0.6196 | 0.1131 | 0.0893 | 0.0238 | 44.2% | 25.6% / 24.2% | 19.8% / 26.6% / 29.1% |
| `action_type` stratify (`dec-0.50`) | 0.1079 | 1.0000 | — | — | — | — | 25.0% / 25.0% | 26.3% / 21.5% / 25.3% |

## Study design and operational notes

- **Architecture and training setup:** Scene `w160l8-p4` (5.78M params, 5×32
  BF16-aligned heads, modernized Transformer program encoder, `card_frames=False`,
  RMSNorm + SwiGLU, `ema=0.99` with warmup, #1000 VRAM caps) over closed-deck
  TLA trophy pools (`complete-games`, 256 streams, `+400` updates from warm-Adam
  `u400`, constant `lr=1e-4`, `tau=0.01259`, no kickstarting).
- **Evaluation protocol:** Local $0 scoring on M4 Max MLX
  (`ETUDE_EVAL_WORKERS=1`, BF16):
  - `tla-w160-native-v4-curve`: 64 crossed deals (256 games/ckpt) at
    `u100/u200/u300/u400` across all 9 arms (36 ckpts, 9,216 games, 0 failed).
  - `tla-w160-native-v4-endpoint-extra`: +64 deals at `u400` (128 deals / 512
    games per arm; 2,560 games, 0 failed).
  - `tla-w160-control-a-u200` (64 deals × 8 challengers, 4,096 games) and
    `tla-w160-control-a-u400` (128 deals × 8 challengers, 8,192 games; 0 failed).
  - `tla-w160-parent-kl`: 32 held-out deals (128 parent-driven games) at `u200`
    and `u400` against `small_exit/anchor-u400@81002` `00000400-ema.safetensors`.
- **Strongest confounds:** Single seed per challenger arm (mitigated by the
  `w160-control-b` A/A noise floor), compact `w160l8-p4` width vs standing
  `W384L12_P6`, and TLA-only instant density.
- **Operational notes:**
  - *2026-12-12:* Historical v11 Wave 1 runs (`fork-control-a@67901`,
    `fork-control-b@67902`, `fork-round-raw@67901`) and `evals-5c52b635b602`
    already occupied those names in R2 under `credit_assignment_forks`; this
    Scene `w160l8-p4` screen uses distinct `w160-*` run names and `tla-w160-*`
    tournament/seating names for full isolation.
  - *2026-12-12:* All 9 arms trained 8-way packed on `colab-g4-s8-4cea2837dde6`
    (`max_hours=11.9`, `Resources(vram_gb=8, ram_gb=11, vcpus=2)`). Eight arms
    completed in 2 clean attempts (hitting the conservative unshared-rate
    attempt deadline with `exit 75` saved stops); `w160-segment-070` finished
    in 1 attempt (`6,309s` active). An Etude Server timeout storm around
    10:13–10:49 UTC delayed status sync for 4 finished arms after their R2
    u400 checkpoints had already sealed; those server slots were cleared and
    the host cycled cleanly with all 9/9 runs marked `done: succeeded` and
    zero active rentals remaining.

## Historical v11 offline probe context (2026-12-03, MTG-572)

An earlier offline probe of the v11 TLA/FDN champion (`w384l8@65501`, raw u400)
motivated the 9-arm design: forcing a cast on the opponent's turn scored
`−4.53 ± 1.48 pp` relative to passing, `own-turn-0.50` raised global pass
retention from `11.9%` to `21.4%`, and `phase-segment-0.70` had the lowest v11
MSE (`0.0911` vs `0.1232`). Scene `u400` showed a different timing profile
(Main 2 under-casting rather than opponent-turn over-casting) and was
re-probed and recalibrated before training.

## Evidence & provenance

[Experiment declaration](../credit_assignment_forks.py) ·
[Offline probe CLI](../../docs/learning.md#comparing-clocks-offline).

- **Launched revision:** `632dfc0874` (2026-12-12, `colab-g4-s8`, `--stage train`,
  limit `$25.00`, settled launcher cost `~$2.94`).
- **Parent anchor:** `small_exit/anchor-u400@81002` (`e45f91b3e3ec`, 400 updates,
  `00000400-learner.safetensors` sha256 `5f99fed4...`, `00000400-ema.safetensors`
  sha256 `2b77aec0...`, ~14.52 CU / ~$1.45).
- **Completed training runs (all 9 `done: succeeded`, `updates=400`, `colab-g4-s8-4cea2837dde6`):**
  - `credit_assignment_forks/w160-control-a@67901` (`55ffddb70536420aa57a6e288c2e5194`, 21.76M trans, 8,411s, ~$0.27)
  - `credit_assignment_forks/w160-control-b@67902` (`3434442f85bf4caebeec24f045bce3ea`, 21.17M trans, 8,644s, ~$0.26)
  - `credit_assignment_forks/w160-round-raw@67901` (`9b821c9fc9334c8b9077e226972379b2`, 22.70M trans, 8,807s, ~$0.31)
  - `credit_assignment_forks/w160-round-fixed@67901` (`284b53dd5d5040739f099258618a1ac2`, 21.23M trans, 8,212s, ~$0.30)
  - `credit_assignment_forks/w160-round-000@67901` (`f64fe4afa46f45c38836f744de02d9be`, 21.98M trans, 8,762s, ~$0.35)
  - `credit_assignment_forks/w160-round-010@67901` (`c69feb6360cb48739215e19cc48a98c3`, 22.33M trans, 8,709s, ~$0.37)
  - `credit_assignment_forks/w160-strat@67901` (`2fb6d01b345a475c9e26f87d509eb69f`, 21.55M trans, 8,439s, ~$0.37)
  - `credit_assignment_forks/w160-v095@67901` (`1c320e2e239b4adfb7f13525f779d225`, 20.75M trans, 8,140s, ~$0.37)
  - `credit_assignment_forks/w160-segment-070@67901` (`0fff306b2bc047f5831c75204bebcef3`, 21.34M trans, 6,309s, ~$0.28)
