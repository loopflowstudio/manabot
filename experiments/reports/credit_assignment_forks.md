# Scene credit assignment when both casting and passing are legal

Does replacing the default per-decision actor trace (`decision`, $\lambda_\pi = 0.50$)
with turn-aligned or phase-segment credit clocks, decoupled row selection,
action-type stratification, or a longer critic trace ($\lambda_V = 0.95$)
improve held-out TLA playing strength and cast timing on our Scene policy
architecture? This replaces the unrun v11 fork screen with a Scene warm-Adam
9-arm screen (`u400 -> u800`, EMA export) on Colab G4, scored locally at $0 on
M4 Max MLX. Training forks have not yet run.

## Study design

- **Question:** On Scene `w160l8-p4` (RMSNorm + SwiGLU, modernized Transformer
  program encoder, `card_frames=False`, `ema=0.99` with warmup, #1000 VRAM caps)
  over closed-deck TLA trophy pools, does changing the credit clock, row
  selection, action-type stratification, or critic $\lambda_V$ beat the standing
  `decision-0.50` / `value_lambda=0.80` control in held-out TLA play and
  Main 1 / Main 2 / opponent-turn cast timing?
- **Parent anchor (true warm-Adam):** Pinned to `small_exit/anchor-u400@81002`
  (`00000400-learner.safetensors`, carrying raw weights, EMA weights with
  `ema_updates=400`, and warm Adam moments at 20.12M transitions; finished on
  Colab G4 at ~14.52 CU / ~$1.45), with `00000400-ema.safetensors` as the
  fixed-parent timing KL anchor. A self-contained `--stage anchor` fallback
  (`parent-u400`, `max_usd=$2.00`) remains declared when `PARENT_LEARNER` is
  unset.
- **Offline Scene probe before queuing fixed-selection forks:** Before launching
  `wave2`/`wave3`, run `scripts/credit_assignment_probe.py filter-replay`
  (`--population tla --batch-closure complete-games`) and `branch-probe` on the
  Scene `u400` parent checkpoint to measure Scene Main 1 / Main 2 / opponent-turn
  cast-vs-pass outcomes and empirical Scene `advantage_scale` constants.
  `training_jobs()` blocks fixed-selection arms until `ADVANTAGE_SCALES_CALIBRATED`
  is set from that probe so stale v11 scales cannot be reused silently.
- **Nine warm-Adam arms (`+400` updates, `u400 -> u800`, EMA export):**
  - *Wave 1 (noise floor + uncoupled own-turn):* `w160-control-a` (seed 67901),
    `w160-control-b` (seed 67902, A/A noise floor), and `w160-round-raw`
    (`policy_lambda_clock="own-turn"`, $\lambda_\pi = 0.50$, driving both credit
    and row selection).
  - *Wave 2 (credit vs selection, stratification, critic trace):*
    `w160-round-fixed` (`own-turn`, $\lambda_\pi = 0.50$), `w160-round-000`
    (`own-turn`, $\lambda_\pi = 0.00$), and `w160-round-010` (`own-turn`,
    $\lambda_\pi = 0.10$) — all with decoupled `decision-0.50` selection and
    calibrated Scene `advantage_scale` — plus `w160-strat`
    (`filter_stratify="action_type"`) and `w160-v095` (`value_lambda=0.95`).
  - *Wave 3 (phase-segment clock):* `w160-segment-070` (`phase-segment`,
    $\lambda_\pi = 0.70$, decoupled `decision-0.50` selection, calibrated Scene
    `advantage_scale`).
- **Control, matching clock, and paired deals:** Equal updates (`+400` updates
  from `u400` with constant `u401` standing rates `lr=1e-4`, `tau=0.01259...`,
  no kickstarting, `checkpoint_weights="ema"`), tracking active seconds and
  learner decisions alongside updates. All evaluation runs locally at $0 on M4
  Max MLX (`ETUDE_EVAL_WORKERS=1`, BF16, never `mini-r2`):
  - Held-out TLA vs `native-v4`: 64 crossed deals (256 games/ckpt) at
    `u100/u200/u300/u400` + 64 extra deals at `u400` (128 crossed deals / 512
    games/arm), recording `behaviour` cast-when-able rates for `main1`, `main2`,
    and `opponent_turn`.
  - Direct head-to-head vs `w160-control-a`: 64 crossed deals at `u200` and 128
    crossed deals (512 games/pair) at `u400`, including `w160-control-b` for the
    empirical A/A spread.
  - Fixed-parent timing KL (`timing_drift.play`): 32 held-out TLA deals (128
    parent-driven games) at `u200` and `u400` measuring `KL(fork || parent)`,
    reverse KL, and cast-probability shift in `main1`, `main2`, and
    `opponent_turn`.
  - Optional Real-Game Value Lens (`scripts/run_value_lens.py` on M4 Max MLX)
    on `w160-v095` and top finalists to check split-half critic GapMSE on
    contested held-out roots.
- **Placement and cost cap:** Colab-only (`colab-g4-s8` preferred,
  `colab-l4-4x-s2` fallback, `max_hours=11.9`, no RunPod). At
  `Resources(vram_gb=8, ram_gb=11, vcpus=2)`, up to 8 arms pack onto one
  `colab-g4-s8` behind active Colab experiments. Per-fork cap is `$2.25`
  (`$20.25` across 9 forks; `$22.25` max with fallback anchor; hard experiment
  cap `<= $25.00`, expected actual ~$7–$13).
- **Strongest confounds:** (1) Single training seed per challenger arm (mitigated
  by the `w160-control-b` A/A noise floor and top-candidate second-seed
  confirmation if a clear winner emerges); (2) `w160l8-p4` is narrower than the
  standing `W384L12_P6` default, so a credit-clock win on `w160l8-p4` must be
  checked for critic-quality dependence before promoting unconditionally;
  (3) TLA-only closed-deck training may differ from multi-set instant density.
- **Operational notes:**
  - *2026-12-12:* Historical v11 Wave 1 runs (`fork-control-a@67901`,
    `fork-control-b@67902`, `fork-round-raw@67901`) and `evals-5c52b635b602`
    (`tla-parent-kl`) already exist under `credit_assignment_forks` in R2;
    this Scene `w160l8-p4` screen uses distinct `w160-*` run names and
    `tla-w160-*` tournament/seating names so Etude never collides with or
    reuses legacy v11 state.
- **Decision rule:** Make a best-guess recommendation from the full evidence
  (head-to-head vs both controls, `native-v4` curve, Main 1 / Main 2 /
  opponent-turn timing behavior, training stability, and wall-time cost) without
  a rigid pre-set switch bar.

## Scene offline probe (2026-12-12, `small_exit/anchor-u400@81002` raw)

Before queuing the 9 warm-Adam forks, both offline probes ran locally on M4 Max
MPS (`float32`, seed `67901`) against the Scene `u400` raw collection policy
(`00000400-raw.safetensors`, matching self-play collection weights):

- **Causal cast-vs-pass branch probe (120 balanced TLA roots, 1,920 paired
  continuations, 0 failures / 0 dropped pairs):** Unlike the earlier v11
  champion (which over-cast on the opponent's turn by −4.53 pp), Scene `u400`
  is **under-casting in Main 2**: forcing a cast beat forcing a pass by
  **+6.25 pp** (paired SE 2.08 pp, `Q(cast) - Q(pass) = +0.1250 ± 0.0415`),
  while Main 1 (−1.41 ± 1.75 pp) and Opponent turn (+1.09 ± 1.60 pp) were within
  1 SE of zero (overall +1.98 ± 1.08 pp).
- **Trace bias/variance tradeoff on Scene:** `own-turn-0.50` won offline on
  **both** MSE and sign agreement, cutting MSE by **27.8%** (0.1008 vs. 0.1396
  for `decision-0.50`), cutting squared bias in half (0.0639 vs. 0.1339), and
  lifting sign agreement by **+14.2 pp** (50.0% vs. 35.8%). `decision-0.50`
  had the worst MSE and lowest sign agreement of all 11 tested traces:

| Trace | `adv_std` | `advantage_scale` | MSE | `bias^2` | Var | Sign agree | Global pass / cast retention | Pass timing (M1 / M2 / Opp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `decision-0.50` | 0.1079 | 1.0000 | 0.1396 | 0.1339 | 0.0057 | 35.8% | 18.8% / 42.7% | 19.1% / 17.7% / 18.0% |
| `own-turn-0.00` | 0.2724 | 0.5899 | 0.1212 | 0.0994 | 0.0218 | 46.7% | 24.8% / 27.3% | 27.0% / 21.5% / 10.3% |
| `own-turn-0.10` | 0.2772 | 0.5783 | 0.1163 | 0.0942 | 0.0221 | 47.5% | 25.0% / 26.8% | 24.7% / 24.1% / 10.3% |
| `own-turn-0.50` | 0.3423 | 0.4731 | **0.1008** | **0.0639** | 0.0369 | **50.0%** | 26.0% / 25.2% | 24.7% / 22.8% / 16.5% |
| `phase-segment-0.70` | 0.2430 | 0.6196 | 0.1131 | 0.0893 | 0.0238 | 44.2% | 25.6% / 24.2% | 19.8% / 26.6% / 29.1% |
| `action_type` stratify (`dec-0.50`) | 0.1079 | 1.0000 | — | — | — | — | 25.0% / 25.0% | 26.3% / 21.5% / 25.3% |

- **Credit-vs-selection skew (20,814 complete-game rows across 2,058 rounds,
  mean round size 10.11 / row-weighted 19.50):** Under `decision-0.50`, cast
  rows are retained 2.27× as often as pass rows (42.7% vs. 18.8%). Switching
  to `own-turn-0.50` removes the aggregate pass/cast skew (26.0% / 25.2%) while
  shifting pass retention away from opponent-turn passes (16.5%, and 10.3% for
  `own-turn-0.00/0.10`); `phase-segment-0.70` instead boosts opponent-turn pass
  retention to 29.1%. All four fixed-selection arms use the Scene-calibrated
  `advantage_scale` constants above (`0.5899`, `0.5783`, `0.4731`, `0.6196`).

## Historical v11 offline probe context (2026-12-03, MTG-572)

An earlier offline probe of the v11 TLA/FDN champion (`w384l8@65501`, raw u400)
motivated the 9-arm design without running the training forks:

- **Forced cast vs. pass (120 held-out roots, 1,920 paired continuations):**
  forcing a cast on the opponent's turn scored **−4.53 points** (paired SE 1.48)
  relative to forcing a pass; Main 1 (+0.78 ± 2.83) and Main 2 (−1.56 ± 1.66)
  were within one SE of zero; overall −1.77 ± 1.21.
- **Credit vs. selection confound (16,384 exact-quota rows):** switching from
  `decision-0.50` to `own-turn-0.50` raised global pass retention from 11.9% to
  21.4% (25.4% in Main 1 vs. 10.9% on the opponent's turn), while
  `phase-segment-0.70` kept 16.6% in Main 1 and 21.8% on the opponent's turn,
  and action-type stratification balanced aggregate pass/cast retention near 25%.
- **Trace bias/variance tradeoff:** `phase-segment-0.70` had the lowest pooled
  MSE (0.0911 vs. 0.1232 for `decision-0.50`), while `own-turn-0.50` and
  `game-turn-0.70` had the highest sign agreement (41.7% vs. 35.8%) and ~57%
  lower squared bias.

Those v11 numbers are retained strictly as background; the Scene run re-measures
both probes and recalibrates `advantage_scale` on Scene before queuing
fixed-selection arms.

## Evidence

[Experiment declaration](../credit_assignment_forks.py) ·
[Offline probe CLI](../../docs/learning.md#comparing-clocks-offline).

### Run provenance

- **Launched revision:** `632dfc0874` (2026-12-12, `colab-g4-s8`, `--stage train`,
  limit raised to `$25.00`).
- **Parent anchor:** `small_exit/anchor-u400@81002` (`e45f91b3e3ec`, 400 updates,
  `00000400-learner.safetensors` sha256 `5f99fed4...`, `00000400-ema.safetensors`
  sha256 `2b77aec0...`, ~14.52 CU / ~$1.45).
- **Admitted training runs (9 warm-Adam forks, `u400 -> u800`, EMA export):**
  - `credit_assignment_forks/w160-control-a@67901` (`55ffddb70536420aa57a6e288c2e5194`)
  - `credit_assignment_forks/w160-control-b@67902` (`3434442f85bf4caebeec24f045bce3ea`)
  - `credit_assignment_forks/w160-round-raw@67901` (`9b821c9fc9334c8b9077e226972379b2`)
  - `credit_assignment_forks/w160-round-fixed@67901` (`284b53dd5d5040739f099258618a1ac2`)
  - `credit_assignment_forks/w160-round-000@67901` (`f64fe4afa46f45c38836f744de02d9be`)
  - `credit_assignment_forks/w160-round-010@67901` (`c69feb6360cb48739215e19cc48a98c3`)
  - `credit_assignment_forks/w160-strat@67901` (`2fb6d01b345a475c9e26f87d509eb69f`)
  - `credit_assignment_forks/w160-v095@67901` (`1c320e2e239b4adfb7f13525f779d225`)
  - `credit_assignment_forks/w160-segment-070@67901` (`0fff306b2bc047f5831c75204bebcef3`)
