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
- **Parent anchor (true warm-Adam):** A Scene `w160l8-p4` `u400` learner
  milestone (`00000400-learner.safetensors`, carrying raw weights, EMA weights
  with `ema_updates=400`, and Adam moments). Target anchor is
  `small_exit/anchor-u400@81002` (finished `u400` on Colab G4 at ~14.52 CU /
  ~$1.45; `81001` finished at ~11.14 CU / ~$1.11, both awaiting courier
  delivery at design time), with a self-contained `--stage anchor` fallback
  (`parent-u400`, `max_usd=$2.00`) if delivery does not complete.
- **Offline Scene probe before queuing fixed-selection forks:** Before launching
  `wave2`/`wave3`, run `scripts/credit_assignment_probe.py filter-replay`
  (`--population tla --batch-closure complete-games`) and `branch-probe` on the
  Scene `u400` parent checkpoint to measure Scene Main 1 / Main 2 / opponent-turn
  cast-vs-pass outcomes and empirical Scene `advantage_scale` constants.
  `training_jobs()` blocks fixed-selection arms until `ADVANTAGE_SCALES_CALIBRATED`
  is set from that probe so stale v11 scales cannot be reused silently.
- **Nine warm-Adam arms (`+400` updates, `u400 -> u800`, EMA export):**
  - *Wave 1 (noise floor + uncoupled own-turn):* `fork-control-a` (seed 67901),
    `fork-control-b` (seed 67902, A/A noise floor), and `fork-round-raw`
    (`policy_lambda_clock="own-turn"`, $\lambda_\pi = 0.50$, driving both credit
    and row selection).
  - *Wave 2 (credit vs selection, stratification, critic trace):*
    `fork-round-fixed` (`own-turn`, $\lambda_\pi = 0.50$), `fork-round-000`
    (`own-turn`, $\lambda_\pi = 0.00$), and `fork-round-010` (`own-turn`,
    $\lambda_\pi = 0.10$) — all with decoupled `decision-0.50` selection and
    calibrated Scene `advantage_scale` — plus `fork-strat`
    (`filter_stratify="action_type"`) and `fork-v095` (`value_lambda=0.95`).
  - *Wave 3 (phase-segment clock):* `fork-segment-070` (`phase-segment`,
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
  - Direct head-to-head vs `fork-control-a`: 64 crossed deals at `u200` and 128
    crossed deals (512 games/pair) at `u400`, including `fork-control-b` for the
    empirical A/A spread.
  - Fixed-parent timing KL (`timing_drift.play`): 32 held-out TLA deals (128
    parent-driven games) at `u200` and `u400` measuring `KL(fork || parent)`,
    reverse KL, and cast-probability shift in `main1`, `main2`, and
    `opponent_turn`.
  - Optional Real-Game Value Lens (`scripts/run_value_lens.py` on M4 Max MLX)
    on `fork-v095` and top finalists to check split-half critic GapMSE on
    contested held-out roots.
- **Placement and cost cap:** Colab-only (`colab-g4-s8` preferred,
  `colab-l4-4x-s2` fallback, `max_hours=11.9`, no RunPod). At
  `Resources(vram_gb=8, ram_gb=11, vcpus=2)`, up to 8 arms pack onto one
  `colab-g4-s8` behind active Colab experiments. Per-fork cap is `$2.25`
  (`$20.25` across 9 forks; `$22.25` max with fallback anchor; hard experiment
  cap `<= $25.00`, expected actual ~$7–$13).
- **Strongest confounds:** (1) Single training seed per challenger arm (mitigated
  by the `fork-control-b` A/A noise floor and top-candidate second-seed
  confirmation if a clear winner emerges); (2) `w160l8-p4` is narrower than the
  standing `W384L12_P6` default, so a credit-clock win on `w160l8-p4` must be
  checked for critic-quality dependence before promoting unconditionally;
  (3) TLA-only closed-deck training may differ from multi-set instant density.
- **Decision rule:** Make a best-guess recommendation from the full evidence
  (head-to-head vs both controls, `native-v4` curve, Main 1 / Main 2 /
  opponent-turn timing behavior, training stability, and wall-time cost) without
  a rigid pre-set switch bar.

## Scene offline probe (pending)

*To be populated after running `scripts/credit_assignment_probe.py filter-replay`
and `branch-probe` on the Scene `u400` parent checkpoint.*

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
