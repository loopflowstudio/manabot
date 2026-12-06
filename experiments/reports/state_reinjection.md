# Restarting self-play from contested boards

Restarting some self-play games from close board states did not sharpen
the critic. Both the late and midgame restart arms lost to both
fresh-only controls and took longer to train. Keep fresh-only self-play
as the default.

- **Primary head-to-head strength (pooled over `+100`, `+150`, `+200`, 64 TLA +
  64 FDN deals × 4 crossed legs = 1,536 planned games per opponent):**
  - `late-restarts` lost to **both** controls: **45.37%** `[43.06%, 47.59%]` vs
    `control-a` (`696.0/1,534` valid) and **47.04%** `[45.12%, 48.96%]` vs
    `control-b` (`722.0/1,535` valid).
  - `midgame-restarts` lost to **both** controls: **42.93%** `[40.90%, 44.92%]`
    vs `control-a` (`659.0/1,535` valid) and **44.95%** `[42.74%, 47.20%]` vs
    `control-b` (`690.0/1,535` valid).
  - Fresh controls matched near parity (`control-b` vs `control-a`: **48.63%**
    `[46.74%, 50.52%]`, `747.0/1,536`).
  - Both restart arms also trailed both controls against `native-v4` by
    `3.5–4.4` percentage points (`40.81%` and `40.76%` vs `45.18%` and `44.27%`)
    and took `12–17%` longer per 200 updates in active training time.
- **Value Lens (`--self-rollouts` at `+200` vs same-seed `control-a`, 128
  held-out roots):** neither arm achieved the predicted 19% GapMSE drop on its
  targeted contested slice; both moved sharply higher (worse calibration, lower
  correlation, more sign flips):
  - `late-restarts`: `contested late (T6+)` rose `+131.3%` (`0.0930 ± 0.0246` vs
    `0.0402 ± 0.0106`, `+1.97 SE`, unresolved just shy of the `2.00 SE` screen);
    `contested before late (T2–5)` was unresolved (`0.0168 ± 0.0058` vs
    `0.0195 ± 0.0067`, `-0.30 SE`, comparable to `control-b`'s `0.0173`).
  - `midgame-restarts` (`2/4,096` scoring rollouts censored by a native
    `Waterbend` engine error): `contested midgame (T2–7)` rose `+119.5%`
    (`0.0641 ± 0.0160` vs `0.0292 ± 0.0070`, `diff = +0.0349` vs `2*SE = 0.0349`,
    borderline unresolved at 4 decimal places), while broader `contested (15–85%)`
    (`+143.8%`, `+2.52 SE`) and `contested late (T6+)` (`+161.9%`, `+2.00 SE`)
    were resolved increases.
- **Mechanism clue (holding the bundle caveat open):** because fresh games kept
  only the top-25% advantage-filtered rows in critic loss while
  `snapshot_critic_scope="all"` kept 100% of restart rows, the 20% episode
  restart budget became **40.8%** (`late-restarts`) and **48.4%**
  (`midgame-restarts`) of all critic rows, training nearly half the critic
  budget on unbootstrapped terminal-outcome (`lambda=1.0`) targets from repeated
  fixed-hand roots. This screen refutes the bundled restart recipe; it does not
  isolate whether advantage-filtered, TD-bootstrapped restarts alone would still
  fail.

## Design

Train one from-scratch `w384l8` parent to u400 on closed decklists. Each
seat independently chooses TLA or FDN with equal probability, then a
playable deck from that training split. Start each +200-update fork from
the same stored learner milestone with raw weights, EMA and Adam intact.
The fork update clocks restart, so pin LR and damping to the parent's u401
rates. Score raw weights and use fork seed 78811 for the two restart arms
and control A, 78812 for control B. The two controls estimate the variation
between fresh-only runs. Neither restart arm is dropped because the
parent's pooled late-game Brier is already low.

Both restart arms reserve 80% of episode starts for fresh games and target
up to 20% restarts once the bank has eligible roots. Sample uniformly from
the bank and play one continuation per drawn root, with independently
shuffled libraries and no artificial horizon. Capture only fresh decisions
with at least three legal actions. Late restarts use full turn 6 onward
and a life difference at most 10. Midgame restarts use full turns 2–7, a
life difference at most 10, and at least 6 life on both sides. At most
32 roots per update enter the capture path, at 5% probability per eligible
decision. Record the realized starts, eligible rows, retained actor rows and
critic rows rather than treating the 20% episode budget as a row share.

The arms change three things together. They change where games start, keep
all positive-weight restart rows in critic loss, and use terminal outcome
targets on those rows. Fresh games keep their existing actor and critic
filter and value trace. This screen cannot isolate re-injection from the
critic-filter question (MTG-566), or identify an optimal allocation.

### Preregistered prediction

We predicted that at least one restart arm would score at least 55%
against **each** fresh-only control, pooled over matched +100, +150,
and +200 checkpoints. At +200 we expected a Value Lens GapMSE decrease
of at least 19% of the same-seed control's GapMSE on `contested late (T6+)`
for late restarts and on `contested midgame (T2-7)` for midgame restarts.
For late restarts we also expected a decrease of at least 10% on
`contested before late (T2-5)`, before any late restart starts. Each policy
supplies its own continuation outcomes on the same roots. Scores at or
below 50% against either control refute that arm's strength prediction.
A GapMSE difference within two combined standard errors is unresolved,
even if the point estimate meets the prediction. A resolved increase runs
against the value prediction. The total paid-compute cap is **$6.50**
($1.50 for the parent and $1.25 per fork). Lens and held-out evaluation use
owned compute.

## Readout

1. **Parent Value Lens before the forks.** Capture 128 held-out self-play
   roots with 16 pilot and 16 + 16 scoring continuations per root. Publish
   GapMSE, its root-level standard error, and correlation by progress
   decile and for contested midgame (full turns 2–7), contested before late
   (full turns 2–5), and contested late (full turn 6 onward). Pilot win
   probabilities of 15–85% define the contested slices. The noise floor
   is conditional on the dealt hidden hand, which remains fixed during
   library shuffles.
2. **Primary held-out full games.** At each fork endpoint, play 64 TLA
   and 64 FDN held-out deals, each with four crossed deck and starting-seat
   legs, against the control checkpoints at the same update. Count complete
   deals and report their denominator by set and opponent. For pooled
   intervals, resample deals within set, keeping all legs and checkpoints
   for a deal together. +100, +150, and +200 are checkpoints of one training
   seed per arm, not three replications. Confirm a promising arm on another
   training seed before promoting it. Read active training time alongside
   matched-update scores. The secondary native-v4 comparison plays 32 deals
   per set per checkpoint (256 games).
3. **Critic readout.** Re-score all forks on the cached parent roots to
   measure agreement with the parent's play. For arm-specific calibration
   use `score --self-rollouts`, which keeps the same roots and pilot
   membership but scores outcomes under each arm's policy. Subtract the
   same-seed control's signed GapMSE from the arm's. Read the difference
   against twice `sqrt(SE_arm² + SE_control²)`. This is a screening rule
   using the two marginal root-level errors, not a paired confidence
   interval or an estimate of variation across training seeds. If either
   error is unavailable, the difference is unresolved. A nonpositive
   control estimate cannot establish a relative reduction. A decrease
   before turn 6 with improved late calibration supports the bootstrapping
   hypothesis without isolating the mechanism.

   Keep collection-time fresh Brier as a secondary online diagnostic.
   Summarize available progress deciles as early 0–2, mid 3–6, and late
   7–9. Mid-progress Brier overlaps full turns 6 and later, so it cannot
   distinguish a gain before the restart region. The Etude report shows
   the contributing decile series and snapshot accounting before the
   module norms.

The [Etude declaration](../state_reinjection.py) releases the four forks
only after the finished parent exposes `out/policies/00000400-learner.safetensors`.
For Step 0, take the parent's `00000400-raw.safetensors` and use the
[Value Lens capture command](../../docs/evaluation.md#real-game-value-lens)
with `--games 128 --roots 128`.
Review the GPU launch quote against the paid cap and use the owned
`mini-r2` pool for evaluation. Stage 0, Step 0, and Wave 1 are complete and
scored below.

## Operational log

- **2026-12-05:** Adjusted packing settings without changing the scientific
  question, model, learning rates, or `$6.50` cap: set `workers=1, threads=1`
  for 8-slot `colab-g4-s8` packing, `max_hours=5` on `parent-u400` with
  `max_attempts=3` (fits G4 #1's remaining lease window and resumes cleanly on
  renewal), and split `eval_jobs` to one checkpoint per `EvalJob` for `mini-r2`
  memory headroom.
- **2026-12-06:** `parent-u400@78801` reached `u332` cleanly (`exit 75` at the
  deadline, `~5.45 CU / ~$0.55`, 3/3 attempts used); raised `max_attempts=6` to
  resume the same run ID in place for the final 68 updates to `u400`.
- **2026-12-06:** `parent-u400@78801` completed `400/400` updates on
  `colab-g4-s8-fa92283a57e9` (`~7.12 CU / ~$0.71`, 4/6 attempts, commit
  `9db0cf4f218f`). Completed Step 0 (128-root Parent Value Lens on M4 Max MLX
  `bf16`, `$0.00`, `11m 10s`, `6.94 GiB` peak RSS, `0/2048` pilot and `0/4096`
  scoring rollouts censored) before queueing Wave 1.
- **2026-12-06:** All four Wave 1 forks completed `200/200` updates on
  `colab-g4-s8-dce40ffef541` at commit `836b343eec62` (3–4/6 attempts each via
  clean `exit 75` checkpoints). All 27 single-checkpoint `EvalJob`s completed on
  owned `mini-r2` (`evals-d3ae2d028814`: `1,152/1,152` matches;
  `evals-a6417e149a4d`: `1,536/1,536` matches; `$0.00`).
- **2026-12-06:** During the local M4 Max Value Lens `--self-rollouts` pass on
  `midgame-restarts`, 2 of 4,096 rollouts triggered a rare native `Waterbend`
  empty-action-space bug (`Foggy Swamp Vinebender`). Added opt-in
  `censor_game_errors=True` to `manabot/eval/policy_games.py` (used by
  `manabot/eval/value_lens.py`) so rare native engine errors censor the affected
  rollout rather than aborting the lens run; `control-a`, `control-b`, and
  `late-restarts` had `0/4,096` censored rollouts.

## Wave 1: Primary held-out full games

All 15 head-to-head tournaments (`128` deals = `64 TLA + 64 FDN` × `4` crossed
legs = `512` games per checkpoint) and 12 `native-v4` tournaments (`64` deals =
`32 TLA + 32 FDN` × `4` legs = `256` games per checkpoint) finished on `mini-r2`
(`10,746/10,752` valid games; only 6 FDN observation/environment truncations
across the entire study). Pooled 95% confidence intervals resample deals within
each set (`10,000` bootstrap draws), keeping all four crossed legs and all three
checkpoints for a deal together.

### Pooled head-to-head over matched `+100 / +150 / +200` checkpoints

| Matchup | Pooled win rate `[95% CI]` | Valid score (of 1,536) | Full-denom bounds | TLA `[95% CI]` (complete deals) | FDN `[95% CI]` (complete deals) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `late-restarts` vs `control-a` | **45.37%** `[43.06%, 47.59%]` | `696.0 / 1,534` | `45.31–45.44%` | `46.22% [43.36, 48.96]` (`64/64`) | `44.52% [40.78, 48.04]` (`62/64`) |
| `late-restarts` vs `control-b` | **47.04%** `[45.12%, 48.96%]` | `722.0 / 1,535` | `47.01–47.07%` | `46.61% [44.01, 49.09]` (`64/64`) | `47.46% [44.52, 50.39]` (`63/64`) |
| `midgame-restarts` vs `control-a` | **42.93%** `[40.90%, 44.92%]` | `659.0 / 1,535` | `42.90–42.97%` | `44.40% [41.67, 47.01]` (`64/64`) | `41.46% [38.41, 44.50]` (`63/64`) |
| `midgame-restarts` vs `control-b` | **44.95%** `[42.74%, 47.20%]` | `690.0 / 1,535` | `44.92–44.99%` | `45.57% [42.45, 48.57]` (`64/64`) | `44.33% [41.07, 47.59]` (`63/64`) |
| `control-b` vs `control-a` *(A/A)* | **48.63%** `[46.74%, 50.52%]` | `747.0 / 1,536` | `48.63–48.63%` | `48.18% [45.70, 50.65]` (`64/64`) | `49.09% [46.22, 51.95]` (`64/64`) |

### Per-checkpoint head-to-head trajectory (512 planned games per cell)

| Matchup | `+100` `[95% CI]` | `+150` `[95% CI]` | `+200` `[95% CI]` |
| --- | ---: | ---: | ---: |
| `late-restarts` vs `control-a` | `44.73% [41.02, 48.24]` (`128/128`) | `43.92% [40.31, 47.27]` (`126/128`) | `47.46% [44.34, 50.59]` (`128/128`) |
| `late-restarts` vs `control-b` | `48.83% [45.70, 51.95]` (`128/128`) | `46.97% [43.90, 50.00]` (`127/128`) | `45.31% [41.99, 48.44]` (`128/128`) |
| `midgame-restarts` vs `control-a` | `41.88% [38.75, 45.01]` (`127/128`) | `42.38% [39.26, 45.51]` (`128/128`) | `44.53% [41.41, 47.66]` (`128/128`) |
| `midgame-restarts` vs `control-b` | `43.05% [39.76, 46.37]` (`127/128`) | `45.31% [42.19, 48.44]` (`128/128`) | `46.48% [43.16, 49.61]` (`128/128`) |
| `control-b` vs `control-a` *(A/A)* | `48.24% [44.92, 51.37]` (`128/128`) | `48.44% [45.31, 51.56]` (`128/128`) | `49.22% [46.09, 52.15]` (`128/128`) |

### Secondary held-out play vs `native-v4` (256 planned games per checkpoint)

| Arm | `+100` | `+150` | `+200` | Pooled `[95% CI]` | TLA / FDN pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| `control-a` | `44.14%` (`64/64`) | `46.09%` (`64/64`) | `45.31%` (`64/64`) | **45.18%** `[41.28%, 49.09%]` | `44.79% / 45.57%` |
| `control-b` | `42.58%` (`64/64`) | `43.75%` (`64/64`) | `46.48%` (`64/64`) | **44.27%** `[39.71%, 48.83%]` | `42.45% / 46.09%` |
| `late-restarts` | `40.23%` (`64/64`) | `40.39%` (`63/64`) | `41.80%` (`64/64`) | **40.81%** `[37.03%, 44.72%]` | `40.36% / 41.25%` |
| `midgame-restarts` | `39.06%` (`64/64`) | `39.84%` (`64/64`) | `43.36%` (`64/64`) | **40.76%** `[36.85%, 44.66%]` | `37.24% / 44.27%` |

## Wave 1: Critic readout (`+200` Value Lens & online fresh Brier)

All four `+200` raw checkpoints were scored on the exact Step 0 128-root pack
(M4 Max MLX `bf16`, `$0.00`, `128/128` critic reads per arm, `0/2,048` pilot
rollouts censored; `0/4,096` scoring rollouts censored for `control-a`,
`control-b`, and `late-restarts`; `2/4,096` censored for `midgame-restarts`):

- `control-a@78811` u200 raw SHA-256: `01884d33c3a33cde1344aa0ff790fbd5547a3e713b30e14cd38fc738c66cf7d3`
- `control-b@78812` u200 raw SHA-256: `3f50ec490d0339b9eaa1021ab2a09c7467a7c863aec541391e50fd41f6220c8f`
- `late-restarts@78811` u200 raw SHA-256: `c4a364f5c40776e73013d8faba66a47be21ca44a0261562dc74cf7eef203c193`
- `midgame-restarts@78811` u200 raw SHA-256: `b30d6d8a5f30f9fc3acb380ad1fa2164249a750060bed218df4a6f738b4a2e97`

### Preregistered arm-specific Value Lens (`--self-rollouts`) vs `control-a` (seed `78811`)

| Slice (`n`) | `control-a` (`GapMSE ± SE`, `r`) | `control-b` (`GapMSE ± SE`, `r`) | `late-restarts` (`GapMSE ± SE`, `r`) | `midgame-restarts` (`GapMSE ± SE`, `r`) |
| --- | ---: | ---: | ---: | ---: |
| `overall` (`128`) | `0.0320 ± 0.0044` (`0.878`) | `0.0332 ± 0.0045` (`0.884`) | `0.0432 ± 0.0069` (`0.831`) | `0.0427 ± 0.0077` (`0.832`) |
| `contested (15–85%)` (`50`) | `0.0299 ± 0.0057` (`0.669`) | `0.0312 ± 0.0058` (`0.698`) | `0.0519 ± 0.0113` (`0.515`) | **`0.0729 ± 0.0161`** (`0.443`) |
| `contested midgame (T2–7)` (`37`) | `0.0292 ± 0.0070` (`0.673`) | `0.0302 ± 0.0070` (`0.688`) | `0.0459 ± 0.0142` (`0.574`) | `0.0641 ± 0.0160` (`0.546`) |
| `contested before late (T2–5)` (`23`) | `0.0195 ± 0.0067` (`0.639`) | `0.0173 ± 0.0055` (`0.682`) | `0.0168 ± 0.0058` (`0.666`) | `0.0588 ± 0.0215` (`0.538`) |
| `contested late (T6+)` (`20`) | `0.0402 ± 0.0106` (`0.670`) | `0.0476 ± 0.0120` (`0.673`) | `0.0930 ± 0.0246` (`0.449`) | **`0.1053 ± 0.0307`** (`0.325`) |
| `decile_7` (`13`) | `0.0390 ± 0.0158` (`0.895`) | `0.0333 ± 0.0193` (`0.906`) | `0.0682 ± 0.0261` (`0.812`) | `0.0683 ± 0.0360` (`0.827`) |
| `decile_8` (`12`) | `0.0436 ± 0.0264` (`0.884`) | `0.0421 ± 0.0178` (`0.894`) | `0.0248 ± 0.0114` (`0.941`) | `0.0472 ± 0.0385` (`0.879`) |
| `decile_9` (`12`) | `0.0010 ± 0.0008` (`0.998`) | `0.0024 ± 0.0016` (`0.996`) | `0.0019 ± 0.0015` (`0.996`) | `0.0001 ± 0.0000` (`1.000`) |

### Screening rule (`diff = GapMSE_arm − GapMSE_control-a` vs `2 * sqrt(SE_arm² + SE_control²)`)

| Arm & slice | `diff` (rel. `%`) | `2 * SE_comb` (`z`) | Screening status |
| --- | ---: | ---: | --- |
| `control-b` (all 5 key slices) | `-0.0022` to `+0.0074` (`-11%` to `+18%`) | `|z| <= 0.46` | Unresolved (tight A/A agreement) |
| `late-restarts` — `contested late (T6+)` *(preregistered)* | `+0.0528` (`+131.3%`) | `0.0536` (`+1.97`) | Unresolved (wrong direction, just below `2*SE`) |
| `late-restarts` — `contested before late (T2–5)` *(preregistered)* | `-0.0027` (`-13.8%`) | `0.0177` (`-0.30`) | Unresolved |
| `midgame-restarts` — `contested midgame (T2–7)` *(preregistered)* | `+0.0349` (`+119.5%`) | `0.0349` (`+2.00`) | Unresolved (at `2*SE` boundary, wrong direction) |
| `midgame-restarts` — `contested (15–85%)` *(diagnostic)* | `+0.0430` (`+143.8%`) | `0.0342` (`+2.52`) | **Resolved increase** |
| `midgame-restarts` — `contested late (T6+)` *(diagnostic)* | `+0.0651` (`+161.9%`) | `0.0650` (`+2.00`) | **Resolved increase** |

### Cached parent-play agreement (`score` without `--self-rollouts`)

Scoring the four `+200` critics against the frozen parent `u400` continuations
shows the same qualitative degradation on contested boards:
- `overall`: `control-a` `0.0359 ± 0.0052`, `control-b` `0.0343 ± 0.0047`,
  `late-restarts` `0.0413 ± 0.0067`, `midgame-restarts` `0.0381 ± 0.0064`.
- `contested late (T6+)`: `control-a` `0.0303 ± 0.0091`, `control-b`
  `0.0329 ± 0.0083`, `late-restarts` `0.0441 ± 0.0154`, `midgame-restarts`
  `0.0411 ± 0.0119`.
- `contested midgame (T2–7)`: `control-a` `0.0265 ± 0.0076`, `control-b`
  `0.0282 ± 0.0069`, `late-restarts` `0.0234 ± 0.0079`, `midgame-restarts`
  `0.0496 ± 0.0147`.

### Online collection-time fresh Brier (last 50 updates)

| Run | Overall | Early (`0–2`) | Mid (`3–6`) | Late (`7–9`) |
| --- | ---: | ---: | ---: | ---: |
| `parent-u400@78801` *(u351–400)* | `0.1307` | `0.2088` | `0.1313` | `0.0530` |
| `control-a@78811` *(u151–200)* | `0.1289` | `0.2054` | `0.1306` | `0.0513` |
| `control-b@78812` *(u151–200)* | `0.1243` | `0.2053` | `0.1227` | `0.0461` |
| `late-restarts@78811` *(u151–200)* | `0.1339` | `0.2146` | `0.1340` | `0.0541` |
| `midgame-restarts@78811` *(u151–200)* | `0.1292` | `0.2103` | `0.1281` | `0.0505` |

## Snapshot accounting, active training time, and launcher cost ledger

| Run (Etude ID) | Updates | Active time (`running_hours` / `training_seconds`) | Learner transitions | Snapshot captures / starts / terminals (failed) | Fresh critic rows | Snapshot critic rows (share of critic rows) | Launcher cost (`etude status`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `parent-u400@78801` | 400 | `3.50 h` (`12,289 s`) | `16.53M` | — | `4.13M` | — | `~7.12 CU (~$0.71)` |
| `control-a@78811` | 200 | `2.49 h` (`8,781 s`) | `9.00M` | — | `2.25M` | — | `~2.97 CU (~$0.30)` |
| `control-b@78812` | 200 | `2.40 h` (`8,437 s`) | `8.57M` | — | `2.14M` | — | `~2.58 CU (~$0.26)` |
| `late-restarts@78811` | 200 | `2.92 h` (`10,294 s`) | `8.95M` | `6,398 / 11,191 / 11,185` (`6` failed, `0` cuts) | `1.91M` (`25%` of `7.64M`) | `1.32M` (**`40.8%`**; actor retained `329k`) | `~3.41 CU (~$0.34)` |
| `midgame-restarts@78811` | 200 | `2.78 h` (`9,805 s`) | `8.36M` | `6,399 / 10,802 / 10,800` (`2` failed, `0` cuts) | `1.69M` (`25%` of `6.77M`) | `1.59M` (**`48.4%`**; actor retained `398k`) | `~3.50 CU (~$0.35)` |
| `evals-d3ae2d028814` (`mini-r2`) | — | — | — | `1,152 / 1,152` matches | — | — | `$0.00` |
| `evals-a6417e149a4d` (`mini-r2`) | — | — | — | `1,536 / 1,536` matches | — | — | `$0.00` |
| **Total** | — | — | — | — | — | — | **`~19.58 CU (~$1.96)`** *(cap `$6.50`)* |

Both restart banks saturated immediately (`32.0` captures/update) and played
cleanly to terminal (`0` horizon cuts, `< 0.06%` failed branches), so the loss
is not a plumbing failure. Rather, combining `snapshot_critic_scope="all"`
(100% critic retention) with fresh games' top-25% advantage filter shifted
40.8–48.4% of all critic updates onto unbootstrapped Monte Carlo (`lambda=1.0`)
terminal targets from repeated fixed-hand roots, while slowing active wall time
by 12–17% per 200 updates. Combined with the earlier w64 PLR + Vine-RLOO trial
([`tla_frontier_snapshots.md`](tla_frontier_snapshots.md), 44.9–46.7% H2H vs
fresh `tau-x2`), neither high-fraction PLR nor 20% uniform filtered restarts
with `snapshot_critic_scope="all"` / `lambda=1.0` improved strength or critic
calibration. Before trying a backward schedule, isolate the effects of
critic filtering and TD targets from the effect of restarting. Look for
a calibration gain beyond root-level noise and strength against both
fresh-only controls, then confirm a promising result on another seed.

## Step 0: Parent Value Lens (`parent-u400@78801`, u400 raw)

Checkpoint SHA-256: `48047dc475a3b77a45d1ca598a2b7ccef1656f6c885e4ac504df2b494b6d747b` (`00000400-raw.safetensors`, MLX `bf16`, 128 held-out roots, 16 pilot + 16 + 16 independent `shuffle_libraries` scoring rollouts; `0` censored).

| Slice | `n` | `gap_mse` | `gap_mse_se` | `gap_rmse_pp` | `irreducible_var` | `bias_pp` | `corr` | `miss20_pct` | `sign_flip_pct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | 128 | 0.0341 | 0.0051 | 18.5 | 0.0997 | -1.2 | 0.869 | 29.7 | 0.8 |
| **contested (15–85%)** | 50 | **0.0324** | 0.0063 | **18.0** | 0.1981 | -3.8 | **0.603** | 38.0 | 0.0 |
| **contested midgame (T2–7)** | 37 | **0.0305** | 0.0079 | **17.5** | 0.1935 | -6.6 | **0.685** | 32.4 | 0.0 |
| **contested before late (T2–5)** | 23 | **0.0299** | 0.0090 | **17.3** | 0.2074 | -7.9 | **0.560** | 34.8 | 0.0 |
| **contested late (T6+)** | 20 | **0.0297** | 0.0112 | **17.2** | 0.1918 | -4.9 | **0.667** | 30.0 | 0.0 |
| T0–1 | 8 | 0.0654 | 0.0199 | 25.6 | 0.1704 | +17.1 | 0.527 | 75.0 | 0.0 |
| T2–4 | 23 | 0.0417 | 0.0097 | 20.4 | 0.1669 | -2.8 | 0.689 | 43.5 | 0.0 |
| T5–7 | 73 | 0.0315 | 0.0073 | 17.8 | 0.0799 | -2.7 | 0.899 | 24.7 | 1.4 |
| T8+ | 24 | 0.0241 | 0.0100 | 15.5 | 0.0718 | -1.4 | 0.929 | 16.7 | 0.0 |
| decile_0 | 13 | 0.0488 | 0.0157 | 22.1 | 0.1968 | +13.3 | 0.389 | 53.8 | 0.0 |
| decile_1 | 13 | 0.0351 | 0.0097 | 18.7 | 0.1593 | -2.6 | 0.775 | 30.8 | 0.0 |
| decile_2 | 13 | 0.0570 | 0.0140 | 23.9 | 0.1232 | -12.8 | 0.899 | 69.2 | 0.0 |
| decile_3 | 13 | 0.0352 | 0.0166 | 18.8 | 0.1013 | -5.4 | 0.896 | 30.8 | 0.0 |
| decile_4 | 13 | 0.0138 | 0.0058 | 11.7 | 0.1229 | +6.1 | 0.915 | 15.4 | 0.0 |
| decile_5 | 13 | 0.0167 | 0.0116 | 12.9 | 0.1304 | +1.3 | 0.897 | 7.7 | 0.0 |
| decile_6 | 13 | 0.0265 | 0.0105 | 16.3 | 0.0316 | +4.2 | 0.931 | 23.1 | 0.0 |
| decile_7 | 13 | 0.0563 | 0.0305 | 23.7 | 0.0733 | -13.3 | 0.872 | 30.8 | 7.7 |
| decile_8 | 12 | 0.0484 | 0.0212 | 22.0 | 0.0462 | -3.5 | 0.882 | 33.3 | 0.0 |
| decile_9 | 12 | 0.0018 | 0.0011 | 4.3 | 0.0000 | +0.4 | 0.997 | 0.0 | 0.0 |
| opponent hand 0–1 (T2–7) | 9 | 0.0355 | 0.0181 | 18.9 | 0.0933 | -5.8 | 0.895 | 22.2 | 0.0 |
| behind board + ahead hand (T2–7) | 16 | 0.0393 | 0.0167 | 19.8 | 0.1138 | -3.0 | 0.785 | 31.2 | 0.0 |

**Key Step 0 takeaway:** While the final decile (`decile_9`, already-decided end states) is nearly exact (`4.3 pp` RMSE, `r = 0.997`), the penultimate endgame deciles (`decile_7`: `23.7 pp`, `decile_8`: `22.0 pp`) and `contested late (T6+)` (`17.2 pp` RMSE, `r = 0.667`) still have substantial reducible error — essentially matching `contested midgame (T2–7)` (`17.5 pp`, `r = 0.685`) and `contested before late (T2–5)` (`17.3 pp`, `r = 0.560`). Both `late-restarts` and `midgame-restarts` enter Wave 1 with clear headroom.

## Local handoff smoke

A two-update CPU fixture used 16-card Gray Ogre mirrors, a width-16
model, six streams, and capture probability 1. It captured 32 roots
per update. At update 2 it completed one restart, with 51 snapshot
rows reaching critic loss and 13 retained for the actor. Fresh-game
Brier was 0.2515 and 0.2507 at the two updates.

```sh
mkdir -p .runs
smoke_dir=$(mktemp -d .runs/state-reinjection-smoke-XXXXXX)
printf '%s\n' 'from experiments.state_reinjection import train' > "$smoke_dir/recipe.py"
ETUDE_TRACK_DIR="$smoke_dir/track" uv run --extra artifacts etude train \
  "$smoke_dir/recipe.py" --experiment state_reinjection_smoke \
  --config '{"arm":"midgame-restarts","fixture":true,"device":"cpu","updates":2,"checkpoint_every":2,"streams":6,"rows":64,"workers":1,"threads":1}'
ckpt="$smoke_dir/track/state_reinjection_smoke/out/policies/00000002-raw.safetensors"
uv run python scripts/run_value_lens.py capture --checkpoint "$ckpt" \
  --match gray-ogre --games 4 --roots 4 --pilot 2 --half 2 --streams 4 \
  --out-dir "$smoke_dir/lens"
uv run python scripts/run_value_lens.py score --cache "$smoke_dir/lens" --checkpoint "$ckpt"
```

The raw checkpoint supplied all four Value Lens roots and all 24
continuations. Re-scoring the cache reproduced the table, but none
of the roots met the contested pilot interval. Peak process RSS was
460 MiB for training and 382 MiB for capture. That checks the handoff
and metrics, not warm-Adam training, realistic capture rates or a
calibration gain.

## Evidence

[Experiment declaration](../state_reinjection.py) ·
[Value Lens capture and scoring](../../docs/evaluation.md#real-game-value-lens).
The production forks depend on the parent's `00000400-learner.safetensors`.
