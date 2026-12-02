# Exploratory interim: higher `value_lambda` and an unfiltered critic (MTG-566)

## Exploratory

**Exploratory, interim.** This report covers update-100 playing strength for the four RunPod arms and live training curves through updates 171–226 (RunPod) and 24–38 (Colab L4). Training is still running. Update-200/400 strength, the L4 arms' strength and stratified value-quality measures (Brier score and ECE against game outcomes) come next. No prediction or decision threshold was committed before scoring.

- **Unfiltered critic at `λ=0.80` (`vl080-a`) looks better than the control.** It beat the filtered control `vl080-ac` head-to-head at matched update 100 (`60.9% ± 7.2`, 95% CI `[53.7%, 68.2%]`). Its paired gain against the native-v4 heuristic was `+4.7 ± 8.7 pts`, which is not separated from zero.
- **`λ=0.95` with an unfiltered critic (`vl095-a`) is neutral** at update 100: `50.8% ± 6.3` head-to-head and `−0.8 ± 10.4 pts` paired against the heuristic.
- **`λ=1.00` with an unfiltered critic (`vl100-a`) is clearly worse.** It scored `36.7% ± 6.9` head-to-head and `−18.0 ± 8.6 pts` paired against the heuristic (`25.8%` vs `43.8%`). Its critic explains only `0.33–0.39` of the variance of its own targets, against `0.93–0.94` for both `λ=0.80` arms.
- **Teacher forwards on actor rows only:** for the unfiltered-critic arms, skipping non-actor rows (v1 → v2) cut `teacher_forward` from `155.9` to `44.0 s/update` (`3.54×`). Whole updates went from `227` to `108 s` (`2.10×`). Adding packed `minibatch_rows=256` and fused Adam (v3) took the optimizer step from `~1.1` to `0.19 s` on the filtered control. That made control updates `1.17×` faster than v2, and unfiltered-arm updates `~1.01×`.
- **Numerical health:** every run so far has `0` non-finite counts and `0` skipped optimizer steps.

These are single-seed, update-100 numbers. They are directional and will not be cited as findings.

## Question

On the TLA trophy self-play stack, with a `w384l8` student kickstarted from `w160l8@40902` update 2000 (policy-only, `policy_weight=0.2`, linear fade to zero at update 200), the study asks two things:

- Does raising GAE `value_lambda` from `0.80` to `0.95` or `1.00` improve value quality and held-out playing strength?
- Does training the critic on every row (`filter_scope="actor"`) rather than only the advantage-selected actor rows (`"actor_critic"`) do the same?

## Method

All arms are declared in [`experiments/g4_value_lambda.py`](../g4_value_lambda.py) and share one recipe:

- Data and model: `tla_trophies` data, policy input v11, the `w384l8` model (`hidden_dim=384`, 8 attention layers, 6 heads, `focus_film`, `stream_norm`).
- Sampling and schedule: `tau_scale=0.1`, bf16 on CUDA, `streams=256`, `rows=512`, `workers=4`, `schedule_steps=2000`, seed `40902`, 400 target updates, raw checkpoints every 50 updates.
- Teacher: the frozen `w160l8@40902` update-2000 checkpoint from `tla_trophies_colab_500k_v2`. It contributes a forward-KL policy loss only (`value_weight=0`), fading linearly to exactly zero at update 200, so each critic learns only from its own targets.

The arms ran in two Etude experiments launched from this file:

| Arm | `value_lambda` | Critic rows | Value head | Etude experiment | Machine |
| --- | ---: | --- | --- | --- | --- |
| `vl080-ac` (control) | 0.80 | advantage-selected (`actor_critic`) | scalar | `rp_value_lambda_v3` | RunPod RTX PRO 6000 Blackwell (4 arms share one GPU) |
| `vl080-a` | 0.80 | all rows (`actor`) | scalar | `rp_value_lambda_v3` | same pod |
| `vl095-a` | 0.95 | all rows | scalar | `rp_value_lambda_v3` | same pod |
| `vl100-a` | 1.00 | all rows | scalar | `rp_value_lambda_v3` | same pod |
| `vl095-ac` | 0.95 | advantage-selected | scalar | `l4_value_lambda` | Colab L4 (2 arms share one GPU) |
| `vl100-a-wdl` | 1.00 | all rows | categorical win/draw/loss | `l4_value_lambda` | same Colab L4 |

`vl100-ac` is declared in the file but has not been launched.

**Evaluation.** All games are policy-only (raw checkpoints, no search). They use the 32 held-out TLA trophy deals with both seats and both decks crossed: 4 games per deal, 128 games per checkpoint. Strength is measured two ways:

- **Against the heuristic:** each arm plays the native-v4 heuristic.
- **Head-to-head against the control:** each treatment arm plays `vl080-ac` at the same update.

Intervals are two-sided 95% t-intervals clustered over the 32 deals (`df=31`, `t=2.040`). Paired differences against the heuristic subtract the control's per-deal score from the arm's per-deal score on the same deal before taking the interval.

## Results

### 1. Playing strength at update 100

| Arm (u100, 128 games each) | vs native-v4 heuristic | Paired Δ vs control, vs heuristic | Head-to-head vs `vl080-ac` u100 |
| --- | ---: | ---: | ---: |
| `vl080-ac` (control) | `43.8% ± 8.6` | — | — |
| `vl080-a` | `48.4% ± 8.2` | `+4.7 ± 8.7 pts` `[−4.0, +13.4]` | **`60.9% ± 7.2`** `[53.7, 68.2]` |
| `vl095-a` | `43.0% ± 8.0` | `−0.8 ± 10.4 pts` `[−11.1, +9.6]` | `50.8% ± 6.3` `[44.5, 57.0]` |
| `vl100-a` | **`25.8% ± 7.4`** | **`−18.0 ± 8.6 pts`** `[−26.6, −9.3]` | **`36.7% ± 6.9`** `[29.9, 43.6]` |

All 896 games in these tables finished decisively, with no draws, timeouts or invalid games. Against the heuristic, the control went from `37.5% ± 8.6` (u50) to `43.8% ± 8.6` (u100) and `45.3% ± 8.1` (u150).

The cancelled first evaluation pass also left a partial `vl080-ac` u50 score against the `w160l8@u2000` teacher: `21.2% ± 7.8` over 20 of 32 deals (80 games). This report does not use it.

The ordering at update 100 is `vl080-a ≥ vl080-ac ≈ vl095-a > vl100-a`. Both comparisons against the control are paired over the same deals:

- **Head-to-head** is the more sensitive one, because both seats are learning policies at the same update.
- **Against the heuristic**, deal-to-deal variance is larger, so the `vl080-a` gain is not separated from zero there.

### 2. Value quality from training telemetry

Explained variance is each critic's fit to its **own** λ-return targets. A larger λ makes the targets noisier: at `λ=1` they are near-terminal ±1 outcomes, with target standard deviation `0.99` vs `0.59–0.73` at `λ≤0.95`. Explained variance therefore cannot rank value quality across λ. The comparable measure is calibration against final outcomes on the same states, stratified by game phase (Brier score and ECE), which is the next step. Within one λ, explained variance does compare the two filter scopes.

| Arm (window means) | EV u1–25 | EV u26–50 | EV u51–100 | EV u101–150 | EV u151–200 | Latest EV | Value loss u151–200 | Critic rows / update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vl080-ac` | `0.757` | `0.927` | `0.932` | `0.937` | `0.935` | `0.942` @u226 | `0.064` | `~12.0k` (selected) |
| `vl080-a` | `0.733` | `0.933` | `0.937` | `0.937` | `0.936` | `0.933` @u191 | `0.039` | `~48k` (all) |
| `vl095-a` | `0.649` | `0.793` | `0.801` | `0.813` | `0.810` | `0.842` @u215 | `0.087` | `~47.5k` (all) |
| `vl100-a` | `0.217` | `0.320` | `0.335` | `0.331` | `0.355` | `0.394` @u174 | `0.640` | `~45k` (all) |
| `vl095-ac` (L4) | `0.569` | `0.780` | — | — | — | `0.808` @u38 | — | `~11.6k` (selected) |
| `vl100-a-wdl` (L4) | `0.209` | — | — | — | — | `0.259` @u24 | — | `~53k` (all) |

At `λ=0.80`, the unfiltered critic trains on about four times as many rows. It reaches the same explained variance as the filtered critic (`0.936` vs `0.935`) and a lower value loss (`0.039` vs `0.064`). At update 100 it also gave the stronger policy. Value-target spread is wider when every row is included (`0.68` vs `0.59` target std in u151–200).

The `λ=1.00` critic has learned little after 170 updates: prediction std is `0.69` against target std `0.99`, and value loss is noisy (`0.38–0.64` window means). This is consistent with the weaker policy: with near-Monte-Carlo targets, the advantages that select and weight actor rows are dominated by outcome noise.

The teacher's forward KL fell as expected while the teacher loss faded:

| Arm | u1–25 | u51–100 | u151–200 |
| --- | ---: | ---: | ---: |
| `vl080-ac` | `0.49` | `0.22` | `0.20` |
| `vl080-a` | `0.44` | `0.16` | `0.18` |
| `vl095-a` | `0.36` | `0.23` | `0.21` |
| `vl100-a` | `0.46` | `0.34` | `0.28` |

`vl100-a` tracked the teacher least closely.

### 3. Training throughput

`rp_value_lambda` (v1) and `rp_value_lambda_v2` were short launches of the same four arms on the same RunPod RTX PRO 6000 shape. Both were cancelled after 7–19 updates once the speedups landed. v3 is the live run.

| Version | Learner change | Etude source |
| --- | --- | --- |
| v1 | teacher forward over every critic row | `9b310c196f4d` |
| v2 | teacher forward over actor rows only | `fe5707e4a101` |
| v3 | v2 plus packed `minibatch_rows=256` and fused Adam | `f6e6b3b7bd7e` |

Times below are means over the updates each arm reached in all three versions, excluding update 1 (updates 2–6 or 2–7 for unfiltered arms, 2–16 for the control). Four arms share the GPU, so per-arm seconds include contention.

| Mean of 3 unfiltered arms | v1 | v2 | v3 | v1→v2 | v1→v3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `teacher_forward` (s/update) | `155.9` | `44.0` | `41.7` | **`3.54×`** | `3.74×` |
| learning (s/update) | `198.9` | `85.2` | `82.5` | `2.33×` | `2.41×` |
| whole update (s/update) | `227.2` | `108.2` | `107.3` | **`2.10×`** | `2.12×` |

Per arm, v1→v2 `teacher_forward` gained `3.42×` (`vl080-a`), `3.57×` (`vl095-a`) and `3.65×` (`vl100-a`). These match the `3.59×` and `2.07×` read off the live runs.

The filtered control already ran its teacher only on its selected rows, so skipping non-actor rows does not change it (`32.4 / 39.3 / 39.2 s` `teacher_forward`, within noise). Packed minibatches and fused Adam are what help it:

- optimizer step: `1.08 → 0.19 s`
- learning: `68.7 → 50.6 s/update`
- whole update: `88.7 → 75.8 s` (`1.17×` over v2)

For the unfiltered arms, v2 → v3 is within noise (`1.01×` per update), because the 4× larger critic batch still dominates learning time.

After the teacher fades at update 200, `teacher_forward` drops to `0 s`:

| Arm | Games/hr u151–200 | Games/hr u201–250 | Learning s/update after fade |
| --- | ---: | ---: | ---: |
| `vl080-ac` | `11.5k` | `19.4k` | `42 → 8.6` |
| `vl095-a` | `11.4k` | `21.1k` | `63 → 26` |

On Colab L4, before the fade, `vl095-ac` ran at `~9.0k games/hr`. `vl100-a-wdl` ran at `~5.0k games/hr`: its categorical head and unfiltered critic doubled learning time (`138 s/update`, optimizer step `2.1 s`).

## What this supports

- **Keep `λ=1.00` with an unfiltered scalar critic out of the follow-up grid** unless the stratified calibration check reverses the picture. Its update-100 deficit (`−18 pts` against the heuristic, `36.7%` head-to-head) is the one interval here clearly separated from zero.
- **`vl080-a` is the leading candidate.** It is the only arm whose head-to-head interval against the control excludes 50%. Confirm at u200/u400 before treating it as a recipe change.
- **The learner speedups are real and need no further study.** Computing the teacher forward only on actor rows (about 3.5× faster teacher forward, about 2.1× faster updates for unfiltered critics) and packed minibatches with fused Adam are worth keeping as defaults.

## Next

1. **Strength at u200 and u400:** score all arms against the heuristic, head-to-head against `vl080-ac`, against the `w160l8@u2000` teacher, and against themselves at half their updates. `vl080-ac` and `vl095-a` already have u200 checkpoints.
2. **L4 arms:** score `vl095-ac` (separates λ from filter scope at `0.95`) and `vl100-a-wdl` (tests whether a categorical head rescues `λ=1`) once they reach u100.
3. **Value quality:** compute Brier score and ECE of each critic's win probability against final outcomes, stratified by turn and game phase, on the same held-out states for every arm. This is the measure that compares value quality across λ.

## Caveats

- **Single seed, update 100 only.** Every arm uses seed `40902`, and strength is scored at one checkpoint while training continues. Three comparisons against one control share a family-wise error rate; no correction is applied.
- **Shared GPUs.** The four RunPod arms share one RTX PRO 6000, and the two L4 arms share one L4. Wall-clock numbers include contention, and arms progress at different rates (u171–226). Strength is compared at matched updates, not matched time.
- **Branch source.** All training and evaluation ran from `jack-heart/h100-training` with uncommitted changes:
  - training: `f6e6b3b7bd7e` (v3) and `d4819f96dc49` (L4)
  - evaluation: `d4819f96dc49` and `03a5d051cf4c`

  This PR carries the experiment declaration; the learner changes land separately.
- **Explained variance is not comparable across λ** (see section 2).

---

<details>
<summary>Appendix: runs, evaluations, cost and change log</summary>

### Runs (state at 2026-12-01 ~24:00 UTC)

| Etude run | Source | Machine | State | Launcher cost |
| --- | --- | --- | --- | ---: |
| `rp_value_lambda/{vl080-ac,vl080-a,vl095-a,vl100-a}@40902` | `9b310c196f4d` | `rp-pro6000-s4-2512d6ce21c6` | cancelled at u7–18 (v1 timing) | `$0.81` total |
| `rp_value_lambda_v2/{…}@40902` | `fe5707e4a101` | `rp-pro6000-s4-71298114b3bf` | cancelled at u14–19 (v2 timing) | `$0.17` total |
| `rp_value_lambda_v3/{vl080-ac,vl080-a,vl095-a,vl100-a}@40902` | `f6e6b3b7bd7e` | `rp-pro6000-s4-87462a299ebb` | running, u171–226 | `~$2.70` so far (one shared pod; `$22.30` cap) |
| `l4_value_lambda/{vl095-ac,vl100-a-wdl}@40902` | `d4819f96dc49` | `colab-l4-4x-s2-cb007fdf6261` | running, u24–38 | `~1.53 CU` (`~$0.15`) so far (`$10` cap) |
| `rp_value_lambda_v3/evals-6737ae3fe9fc` | `d4819f96dc49` | `mini-r2` (owned) | cancelled, 116/896 matches | `$0.00` |
| `rp_value_lambda_v3/evals-a2209a1b4dd3` | `03a5d051cf4c` | `mini-r2` (owned) | succeeded, 192/192 matches | `$0.00` |

`evals-6737ae3fe9fc` completed the control's u50/u100/u150 games against the heuristic (384 games) and 20 deals of its u50 games against the teacher before it was cancelled. A narrower pass then replaced it: `evals-a2209a1b4dd3` covered the three treatment arms at u100, against the heuristic and head-to-head against the control.

### Data

- Records: `r2://manabot/jobs/rp_value_lambda_v3/` and `r2://manabot/jobs/l4_value_lambda/`. Scores were read through `etude.eval.query.statsdb` and curves through `etude.train.read.read`.
- Teacher: `r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors` (SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`, `27,688,498` bytes).

### Change log

- **2026-12-01:** v1 and v2 launched and cancelled for timing. v3 launched on RunPod RTX PRO 6000 at about 19:01 UTC; L4 arms launched on Colab. `evals-a2209a1b4dd3` finished at about 23:40 UTC. Interim report written from live records.

</details>
