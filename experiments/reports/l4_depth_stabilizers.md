# Exploratory L4 depth × attention-stabilizer screen: QK-RMSNorm + logit z-loss on kickstarted 8- and 12-layer models

## Exploratory — interim

**Exploratory, interim (2026-12-01).** Four BF16 arms on two 2-slot Colab L4s, all kickstarted from `w160l8@u2000` (`policy_weight=0.2`, linear fade to zero at update 200), crossed depth (`w384l8` 8L vs `w512l12` 12L) with `MTG-536`'s stabilizer bundle (`attention_qk_norm=True` at scale `1.3` plus `logit_z_loss=1e-4`). The 8-layer pair stopped at updates 276 / 228 after two engine panics, both since fixed; the 12-layer pair is still training toward its update-400 checkpoint. Only one strength reading exists so far, at update 200.

- **The stabilizers hold the policy's log-partition down at both depths.** Without them, mean squared log-partition grew from `~13` (u1–50) to `58` (8L, u201–275) and `71` (12L, u201–298), and the widest legal-logit gap reached `46–51`. With them it stayed at `5.6–5.8`, and the gap stayed at `24–25`. Neither arm had a non-finite value or a rejected step.
- **They keep the deep half of the 12-layer stack moving.** Between update 1 and update 275, the 12-layer control's layers L7–L11 changed parameter norm by `+0.03%` to `+0.12%`, and L8–L11 were slightly below their initial norms at update 200. With the stabilizers, the same layers changed by `+0.39%` to `+0.55%`. The 8-layer stack showed the same direction with a smaller gap (L4–L7: `+0.64…+0.43%` control vs `+1.96…+0.92%` stabilized at u200).
- **First strength reading (u200, 8L only, 128 games each, vs native-v4 heuristic on 32 held-out deals):** control `43.0% ± 6.6`, stabilized `50.0% ± 8.9`, paired `+7.0 ± 8.6 pts`. The interval crosses zero.
- **Cost:** the stabilized arms ran `3–5%` slower per update than their controls after fade-out and used `8–11%` more peak CUDA memory. During updates 1–200, the teacher forward pass cost `~42 s/update` (about 20% of an update on the L4). Launcher estimates so far are `~$1.72` (8L machine, stopped) plus `~$2.28` (12L machine, still running).
- **Still to come:** `evals-b7298b821bdb` (256 matches at u200 across all four arms, including both 12-layer arms, the teacher, half-training and all four head-to-heads) is queued on `mini-r2` behind `rp_value_lambda_v3`. The 12-layer u400 checkpoints are about five hours out.

These numbers are directional. Nothing here is a finding.

## Question

Two questions, both inherited from `l4_ceiling_s2` and `MTG-536` (`adf0e4779`):

1. Does cross-architecture kickstarting from `w160l8@u2000` rescue 12-layer `w512l12` from its cold-start lag?
2. On BF16 CUDA L4, do `MTG-536`'s opt-in stabilizers (`attention_qk_norm=True`, default scale `1.3`, plus `logit_z_loss=1e-4`) give healthier per-layer learning and better playing strength at 8 and 12 layers?

No prediction was committed because this is an exploratory screen. At this point it can only speak to the training dynamics in question 2. Question 1 has no evaluation yet.

## Method

All four arms are declared in [`experiments/l4_depth_stabilizers.py`](../l4_depth_stabilizers.py). They share the `tla_trophies` stack (`tau_scale=0.1`, policy input v11, `focus_film`, `stream_norm`, `streams=256`, `rows=512`, `workers=4`, `threads=2`) and use BF16 on CUDA, `IterationSchedule(steps=2000, reference_steps=10000)`, seed `40902`, a 600-update target and checkpoints every 200 updates. Every arm is kickstarted from the frozen `tla_trophies_colab_500k_v2/w160l8@40902` update-2000 raw checkpoint (forward-KL `policy_weight=0.2`, `value_weight=0`, linear fade to zero at update 200).

| Arm | Size | Heads | QK-RMSNorm | `logit_z_loss` | Machine |
| --- | --- | --- | --- | --- | --- |
| `w384l8-base` | 8L, 23.9M params, `hidden=384` | `6×64` | off | `0` | `colab-l4-4x-s2-007932bdf259` |
| `w384l8-qk` | 8L, 23.9M params, `hidden=384` | `6×64` | on (`1.3`) | `1e-4` | same L4 (shared) |
| `w512l12-base` | 12L, 54.1M params, `hidden=512` | `8×64` | off | `0` | `colab-l4-4x-s2-b2aa51d28373` |
| `w512l12-qk` | 12L, 54.1M params, `hidden=512` | `8×64` | on (`1.3`) | `1e-4` | same L4 (shared) |

Each depth pair shares one 2-slot L4, so their speed comparisons are paired on the same machine. The stabilizer arms change two things at once, QK-RMSNorm and z-loss, so this screen cannot tell which one does the work. The `logit_z_loss` series is the mean squared legal-policy log-partition. Controls log it as a diagnostic with coefficient `0`. Per-module parameter and gradient norms are logged every 25 updates.

**Evaluation:** the update-200 held-out games below were played locally (policy-only raw checkpoints, BF16) against the `native-v4` heuristic on the 32 held-out trophy deals, 4 games per deal (128 games per arm, 64 on the play). Intervals are two-sided 95% t-intervals clustered over the 32 deals (`df=31`).

## Results

### 1. Logit growth: the stabilizers cap the log-partition

| Window | `w384l8-base` | `w384l8-qk` | `w512l12-base` | `w512l12-qk` |
| --- | ---: | ---: | ---: | ---: |
| Mean squared log-partition, u1–50 | `13.9` | `7.3` | `12.4` | `7.6` |
| u151–200 (end of fade) | `38.3` | `5.8` | `39.1` | `6.0` |
| u201–230 (just after fade) | `42.3` | `5.8` | `60.4` | `5.6` |
| u201–latest | `57.7` (to u275) | `5.8` (to u227) | `70.6` (to u298) | `5.7` (to u293) |
| Max legal-logit gap, u151–200 | `31.0` | `21.1` | `38.4` | `20.2` |
| Max legal-logit gap, u201–latest | `45.9` | `25.2` | `51.4` | `23.9` |

In both controls the log-partition grows steadily, and the 12-layer control grows faster once the teacher fades. In both stabilized arms it falls slightly from its early level and stays flat. No arm recorded a non-finite value, a rejected step or a legal-probability underflow. That means the controls are not yet failing; their logits are drifting toward the range where BF16 starts to lose resolution.

### 2. Per-layer attention parameter norms: the deep 12-layer blocks barely move without the stabilizers

Percentage change in each attention block's parameter norm from update 1 (identical initialization across arms at each depth: `47.3` at 8L, `54.65` at 12L):

| Layer | `w384l8-base` u200 / u275 | `w384l8-qk` u200 / u225 | `w512l12-base` u200 / u275 | `w512l12-qk` u200 / u275 |
| --- | ---: | ---: | ---: | ---: |
| L0 | `+5.31 / +7.00` | `+6.27 / +7.03` | `+5.29 / +7.16` | `+6.85 / +9.11` |
| L1 | `+3.63 / +4.85` | `+4.08 / +4.63` | `+3.08 / +3.98` | `+3.90 / +5.15` |
| L2 | `+1.79 / +2.48` | `+3.60 / +4.06` | `+1.28 / +1.70` | `+3.05 / +3.98` |
| L3 | `+1.16 / +1.64` | `+2.46 / +2.78` | `+0.57 / +0.84` | `+1.81 / +2.38` |
| L4 | `+0.64 / +0.99` | `+1.96 / +2.20` | `+0.37 / +0.53` | `+1.17 / +1.56` |
| L5 | `+0.51 / +0.79` | `+1.35 / +1.56` | `+0.14 / +0.26` | `+0.87 / +1.23` |
| L6 | `+0.44 / +0.74` | `+1.23 / +1.42` | `+0.11 / +0.22` | `+0.63 / +0.89` |
| L7 | `+0.43 / +0.73` | `+0.92 / +1.09` | `+0.03 / +0.12` | `+0.35 / +0.55` |
| L8 | — | — | `−0.02 / +0.05` | `+0.25 / +0.41` |
| L9 | — | — | `−0.03 / +0.03` | `+0.23 / +0.44` |
| L10 | — | — | `−0.01 / +0.05` | `+0.27 / +0.47` |
| L11 | — | — | `−0.03 / +0.05` | `+0.20 / +0.39` |

Mean attention-block gradient norm (logged every 25 updates), late fade (u125–200) → after fade (u225–275):

| Layer | `w384l8-base` | `w384l8-qk` | `w512l12-base` | `w512l12-qk` |
| --- | ---: | ---: | ---: | ---: |
| L0 | `0.148 → 0.204` | `0.164 → 0.131` | `0.147 → 0.177` | `0.163 → 0.201` |
| L3 | `0.040 → 0.056` | `0.048 → 0.057` | `0.029 → 0.039` | `0.036 → 0.044` |
| L7 | `0.022 → 0.033` | `0.031 → 0.045` | `0.015 → 0.019` | `0.016 → 0.019` |
| L11 | — | — | `0.013 → 0.018` | `0.015 → 0.019` |

The gradient reaching the deepest 12-layer blocks is nearly the same in both arms (`0.015–0.019`). Under the stabilizers, though, those layers' norms change 4–15× more. In the 12-layer control, L8–L11 sit at their initial norm through update 200. The 8-layer stabilized arm also gets more gradient into L4–L7 (`0.031–0.044` vs `0.022–0.029` late in the fade; `0.044–0.049` vs `0.033–0.039` after it). A parameter norm is only a proxy for learning: weights can rotate without changing their norm. Whether the movement shows up as play is what the pending evaluation will test.

### 3. Training health before and after the teacher fades

Means over each window. "Pre-fade" is u1–200. "Post-fade" is u201–latest, which ends at u275 / u227 / u298 / u293.

| Metric | `w384l8-base` pre → post | `w384l8-qk` pre → post | `w512l12-base` pre → post | `w512l12-qk` pre → post |
| --- | ---: | ---: | ---: | ---: |
| Clipped grad norm | `1.70 → 1.46` | `1.71 → 1.16` | `1.82 → 1.80` | `2.01 → 1.47` |
| Value loss | `0.084 → 0.080` | `0.078 → 0.058` | `0.090 → 0.088` | `0.096 → 0.088` |
| Policy loss | `0.047 → 0.031` | `0.038 → 0.020` | `0.050 → 0.029` | `0.048 → 0.032` |
| Entropy (nats) | `0.43 → 0.32` | `0.45 → 0.36` | `0.43 → 0.32` | `0.46 → 0.39` |
| Explained variance | `0.918 → 0.938` | `0.923 → 0.944` | `0.910 → 0.934` | `0.916 → 0.936` |
| Teacher forward KL (u151–200) | `0.162` | `0.188` | `0.205` | `0.190` |
| Clip fraction | `0.159 → 0.107` | `0.159 → 0.100` | `0.144 → 0.104` | `0.163 → 0.129` |
| Seconds per update (`3600 / updates_per_hour`) | `190 → 160` | `199 → 188` | `238 → 196` | `231 → 208` |
| Teacher forward (s/update) | `42.7 → 0.0` | `43.7 → 0.0` | `43.1 → 0.0` | `42.3 → 0.0` |
| Learner time (s/update) | `107.5 → 59.6` | `110.9 → 69.9` | `138.2 → 82.4` | `136.4 → 85.8` |
| Peak CUDA allocated | `3.51 GB` | `3.80 GB` | `5.74 GB` | `6.38 GB` |
| Non-finite / rejected steps | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| Skipped minibatches (no trained rows) | `15` | `9` | `12` | `16` |

At the matched post-fade window u201–230, which all four arms reached, speed was `183` vs `188 s/update` at 8L and `201` vs `210 s/update` at 12L (control vs stabilized). The stabilized 12-layer arm keeps more entropy after fade-out (`0.39` vs `0.32` nats) and a higher clip fraction. With one seed per arm, the policy-loss and value-loss differences cannot be told apart from noise.

### 4. Strength at update 200 (8-layer only so far)

| Arm (u200, raw, BF16) | vs `native-v4` heuristic, 32 deals × 4 games | Where it came from |
| --- | ---: | --- |
| `w384l8-base` | `43.0% ± 6.6` (55/128 wins) | local `~/.etude/track/l4_depth_stabilizers/` |
| `w384l8-qk` | `50.0% ± 8.9` (64/128 wins) | local `~/.etude/track/l4_depth_stabilizers/` |
| Paired difference (qk − base) | `+7.0 ± 8.6 pts` | 32 matched deals |
| `w512l12-base`, `w512l12-qk` | pending | `evals-b7298b821bdb` (queued on `mini-r2`) |
| vs `w160l8@u2000` teacher, half-training, head-to-heads | pending | `evals-b7298b821bdb` |

All 128 games per arm finished decisively; there were no draws or timeouts. On R2, `r2://manabot/jobs/l4_depth_stabilizers/` holds only the four training runs. No eval block has been uploaded yet, so these two rows are the only strength evidence.

## What this supports

- **Mechanism (directional):** QK-RMSNorm plus z-loss stops logit growth at 8 and 12 layers on BF16 L4, at a speed cost of about 3–5% per update after fade-out and 8–11% more memory. At 12 layers the deep blocks (L7–L11) change measurably under the stabilizers and barely at all without them. That deep-stack stall is one plausible cause of the 12-layer cold-start lag in `l4_ceiling_s2`.
- **Not yet supported:** that either the stabilizers or 12-layer depth improve play. The only strength reading is 8-layer, single-seed, 128 games per arm, at the point where the teacher has just faded, and its interval crosses zero.

## Next

1. Read `evals-b7298b821bdb` (u200, all four arms) when `mini-r2` finishes `rp_value_lambda_v3`, then fold in the 12-layer evaluation at u400. This report is final once both are in.
2. If the 12-layer stabilized arm leads its control at u400, separate the bundle: run QK-RMSNorm alone and z-loss alone at 12 layers.
3. The 8-layer pair was stopped by engine panics now fixed on `main` (see Appendix). Resuming them past u276 / u228 on a fixed engine would mix engine versions within each run. A fresh 8-layer pair is cleaner if a u400 8-layer reading is needed.

## Caveats

- **One seed, confounded bundle.** Every arm uses seed `40902`, and QK-norm is never tested apart from z-loss.
- **Training source is a feature branch.** Runs were launched from `jack-heart/h100-training` working-tree snapshots (`17bb3374849c`; the `w384l8-qk` resumes used `f6e6b3b7bd7e` and `c096088bc73c`), not from `main`. The experiment file in this PR is the same declaration, made self-contained against `main`.
- **The 8-layer arms stop at different updates** (276 vs 228). Every comparison above uses matched windows (u1–200, u201–230) or update 200 unless a table says otherwise.
- **Parameter norms are a proxy** for learning, not a measure of it, and they are logged only every 25 updates.
- **The stabilized 8-layer arm resumed from saved state at update 227** on a different source snapshot, after a failed resume attempt. Its post-fade window (`n=27`) therefore spans one resume.

---

## Appendix

### Runs and costs (as of 2026-12-01)

| Etude run | State | Updates | Attempts | Launcher estimate |
| --- | --- | ---: | --- | ---: |
| `l4_depth_stabilizers/w384l8-base@40902` | failed (stopped) | 276 | 1 of 8 | `~$1.72` for the shared 8L L4 |
| `l4_depth_stabilizers/w384l8-qk@40902` | failed (stopped) | 228 | 3 of 8 | (shared, above) |
| `l4_depth_stabilizers/w512l12-base@40902` | running | ~300 | 1 of 8 | `~$2.28` so far for the shared 12L L4 |
| `l4_depth_stabilizers/w512l12-qk@40902` | running | ~294 | 1 of 8 | (shared, above) |
| `l4_depth_stabilizers/evals-b7298b821bdb` | queued on `mini-r2` | — | — | `$0.00` (owned) |

All training records, the u0 and u200 raw/EMA policies, and continuation state are under `r2://manabot/jobs/l4_depth_stabilizers/<arm>@40902/`.

### Why the 8-layer pair stopped

- `w384l8-base` (attempt `074d4430a17d`, source `17bb3374849c`) hit two native worker panics: `src/flow/resolution.rs:2896` (`entered unreachable code: trigger modes are chosen at placement`) and `src/flow/resolution.rs:1704` (`clauses are bound before resolution`). Collection then stalled (`collection rate 220.8 below 0.25 of trailing 909.6`), and the attempt ended with exit 137 at update 276.
- `w384l8-qk` attempt `3df701758773` hit the same `resolution.rs:2896` panic, stalled (`operation has not returned for 600 seconds`) and ended with exit 137 at update 228. Resume `2818e05ee60d` (`f6e6b3b7bd7e`) refused the saved state (`learner.safetensors: incompatible buffer semantic_cards.lengths`). Resume `d212852f1a5d` (`c096088bc73c`) restored from update 227 and was stopped (exit 137) at update 228, together with the control.
- Both panics are v0.3.0 engine bugs, fixed in `MTG-614` ("Choose inherited trigger modes and targets before they stack", `8dac75d0f` on `main`).
- The 12-layer pair has logged collection-rate escalations (`w512l12-qk`: three, the latest at `98.7` vs trailing `400.6`) but no panics, and is still training.

### Dated changes

- 2026-11-30: launched four arms on two `colab-l4-4x-s2` machines.
- 2026-12-01: 8-layer pair stopped after the `resolution.rs` panics. u200 held-out evaluation of the 8-layer pair played locally. `evals-b7298b821bdb` queued on `mini-r2`. This interim report written.
