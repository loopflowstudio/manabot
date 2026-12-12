# Does exact-quota self-play learn more in the same training time on Scene?

## Scene finding design (2026-12-10)

**Finding design.** Should the standing Scene self-play recipe switch its default batch closure from `complete-games` to `exact-quota` ahead of the 0.4.0 Scene-only cutover? Train fresh Scene `w256l12-p6` (`rmsnorm_swiglu`, 19.25M parameters, `ema=0.99` with `ema_warmup=True`, EMA milestone checkpoints, compiled Transformer `ProgramBlock` and board scorer, Scene micro-batch VRAM cap) on closed-decklist TLA trophy training pools (7,859 train pools) across two independent seeds (`40901`, `40902`) and three arms packed onto one shared 6-slot RTX PRO 6000 / Colab G4 (`colab-g4-s8` preferred, else `rp-pro6000-s8`, never Colab L4): control `complete-games` (`transitions=64`, ~41k decisions/update), primary candidate `exact-quota` (`transitions=64`, exact 16,384 decisions/update), and mechanism control `exact-quota-matched` (`transitions=160`, exact 40,960 decisions/update). Every run trains to a matched **5.0 active hours** (`max_training_seconds=18_000`, `updates=8_000` safety ceiling) so all six processes share constant GPU occupancy from start to finish and deliver full wall-time and equal-decision EMA learning curves (~4.1M-decision / ~0.5h save cadence). Evaluate policy-only EMA checkpoints locally at `$0.00` on M4 Max MLX `bf16` (`ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx`, never on `mini-r2`) on held-out TLA trophy deals with both decks and seats crossed (32 deals per curve checkpoint vs `native-v4`, topped up to 160 deals / 640 games at matched active time and equal learner decisions, plus 160-deal direct head-to-head across all three arm pairs at both clocks), alongside Scene combat-saturation probes (`combat/attack/saturated`, `combat/block/saturated`, `|gap| > 9.2`), `bootstrapped_tail_fraction`, held-out attack/block rates, peak RSS/VRAM, and numerical health. The strongest confound is that keeping `transitions=64` couples eliminating straggler idle stream steps with 2.5× smaller, fresher batches and faster progression along the update-indexed `IterationSchedule(steps=4000)` LR/`tau` and EMA-age clocks; `exact-quota-matched` (`transitions=160`) isolates straggler elimination and mid-game cut bootstrapping at equal batch size and update-indexed rates. Open decision: promote `batch_closure="exact-quota"` into the standing default (keeping `transitions=64` or raising `transitions` if `exact-quota-matched` leads) if it wins cleanly on both seeds at matched active wall time without numerical, memory, or combat-saturation regressions; keep opt-in or retain `complete-games` if gains fail to replicate across seeds, regress playing strength, or trigger reproducible combat saturation or critic instability. Total experiment rental ceiling: **≤ $25.00** (`$24.00` declared = `$4.00` per run × 6 runs on one shared GPU; `$0.00` evaluation). [Experiment module](../tla_batch_closure.py)

**Expectation.** At 5.0 active hours on shared Blackwell, I expect `exact-quota` (`transitions=64`) to deliver ~1.35–1.50× more learner decisions and ~3.4–3.9× more outer updates than `complete-games`, beat `complete-games` head to head at matched active time on both seeds (around 55–60% H2H and +4–8 pp vs `native-v4`), and for `exact-quota-matched` (`transitions=160`) to recover most of the decision-throughput gain (~1.35–1.45× decisions/s) with ~30–40% bootstrapped tails (versus ~70–75% for `transitions=64`) and cleaner late combat saturation. A matched-time head-to-head score near or below 50% on either seed, or reproducible combat-saturation blowup above paired `complete-games` controls under EMA, would argue against promoting `transitions=64` exact quota as the default. Verdict reserved until both seeds and all evaluations finish.

### Scene study design and recorded assumptions

| Arm | `batch_closure` | `transitions` | Decisions / update | Checkpoint stride | Active horizon | Seeds | Per-run cap |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `scene-complete-games` *(control)* | `complete-games` | 64 | ~41,000 | 100 u (~4.1M dec) | 5.0 h (18,000 s) | 40901, 40902 | $4.00 |
| `scene-exact-quota` *(primary)* | `exact-quota` | 64 | 16,384 | 250 u (4.10M dec) | 5.0 h (18,000 s) | 40901, 40902 | $4.00 |
| `scene-exact-quota-matched` *(mechanism)* | `exact-quota` | 160 | 40,960 | 100 u (4.10M dec) | 5.0 h (18,000 s) | 40901, 40902 | $4.00 |

- **Prerequisite software landed on this branch:** Scene two-seat `exact-quota` required viewer-safe non-acting Scene cut bootstraps (`project_for_player` / `_scene_rows_for_players` in `managym` and `SceneCollection` support in `_freeze_cut_bootstraps`), and Scene combat saturation monitoring required extending `manabot/training/combat_probe.py` to score two-offer declare/decline log-odds gaps and `|gap| > 9.2` saturation on `SceneRows` without v11 permanent-table edits.
- **Assumptions recorded before launch:**
  1. **TLA-only training and evaluation:** Trains on standing TLA trophy pools (`tla_trophy.settings`) and evaluates on held-out TLA trophy deals (`0..31` curve, `0..159` endpoint/H2H), matching the steer and keeping M4 Max MLX eval runtime bounded.
  2. **5.0 h active target with 8,000-update safety ceiling:** Sits in the middle of the 4–6 h target, keeps all 6 runs under `$24.00` on one shared RTX PRO 6000 (~$16 estimated at ~$2.69/h × 6 h wall), and ensures `exact-quota` never stops early on the update ceiling.
  3. **`checkpoint_learner=False` on milestone publishes:** Saves ~76 MB EMA policies at every milestone while Etude's rolling `out/state` (`save_every=1` for time-bounded runs) preserves full Adam/EMA/collector recovery state on preemption.
  4. **Local MLX device pinning:** `ETUDE_EVAL_DEVICE` accepts `metal`/`cuda`/`cpu` while `MANABOT_EVAL_DEVICE=mlx` pins MLX directly; run local evals with `ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx` (one process, peak RSS checked against M4 Max headroom).
  5. **Update-indexed schedule kept as shipped:** All three arms keep `IterationSchedule(steps=4000, reference_steps=10_000)` so the primary arm measures dropping `batch_closure="exact-quota"` into the standing recipe as shipped, while `exact-quota-matched` isolates straggler removal at matched update-indexed rates.

### Run commands

```sh
# 1. Verify declarations offline
uv run --no-sync etude check experiments/tla_batch_closure.py

# 2. Quote and launch all 6 packed runs on Colab G4 (`colab-g4-s8`)
#    Use `--experiment tla_batch_closure_scene` so this study gets a clean $25 ceiling
#    separate from the historical Dec 4 v11 spend in `tla_batch_closure`.
doppler run -p etude -c prd -- doppler run -p loopflow -c prd -- \
  uv run --no-sync etude limit set tla_batch_closure_scene --max-usd 25
doppler run -p etude -c prd -- doppler run -p loopflow -c prd -- \
  uv run --no-sync etude launch experiments/tla_batch_closure.py \
  --experiment tla_batch_closure_scene --revision COMMIT \
  --rent colab-g4-s8

# 3. Evaluate locally at $0 on M4 Max MLX (NEVER on mini-r2)
ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx \
  doppler run -p etude -c prd -- doppler run -p loopflow -c prd -- \
  uv run --extra artifacts --extra evaluation --extra mlx \
  etude eval experiments/tla_batch_closure.py \
  --experiment tla_batch_closure_scene \
  --source r2://manabot/jobs
```

---

## Scene `w256l12-p6` results (2026-12-11 – 2026-12-12)

**Plain answer.** Switching from `complete-games` to `exact-quota` (`transitions=64`) wins cleanly across both independent training seeds at matched 5.0 h active training time on Colab G4. Pooled across seeds 40901 and 40902 (320 paired four-game deals = 1,280 games, zero missing legs), `exact-quota` (`transitions=64`) beats `complete-games` **56.72%** head to head (95% deal CI **54.61–58.91%**, winning both seeds individually: **58.44%** on seed 40901 and **55.00%** on seed 40902) and outscores `complete-games` against `native-v4` by **+5.27 percentage points** (**+2.62 to +7.93 pp**; **71.72%** vs **63.44%** on seed 40901, **69.92%** vs **67.66%** on seed 40902). The mechanism control `exact-quota-matched` (`transitions=160`) also beats `complete-games` on both seeds (**54.22%** H2H pooled, **52.19–56.25%**; **+4.22 pp** vs `native-v4`) by eliminating 93.8M–118.7M idle straggler stream-steps (+29.2–29.6% decisions/s) with zero per-decision learning loss (**49.22%** H2H at equal decisions). Keeping `transitions=64` adds smaller, fresher batches and 3.5× faster outer-update progression on top, beating both `complete-games` (**+4.10 pp**) and `exact-quota-matched` (**+2.62 pp**) against `native-v4` even at equal learner decisions, while cutting peak VRAM by ~2.0 GiB (7.3–7.4 vs 9.2–9.4 GiB) and improving held-out gameplay (lower chump-attack rate, +60% more off-turn instant casting). All six runs finished cleanly at 5.00 h active time for **~$6.46 total** (`~$6.50` committed of the `$25.00` cap) plus `$0.00` for all 4,992 M4 Max MLX evaluation deals (19,968 games, zero failures). **Recommendation:** promote `batch_closure="exact-quota"` (keeping `transitions=64`) into the standing Scene self-play default.

### Speed, idle stream-steps, memory, and launcher cost

On seed 40901 — where all three arms ran together on the exact same 6–8-way shared Colab G4 machines (`d0ce0baad4f6` → `4cea2837dde6`) for all 5.00 active hours — `exact-quota` (`transitions=64`) processed **1.27× as many learner decisions** (43.93M vs 34.67M; 2,440 vs 1,924 dec/s) and **3.77× as many outer updates** (2,681 vs 711), while `exact-quota-matched` (`transitions=160`) processed **1.29× as many decisions** (44.81M; 2,489 dec/s) and **1.54× as many updates** (1,094 vs 711). On seed 40902, `complete-games@40902` and `exact-quota-matched@40902` spent ~3–4 hours on the lighter 2–4-way G4 (`d3f1fda07e0c`) whereas `exact-quota@40902` stayed on the busier 6–8-way G4s (`d0ce0baad4f6` → `4cea2837dde6`); comparing the two arms that shared `d3f1fda07e0c` confirms the same **1.30× decision throughput gain** (3,259 vs 2,512 dec/s; 58.70M vs 45.29M decisions).

Eliminating **93.8M–118.7M idle straggler stream-steps** shifted GPU time directly from collection into gradient updates: on seed 40901, collection dropped from 75.1% of active time (`13,527 s` collect / `4,444 s` learn) to 66.5% under `exact-quota-matched` (`11,972 s` / `5,981 s`) and 60.5% under `exact-quota(64)` (`10,885 s` / `7,098 s`). Cut-bootstrap inference overhead was negligible (**~0.021–0.023 s/update**, <0.4% of active time). Peak VRAM dropped **1.8–2.6 GiB** (6.76–7.43 GiB vs 9.17–9.42 GiB) and peak RSS dropped **0.5–0.7 GiB** (3.53–4.04 GiB vs 4.24–4.35 GiB) because fixed-quota rollouts eliminate variable-length complete-game tail spikes.

| Arm | Seed | Updates | Active time | Throughput | Decisions | Completed games | Idle stream-steps | Peak VRAM / RSS | End `lr` / `tau` | Launcher cost |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `scene-complete-games` | 40901 | 711 | 5.004 h | 1,924 dec/s · 142.1 u/h | 34.67M | 189,020 | 93.8M | 9.17 / 4.24 GiB | `1.00e-4` / `0.0106` | ~$0.90 |
| `scene-complete-games`\* | 40902 | 890 | 5.008 h | 2,512 dec/s · 177.7 u/h | 45.29M | 234,010 | 118.7M | 9.42 / 4.35 GiB | `1.00e-4` / `0.0099` | ~$1.45 |
| `scene-exact-quota` | 40901 | 2,681 | 5.000 h | 2,440 dec/s · 536.2 u/h | 43.93M | 218,867 | 0 | 7.30 / 3.53 GiB | `3.09e-5` / `0.0071` | ~$0.92 |
| `scene-exact-quota` | 40902 | 2,659 | 5.001 h | 2,420 dec/s · 531.7 u/h | 43.57M | 222,819 | 0 | 7.43 / 3.61 GiB | `3.12e-5` / `0.0071` | ~$0.89 |
| `scene-exact-quota-matched` | 40901 | 1,094 | 5.000 h | 2,489 dec/s · 218.8 u/h | 44.81M | 242,952 | 0 | 6.81 / 3.73 GiB | `8.29e-5` / `0.0093` | ~$0.90 |
| `scene-exact-quota-matched`\* | 40902 | 1,433 | 5.002 h | 3,259 dec/s · 286.5 u/h | 58.70M | 307,181 | 0 | 6.76 / 4.04 GiB | `6.16e-5` / `0.0086` | ~$1.62 |

*\* Seed 40902 `complete-games` and `exact-quota-matched` ran 3–4 hours on the lighter 2–4-way G4 (`d3f1fda07e0c`) before moving to `4cea2837dde6`, whereas `exact-quota@40902` ran exclusively on 6–8-way shared G4s (`d0ce0baad4f6` → `4cea2837dde6`). Total launcher cost across all 6 training runs: `~$6.68` sum of live shared shares (`~$6.50` committed on `etude limits`, `$0.00` in flight; all `tla_batch_closure_scene` rentals ended).*

### Playing strength at matched active training time (5.0 h)

All evaluations ran policy-only in `bf16` on local M4 Max MLX (`ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx`, `$0.00`), completing **4,992 / 4,992 scheduled deals (19,968 / 19,968 games, zero failed or missing legs, zero draws in H2H, 1 draw vs `native-v4`)**.

**Direct head-to-head (160 deals / 640 games per seed; 320 deals / 1,280 games pooled):**

| Matchup (5.0 h matched active time) | Seed 40901 (W/D/L · score · 95% CI) | Seed 40902 (W/D/L · score · 95% CI) | Pooled 320 deals (W/D/L · score · 95% CI) |
| --- | --- | --- | --- |
| `exact-quota (64)` vs `complete-games` | 374/0/266 · **58.44%** (55.31–61.56%) | 352/0/288 · **55.00%** (52.19–57.97%) | 726/0/554 · **56.72%** (54.61–58.91%) |
| `exact-quota-matched (160)` vs `complete-games` | 338/0/302 · **52.81%** (50.16–55.62%) | 356/0/284 · **55.62%** (52.66–58.59%) | 694/0/586 · **54.22%** (52.19–56.25%) |
| `exact-quota (64)` vs `exact-quota-matched (160)` | 335/0/305 · **52.34%** (49.22–55.47%) | 315/0/325 · **49.22%** (46.09–52.34%)\* | 650/0/630 · **50.78%** (48.52–52.97%) |

*\* On seed 40902, `exact-quota-matched@40902` processed 1.35× as many decisions (58.70M vs 43.57M) because of its lighter-packed G4 placement, yet `exact-quota@40902` stayed essentially even (49.22%) and beat `complete-games@40902` 55.00% despite slightly fewer total decisions (43.57M vs 45.29M).*

**Held-out TLA trophy strength against `native-v4` (160 deals / 640 games per checkpoint):**

| Arm (5.0 h endpoint) | Seed 40901 (ckpt · score · 95% CI) | Seed 40902 (ckpt · score · 95% CI) | Paired diff vs `complete-games` (pooled 320 deals) |
| --- | --- | --- | --- |
| `scene-complete-games` | u711 · 63.44% (59.84–66.88%) | u890 · 67.66% (64.69–70.62%) | *(control)* |
| `scene-exact-quota` (`transitions=64`) | u2681 · **71.72%** (68.59–74.84%) | u2659 · **69.92%** (66.56–73.28%) | **+5.27 pp** (+2.62 to +7.93; s40901 +8.28, s40902 +2.27) |
| `scene-exact-quota-matched` (`transitions=160`) | u1094 · **67.97%** (65.00–71.09%) | u1433 · **71.56%** (68.75–74.53%) | **+4.22 pp** (+1.80 to +6.56; s40901 +4.53, s40902 +3.91) |

### Playing strength at equal learner decisions (isolating batch size & cut bootstrapping)

Comparing checkpoints at matched cumulative `learner_transitions` (seed 40901: ~33–35M decisions = `complete-games` u711 [34.67M] vs `exact-quota` u2000 [32.77M] vs `exact-quota-matched` u800 [32.77M]; seed 40902: ~44–45M decisions = `complete-games` u890 [45.29M] vs `exact-quota` u2659 [43.57M] vs `exact-quota-matched` u1100 [45.06M]) cleanly separates the two mechanisms:

1. **Cut bootstrapping at matched batch size (`exact-quota-matched` vs `complete-games`) costs zero per-decision learning quality:** H2H is **49.22%** pooled (95% CI **47.11–51.33%**; 47.19% on s40901, 51.25% on s40902) and `native-v4` paired difference is **+1.48 pp** (**−1.09 to +4.06 pp**; 64.84% vs 63.44% on s40901, 69.22% vs 67.66% on s40902). Thus cutting streams mid-game (~54–55% bootstrapped tails) does not hurt value or policy learning per decision while delivering ~1.29× decisions/s.
2. **Smaller, fresher batches + faster outer updates (`exact-quota` `transitions=64`) add genuine sample-efficiency gains per decision:** Against `complete-games` at equal decisions, `exact-quota(64)` wins **52.19%** H2H on s40901 (49.22–55.31%) and **55.00%** on s40902 (52.19–57.97%, where equal-time and equal-decision pins coincide at u2659 vs u890) — **53.59% pooled** across both seeds — and leads by **+4.10 pp** vs `native-v4` (**+1.45 to +6.72 pp**; +5.94 pp on s40901, +2.27 pp on s40902). Against `exact-quota-matched` at equal decisions, `exact-quota(64)` scores **51.25%** H2H pooled (49.22–53.28%; 52.97% on s40901, 49.53% on s40902) and leads by **+2.62 pp** vs `native-v4` (**+0.23 to +5.00 pp**; +4.53 pp on s40901, +0.70 pp on s40902).

**32-deal learning curves vs `native-v4` (checkpoint progression across updates):**
- `complete-games@40901`: u100 `25.0%` → u200 `35.9%` → u300 `51.6%` → u400 `55.5%` → u500 `50.8%` → u600 `50.8%` → u700 `59.4%` → u711 `57.0%` (160d: `63.44%`)
- `complete-games@40902`: u100 `30.5%` → u200 `41.4%` → u300 `50.8%` → u400 `50.8%` → u500 `52.3%` → u600 `65.6%` → u700 `64.1%` → u800 `62.5%` → u890 `68.0%` (160d: `67.66%`)
- `exact-quota@40901`: u250 `31.2%` → u500 `46.1%` → u750 `48.4%` → u1000 `50.8%` → u1250 `57.8%` → u1500 `60.9%` → u1750 `63.3%` → u2000 `65.6%` (160d: `69.38%`) → u2250 `72.7%` → u2500 `72.7%` → u2681 `77.3%` (160d: `71.72%`)
- `exact-quota@40902`: u250 `34.4%` → u500 `39.1%` → u750 `55.5%` → u1000 `48.4%` → u1250 `52.3%` → u1500 `60.9%` → u1750 `63.3%` → u2000 `65.6%` → u2250 `65.6%` → u2500 `66.4%` → u2659 `68.8%` (160d: `69.92%`)
- `exact-quota-matched@40901`: u100 `28.1%` → u200 `45.3%` → u300 `48.4%` → u400 `51.6%` → u500 `57.8%` → u600 `52.3%` → u700 `64.1%` → u800 `62.5%` (160d: `64.84%`) → u900 `72.7%` → u1000 `69.5%` → u1094 `68.0%` (160d: `67.97%`)
- `exact-quota-matched@40902`: u100 `31.2%` → u200 `38.3%` → u300 `48.4%` → u400 `48.4%` → u500 `57.8%` → u600 `55.5%` → u700 `60.2%` → u800 `62.5%` → u900 `60.9%` → u1000 `66.4%` → u1100 `67.2%` (160d: `69.22%`) → u1200 `67.2%` → u1300 `66.4%` → u1400 `69.5%` → u1433 `70.3%` (160d: `71.56%`)

### Held-out gameplay behavior (160-deal 5.0 h endpoints vs `native-v4`)

| Arm (5.0 h endpoint) | Seed | Mean turns | Land drop | Attack rate (chump %) | Block rate (chump %) | Off-turn casts | Mana use (early / mid / late) |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `scene-complete-games` (u711) | 40901 | 19.95 | 99.8% | 55.8% (5.1%) | 77.2% (27.7%) | 2.4% | 56.9 / 82.6 / 72.6% |
| `scene-complete-games` (u890) | 40902 | 19.55 | 99.9% | 60.7% (5.1%) | 68.7% (24.1%) | 2.5% | 58.8 / 82.0 / 72.2% |
| `scene-exact-quota` (u2681) | 40901 | 19.81 | 99.1% | 57.9% (4.3%) | 69.7% (23.3%) | **4.0%** | 58.1 / 81.7 / 68.8% |
| `scene-exact-quota` (u2659) | 40902 | 19.82 | 99.7% | 57.1% (4.4%) | 68.2% (26.3%) | **3.9%** | 57.4 / 82.3 / 70.4% |
| `scene-exact-quota-matched` (u1094) | 40901 | 19.30 | 99.8% | 58.3% (4.8%) | 64.7% (27.0%) | 3.0% | 58.4 / 81.5 / 71.2% |
| `scene-exact-quota-matched` (u1433) | 40902 | 19.42 | 99.8% | 60.2% (4.2%) | 69.9% (29.9%) | 2.9% | 60.3 / 82.1 / 71.5% |

Both `exact-quota` arms play cleaner combat than `complete-games` (lower chump-attack rate: 4.3–4.4% vs 5.1%), and `exact-quota(64)` shows a consistent **+60% jump in off-turn instant casting** (3.9–4.0% vs 2.4–2.5% for `complete-games`, 2.9–3.0% for `exact-quota-matched`) — indicating stronger reactive play as it reaches later policy maturity in the same wall time.

### Numerical health, opening bootstrap shock, and combat-probe saturation

- **Numerical & behavior-ratio guards:** Zero `numerical/nonfinite_count` and zero `numerical/rejected_steps` across all 6 runs (8,468 total updates). Pre-step `numerical/behavior_log_ratio_selected_abs_max` stayed safely below the `0.2` clip bound across every run (max `0.070–0.075` for `complete-games`, `0.075–0.103` for `exact-quota-matched`, `0.135–0.164` for `exact-quota(64)`). Critic calibration was strong across all arms (`value_scale/explained_variance` 0.948–0.954 in the final updates; `fresh_critic_brier/overall` 0.018–0.051 for `exact-quota(64)`, 0.052–0.068 for `exact-quota-matched`, 0.126–0.130 for `complete-games`).
- **Opening-update bootstrap shock (`u1`):** Under synchronous starts with `transitions=64`, `exact-quota@40901` finished **0 games** at u1 (`bootstrapped_tail_fraction = 100.00%`, `value_scale/target_std = 0.0009`), triggering **1 benign `empty_actor_batch` / `skipped_steps = 1`** at u1 before completing 37 games at u2 and 268 games by u5 (`u2..u2681` had zero skipped steps; `value_scale/target_std` recovered to `0.461` by u11–50 and `0.619` late). `exact-quota@40902` finished 4 games at u1 (`98.46%` bootstrapped tails, 0 skipped steps). `exact-quota-matched` (`transitions=160`) stayed at `77.6–78.5%` bootstrapped tails at u1 and `54–55%` steady state (vs `76–77%` steady state for `transitions=64`).
- **Combat-probe saturation is driven by update count / schedule clock, NOT by `exact-quota`:** At matched update windows, `exact-quota(64)` actually has **lower or equal** combat-probe saturation (`|gap| > 9.2`) than `complete-games`:

| Update window | `complete-games` (s40901 / s40902) atk · blk sat | `exact-quota-matched` (s40901 / s40902) atk · blk sat | `exact-quota (64)` (s40901 / s40902) atk · blk sat |
| --- | --- | --- | --- |
| `u1–200` | 0.9% / 0.4% · 0.9% / 0.6% | 0.4% / 4.6% · 0.1% / 2.0% | 0.1% / 0.0% · 1.1% / 0.0% |
| `u201–400` | 5.3% / 4.9% · 12.7% / 8.9% | 8.0% / 8.3% · 6.2% / 6.4% | 6.1% / 4.6% · 3.6% / 2.1% |
| `u401–700` | 18.2% / 21.4% · 14.7% / 11.4% | 13.2% / 19.2% · 5.9% / 10.8% | **6.0% / 11.6%** · **4.7% / 9.8%** |
| `u701–900` | 14.3% / 27.5% · 13.7% / 15.3% | 20.2% / 26.5% · 10.8% / 13.0% | **15.9% / 14.6%** · **8.8% / 13.9%** |
| `u901–1100` | — | 30.9% / 36.8% · 13.0% / 21.5% | 31.6% / 26.5% · 15.2% / 13.7% |
| `u1101–1450` | — | — / 45.2% · — / 28.0% | 43.0% / 33.7% · 21.7% / 18.8% |
| `u2001–2700` | — | — | 57.4% / 55.2% · 39.0% / 33.8% |

All three arms follow the same monotonic saturation trajectory versus outer update number as `tau` decays along `IterationSchedule(steps=4000)` (`tau = 0.010` at u800 → `0.0086` at u1400 → `0.0071` at u2670) and policy entropy drops from `~0.30` to `~0.21`. The late `u2001–2700` probe saturation under `exact-quota(64)` caused no held-out combat pathology (attack rate 57–58%, lowest chump-attack rate 4.3–4.4%, block rate 68–70%, strongest held-out play). If Scene adopts `exact-quota` with `transitions=64`, indexing `IterationSchedule` to decisions/steps (or raising `schedule_steps` proportionally for long runs) is a clean follow-up lever to keep long-horizon `tau` decay aligned with data volume.

### Scene run ledger and dated operational log (`tla_batch_closure_scene`)

All six training runs launched from revision `03116a25d2703f94385502463da279b6746e2a52` under `--experiment tla_batch_closure_scene` (`$25.00` cap, `r2://manabot/jobs` on account `0c2116589ccf3a86ed97e12f122b37e4`), with operational lease/recovery resumes at `02548c6805c7` and `8ceb4dd6b371` (training config and question unchanged). Every one of the 4,992 evaluation deals (19,968 games) ran locally on Apple M4 Max MLX `bf16` (`ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx`, `$0.00`, peak RSS 2.05–2.86 GiB of 128 GiB) with identical receipts (`backend="mlx"`, `device="mlx"`, `precision="bf16"`, `engine_source_sha256="dfd1270ddd6f03ca3a573a928bd5bcee2e3d4a3f16c81c97279d88a4149fcdb0"`, `content_digest="85ca88642b2043d8aa6b66d367cb8dd5f27c61937deed22baf175e4141a1e589"`).

| Run ID (`tla_batch_closure_scene/...`) | Etude UID | Final commit | Attempts | Machines | Outcome | Launcher cost |
| --- | --- | --- | ---: | --- | --- | ---: |
| `scene-complete-games@40901` | `815182e983bc4cbb806a4e43a0bbfe02` | `8ceb4dd6b371` | 5 | `colab-g4-s8-d0ce0baad4f6` → `4cea2837dde6` | succeeded (u711, 5.004 h, 34.67M dec) | ~$0.90 |
| `scene-complete-games@40902` | `dc52bdd5effa40abbe6aaf5e056fa8bc` | `02548c6805c7` | 3 | `d0ce0baad4f6` → `d3f1fda07e0c` → `4cea2837dde6` | succeeded (u890, 5.008 h, 45.29M dec) | ~$1.45 |
| `scene-exact-quota@40901` | `11f7446a24374da1a432658b0a31173d` | `8ceb4dd6b371` | 5 | `colab-g4-s8-d0ce0baad4f6` → `4cea2837dde6` | succeeded (u2681, 5.000 h, 43.93M dec) | ~$0.92 |
| `scene-exact-quota@40902` | `044404047de34de096027e6059a033d9` | `8ceb4dd6b371` | 4 | `colab-g4-s8-d0ce0baad4f6` → `4cea2837dde6` | succeeded (u2659, 5.001 h, 43.57M dec) | ~$0.89 |
| `scene-exact-quota-matched@40901` | `08cdc327e1fb4831aab8e8b183122aad` | `8ceb4dd6b371` | 5 | `colab-g4-s8-d0ce0baad4f6` → `4cea2837dde6` | succeeded (u1094, 5.000 h, 44.81M dec) | ~$0.90 |
| `scene-exact-quota-matched@40902` | `48fb02f9fb1b4b66a510b59d93b498e3` | `02548c6805c7` | 3 | `d3f1fda07e0c` → `4cea2837dde6` | succeeded (u1433, 5.002 h, 58.70M dec) | ~$1.62 |
| Local M4 Max MLX eval passes (6 incremental passes, 4,992 deals / 19,968 games) | `565f63d5…` through `1cedcd50…` (53 eval runs) | `90463f51450c` / `8ceb4dd6b371` | 1 | local M4 Max (`mlx`, `bf16`, 1 worker) | succeeded (4,992 / 4,992 deals, 0 failed) | $0.00 |

- **2026-12-10 22:44 UTC** — Initial `colab-g4-s8` launch from `03116a25d270` hit Colab HTTP 503 ("no G4 capacity"); canceled at `$0.00`. A subsequent `etude run --resume --detach` attempt hung without submitting (`$0.00`).
- **2026-12-11 21:21–21:42 UTC** — Resumed all 6 runs on `colab-g4-s8` (`Colab-only` steer; zero RunPod rented). Sniped Colab G4 `colab-g4-s8-d0ce0baad4f6` (5 runs sharing with `small_exit`) and `colab-g4-s8-d3f1fda07e0c` (`exact-quota-matched@40902`).
- **2026-12-11 23:08–23:28 UTC** — `d0ce0baad4f6` rolled at its inherited 23:08 UTC deadline; updated `experiments/tla_batch_closure.py` to `max_hours=11.9, max_attempts=6` (`02548c6805c7`), ran `etude rent colab-g4-s8 --hours 11.9`, and landed `colab-g4-s8-4cea2837dde6` (held through 2026-12-12 21:24 UTC). Discovered Etude Server's R2 bucket lives under Doppler `loopflow/prd` (`0c2116589ccf3a86ed97e12f122b37e4`), not `manabot/prd`, and began incremental `$0` local M4 Max MLX curve evaluations.
- **2026-12-12 02:32–03:04 UTC** — `d3f1fda07e0c` rolled at 02:29 UTC and shared `4cea2837dde6` hit disk `ENOSPC` due to multi-hundred-MB `out/game-attempts/*.jsonl` files (120–696 MB each, ~3.5 GB across 6 runs), which also triggered Cloudflare R2 HTTP 400 multipart errors in `etude/s3.py:477 put_file` on live-appended ledgers and left one truncated EOF line in `scene-complete-games@40901/out/game-attempts/0001.jsonl`. Fixed `nearest_on_clock` tolerance and `arm_finished` (`90463f51450c`), fixed `game_errors.open_ledger` to ignore an unterminated partial EOF line while staying fail-closed on newline-terminated corruption (`8ceb4dd6b371`), filed [Game-attempts JSONL bloat & multipart uploads](loopflow://manabot/task/5b6f3a), and resumed all runs cleanly on `4cea2837dde6`.
- **2026-12-12 05:26–07:24 UTC** — Recovered the final 3 runs after a second transient `ENOSPC` on `4cea2837dde6` using `8ceb4dd6b371`; all 6/6 training runs finished cleanly at 5.00 h active time (`~$6.50` committed of `$25.00`, `$0.00` in flight; zero remaining `tla_batch_closure_scene` rentals).
- **2026-12-12 07:25–08:01 UTC** — Completed the final local M4 Max MLX evaluation pass (3,136 remaining deals in 36m12s, 2.86 GiB peak RSS, 0 failures), bringing total verified coverage to 4,992/4,992 deals (19,968/19,968 games) at `$0.00`.

---

## Background: December 4–5 v11 interim findings (deprecated v11/L4)

*Preserved intact as historical context prior to the 2026-12-10 pivot onto Scene `w256l12-p6`.*

### Question (Dec 4 v11 screen)

**Finding design.** Should the standing stabilized `tla-v3` recipe switch from `complete-games` to `exact-quota` at its current 64 transitions? Train fresh policies with each closure on independent seeds 40901 and 40902, pairing arms within seed. Measure policy-only game outcomes head to head at matched active training time and at update 800, and against `native-v4` on the same 160 held-out deals per set with both seats and decks crossed. The main confound is exposure. At 256 streams, exact quota always collects 16,384 learner decisions per update, whereas the control finishes its games after reaching the floor. This also changes Adam steps per update and the number of terminal rewards available to the critic. The whole experiment has a $25 ceiling including retries, with evaluation on owned `mini-r2`.

**Prediction.** I expect exact quota to reach u800 at least 25% sooner, score about 48% head to head at u800 and about 53% at matched active time. A pooled equal-time score at or below 50% would refute the predicted strength advantage. The prior error-free L4 measurement found 1,260 versus 1,078 collection decisions/s at this width. It used a quota of 186 and measured five updates from fresh weights. [Collection throughput report](collection_overlap.md)

**Interim answer (incomplete two-seed screen — inconclusive).** On seed 40902, the only seed with matched-time scores, exact quota reached update 800 in **26% of the active time** (4.25 versus 16.30 active hours and 20,008 versus 13,262 games/hour) and beat complete games **60.00%** head to head at matched active time (95% deal interval 57.89–62.11%) while gaining **+7.89 percentage points** against `native-v4` (+5.31 to +10.39). However, that same exact-quota seed exceeded both standing combat-saturation ceilings at u751–800 (21.72% attack and 13.13% block versus 14.26% and 5.82% for its control), seed 40902's equal-update evaluations are still queued on `mini-r2`, and seed 40901's complete-games control has not started because its Colab session failed at creation and remains locked until its December 6 release deadline. Keep `complete-games` as the standing `tla-v3` default and leave `exact-quota` opt-in until both seeds and both clocks finish.

---

## Method

Both arms train fresh policies on the standing `tla-v3` configuration (`w384l8` 6×64 attention, bf16 CUDA, one learning epoch, 256-row packed minibatches, 2,048 facts, 256 streams, 64-transition floor, synchronous resets, and the 4,000-update rate schedule) from the same frozen training revision (`089437cc159e`). Only `batch_closure` differs (`exact-quota` versus `complete-games`). Each seat independently selects TLA or FDN with probability ½ and draws uniformly from the playable closed-decklist training pools (7,859 TLA and 14,899 FDN). Both arms use policy-only self-play and policy-only evaluation with no search, holding deck populations, rules, and engine sources fixed. Two independent training seeds (40901 and 40902) run to update 800 under a $6 per-run cap and a $25 experiment ceiling, saving raw policies every 100 updates on two-slot Colab L4 machines (`colab-l4-4x-s2`). [Experiment module](../tla_batch_closure.py)

For each seed, the matched-time comparison anchors on the shorter arm's u800 active `training_seconds` (active collection plus learning) and pairs it with the other arm's nearest positive checkpoint within the standing 15% tolerance (earlier save on a tie). All evaluations run policy-only in `float32` on owned `mini-r2` (Torch/MPS, $0.00):

- **Early check (u100):** each arm against `native-v4` on deals 1–32 of TLA and FDN (128 games per set).
- **Matched active time and equal updates (u800):** head-to-head between paired arms and each endpoint policy against `native-v4` on deals 1–160 of TLA and FDN (640 games per set). Each deal crosses both decks and play/draw across four legs, separating learned skill from deck strength and seat order.
- **Scoring and uncertainty:** wins score 1, draws ½, losses 0. Missing legs stay in the scheduled denominator as missing (never zero, never dropped), reported alongside complete-deal scores and full-denominator bounds. Percentile 95% intervals resample whole four-game deals within each set (20,000 resamples), pairing arms on the same deal index; because only one paired seed is complete, these intervals describe deal variance for a single trained pair, not training-seed variance.
- **Diagnostics and guards:** opening-update critic health (u1, u2–10, u11–50: completed games, fraction of seat trajectories ending in a bootstrap, value-target standard deviation, value loss) and standing guards across all 800 updates (zero rejected/skipped/nonfinite steps, peak RSS ≤ 24 GiB, peak reserved VRAM ≤ 11 GiB, selected-action pre-step log-ratio max < 0.2, and u751–800 two-offer attack and block combat probes against the `tla-v2` 9.3% / 4.6% and `tla-v1` 15.1% / 11.1% saturation ceilings). [Standing guards](../../docs/experiments.md#objective-and-guards)

---

## Results

### Speed, exposure, and training cost

Exact quota reached update 800 in **26% of the control's active time** on seed 40902 (4.25 versus 16.30 active hours, beating the 25% prediction by a wide margin) and ran **1.47× faster in learner decisions per second** (857 versus 583 decisions/s and 20,008 versus 13,262 games/hour). Most of the time saved to u800 comes from collecting **38% as many decisions per update** (16,384 fixed versus 42,781 average when finishing straggler games), multiplied by the 1.47× throughput gain. On the same physical L4 where `exact-quota@40901` ran concurrently with `complete-games@40902`'s opening 4.7 hours, exact quota still ran **1.36× faster** through u200 (763 versus 562 decisions/s and 18,835 versus 13,812 games/hour).

At seed 40902's matched active time (exact quota u800 at 4.25 hours versus complete games u200 at 3.95 hours), exact quota trained 18.0 minutes longer (7.08% of the shorter endpoint target) because of 100-update checkpoint spacing and processed **1.64× as many learner decisions and Adam steps**, **1.56× as many completed games**, and **4× as many outer-loop policy updates** (moving further down the update-indexed damping schedule: `tau = 0.01023` at u800 versus `0.01551` at u200, while `lr = 1e-4` stayed constant).

| Arm and checkpoint | Seed | Active time | Pace | Throughput | Decisions | Completed games | Adam steps | Launcher cost |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Exact quota, u800 | 40901 | 4.72 h | 21.2 s/upd | 772 dec/s · 18,358 games/h | 13,107,200 | 86,565 | 12,918 | ~$1.27\* |
| Exact quota, u800 | 40902 | 4.25 h | 19.1 s/upd | 857 dec/s · 20,008 games/h | 13,107,200 | 84,958 | 12,941 | ~$0.73 |
| Complete games, u200 *(matched time)* | 40902 | 3.95 h | 71.0 s/upd | 562 dec/s · 13,812 games/h | 7,989,637 | 54,500 | 7,900 | *(in u800)* |
| Complete games, u800 | 40902 | 16.30 h | 73.3 s/upd | 583 dec/s · 13,262 games/h | 34,224,771 | 216,132 | 33,817 | ~$1.26\* |
| Complete games, u800 | 40901 | *pending* | — | — | — | — | — | *unknown\** |

*\* `exact-quota@40901` and `complete-games@40902` shared `colab-l4-4x-s2-04298059f100`, which remains open for an unrelated run; Etude's live shared cost was ~$1.27 and ~$1.26 as of 2026-12-05 14:15 UTC (`exact-quota@40901` read ~$0.47 on Dec 5 00:05 UTC). `exact-quota@40902` is final (~$0.73 on closed machine `b9eb8d249180`). `complete-games@40901` is stuck on unconfirmed Colab session `3ae718653764` (no worker started; release deadline 2026-12-06 05:49 UTC).*

### Strength at matched active training time

On seed 40902, exact quota u800 (4.25 h) beat complete games u200 (3.95 h) **60.00%** head to head across both held-out sets (95% deal interval **57.89–62.11%**; +10.00 percentage points over even), winning cleanly on both TLA (**60.63%**) and FDN (**59.38%**). All 320 four-game deals (1,280 games) finished with zero draws and zero missing legs. Seed 40901 has no matched-time comparison yet because its control has not trained.

| Held-out set (seed 40902, matched time) | Exact quota wins / draws / losses / missing | Complete deals | Exact quota head-to-head score (95% deal CI) |
| --- | ---: | ---: | ---: |
| TLA held out (160 deals) | 388 / 0 / 252 / 0 | 160 / 160 | 60.63% (57.66–63.59%) |
| FDN held out (160 deals) | 380 / 0 / 260 / 0 | 160 / 160 | 59.38% (56.41–62.34%) |
| **Pooled TLA + FDN (320 deals)** | **768 / 0 / 512 / 0** | **320 / 320** | **60.00% (57.89–62.11%)** |

Against `native-v4` on the same 320 deals at those matched clocks, exact quota led by **+7.89 percentage points** pooled (95% paired deal interval **+5.31 to +10.39**), gaining **+6.41 points** on TLA and **+9.38 points** on FDN with zero missing legs.

| Held-out set (seed 40902 vs `native-v4`) | Exact quota u800 W/D/L/M | Complete games u200 W/D/L/M | Exact quota score | Complete games score | Paired difference (95% deal CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLA held out (160 deals) | 243 / 0 / 397 / 0 | 202 / 0 / 438 / 0 | 37.97% | 31.56% | +6.41 pp (+2.66 to +10.16) |
| FDN held out (160 deals) | 278 / 0 / 362 / 0 | 218 / 0 / 422 / 0 | 43.44% | 34.06% | +9.38 pp (+6.09 to +12.81) |
| **Pooled TLA + FDN (320 deals)** | **521 / 0 / 759 / 0** | **420 / 0 / 860 / 0** | **40.70%** | **32.81%** | **+7.89 pp (+5.31 to +10.39)** |

### Strength at equal updates (one paired u100 reading, u800 pending)

At u100 — where complete games had already trained **4.59× longer** (2.03 versus 0.44 active hours on seed 40902) and processed **2.49× as many learner decisions** (4.08M versus 1.64M) — exact quota scored **7.81 percentage points below complete games** against `native-v4` on seed 40902 (−13.67 to −1.95; −4.69 pp on TLA and −10.94 pp on FDN across 32 deals per set). Both exact-quota seeds scored in a similar low-teens band at u100 (seed 40901: 10.94% TLA, 17.19% FDN; seed 40902: 17.19% TLA, 15.63% FDN).

At u800, both exact-quota seeds finished their 160-deal evaluations against `native-v4`, showing differences between the two seeds: seed 40901 outscored seed 40902 by **+4.22 points on TLA** (42.19% versus 37.97%) and **+1.53 points on FDN** (44.97% over complete deals versus 43.44%). On seed 40901 FDN, one leg of 640 failed when the observation reached 110 permanents against capacity 96 (deal 102, leg 2; the other three legs scored 2 wins and 1 loss); keeping that leg in the 640-game denominator as missing bounds seed 40901's FDN score to **45.00–45.16%** (288 wins, 351 losses, 1 missing; 44.97% over the 159 complete deals). Seed 40902's equal-update u800 head-to-head and control u800 `native-v4` evaluations are queued on `mini-r2` (`evals-d13e35cc0f99`), and seed 40901's control has not started.

| Checkpoint vs `native-v4` | Seed | TLA W/D/L/M · complete deals | TLA score (95% deal CI) | FDN W/D/L/M · complete deals | FDN score (95% deal CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact quota, u100 (0.60 h) | 40901 | 14 / 0 / 114 / 0 · 32/32 | 10.94% (6.25–16.41%) | 22 / 0 / 106 / 0 · 32/32 | 17.19% (10.16–25.00%) |
| Exact quota, u100 (0.44 h) | 40902 | 22 / 0 / 106 / 0 · 32/32 | 17.19% (11.72–23.44%) | 20 / 0 / 108 / 0 · 32/32 | 15.63% (10.94–21.09%) |
| Complete games, u100 (2.03 h) | 40902 | 28 / 0 / 100 / 0 · 32/32 | 21.88% (14.84–29.69%) | 34 / 0 / 94 / 0 · 32/32 | 26.56% (18.75–34.38%) |
| Exact quota, u800 (4.72 h) | 40901 | 270 / 0 / 370 / 0 · 160/160 | 42.19% (38.75–45.63%) | 288 / 0 / 351 / 1 · 159/160 | 44.97% complete (41.35–48.58%); 45.00–45.16% all 640 |
| Exact quota, u800 (4.25 h) | 40902 | 243 / 0 / 397 / 0 · 160/160 | 37.97% (34.69–41.25%) | 278 / 0 / 362 / 0 · 160/160 | 43.44% (40.31–46.72%) |
| Complete games, u800 (16.30 h) | 40902 | *queued (`evals-d13e35cc0f99`)* | — | *queued (`evals-d13e35cc0f99`)* | — |

### Opening-update bootstrap shock and critic health

Synchronous openings under exact quota produced a sharp but transient bootstrap spike at u1: both seeds finished only **4 games** (versus 259 in complete games), with **98.46%** of seat trajectories ending in a bootstrap and a compressed value-target standard deviation (**0.100** and **0.093** versus **0.189**). By u11–50, value-target spread recovered to **0.450–0.453** (versus 0.557 in complete games) and value loss remained stable (**0.055–0.079** versus 0.087) with zero rejected or nonfinite steps. About three quarters of exact-quota seat trajectories still ended in a bootstrap throughout training (76.04% and 71.22% at u751–800), as expected when each update cuts streams at 64 decisions; this did not destabilize the critic or prevent seed 40902 from winning at matched active time.

| Arm | Seed | Update window | Completed games | Bootstrapped trajectories | Value-target SD | Value loss |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Exact quota | 40901 | u1 / u2–10 / u11–50 | 4 / 696 / 3,802 | 98.46% / 77.68% / 74.01% | 0.100 / 0.203 / 0.450 | 0.056 / 0.145 / 0.079 |
| Exact quota | 40902 | u1 / u2–10 / u11–50 | 4 / 717 / 3,706 | 98.46% / 77.22% / 74.53% | 0.093 / 0.210 / 0.453 | 0.027 / 0.054 / 0.055 |
| Complete games | 40902 | u1 / u2–10 / u11–50 | 259 / 2,326 / 10,854 | 0% / 0% / 0% | 0.189 / 0.332 / 0.557 | 0.120 / 0.083 / 0.087 |

### Combat probes and standing guards

All three completed runs passed the numerical, memory, and behavior-log-ratio guards cleanly across all 800 updates: zero rejected, skipped, or nonfinite steps; peak RSS **3.43–3.79 GiB** (limit 24 GiB); peak reserved VRAM **7.38–7.63 GiB** (limit 11 GiB); and selected-action pre-step log-ratio maxima **0.0622–0.0683** (limit 0.2; all-action means 0.00189–0.00205, maxima 0.147–0.174).

Combat-probe saturation at u751–800 is the one warning sign, and it varies heavily across both seeds and update windows. `exact-quota@40902` reached **21.72% attack** and **13.13% block** saturation, failing both the `tla-v2` (9.3% / 4.6%) and `tla-v1` (15.1% / 11.1%) ceilings. `exact-quota@40901` passed both ceilings at u751–800 (**1.13% attack**, **3.83% block**), yet it had spiked to **13.75% attack / 13.16% block** during u601–700 before subsiding. Even `complete-games@40902` exceeded the `tla-v2` ceilings at u751–800 (**14.26% attack**, **5.82% block**, after spiking to 16.68% / 13.14% in u601–700), whereas at its matched-time checkpoint (u151–200, `tau = 0.01551`) it sat at **0.12% attack / 1.52% block**. Every run retained the expected directional signs on all four creature-stat interventions.

| Arm and window | Seed | Probe (2,560 pos) | Declare–decline gap | Saturation | Friendly 0/1 | Friendly 9/9 | Opposing tapped 0/1 | Opposing untapped 9/9 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact quota, u751–800 | 40901 | Attack / Block | 1.27 / 0.65 | 1.13% / 3.83% | −2.60 / −1.82 | +4.78 / +2.97 | +3.76 / +2.02 | −2.67 / +1.24 |
| Exact quota, u751–800 | 40902 | Attack / Block | 5.45 / 0.00 | **21.72% / 13.13%** | −4.03 / −2.32 | +5.10 / +7.28 | +2.67 / +3.18 | −4.61 / +3.01 |
| Complete games, u751–800 | 40902 | Attack / Block | 3.94 / 0.32 | 14.26% / 5.82% | −3.84 / −1.90 | +5.98 / +5.42 | +3.05 / +3.26 | −3.05 / +1.97 |
| Complete games, u151–200 *(matched time)* | 40902 | Attack / Block | 3.67 / 2.48 | 0.12% / 1.52% | −2.43 / −1.80 | +3.27 / +3.66 | +1.66 / +1.64 | −3.04 / +0.01 |

---

## What the results support

**Supported by the data:**
- **Substantial two-slot L4 throughput gain at `w384l8` bf16.** Stopping collection at an exact 64-transition quota increased learner decisions/second by **1.47×** (857 versus 583 dec/s) and games/hour by **1.51×** (20,008 versus 13,262) over the full seed 40902 runs. At u200 on the same L4, the cross-seed throughput comparison was **1.36×** in both units.
- **Large matched-time strength gain on seed 40902.** Across 320 paired, deck-and-seat-crossed held-out deals, exact quota won **60.00%** head to head (57.89–62.11%) and **+7.89 pp** against `native-v4` (+5.31 to +10.39), winning on both TLA and FDN. The exact-quota endpoint saw 1.64× as many learner decisions and Adam steps and 4× as many policy updates. It also had 18 more minutes of active training.
- **No early-horizon critic collapse.** The 98.46% bootstrap spike at u1 resolved in value-target spread and loss by u11–50 on both exact-quota seeds, with zero numerical or memory faults across 1,600 exact-quota updates. No separate staggered-reset fix is indicated by the opening metrics alone.

**Not settled by the data:**
- **Training-seed replication and the noise floor.** Only one paired seed (40902) has been measured. Across the two completed exact-quota seeds alone, u800 `native-v4` strength differed by **4.22 pp on TLA** and **1.53 pp on FDN**, and late attack saturation differed by **20.6 percentage points** (1.13% versus 21.72%). One seed cannot establish cross-seed reliability.
- **Equal-update strength at u800.** `evals-d13e35cc0f99` (seed 40902 equal-update head-to-head and control u800 versus `native-v4`) is still queued on `mini-r2`, and seed 40901 has no control run.
- **Whether exact quota worsens combat saturation.** `exact-quota@40902` failed both saturation ceilings (21.72% / 13.13%), while `exact-quota@40901` passed both (1.13% / 3.83%) and `complete-games@40902` also exceeded the `tla-v2` ceilings (14.26% / 5.82%) under `tla-v3`'s sustained `1e-4` learning rate. Without seed 40901's control, we cannot separate closure-driven saturation (e.g., from smaller batches or lower update-indexed `tau` at u800 versus u200) from high-variance late-run oscillation common to both arms.
- **Throughput versus batch-size/schedule effects.** Keeping `transitions=64` couples higher throughput (+47% dec/s on seed 40902 through u800) with 2.61× smaller per-update batches (16.2 versus 42.3 Adam steps/update) and faster decay along the update-indexed `tau` schedule (`0.01023` at u800 versus `0.01551` at u200). These runs measure switching the default as shipped, not equal-batch-size closure (`transitions=186`).

---

## Recommendation

**Keep `complete-games` as the standing `tla-v3` default and keep `exact-quota` opt-in (`inconclusive` in the experiment ledger) until the two-seed comparison completes.**

The seed 40902 matched-time gain (+10.0 pp over even head to head, +7.89 pp against `native-v4`, 1.47× decisions/s, 3.84× faster to u800) is strong enough that the lever should **not** be dropped, and it already exists cleanly behind `batch_closure="exact-quota"`. Promoting it into `manabot/recipes/tla_trophy.py` today would violate two standing bars: replication across independent training seeds (`N = 1` paired seed) and the combat-saturation guard (failed on `exact-quota@40902`).

**What would change this recommendation:**
- **Promote `exact-quota` to the `tla-v3` default** once: (1) queued `evals-d13e35cc0f99` completes on `mini-r2` without an unexpected equal-update regression beyond the 2.61× exposure difference; (2) `complete-games@40901` resumes after Etude releases zombie session `3ae718653764` (2026-12-06 05:49 UTC) on a matching two-slot L4 and completes its matched-time and equal-update evaluations; (3) seed 40901 confirms a matched-time win on both TLA and FDN; and (4) the two-seed saturation readings show exact quota does not systematically worsen saturation relative to paired `tla-v3` controls (or a follow-up aligns the `tau` schedule to decisions/steps rather than updates).
- **Keep opt-in or reject for `tla-v3`** if seed 40901 fails to win at matched active time on either set or if exact quota reproducibly increases combat saturation over paired controls.

---

## Caveats

- **Incomplete second seed and queued equal-update scoring.** `complete-games@40901` has zero updates due to a Colab HTTP 500 allocation lock (`3ae718653764`, release deadline 2026-12-06 05:49 UTC), and `evals-d13e35cc0f99` is waiting in `mini-r2`'s queue.
- **Exposure, checkpoint spacing, and schedule coupling (strongest confound).** At matched active time on seed 40902, exact quota trained 18.0 minutes longer (7.08% of the shorter endpoint target), ran 1.64× as many learner decisions and Adam steps, made 4× as many policy updates (u800 versus u200), and reached a lower update-indexed KL damping coefficient (`tau = 0.01023` versus `0.01551`).
- **Cross-machine placement on seed 40902.** `exact-quota@40902` shared L4 `b9eb8d249180` with `tla_fdn_champion/w384l8@65501`, while `complete-games@40902` shared L4 `04298059f100` with `exact-quota@40901` (4.72 h), ran solo for 11 minutes, and then shared with `tla_fdn_value_head/scalar@66901`. Both matched-time windows had two concurrent processes per L4, and `exact-quota@40901` still beat `complete-games@40902` by 1.36× decisions/s through u200 on the same L4.
- **Capacity-limit selection and one missing evaluation leg.** One of 640 scheduled FDN legs for `exact-quota@40901` u800 vs `native-v4` failed on permanent capacity (110 > 96, deal 102 leg 2) and is retained in the denominator as missing. During training, game-local recovery quarantined 7 games in `exact-quota@40901`, 3 in `exact-quota@40902`, and 16 in `complete-games@40902`. Because exact quota learns from completed segments before a game ends, those failed exact-quota games had already contributed 2,122 and 826 learner rows before discarding 183 and 142 tail rows, whereas complete games discarded all 4,080 rows from its 16 failed games with zero prior optimization.
- **Scope.** Results cover policy-only `w384l8` bf16 self-play on 50/50 TLA+FDN closed trophy pools through u800 (`MEDIUM`) evaluated in Torch/MPS `float32`. They do not cover `LARGE` (u4000), matched-batch exact quota (`transitions=186`), or search-assisted play.
- **Shared-machine billing drift.** Etude's live cost shares for `exact-quota@40901` and `complete-games@40902` reflect an open shared L4 (`04298059f100`), and `complete-games@40901`'s unconfirmed session cost is unobserved (`~$9.26` committed of `$25.00` as of 2026-12-05 14:10 UTC).

---

## Appendix: runs, costs, operational log, admission checks, and evidence

### Run ledger

All run IDs below carry the prefix `tla_batch_closure/`. Training runs launched from revision `089437cc159e003258597bbe0aafb55b57c08b4d` under the `$25.00` experiment cap (`~$9.26` committed as of 2026-12-05 14:10 UTC). All completed evaluations ran on owned `mini-r2` (`torch` / `mps`, `float32`, `$0.00`).

| Run ID | Commit | Machine | State | Outcome | Launcher cost |
| --- | --- | --- | --- | --- | ---: |
| `exact-quota@40901` | `089437cc159e` | `colab-l4-4x-s2-04298059f100` (L4, 2-slot) | succeeded | u800 in 16,975.82 s, 13,107,200 dec, 86,565 games, 12,918 Adam steps | ~$1.27 (Dec 5 14:15 UTC; ~$0.47 at 00:05 UTC) |
| `exact-quota@40902` | `089437cc159e` | `colab-l4-4x-s2-b9eb8d249180` (L4, 2-slot) | succeeded | u800 in 15,286.39 s, 13,107,200 dec, 84,958 games, 12,941 Adam steps (ended Dec 5 01:33 UTC) | ~$0.73 |
| `complete-games@40902` | `089437cc159e` | `colab-l4-4x-s2-04298059f100` (L4, 2-slot) | succeeded | u800 in 58,668.88 s, 34,224,771 dec, 216,132 games, 33,817 Adam steps | ~$1.26 (Dec 5 14:15 UTC; ~$1.13 at 11:40 UTC) |
| `complete-games@40901` | `089437cc159e` | `colab-l4-4x-s2-3ae718653764` | renting (zombie) | 0 updates; Colab HTTP 500 at creation, no runtime, release deadline Dec 6 05:49 UTC | unknown |
| `evals-35552c5bc0b9` | `e0c68a6a2e57` | `mini-r2` | succeeded | Exact quota 40901 u100 vs `native-v4`: TLA 14/0/114, FDN 22/0/106 (64/64 matches) | $0.00 |
| `evals-a8bb569daceb` | `25e25309dc7b` | `mini-r2` | succeeded | Exact quota 40902 u100 vs `native-v4`: TLA 22/0/106, FDN 20/0/108 (64/64 matches) | $0.00 |
| `evals-dfe9abc56429` | `25e25309dc7b` | `mini-r2` | succeeded | Complete games 40902 u100 vs `native-v4`: TLA 28/0/100, FDN 34/0/94 (64/64 matches) | $0.00 |
| `evals-9ee65aacf224` | `4514c85dfd12` | `mini-r2` | succeeded | Exact quota 40901 u800 vs `native-v4`: TLA 270/0/370, FDN 288/0/351/1 missing (320/320 matches) | $0.00 |
| `evals-c71703a2937e` | `ee265926b8b5` | `mini-r2` | succeeded | Exact quota 40902 u800 vs `native-v4`: TLA 243/0/397, FDN 278/0/362 (320/320 matches) | $0.00 |
| `evals-4cacefcbb257` | `cde53cbc9a12` | `mini-r2` | succeeded | Seed 40902 matched-time H2H and control u200 vs `native-v4` (640/640 matches) | $0.00 |
| `evals-d13e35cc0f99` | `bc650b2e748b` | `mini-r2` | queued | Seed 40902 equal-update u800 H2H and control u800 vs `native-v4` (640 matches) | $0.00 |

### Dated change and operational log (question unchanged)

- **2026-12-04 UTC** — The shared Etude database requires launcher 0.5.3. Used that version for submission with the $25 experiment limit and training revision `089437cc159e003258597bbe0aafb55b57c08b4d`. [Locked launcher compatibility](loopflow://manabot/task/6122bc)
- **2026-12-04 UTC** — Colab refused the G4 allocation (HTTP 503); Etude confirmed no machine was acquired. Used the two-slot L4 queue (`colab-l4-4x-s2`) with a 30-hour requested window and the original $6 cap per learner. Initial placement at 19:02 UTC: `exact-quota@40901` and `complete-games@40902` on `colab-l4-4x-s2-04298059f100` (95 s apart); `exact-quota@40902` and `complete-games@40901` queued.
- **2026-12-04 UTC** — At the first u100 checkpoint, Etude 0.5.3 rejected the duplicate tournament `name` argument in `_eval_job` before scoring. Removed the redundant argument; both SDK versions declared the same 32 TLA and 32 FDN deals for `exact-quota@40901`. [Launcher compatibility Task](loopflow://manabot/task/6122bc)
- **2026-12-04 UTC** — Etude queued `tla_batch_closure/evals-35552c5bc0b9` on owned `mini-r2` from scoring revision `e0c68a6a2e`. `exact-quota@40902` started on two-slot L4 `colab-l4-4x-s2-b9eb8d249180`, sharing with `tla_fdn_champion/w384l8@65501`.
- **2026-12-04 UTC** — Released each u800 policy's two 160-deal `native-v4` evaluations when that policy is saved; an offline comparison confirmed identical tournament declarations once both arms were available, including the matched-time matchup.
- **2026-12-04 UTC** — Colab returned HTTP 500 during creation of session `3ae718653764` for `complete-games@40901`. Etude retained the unconfirmed allocation without a worker or observed CU rate. Cancellation and cleanup requested on Dec 5; Etude still held the claim at 00:05 UTC. [Etude rental safeguards](loopflow://etude/task/1921b4)
- **2026-12-05 UTC** — Released equal-time scoring once one arm finishes and the other has delivered every scheduled save through its first checkpoint at or past that clock; the nearest checkpoint and 15% tolerance give the same pair as at run end. Equal-update scoring still requires both u800 policies.
- **2026-12-05 UTC** — Etude queued u800 `native-v4` scoring on `mini-r2`: `evals-9ee65aacf224` (`4514c85dfd12`, seed 40901) and `evals-c71703a2937e` (`ee265926b8b5`, seed 40902), 160 TLA and 160 FDN deals each.
- **2026-12-05 05:50 UTC** — Colab's assignment lookup on the Etude controller found no runtime for `3ae718653764` and confirmed `complete-games@40902` live on `04298059f100`. Etude still held the 40901 attempt with a December 6 05:49 UTC deadline. [Etude rental safeguards](loopflow://etude/task/1921b4)
- **2026-12-05 11:40 UTC** — `complete-games@40902` reached u800. Etude queued `evals-d13e35cc0f99` (`bc650b2e748b`) on `mini-r2` for seed 40902's equal-update matchup and control u800 `native-v4` sets (160 deals per set and matchup). The control's L4 slot was released; `04298059f100` stayed rented for `tla_ema_warmup/w384l8@40902`.
- **2026-12-05 14:10 UTC** — Re-requested cancellation of `complete-games@40901` and termination of `colab-l4-4x-s2-3ae718653764` to resume on `04298059f100`'s free slot. Etude 0.5.3 refused both while the attempt remains allocated and releases unconfirmed rentals only at their deadline (December 6 05:49 UTC). Committed spend was ~$9.26 of $25. [Etude rental safeguards](loopflow://etude/task/1921b4)
- **2026-12-05 14:15 UTC** — Verified Etude status before compiling this interim report: `evals-d13e35cc0f99` remains queued behind `fra_vow_curriculum/evals-912460c206de` and `jace_vs_manabot_search/evals-7a3e01cc60e2` on `mini-r2`, and `complete-games@40901` remains in `renting`.

### Admission checks, execution receipts, and reproduced failures

- **Evaluation execution receipts:** Every scored row across all 14 published tournament CSVs (5,888 scheduled legs: 5,887 valid, 1 missing, 0 draws) records `backend="torch"`, `device="mps"`, `precision="float32"`, `engine_source_sha256="31f37eed98f8fd11e554263eb65066c0587dfda2e583a63ece0f502315258848"`, and `content_digest="e2b36915aad727487b751db31ff013d0083ea02e9d0be465edb4e2271e2931f8"`. All 1,280 `complete-games@40902` u200 vs `native-v4` game rows passed replay verification.
- **Evaluation capacity failure (1 missing leg):** `evals-9ee65aacf224`, `exact-quota@40901` u800 vs `native-v4`, FDN deal 102 leg 2 stopped at action index 199 with 110 permanents against saved capacity 96 (legs 0, 1, 3 scored 1, 0, 1). Positional and semantic diagnostic replays reproduced the recorded frame and error; the game journal, rows, and 200 translated Commands live under `experiments/data/mtg691/evaluations/failures/evals-9ee65aacf224/fdn-102/`. [Permanent capacity](loopflow://manabot/task/MTG-548)
- **Training capacity failures (all locally reproduced via both positional prefixes and translated semantic Commands):**
  - `exact-quota@40901`: 7/86,572 settled games (2 permanent-limit > 96, 5 stack-limit > 32); 2,122 prior learner rows contributed, 183 tail rows discarded.
  - `exact-quota@40902`: 3/84,961 settled games (2 permanent-limit, 1 stack-limit); 826 prior learner rows contributed, 142 tail rows discarded.
  - `complete-games@40902`: 16/216,148 settled games (15 permanent-limit, 1 stack-limit); 4,080 learner rows discarded, 0 prior rows optimized. [Permanent capacity](loopflow://manabot/task/MTG-548) · [Stack capacity](loopflow://manabot/task/MTG-584)

### Published evidence artifacts

All raw data, checkpoints, replay reproductions, and per-game evaluation CSVs are published to the artifact store and recorded in [Data manifest](../data.manifest.json) under `experiments/data/mtg691/`:

- `experiments/data/mtg691/exact-quota-40901/` — `updates.csv`, `attempt-counts.json`, `exact-quota@40901-0000.jsonl`, `diagnostics.jsonl`, and u100/u800 raw policies.
- `experiments/data/mtg691/exact-quota-40902/` — `updates.csv`, `attempt-counts.json`, `exact-quota@40902-0000.jsonl`, `diagnostics-0000.jsonl`, and u100/u800 raw policies.
- `experiments/data/mtg691/complete-games-40902/` — `updates.csv`, `attempt-counts.json`, `complete-games@40902-0000.jsonl`, `diagnostics-0000.jsonl`, and u100/u200/u800 raw policies.
- `experiments/data/mtg691/evaluations/` — 14 per-game tournament score CSVs with execution receipts, `evals-4cacefcbb257-control-u200-native-rows.json.gz`, and `failures/evals-9ee65aacf224/fdn-102/`.
