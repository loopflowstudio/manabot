# Small-Model Scene ExIt vs. Pure RL on TLA

> **Status: In progress — Stages 1 & 2 complete, launching Stage 3 (6-hour matched trial) on `colab-g4-s8`.** Small-model Scene ExIt hit **105.9–114.8 retained labels/active-s** (~8× faster than `v11-w384l8` ExIt) with `99.75%` card-vector cache hit rate, `2.41 GiB` peak VRAM, `5.59 GiB` peak RSS, `0` fallbacks, and `0` timed Dynamo recompiles.

Can online Expert Iteration (ExIt) beat pure damped-policy self-play at **equal wall time and equal dollar cost** on a compact Scene model where search rollouts are fast? This design compares `pure-rl`, `exit-hybrid`, and `exit-pure` over 6 active hours on two independent seeds of a **5.78M-parameter `w160l8-p4` RMSNorm+SwiGLU Scene Transformer** (`ema=0.99` with warmup), after measuring exact small-model Scene ExIt throughput and L40S-vs-Blackwell packing economics in a short probe. The entire four-stage study fits comfortably under **$25** (**~$12.35** expected settled spend under 6-arm L40S packing, or **~$19.45** under 3-arm L40S packing if vCPU contention requires 4 vCPUs/arm).

## 1. Questions & Pre-Committed Method

We answer three questions in sequence:

1. **Throughput & resource profile:** What are retained labels/wall-s, reproducible overrides/wall-s (at `target_beta=0.10`), updates/hr, phase breakdown (`prepare`, `step`, `determinization`, `cuda_model`, `learning`), `SceneInference.card_vectors` cache hit rate, peak RSS, peak reserved VRAM, and GPU utilization for small-model Scene ExIt?
2. **Hardware economics:** Which packed setup maximizes learning/second and learning/$ across RunPod L40S (`rp-l40s-s6`, 12 vCPUs, 48 GB RAM, $1.09/hr) vs. RunPod RTX PRO 6000 Blackwell (`rp-pro6000-s8`, 16 vCPUs, 64 GB RAM, $2.69/hr)?
3. **Playing strength (primary finding):** Starting from two independent warm `u400` anchors (`81001`, `81002`), over 6 active hours of matched same-host training, how do `exit-hybrid` and `exit-pure` compare against `pure-rl` on held-out closed-deck TLA trophy deals (hourly `0h–6h` trajectories vs. `native-v4`, `2h/4h` 64-deal direct H2H, and a `6h` 128-deal/seed endpoint = **1,024 replay-verified games per pairing pooled across 2 seeds**)?

**Control, clocks, and decision framing:**
- **Control:** `u400-pure-rl` running the standing `tla-v3` Scene `DampedPolicyLearning` loop (`ema=0.99`, `ema_warmup=True`) at the parent's natural `u400` standing rate (`lr=1.0e-4`, `tau=0.01259`) with 5-step LR warmup, sharing the exact same GPU and active-time clock (`max_training_seconds = 21,600 s`).
- **Matching clocks:** Primary clock is **active training seconds** (collection + search + learning) on the same rented host, which also equalizes **wall time** and **dollars** across all three arms. Report realized wall time and updates alongside active seconds; flag if wall/active diverges by >5% across arms.
- **No rigid pre-set verdict bar:** We will make a best-guess recommendation from the full evidence (pooled 2-seed endpoint score + 95% whole-deal bootstrap CI, per-seed sign agreement, hourly curve slope, behavior diagnostics, and throughput/cost profile).
- **Strongest confounds:**
  1. **Teacher deck privilege vs. closed-deck student:** The ExIt teacher determinizes using the opponent's true submitted decklist while both student and rollout policy observe only closed-deck acting views (same setup as `search_exit`).
  2. **Update-cadence EMA lag:** Over 6h, `pure-rl` takes ~900–1,400 updates while `exit-pure` takes ~120–240 generations. Evaluating `ema` checkpoints would damp `exit-pure` toward `u400` far more than `pure-rl`; therefore we keep `ema=0.99` active during training and score **`checkpoint_weights="raw"`** uniformly across all three arms.
  3. **Host-CPU / Python `prepare_rows` sharing:** Packed ExIt processes contend on host vCPUs rather than GPU compute. Stage 2 measures exact solo phase breakdown and Stage 3 colocates all 3 arms per seed on the same physical machine so contention is symmetric across arms.
- **Cost cap:** **$25.00** hard Etude ceiling across all four stages.

## 2. Model Size Pick: `w160l8-p4` (RMSNorm + SwiGLU)

| Candidate | Width / Heads (hw) | Board / Prog Depth | FFN (Board / Prog) | Params | `cuda_bf16_model_supported` | Compiled CUDA Programs | Verdict |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `w128l6-p4` SwiGLU | 128 / 4 (32) | 6 / 4 | 320 / 192 | 3.28M | **False** (`< 160`) | **Disabled** | **Reject** — falls below `BF16_MIN_HIDDEN_DIM = 160` (`manabot/infra/config.py:347`), silently dropping CUDA and MLX to `float32` and disabling Inductor program compilation (`-29%` to `-60%` active ms/row). |
| `w160l6-p4` SwiGLU | 160 / 5 (32) | 6 / 4 | 448 / 192 | 4.88M | True | Enabled | Runner-up — only 15.6% fewer params than `w160l8-p4`, negligible wall-time savings in CPU-bound ExIt, with shallower board depth for end-of-turn critic values. |
| **`w160l8-p4` SwiGLU** | **160 / 5 (32)** | **8 / 4** | **448 / 192** | **5.78M** | **True** | **Enabled** | **Pick** — 4.87× smaller than `v11-w384l8` (28.12M) and 2.37× smaller than `w256l8-p4` (13.67M), sits right on the BF16 floor with 8-aligned 32-wide FlashAttention heads + RoPE, proven stable on Blackwell BF16 (`1.24–1.61 GiB` VRAM in `tla_scene_encoder_2x2`), and retains 8 board + 4 program layers for a strong rollout critic. |
| `w256l8-p4` SwiGLU | 256 / 4 (64) | 8 / 4 | 704 / 320 | 13.67M | True | Enabled | Scale-up target if `w160l8-p4` ExIt wins; 2.37× heavier per forward. |

**Why small-model Scene ExIt is uniquely fast:** Within a single ExIt generation, weights are frozen across all live games and all `16 worlds × retained offers × ~8 plies` of search rollouts. `SceneInference.card_vectors` caches encoded card-rules vectors by `CardDefId` across the generation. TLA Limited has ~280 unique cards, so after 1–2 waves the 4-layer card-rules encoder hits ~100% cache and rollout forwards run only the tiny 5.78M board `SceneBlock`s under compiled CUDA BF16.

## 3. Starting-Checkpoint Plan

An R2 inventory of `tla_scene_stabilized`, `tla_scene_scale`, and historical Scene runs confirmed that **no `w160l8-p4` RMSNorm+SwiGLU checkpoint exists on R2** (all completed `u500` Scene runs in `tla_scene_stabilized` are `w256`/`w384` LayerNorm/ReLU raw-only).

1. **Stage 1 trains two independent `u400` warm anchors (`81001`, `81002`)** packed together on one `rp-l40s-s6` ($1.09/hr, 6 vCPUs/seed) using the standing `tla-v3` 4,000-step `IterationSchedule`, `ema=0.99` with warmup, and `checkpoint_learner=True` (saving `raw`, `ema`, and `learner` milestones at `u200` and `u400`).
   - Using **two independent anchors** (seed `81001` forks from `anchor-u400@81001`, seed `81002` from `anchor-u400@81002`) costs the exact same ~$2.75 as one solo L40S run while eliminating single-anchor bias.
   - Forking from `00000400-raw.safetensors` with fresh Adam + 5-step LR warmup at the parent's natural `u400` rate (`lr=1.0e-4`, `tau=0.01259`) avoids handing `pure-rl` pre-conditioned RL Adam moments and avoids the 2× LR handicap `5e-5` would impose at `u400`.
2. **Free mature anchor (`~u1200–u1600`) for optional Phase 2:** Stage 3's `u400-pure-rl` arm keeps `checkpoint_learner=True` and trains for 6 active hours (~140–200 updates/hr), automatically producing a mature `~u1200–u1600` Scene checkpoint at **$0 extra cost**. If `u400` shows a promising ExIt signal (or is close and warrants a plateau test), we can immediately fork an optional late-stage cohort from that checkpoint without paying upfront.

## 4. Software Prerequisites (Land Before Launching)

Two reusable software prerequisites must land on `main` before running Stages 2–3:

1. **Sibling Task `15c5b2` (Scene search parity):** Support `ScenePolicy` / `SceneSpace` / `SceneRows` / `SceneInference` across `manabot/sim/search/`, `managym/search.py`, `manabot/training/loops/search_exit.py` (`admit_teacher`, native turn reader, `SceneInference` card-vector caching across rollout plies closed before Adam steps), and `manabot/training/updates/search_target.py` (Scene graph micro-batching under `execution_nodes=32_768`, `execution_edges=131_072` and `reference_distribution`).
2. **ExIt throughput & active-time milestone PR (ported from abandoned `04d456`):** Cherry-pick and adapt commits `420635c7a8` (persistent rollout `VectorEnv` cache, `_load_slots_unencoded`, `_active_observation_rows`, `rollout_mana_payment="auto"`, configurable `forward_rows`) and `7d74594a92` (Rust parallel `_sample_closed_deck_worlds`, single forward readback, `checkpoint_every_seconds` active-time milestone publishing). Those two commits delivered a **2.24×** throughput win on v11 (`6.29 → 14.1` labels/wall-s at `128` streams / `1024` forward rows, 5.12 GiB RSS) and were never merged because `04d456` was abandoned during the Waterbend investigation (now fixed on `main` by #962 and #975).
3. **Optional follow-up (non-blocking):** Extend `manabot/eval/value_lens.py` from `V11Policy` to `ScenePolicy` so we can run split-half GapMSE Value Lens on the saved `6h` endpoints if `exit-pure` and `exit-hybrid` diverge in critic quality.

## 5. Locked Teacher & Hardware Packing Strategy

- **Teacher (locked from `#913` / `04d456`):** `flat_mirror`, `worlds=16` shared CRN worlds per retained offer, `turn_horizon=1` (end of turn), `depth=48` cap, `alpha=0.02`, `beta=0.05`, `prior_floor=0.01`, `gate="no_mana_payment"`, `rollout_mana_payment="auto"`, `search_probability=0.50`, student `target_beta=0.10`, `batch_roots=2048` (at 128 streams the cohort floor is ~3,000–4,000 labels, giving clean single-cohort generations without multi-wave tail stalls).
- **Why L40S is our primary bet for Question 2:** Even 28.1M `v11-w384l8` ExIt ran at only **~15% GPU utilization** on Blackwell (`04d456` probe) because Rust stepping, determinization, and host `prepare` dominate wall time. On a 5.78M Scene model, ExIt is overwhelmingly **vCPU-bound**:
  - `rp-l40s-s6` ($1.09/hr): **11.0 vCPUs/$** (12 vCPUs, 43.2 GiB usable RAM, 44.4 GiB VRAM).
  - `rp-pro6000-s8` ($2.69/hr): **5.95 vCPUs/$** (16 vCPUs, 57.6 GiB usable RAM, 80–95 GiB VRAM).
  - `colab-g4-s8`: excluded from primary controlled timing because CU rates are unobserved (`max_usd` unenforced) and frequent preemptions disrupt equal-wall-time curves.
- **Stage 2 decides Stage 3 placement empirically:** We run the identical 6-cell probe (`pure-rl` + `exit-pure` at `64/128/192/256` streams with `auto` mana + `128` `manual` control) once on `rp-l40s-s6` and once on `rp-pro6000-s8` (~$1.50 settled total), then pick:
  - **Plan A (`l40s-6arm`, default):** All 6 Stage-3 runs packed on 1 `rp-l40s-s6` (`Resources(vram_gb=6, ram_gb=7, vcpus=2)`, `6 × $1.30 = $7.80` pooled dollar-only cap, `max_hours=None`) if Stage 2 confirms `RSS <= 6.0 GiB` and 2 vCPUs/arm keeps strong throughput.
  - **Plan B (`l40s-3arm`, fallback if CPU-starved or `RSS > 6.0 GiB`):** 2× `rp-l40s-s6` (1 pod per seed, all 3 arms colocated on the same pod with `4 vCPUs` and `14 GiB RAM` each; `6 × $2.50 = $15.00` cap).
  - **Plan C (`blackwell`, fallback if Blackwell beats L40S on learning/$):** All 6 runs packed on 1 `rp-pro6000-s8` (`Resources(vram_gb=8, ram_gb=9, vcpus=2)`, 5–6h active).

## 6. Cost Quote (Strictly <= $25.00)

| Stage | Workload | Placement | Active Time | Expected Settled | Etude Cap |
| --- | --- | --- | ---: | ---: | ---: |
| **0. Prerequisites** | `15c5b2` + `04d456` ExIt throughput PR + local CPU smoke | Local CPU | — | $0.00 | $0.00 |
| **1. Warm anchors** | 2× `anchor-u400` (`81001`, `81002`), `u0 → u400`, `checkpoint_learner=True` | 1× `rp-l40s-s6` (2 packed) | ~2.2 h | **~$2.75** | $3.60 |
| **2a. L40S probe** | 6-cell throughput & memory sweep (`pure-rl` + 5 ExIt cells) | 1× `rp-l40s-s6` (isolated) | ~0.35 h | **~$0.55** | $2.45* |
| **2b. Blackwell probe** | Same 6-cell sweep for L40S vs. PRO 6000 learning/s and learning/$ | 1× `rp-pro6000-s8` (isolated) | ~0.25 h | **~$0.95** | $5.60* |
| **3. 6h matched trial** | 2 seeds × 3 arms (`pure-rl`, `exit-hybrid`, `exit-pure`), hourly saves | Plan A: 1× `rp-l40s-s6` (6 packed)<br>Plan B: 2× `rp-l40s-s6` (3/pod) | 6.0 h | **Plan A: ~$7.10**<br>**Plan B: ~$14.20** | Plan A: $7.80<br>Plan B: $15.00 |
| **4. Held-out scoring** | `0h..6h` vs. `native-v4` + `2h/4h/6h` H2H (64 deals; 128 at 6h; ~17.4k games) | 1× `rp-l40s-s6` (~40 min) or M4 Max MLX ($0) | ~0.7 h | **~$1.00** (or $0) | $2.20 |
| **Total** | **Full 2-seed study** | | | **Plan A: ~$12.35**<br>**Plan B: ~$19.45** | **<= $25.00** |

*\*Stage 2 probe caps reflect Etude's 2-hour minimum rental admission window; each probe finishes in 15–25 minutes and settles to ~$0.55–$0.95 before Stage 3 is quoted, keeping cumulative committed spend strictly below $25.00 at every step.*

## 7. Run Commands (After Approval & Prerequisites)

```sh
# Offline checks (runnable today)
uv run etude check experiments/small_exit.py
uv run etude check experiments/small_exit.py --stage probe --fixture
uv run etude check experiments/small_exit.py --stage train --fixture

# After 15c5b2 + throughput PR land on main and budget is approved:
doppler run -p manabot -c prd -- uv run etude limit set small_exit --max-usd 25
doppler run -p manabot -c prd -- doppler run -p loopflow -c prd -- \
  uv run etude launch experiments/small_exit.py --stage anchor --rent rp-l40s-s6 --quote
```

## Operational log

- **2026-12-11:** Design approved with one operational hardware change (keeping the same scientific question, model, teacher, and equal-active-time matching): run all training stages on Colab only (`colab-g4-s8` preferred, `colab-l4-4x-s2` fallback; no RunPod). Added `max_hours` (`5.0` anchor / `2.0` probe / `8.0` train) and `max_attempts=6` for clean Colab `exit 75` resumes, and switched Stage 2–3 placements to `g4-6arm` / `g4-3arm` / `l4-3arm`.
- **2026-12-11:** Launched Stage 1 warm `u400` anchors at commit `e45f91b3e3ec` on `colab-g4-s8`: `small_exit/anchor-u400@81001` (`9d5533537cf94e2db3134376ea96a3f8`) and `small_exit/anchor-u400@81002` (`41e4939de2a649eeb42718f42df3e5ab`).
- **2026-12-11:** Stage 1 completed cleanly on `colab-g4-s8` (`~25.66 CU / ~$2.56` total): `anchor-u400@81001` (`400` updates, `19.51M` transitions, `2.09h` active, `~11.14 CU / ~$1.11`, raw SHA-256 `3a34aa53...1400b`) and `anchor-u400@81002` (`400` updates, `20.12M` transitions, `1.61h` active, `~14.52 CU / ~$1.45`, raw SHA-256 `69463716...3899`). Updated `max_hours=11.9` across Colab G4 stages so short runs never truncate scarce G4 leases.
- **2026-12-12:** Stage 2 6-cell throughput probe (`small_exit/throughput-probe-colab-g4@81001`, run `31a0f05cffc043de9e8d7ad41f0e6a16`, commit `9a7b4221a833`) finished cleanly on `colab-g4-s8-4cea2837dde6` (NVIDIA RTX PRO 6000 Blackwell, 48 host vCPUs, shared by 5 runs) in `~0.76 CU (~$0.08)`. Both `0h` anchor evaluations (`small_exit/evals-9ce515dd9648`, 128/128 deals, 0 dropped) also completed (`~2.04 CU / ~$0.20`). Set `TRAIN_RESOURCES_G4_6ARM = Resources(vram_gb=6, ram_gb=9, vcpus=2)` based on measured `2.41 GiB` peak VRAM and `5.59 GiB` peak RSS so all 6 Stage 3 runs pack symmetrically onto one `colab-g4-s8`.
- **2026-12-12:** Launched Stage 3 matched 6-hour trial (`g4-6arm`, commit `e62df7436456`, `max_training_seconds=21600`, `checkpoint_every_seconds=3600`, `max_hours=11.9`, `max_attempts=6`) on `colab-g4-s8`: `s81001-u400-pure-rl@81001` (`186c68a6fe6b4641b73f26aa2f0c5627`), `s81001-u400-exit-pure@81001` (`b65a3cbdc1fe45f8aec76b4278881bc6`), `s81001-u400-exit-hybrid@81001` (`27d1d36bc0f5422ba3a3ab1ca5294b1b`), `s81002-u400-pure-rl@81002` (`2b5efe7e26014386be008a47c408a3ef`), `s81002-u400-exit-pure@81002` (`3f8cb46c4ea140c0bbab03d585ccf797`), `s81002-u400-exit-hybrid@81002` (`7d22027c32e94602b8b12e3099ec6168`).
- **2026-12-12:** `s81002-u400-pure-rl@81002` hit a truncated trailing JSONL line in `game_errors.open_ledger` after a host ENOSPC around `u462–u463`; fixed in commit `e3279c520d0b` (ignore unterminated trailing ENOSPC partial lines on resume) and resumed the same run ID cleanly in place past `u494`. Raised `COLAB_MAX_ATTEMPTS = 12` so runs crossing ~1h Colab `exit 75` checkpoints can complete the full `6.0h` (`21,600 s`) active-time target cleanly.

## Results

### Stage 2: Throughput & Resource Profile (`colab-g4-s8`, RTX PRO 6000 Blackwell, BF16)

Measured from `anchor-u400@81001` on `colab-g4-s8-4cea2837dde6` (`48` host vCPUs, shared by 5 runs, `workers=4, threads=2`, `~$0.08` total):

| Cell | Streams / FwdRows | Rollout Mana | Active s | Rate | Retained Roots | Labels / active-s | Repro Overrides / s | Override Rate | Split-Half Agr | Card-Vec Cache Hit | Peak RSS | Peak VRAM | New Dynamo Graphs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure-rl-s256` | 256 / 512 | manual | 61.73 (4 upd) | 229.5 upd/hr | — | 2,815 tr/s | — | — | — | — | 5.50 GiB | 2.12 GiB | 0 |
| `exit-s64-f512-auto` | 64 / 512 | auto | 32.74 | 105.3 gen/hr | 1,796 | 54.9 | 6.11 | 12.03% | 98.2% | 99.75% (281) | 5.50 GiB | 2.35 GiB | 1 |
| **`exit-s128-f1024-auto`** | **128 / 1024** | **auto** | **32.02** | **105.8 gen/hr** | **3,390** | **105.9** | **12.84** | **13.45%** | **97.5%** | **99.75% (297)** | **5.59 GiB** | **2.41 GiB** | **0** |
| `exit-s192-f1024-auto` | 192 / 1024 | auto | 45.18 | 75.2 gen/hr | 5,042 | 111.6 | 14.23 | 14.10% | 97.8% | 99.78% (308) | 5.73 GiB | 2.44 GiB | 0 |
| `exit-s256-f2048-auto` | 256 / 2048 | auto | 57.24 | 59.5 gen/hr | 6,569 | 114.8 | 13.42 | 13.20% | 97.6% | 99.79% (312) | 4.94 GiB | 2.47 GiB | 0 |
| `exit-s128-f1024-manual` | 128 / 1024 | manual | 32.33 | 104.7 gen/hr | 3,454 | 106.8 | 12.87 | 13.43% | 97.8% | 99.76% (298) | 4.58 GiB | 2.47 GiB | 0 |

Key Stage 2 takeaways:
- **7.5×–8.1× throughput jump over `v11-w384l8` ExIt (`105.9–114.8` vs. `14.1` labels/s).** In `exit-s128-f1024-auto` (`32.02 s` active), collection is `28.17 s` (`88.0%`: rollouts `18.43 s` with `load/encode = 0.0 s`, determinization `4.45 s`, live forward `2.28 s`, live step `0.63 s`, gate `0.22 s`) and learning is `3.85 s` (`12.0%`).
- **Card-vector caching works as predicted:** `99.75%` cache hit rate (`297` misses = the unique TLA cards encoded once per generation).
- **Zero operational failures:** `0` search fallbacks, `0` nonfinite steps, `0` Waterbend errors, `0` timed Dynamo recompiles after the initial ExIt cell.
- **Stage 3 pick:** Keep locked `search_streams=128`, `forward_rows=1024`, `rollout_mana_payment="auto"`, `batch_roots=2048` (hits 95% of peak label throughput while updating policy weights ~106 times/hr vs. 60–75 times/hr at 192–256 streams) and pack all 6 Stage 3 runs symmetrically under `g4-6arm` (`6 GiB VRAM, 9 GiB RAM, 2 vCPUs` per arm) on `colab-g4-s8`.

*Stage 3 matched 6-hour trial launching on `colab-g4-s8`.*
