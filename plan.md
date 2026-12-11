# Plan: Small-Model Scene ExIt vs Pure-RL (`small_exit`)

Status: **APPROVED (Colab-only)** — run all stages on Colab (`colab-g4-s8` preferred, `colab-l4-4x-s2` fallback; do NOT rent RunPod). Launch Stage 1 `u400` pure-RL anchors immediately while PR #1013 (`15c5b2`) finishes CI/merge.

## Stage 0 — Prerequisites (before launching)
1. Wait for sibling task `15c5b2` (Scene search parity) to merge to `main`, then `lf sync main`.
2. Land the ExIt throughput & active-time milestone prerequisite PR (porting `04d456` commits `420635c7a8` persistent rollout `VectorEnv` + `_rollout_mana_payment="auto"` + `forward_rows` and `7d74594a92` Rust `_sample_closed_deck_worlds` + `checkpoint_every_seconds`, adapted for `SceneRows` / `SceneInference` with card-vector caching across rollout plies and Scene graph micro-batching in `update_search_target_iteration`).
3. Verify local CPU smoke (`Gray Ogre` 3-arm Scene ExIt fixture) and `etude check` across all stages (`anchor`, `probe`, `train`).

## Stage 1 — Warm `u400` Anchors (`~$2.75`, cap `$3.60`)
1. `doppler run -p manabot -c prd -- uv run etude limit set small_exit --max-usd 25`
2. Quote & launch 2 independent seeds (`81001`, `81002`) of `w160l8-p4` RMSNorm+SwiGLU (`ema=0.99` with warmup, `checkpoint_learner=True`) packed on 1 `rp-l40s-s6` to `u400`.
3. Pin both delivered `00000400-raw.safetensors` digests and byte sizes into `ANCHORS` in `experiments/small_exit.py`.

## Stage 2 — Throughput & Hardware Probe (`~$1.50` settled)
1. Wire the 6-cell probe runner (`pure-rl` + 5 ExIt cells: `64/128/192/256` streams `auto` + `128` `manual`) once `15c5b2` + throughput PR land.
2. Quote & run once on `rp-l40s-s6` (~20 min, ~$0.55) and once on `rp-pro6000-s8` (~15 min, ~$0.95).
3. Verify zero nonfinite/rejected steps, zero Waterbend crashes, zero timed Dynamo recompiles, high `SceneInference.card_vectors` cache hit rate, and RAM/VRAM headroom.
4. Pick winning `(search_streams, forward_rows)` and Stage 3 placement (`l40s-6arm` Plan A ~$7.10 vs `l40s-3arm` Plan B ~$14.20 vs `blackwell` Plan C).

## Stage 3 — Matched 6-Hour Trial (`~$7.10` Plan A / `~$14.20` Plan B)
1. Quote & launch 2 seeds (`81001`, `81002`) × 3 arms (`pure-rl`, `exit-hybrid`, `exit-pure`) forked from their respective `u400` raw anchors (`lr=1.0e-4`, `tau=0.01259`, 5-step LR warmup, `ema=0.99` with warmup, hourly `checkpoint_every_seconds=3600`, `max_training_seconds=21600`, `checkpoint_learner=True` on `pure-rl` to harvest a free mature `~u1200–u1600` anchor).
2. Confirm all 6 runs finish cleanly with hourly checkpoints (`1h..6h`) delivered in `r2://manabot/jobs` (read with dual Doppler `manabot/prd` + `loopflow/prd`).

## Stage 4 — Held-Out Closed-Deck TLA Scoring & Report (`~$1.00` or `$0` local M4 Max)
1. Score `0h..6h` vs `native-v4` (64 deals/hr; 128 deals at 6h) and `2h/4h/6h` direct H2H (64 deals at 2h/4h; 128 deals/seed = 1,024 games pooled at 6h).
2. Update `experiments/reports/small_exit.md`, `report()` metadata (`verdict`, `summary`, hero `lead` figure), and `experiments/ledger.tsv` with final results, hardware recommendation, and optional mature-anchor follow-up decision.
