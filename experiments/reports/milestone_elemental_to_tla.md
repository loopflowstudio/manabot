# From Elemental to Full-Set TLA: Teaching Manabot Real Draft Magic

If you're catching up on what Manabot has been up to since late October 2026, this is the high-level arc of how we went from a ten-deck Elemental benchmark to playing real human-drafted Magic: The Gathering Limited across thousands of closed-decklist pools.

## The starting line: ten Elemental decks (late October – mid November)

In late October we froze the ten-deck **Elemental** benchmark (`elemental`) and moved Manabot's experiments onto **Etude** (`etude_execution`) with durable stop-and-resume, paired whole-deal scoring, and repeatable evaluation ladders. That era settled two foundational choices:

- **One observation token per game thing (`v11`)** matched earlier layouts at lower complexity and became the standing flat representation.
- **Pure win/loss/draw self-play** beat fixed-opponent curricula (`exp-11`), while a sharper heuristic (`native-v4`, beating `v3` `82%` at `4.37 µs`/decision) gave us a fast, trustworthy yardstick.

## Scaling up to real Limited: 7,859 TLA trophy pools (late November – early December)

Moving from 10 constructed Elemental decks to **7,859 real human-drafted TLA trophy pools** (with 873 sequestered held-out pools) broke several small-scale assumptions and drove three rapid recipe generations (detailed in the [TLA Trophy Training Recipe Digest](/reports/digest_tla_training_recipe)):

1. **`tla-v1` (`w160l8`, float32):** Packed rollouts (`256` streams / `512` rows, `2.33×` decisions/$) + doubling policy damping (`tau ×2`, jumping w64 heuristic score `64% → 73%`) + scaling from `w64` to `w160l8` (`61.2%` at u2000, `58.1%` at equal wall time).
2. **`tla-v2` (8-aligned BF16 `5×32` + fused Adam + 256-row minibatches):** Beat `tla-v1` **54.69% ± 3.23** in **1.38 fewer hours** (`8.85h` vs `10.23h`) while halving late combat saturation (`9.3%` attack, `4.6%` block).
3. **`tla-v3` (stabilized `w384l8`, `6×64`, QK-RMSNorm + logit z-loss, 1 epoch):** Tamed logit blowup (`38.3 → 5.8` squared log-partition) and let a 24.6M-parameter trunk train cleanly at 1 epoch per update.

## Making iteration cheap enough to explore (Throughput & Infra)

Recipe progress only happened because we simultaneously drove training and eval throughput up by an order of magnitude (see [Training, Evaluation & GPU Packing Throughput Digest](/reports/digest_throughput_and_infra)):

- **Packed RunPod L40S (`49.5k games/$`) and RTX PRO 6000 Blackwell (`118.8k games/hr`)** replaced solo L4s.
- **Inductor `torch.compile` (`1.30–1.75×`)**, **Rust observation prep (`-49%` prep time)**, **aligned slabs**, and **deferred readbacks** stripped host bottlenecks out of collection.
- **Vectorized BF16 eval + Etude's worker pool** scaled replay-verified evaluation to **~28k games/hr** on L4 and **27k games/hr** on M4 Max.

## What didn't work (so we don't repeat it)

- **Heavy off-policy replay (PLR / Vine-RLOO):** Scored `44.9–46.7%` against plain `tau ×2` self-play.
- **Keeping weak advantage rows (`keep-all` / `keep-50`):** Focusing on the top 25% of advantages beat both at equal time.
- **Extra epochs or `3×–4×` LR at `w384l8`:** Lost at equal wall time and degraded combat play.
- **Unaligned `8×20` BF16 heads:** Crashed in CUDA Flash Attention backward (`validate_training_model` now enforces 8-aligned heads).

## Where this leads next

`tla-v3` pushed flat card-ID policies close to their architectural ceiling on a single set. The next milestone—[Scene Architecture & Imperfect-Information Search](/reports/milestone_scene_and_search)—tackles the two problems flat policies alone can't solve: **generalizing to unseen cards via compiled rules programs (Scene)** and **using test-time search + opponent beliefs at play time**.
