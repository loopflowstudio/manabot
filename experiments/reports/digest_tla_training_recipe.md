# TLA Trophy Training Recipe & Curriculum Digest

Between late November and early December 2026, we moved Manabot from a ten-deck Elemental sandbox onto **7,859 real human-drafted Avatar: The Last Airbender (TLA) Limited trophy pools** (with 873 held-out pools for evaluation). Fourteen experiments shaped the evolution from the first `w64` pilot through `tla-v1`, `tla-v2`, and the standing `tla-v3` recipe, and began probing multi-set training across FDN, VOW, FRA, and TLA.

## How the recipe evolved (what won)

| Step | What changed | Why it won |
| --- | --- | --- |
| **Packed rollouts** (`tla_trophies`) | 256 streams / 512 rows (up from 64/64) | **2.33× decisions/$** on L4 by saturating GPU inference during self-play. |
| **2× policy damping (`tau_scale=0.1`)** (`tla_trophies_floor`) | Doubled `tau` | Lifted w64 u400 vs heuristic from **64% → 73%** by preventing premature combat lock-in without hurting peak strength (unlike `tau ×4` or a forward-KL floor). |
| **Model scale `w64 → w160l8` (`tla-v1`)** (`tla_trophies_colab`) | 160-wide, 8-layer trunk | Beat `w64` **61.2%** at u2000 and **58.1%** at matched wall time (~42.5h), establishing the first standing control and the u2000 kickstart teacher. |
| **Aligned BF16 + fused Adam + 256-row minibatches (`tla-v2`)** (`tla_aligned_bf16`) | 8-aligned `5×32` heads, BF16 Flash Attention, fused Adam (`6.35 → 0.59 s`), wide minibatches (`65.4 → 18.3 s`) | Beat `tla-v1` **54.69% ± 3.23** in **1.38 hours less time** (`8.85h` vs `10.23h`) while cutting late combat saturation (`9.3%` attack, `4.6%` block). Unaligned `8×20` heads crashed in BF16 backward. |
| **Stabilized `w384l8` + QK-RMSNorm + logit z-loss (`tla-v3`)** | `6×64` heads (`24.62M` params), `attention_qk_norm`, `logit_z_loss=1e-4`, 1 epoch, 4,000-update schedule | Cut squared log-partition **38.3 → 5.8** (`PR #691`), ran fastest per update among wide L4 models (`PR #693`), and kept 1-epoch updates fast and clean (`44.5%` for 2 epochs vs 1 epoch on kickstarted `w384l8`). |
| **Teacher kickstarting (opt-in)** (`tla_trophies_kickstart`) | Fading forward-KL loss to a frozen teacher | Exploratory **+5.9 pp** (w64) and **+10.9 pp** (w160l8) at u400 for ~11% extra compute during the fade. |

## What failed (and saved us from complexity)

- **Keeping more advantage rows (`tla_learning_utilization`):** Keeping all rows scored **41.7% ± 3.4** at equal time; keeping the top 50% scored **49.9% ± 2.7**. Focusing updates on the top 25% of advantage rows (`advantage_quantile=0.75`) beat both.
- **Snapshot replay & state forking (`tla_frontier_snapshots`, `state_reinjection` — see [Snapshot Replay & State Forking Digest](digest_snapshot_replay_and_forking.md)):** Both heavy `w64` PLR + Vine-RLOO (`44.9–46.7%` vs `tau ×2`) and targeted 20% `w384` uniform restarts (`42.9–47.0%` vs fresh controls, `+120–162%` contested Value Lens GapMSE, `12–17%` slower) lost cleanly to fresh self-play. Keep the `$0` Value Lens instrument, park snapshot restarts.
- **Extra epochs or higher LR at `w384l8` (`tla_fdn_epoch_bracket`, `PR #692`):** Two epochs helped smaller `w160l8` BF16 (`53.1%`), but on `w384l8` two epochs tied or lost at equal time (`44.5%` kickstarted, `49.6–50.4%` fresh) and four epochs collapsed (`32–43%`). Raising LR `3×–4×` hurt at every horizon and OOM'd at `4×`.
- **Credit assignment (`tla_turn_lambda`, `credit_assignment_forks`):** Turn-level lambda and advantage-scale forks exposed where value calibration still limits credit assignment.

## Multi-set curricula need time to consolidate

The [first expansion pilot](fra_vow_curriculum.md) learned all four sets without catastrophic forgetting. The [matched E1 study](four_set_curriculum.md) found that joint training led at u400 and uniform expansion pulled ahead over the next 200 updates. At u600, uniform expansion gained **4.19 pp [2.92, 5.50]** against native-v4, with gains across all four formats and both seeds. Direct head-to-head intervals included an even match. Reweighting the newest set to 75% gave a smaller gain against native-v4 within the scale of the observed seed gaps.

## Beyond the numbers: behavioral failure modes we learned to watch

Across this entire recipe arc, **combat saturation** (policies collapsing to 100% all-out attack or passive blocking on tactical probes) was the canary in the coal mine. Whenever regularization was too weak (`tau ×1`), epochs were too high, or logits drifted without QK-RMSNorm + z-loss, combat probes locked up long before training loss looked bad. Watching probe saturation and `behavior_log_ratio` caught regressions days earlier than full held-out tournaments alone.

## Recommendations going forward

1. **Use `tla-v3` (`w384l8`, 8-aligned BF16, QK-RMSNorm, z-loss, 1 epoch, `advantage_quantile=0.75`)** as the standing v11 training recipe.
2. **Avoid re-testing 4 epochs, `3×–4×` LR, `keep-all` advantages, or unaligned BF16 heads.**
3. **Compare set expansion with joint training through consolidation.** Use the E1 result to interpret the [set × guild study](curriculum_2x2.md) before adopting a standing multi-set schedule.
