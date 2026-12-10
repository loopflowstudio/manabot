# MTG-691 Scene batch closure validation

Pivoted onto Scene `w256l12-p6` (`rmsnorm_swiglu`, 19.25M params, `ema=0.99`, `ema_warmup=True`) on synced `origin/main` (including #980 EMA, #1000 Scene micro-batch VRAM cap, and compiled `ProgramBlock`), preserving the Dec 4–5 v11/L4 interim findings in `experiments/reports/tla_batch_closure.md` as background context.

## Prerequisite software added on this branch

1. **Scene cut bootstraps for `batch_closure="exact-quota"`:**
   - `managym/src/scene/mod.rs` (`project_for_player`), `managym/src/agent/env.rs` (`scene_for_player`), `managym/src/agent/vector_env.rs` (`scene_rows_for_players`), `managym/src/python/vector_env_bindings.rs` (`_scene_rows_for_players`).
   - `manabot/scene/rows.py` (`SceneSpace.read_vector_for_players`, `SceneRows.check_action_support(allow_empty=...)`, `RecordedScenes.rows`/`arrays()`), `manabot/scene/input.py`, `manabot/backends/torch/scene_policy.py` (`prepare(..., allow_empty_actions=...)`, `evaluate`), `manabot/training/rollout/admission.py` (`bootstrap_inputs`), `manabot/training/rollout/collection.py` (`_freeze_cut_bootstraps` for `SceneCollection`).
2. **Scene combat saturation probe:**
   - `manabot/training/combat_probe.py`: supports `SceneSpace` two-offer declare/decline log-odds gap and `|gap| > 9.2` saturation (`combat/attack/saturated`, `combat/block/saturated`) without v11 permanent-table edits.

## Next step (`experiment-run`)

1. Launch all 6 packed runs (`scene-complete-games`, `scene-exact-quota`, `scene-exact-quota-matched` × seeds `40901`, `40902`, `max_training_seconds=18_000` / 5.0 h active, `$4.00`/run = `$24.00` <= `$25.00` cap) under `--experiment tla_batch_closure_scene` on **one shared RTX PRO 6000 / Colab G4** (`--rent colab-g4-s8` preferred; fallback `--rent rp-pro6000-s8`; never Colab L4) from the committed HEAD revision.
2. Monitor all 6 runs through 5.0 active hours (watching `bootstrapped_tail_fraction`, `combat/attack/saturated`, `combat/block/saturated`, `coordinates/vram_peak_bytes`, `coordinates/rss_bytes`, and `numerical/*` guards). Distinct `scene-*` job names and `--experiment tla_batch_closure_scene` keep the new $25 ceiling and run store completely separate from the Dec 4 v11 runs in `tla_batch_closure`.
3. Run all held-out TLA trophy evaluations locally at `$0` on M4 Max MLX (`ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx` with `--extra artifacts --extra evaluation --extra mlx`, NEVER on `mini-r2`): 32-deal learning curves vs `native-v4`, 160-deal endpoint top-ups vs `native-v4`, and 160-deal direct H2H at both matched active time and equal learner decisions.
4. If `exact-quota` wins cleanly at matched wall time across both seeds without regressions, promote `batch_closure="exact-quota"` into the standing default in the same PR during `experiment-report`.
