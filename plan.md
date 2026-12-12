# MTG-691 Scene batch closure validation

Pivoted onto Scene `w256l12-p6` (`rmsnorm_swiglu`, 19.25M params, `ema=0.99`, `ema_warmup=True`) on synced `origin/main` (including #980 EMA, #1000 Scene micro-batch VRAM cap, and compiled `ProgramBlock`), preserving the Dec 4–5 v11/L4 interim findings in `experiments/reports/tla_batch_closure.md` as background context.

## Prerequisite software added on this branch

1. **Scene cut bootstraps for `batch_closure="exact-quota"`:**
   - `managym/src/scene/mod.rs` (`project_for_player`), `managym/src/agent/env.rs` (`scene_for_player`), `managym/src/agent/vector_env.rs` (`scene_rows_for_players`), `managym/src/python/vector_env_bindings.rs` (`_scene_rows_for_players`).
   - `manabot/scene/rows.py` (`SceneSpace.read_vector_for_players`, `SceneRows.check_action_support(allow_empty=...)`, `RecordedScenes.rows`/`arrays()`), `manabot/scene/input.py`, `manabot/backends/torch/scene_policy.py` (`prepare(..., allow_empty_actions=...)`, `evaluate`), `manabot/training/rollout/admission.py` (`bootstrap_inputs`), `manabot/training/rollout/collection.py` (`_freeze_cut_bootstraps` for `SceneCollection`).
2. **Scene combat saturation probe:**
   - `manabot/training/combat_probe.py`: supports `SceneSpace` two-offer declare/decline log-odds gap and `|gap| > 9.2` saturation (`combat/attack/saturated`, `combat/block/saturated`) without v11 permanent-table edits.

## State (2026-12-12, after experiment-report)

- All 6 Scene runs and 4,992 evaluation deals done; report rewritten reader-first (`experiments/reports/tla_batch_closure.md`, verdict `promoted`).
- Synced main (`adce3888aa`); promoted `batch_closure="exact-quota"` into Scene `tla-v4` and kept the Scene combat probe on (`50ed6365c3`). Ledger rows `exact-quota` (promoted) and `exact-quota-160` (inconclusive).
- Next: publish the PR and review. Branch is still unpublished.
