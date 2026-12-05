# MTG-788 Resolved Choices, Assumptions & Deferred Threads

## Resolved in `kickoff` (via code/engine probes)

1. **Hidden opponent hand during restarts (`shuffle_libraries` vs `determinize`) — CLOSED BY ENGINE:**
   - Probed `managym/src/flow/search.rs:561` (`sampling_viewer`) and live `RecordedSnapshotVector`: `RestoreOptions.determinize` is rejected on `decklists="closed"` with `AgentError("decklist closed: player N cannot sample the opponent's hidden cards")`.
   - **Chosen:** `sibling_branch_mode="independent_shuffle"` using distinct per-sibling `RestoreOptions.shuffle_libraries(seed_i)` seeds drawn from `BatchPlan.rng`, paired with `draw_mode="uniform"` (uniform draw + FIFO eviction) over observable `BoardFilter` roots.
2. **Observable midgame & late filter bounds — PROBED & SET:**
   - Live probe confirmed `2 <= full_turn <= 7 and min(life) >= 6 and |life[0] - life[1]| <= 10` passes ~26% of `legal>=3` decisions and `slot_metadata` costs ~1.2% of bare stepping (sub-0.3% when gated behind cheap pre-checks and `max_captures_per_batch`).
   - **Chosen:** `late-restarts` = `BoardFilter(min_full_turn=6, min_life_at_most=10, combine="any")`; `midgame-restarts` = `BoardFilter(min_full_turn=2, max_full_turn=7, min_life_at_least=6, max_life_diff=10, combine="all")`.
3. **Public API boundary — CONFIRMED:**
   - `uv run python scripts/public_api.py check` passes. All new snapshot, learning, and value-lens types live off `PUBLIC_MODULES`; `manabot/training/rollout/collection.py` changes only internal `_capture_decisions` with zero `__all__` or signature edits.

## Reversible Headless Choices (easy 1-line config flips)

4. **Restart critic retention scope (`snapshot_critic_scope="all"` vs `"roots"`):**
   - Existing `tests/training/test_snapshot_rollouts.py:1152-1165` requires default `filter_scope="actor_critic"` to keep dropping zero-actor-weight roots, so retention is opt-in via `DampedPolicyLearning.snapshot_critic_scope: Literal["filtered", "roots", "all"] = "filtered"`.
   - **Headless choice for Wave 1:** `"all"` (every positive-weight row of a restarted trajectory reaches critic loss with `restart_value_lambda=1.0`, preventing top-25% `|A|` upset-selection bias on non-root restart rows while keeping fresh rows at `filter_scope="actor_critic"`, `value_lambda=0.8` and actor selection unchanged). Flipping `"all"` ↔ `"roots"` is a 1-line config change if we later want to isolate root-only critic retention.
5. **Keeping `late-restarts` in Wave 1 regardless of Step 0 parent lens:**
   - **Headless choice:** Run Step 0 Value Lens on `parent-u400` and record the baseline before launching Wave 1, keeping `late-restarts` in Wave 1 as the explicit contrast arm against `midgame-restarts` and `control-a/b` (recording our upfront prediction in `experiments/reports/state_reinjection.md`).
6. **512-game H2H split across TLA+FDN:**
   - **Headless choice:** 64 TLA + 64 FDN held-out deals × 4 crossed legs = 512 games per checkpoint per opponent (exact 50/50 match to the TLA+FDN training mixture; 256g per set + 512g pooled per checkpoint, 1,536g pooled across `u100`/`u150`/`u200`).

## Deferred to Wave 2+ (not built in Increment 1)

7. **Global `value_lambda=1.0` + `filter_scope="actor"` (`MTG-566`):** Deferred to Wave 2 stacking comparison once Wave 1 isolates state re-injection.
8. **Lever B (Jace-style Pairwise-CE forks) & Piece 4 (Backward Schedule):** Deferred until Wave 1 reads out; before building Lever B, time one real `branch_credit` batch, weight soft targets inside the damped objective, and handle whole-declaration `DeclareAttacker` lethal lines.
