# MTG-788 Resolved Choices, Assumptions & Deferred Threads

## Resolved in `kickoff` (via code/engine probes)

1. **Hidden opponent hand during restarts (`shuffle_libraries` vs `determinize`) — CLOSED BY ENGINE:**
   - Probed `managym/src/flow/search.rs:561` (`sampling_viewer`) and live `RecordedSnapshotVector`: `RestoreOptions.determinize` is rejected on `decklists="closed"` with `AgentError("decklist closed: player N cannot sample the opponent's hidden cards")`.
   - **Chosen:** `SnapshotConfig.shuffle_libraries=True` (each restart gets `RestoreOptions.shuffle_libraries(seed)` with a seed from `BatchPlan.rng`), paired with `signal="uniform"` over observable `BoardFilter` roots.
2. **Observable midgame & late filter bounds — PROBED & SET:**
   - Live probe confirmed `2 <= full_turn <= 7 and min(life) >= 6 and |life[0] - life[1]| <= 10` passes ~26% of `legal>=3` decisions and `slot_metadata` costs ~1.2% of bare stepping (sub-0.3% when gated behind cheap pre-checks and `max_captures_per_batch`).
   - **Chosen:** `late-restarts` = `BoardFilter(min_full_turn=6, max_life_diff=10)`; `midgame-restarts` = `BoardFilter(min_full_turn=2, max_full_turn=7, min_lowest_life=6, max_life_diff=10)`. Every set bound must hold (see concept review, item 12).
3. **Public API boundary — CONFIRMED:**
   - `uv run python scripts/public_api.py check` passes. All new snapshot, learning, and value-lens types live off `PUBLIC_MODULES`; `manabot/training/rollout/collection.py` changes only internal `_capture_decisions` with zero `__all__` or signature edits.

## Reversible Headless Choices (easy 1-line config flips)

4. **Snapshot critic scope (`snapshot_critic_scope="all"` on restart arms):**
   - `tests/training/test_snapshot_rollouts.py:1152-1165` requires the default to keep dropping zero-actor-weight roots, so retention is opt-in: `DampedPolicyLearning.snapshot_critic_scope: Literal["filtered", "all"] = "filtered"`, with `snapshot_value_lambda=1.0` beside it. A roots-only scope is not built; it filters terminal-target rows by `|A|`.
5. **`late-restarts` stays in Wave 1 as a hypothesis arm (direction, 2026-12-05):**
   - "do not let low pooled late-game Brier auto-kill late-restarts. The hypothesis of late-restarts is whether pushing late-game V from 'pretty good' to excellent (especially on contested late boards, not blowouts) is the key that unlocks sharper midgame V via bootstrapping on the 80% fresh games."
   - Piece 1 reports contested late-game GapRMSE/r (`full_turn >= 6`, `15% <= p_pilot <= 85%`) alongside contested midgame (T2–7) and progress deciles. Both restart arms run.
6. **512-game H2H split across TLA+FDN:**
   - **Headless choice:** 64 TLA + 64 FDN held-out deals × 4 crossed legs = 512 games per checkpoint per opponent (exact 50/50 match to the TLA+FDN training mixture; 256g per set + 512g pooled per checkpoint, 1,536g pooled across `u100`/`u150`/`u200`).

## Concept review choices (headless, reversible)

10. **One restart per root (`group_size=1`) replaces the design's K=4 for Wave 1.** With independent shuffles, a sibling group gives the critic the same summed gradient as single restarts, and gives the actor a root leave-one-out advantage that is mostly draw luck and always clears the filter. K=1 visits four times as many roots per game played. To restore K=4: `group_size=4`, `root_actor_weight=0`; no code. This overturns "Wave 1 holds K=4 fixed" from the round 4 design.
11. **Uniform sampling is `signal="uniform"`, with the bank evicting the root least recently inserted or drawn** (the existing staleness ordering) rather than strict insertion FIFO. Both are blind to a root's content.
12. **`late-restarts` filter drops the `or min(life) <= 10` clause and gains `max_life_diff=10`**, so it selects late non-blowout boards and `BoardFilter` needs no any/all mode. Early low-life boards no longer qualify. To restore them, `BoardFilter` needs a disjunction again.
13. **Fork seeds (`78811`, `78812`) differ from the parent seed (`78801`).** Assumed, not probed: a fork whose clocks restart with the parent's seed would redraw the parent's early deals.
14. **PR #675 (`experiments/value_calibration.py`, open) owns the Dec 1 rollout decomposition this plan ports into `manabot/eval/value_lens.py`.** Assumed here: MTG-788 builds the library version; when #675 lands, its experiment should call the library instead of keeping a second copy. That conversion is not in this Task.

## Implementation pass 1

- Snapshot settings serialize both new fields explicitly. The bank identity omits only the two inert defaults (`board_filter=None`, `shuffle_libraries=False`) so legacy banks resume without a second reader or rewriting receipts. Active settings affect the digest.
- Keep the same late-arm bounds and provisional dose. A bounded uniform-action probe (seed 78801, 8 training-pool mirrors per set, 360 choices maximum per game) found 1,009/1,504 legal≥3 decisions passed the late filter (FDN 355/630, TLA 654/874). Midgame passed 363/1,504. One TLA game reached the bound. Random play does not measure the trained parent or cross-set deals, so confirm actual capture counts on Wave 1; 32 expected captures at p=.05 needs ~640 *filter-passing* decisions per update, irrespective of the denominator.

## Deferred to Wave 2+ (not built in Increment 1)

7. **Global `value_lambda=1.0` + `filter_scope="actor"` (`MTG-566`):** Deferred to Wave 2 stacking comparison once Wave 1 isolates state re-injection.
8. **Lever B (Jace-style Pairwise-CE forks) & Piece 4 (Backward Schedule):** Deferred until Wave 1 reads out; before building Lever B, time one real `branch_credit` batch, weight soft targets inside the damped objective, and handle whole-declaration `DeclareAttacker` lethal lines.

## Implementation pass 2

- Brier uses collected same-seat progress from the first retained decision to the terminal decision. A singleton lands in decile 0, and unvisited bins are absent. Exact-quota terminal suffixes are scored on the observed segment, not as a full-game timeline. Use canonical signed outcome labels; other scalar terminal rewards are not reconstructed into outcomes. Wave 1 uses complete games and canonical rewards.

## Sync to `main`

- Keep the MTG-788 plan, notes, and both concept-review pages in this checkout as ignored scratch files. The merge follows `main`'s removal of scratch from version control without losing the task's working context.

## Implementation pass 3

- Use the existing `PolicyEvaluator[V11Policy]` host interface. `BackendPolicy.evaluate/prepare` is Torch's learner-facing convenience surface, not MLX's. The CLI binds the existing backend projection/forward and the lens imports neither backend.
- Count progress in external decisions with trivial decisions still skipped. Save action indices as the game plays, then use the native engine to replay the selected prefix once. A missing target decile in a very short game uses the nearest actual decision. The fixture compares every captured root's state digest with its live vector decision.
- Use 16-card Gray Ogre mirrors for the CPU smoke, and sample distinct held-out decks within each set with a shuffled, balanced set budget for mixed TLA+FDN. A root pack's native replay owns its boundary. Its match data initializes the shared vector runner before branch loads.
- Only a declared signed-outcome critic is admitted. Draws are half wins, and irreducible variance uses their second moment rather than assuming Bernoulli outcomes. Cache censored rollouts as JSON null. Exclude roots missing a scoring half, and leave the original pilot untouched on self-rollouts. Reuse the stored independent scoring seed streams across checkpoint comparisons.

## Implementation pass 4

- Use Etude's stored `OutMember.input("start")` for the finished u400 learner. Only raw policy weights are registered as Etude checkpoints, so `checkpoint_inputs_for` cannot resolve the actual warm-Adam file.
- The locked Etude has no `etude train --smoke`. Its launcher-backed smoke can publish refs. A temporary import-only recipe exercises the canonical local training path on its CPU smoke config without publishing, without a parent, and without unlocking or spending on production jobs.
- Etude `Series` plots logged keys only. Display the contributing deciles in early (0–2), mid (3–6), and late (7–9) panels and take available-bin means in the written readout, with no new training metrics. Pre-register 55% against each control and relative improvements of 10% in the corresponding contested lens slice and 5% in mid-progress fresh Brier for late restarts.
- A standalone `etude train` leaves the learner file on disk but does not produce the courier's `out.json`. Production gating deliberately uses the courier's delivered membership rather than local file discovery. The CPU smoke verifies export and lens consumption, and declaration tests supply stored learner membership.

## Implementation pass 5

- Preserve the prior 10% GapRMSE effect size as a 19% GapMSE decrease in the matching late and midgame slices. Use a smaller 10% GapMSE decrease for the new pre-late transfer prediction. It is a prospective choice, not a conversion of fresh Brier or an estimate from a scored run.
- Combine the two printed marginal errors in quadrature for the requested screen. Shared roots and scoring seeds mean this is not a paired confidence interval or a measure of seed-to-seed variation.

## Compress

Reuse the credit-assignment fork recipe's balanced training roster for the re-injection study. The shared probe loader keeps the held-out order TLA then FDN. Each CLI still owns its choice of deals and seeds.

## QA pass (2026-12-05)

- Chosen: `capture` refuses to replace an existing `root-pack.json` (no `--force`). Delete the file or pick another `--out-dir`.
- Open, not changed (pre-registered report): on a 32-root lens of `tla_fdn_champion/w384l8@65501`, scaling slice SEs to 128 roots puts two combined errors at or above the whole control GapMSE for contested late (about 0.034 vs 0.013) and contested midgame (about 0.020 vs 0.018). The three critic predictions would stay unresolved even if an arm removed all of the gap. Rough (5 and 9 roots; a different parent from the planned one). Options before Step 0: more roots, or a dated paired per-root secondary analysis.

## Sync onto main

- Assumption: main's concise evaluation QA guide owns the shared workflow. Preserve the branch's state re-injection checks there as short pointers to the bounded smoke and report layout, without restoring the superseded historical recipes or recommending a larger background run.

## Review and publish

- Publish the implementation and preregistration independently of the production campaign. Leave the frozen endpoints, arm choices and caps intact. The lock uses Etude 0.5.1 and `etude pools` reports that the existing launcher database requires at least 0.5.3, so use the compatible launcher when quoting the parent. Do not migrate the shared database or rent compute in this step.
- Enforce the existing no-overwrite pack contract at publication of the on-disk file, in addition to the CLI's early existing-pack check.
- The installed Etude 0.5.3 launcher read the shared database. A no-rent quote for `parent-u400` against an empty run inventory selected `colab-g4-s4` but returned an unknown cost until assignment, with the $1.50 job budget. `rp-pro6000-s4` could not quote because the remote launcher lacks `RUNPOD_API_KEY` even with local Doppler injection. No rental was started and neither quote confirms the parent fits $1.50.
- Review checks on the final Python diff: changed-file Ruff and whitespace checks passed, `scripts/check_loopflow_workflows.py` passed, `etude check` found one parent job, and 22 changed-behavior tests passed. Production runs remain pending. The existing native wheel was built before the main sync; the native runtime-only API leakage test must use the rebuilt wheel.

## Landing CI repair

- Keep the 8,000-byte QA budget. Shorten report replication and launch quoting instructions in place so the guide keeps its runnable checks without another document to maintain.
- Use short fixed decks for both live head-to-head checkpoint tests. CI timed out waiting for the resume test's first Limited batch, and the bound-checkpoint mirror test took 278 seconds in the same job. Neither assertion needs full-length games. Keep real Etude workers, score delivery, resume, and mirror admission in scope.

## Landing sync onto main

- Assumption: the two QA guide edits target the same 8,000-byte limit. Keep the shorter clean-checkout procedure and frozen held-out exclusion, and retain main's zsh, empty-report, and launch option details.
- On the next landing attempt, syncing to `a830d450e3` superseded CI for `e8bafb85bb`. Its aggregate failed because the selected jobs were cancelled, with no test assertion or timeout on that head. Keep the short-deck repair for the last completed evaluation failure and arm the synced head after the focused check.
