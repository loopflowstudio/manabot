# MTG-679: open choices

## Needs a person before PR #708 (MTG-572) merges — irreversible once shipped

**Where does `RolloutBatch.own_turn_rounds` → `clock_readings` land?** (concept review Q1)
- (a) in #708 before it merges (recommended by the review);
- (b) in MTG-679, holding #708 to merge with it;
- (c) #708 merges as is; MTG-679 adds a deprecated `own_turn_rounds` property.
This branch builds the rename either way; if #708 merges first, Pass 1 does (c).

## Reversible choices taken headless (see `scratch/plan.md` Decisions)

1. Wave 3 is the named arm `fork-segment-070`; advantage scales are module constants, replaced by measured `filter-replay` ratios in the launching commit (review Q2 (a)). Passed over: launch arguments.
2. All five clocks train (review Q3 (a)). Passed over: training keeps three.
3. Fixed scalar `advantage_scale` on the surrogate rather than per-batch target-std normalization, preserving the "no per-batch advantage normalization" contract.
4. Parent-matched constant `(lr, tau)` on forks (`power=0.0`), avoiding a 10× tau spike from a fresh schedule.
5. Phase segments: own Beginning+Main 1 → Combat (each extra combat +1) → Main 2+Ending → opponent turn; 4 boundaries per normal round.
6. Branch probe pairs the pass slot against the policy's modal cast slot with paired library-shuffle seeds.
7. Selection trace is set whole (clock and lambda together) rather than inheriting per field from the policy trace.
8. The clock table lives in `manabot/policy/credit_clock.py`. It reads the native action enum for non-pass credit. The package-boundary test requires generic returns to import without the engine.
9. Filter replay stratifies by position bins pooled across rounds. The first decision represents a singleton round. It uses the training quantile and floor for every variant.
10. Branch discovery reserves one uniformly sampled position per timing bucket per game and fills balanced quotas. A failed continuation drops its whole cast/pass pair. The two branches share both the library-shuffle seed and the policy-sampling seed.
11. Filter replay uses complete games for checkpoints with policy event history because the collector cannot bootstrap both players' event history at exact quota. Other checkpoints use exact quota.
12. Brought in the merged deck-group sampler from `664509d7c` alone to preserve the stack on #708 and avoid unrelated engine changes. The Stage 1 evaluation uses Etude's `mini-r2` placement flag and declares MLX in worker extras.
13. Advantage scale is the mean-|A| ratio on the decision-0.50 kept rows, keyed by trace name (second review Q2 (a)). Passed over: whole-batch std ratio with trace keys (b). Reversible until Waves 2–3 launch.
14. Filter replay reports a null scale when the decision filter keeps no rows or the trace has zero magnitude on those rows. The four keyed estimates retain their provisional values until the launching commit.

15. Run read-back of the scale: log `actor_advantage_abs_mean` and chart it in ML (third review Q2 (a)). Passed over: re-running filter-replay on each fork checkpoint.

16. The fork shares the standing trophy recipe’s stabilized w384l8 model definition. Its serialized model settings matched the fork on every field before extraction. The fork still declares its own training settings.

17. Match the proposed fork's default batch for full filter replay: 256 streams × 64 transitions on the held-out TLA/FDN pools, using seed 67901 and MLX bf16 on `mini-r2`. The run uses the staged source and native extension from this checkout.

18. Set PR #722 back to draft while the paired-probe evidence is pending. The PR had no review requests or auto-merge when it was converted.

19. The 2026-12-03 warm-Adam direction requires a learner milestone from `tla_fdn_champion/w384l8@65501` at u400. The parent is past u400. Its retained R2 milestone contains the raw and EMA policies. Direct reads for `out/policies/00000400-learner.safetensors` and the u400 rolling save's `learner.safetensors` and `state.json` returned absent. The raw policy read succeeded. Preserve the pending learner input requirement and use the staged raw checkpoint for the offline probe.

    After the parent stopped at u1003 and delivered its outputs, Etude's inventory confirmed no u400 learner milestone. The R2 u400 save prefix still contained no entries.

20. Keep the 25-update checkpoint interval and evaluate each run's final checkpoint. The default evaluation grid is 50, 100 and 200.

PR #708 was still open on 2026-12-03 at the third review; the rename question above stands for ship-review.

## Found at QA (2026-12-03)

- `etude smoke experiments/credit_assignment_forks.py` fails with `input_undelivered`: Etude's local smoke machine cannot fetch the declared `pretrained` R2 input, and `SmokeForm` cannot drop inputs. Same for `tla_turn_lambda.py`. An Etude change (smoke fetching inputs, or per-smoke inputs) fixes it; local `etude train --job` works meanwhile.
- On a 64-row parent filter replay, every measured `advantage_scale` came out between 0.89 and 1.08 (CPU and MLX). The provisional constants are 0.35–0.55. 64 rows are too few to set the scales, so the full parent probe at launch should decide.
