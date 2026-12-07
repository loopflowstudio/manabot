# Scene throughput and playing strength on the L4

**Eager w64l2 Scene used 0.837× v11's active time per collected row on the
same L4.** Batching numeric readings later made observation preparation
cheaper again. Scene held its own in the available equal-time duels, but
that evidence is thin and both families still trailed the heuristic.
The remaining systems problem is BF16 critic parity, not a shortage of
possible kernel changes.

We separated two questions. First, how much does it cost to process a row
without changing the representation or learning rule? Second, how strong
are checkpoints trained with the same active-time budget? The first needs
same-host profiling. The second also reflects how many decisions the
policies create in their own games.

## Timing

The same-host timing compared three eager scorers on the 16-stream TLA
workload, in two blocks with reversed order. Each arm contributed eight
warm updates and 128 complete games. This is an eager-to-eager comparison,
not a benchmark against the later compiled v11 default.

| Scorer | Active ms/row | Collection prep ms/row | Collection inference and action selection ms/row | Learner forward and loss ms/row | Learner backward and clipping ms/row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pre-R14 Scene | 4.431 | 0.502 | 1.450 | 1.049 | 1.034 |
| Post-R14 Scene | 3.202 | 0.389 | 0.767 | 0.878 | 0.871 |
| v11 | 3.824 | 0.194 | 1.164 | 0.975 | 1.037 |

Post-R14 Scene cut active time per row by 28% from the earlier Scene scorer,
mostly in collection inference and action selection. Peak CUDA allocation
was 0.089 GiB for matched Scene and 0.360 GiB for v11. The separate
128-row probe was fastest of the tested wider execution limits for both
w64l2 families, at 1.721 ms/row for Scene and 1.760 for v11. Those wider
probes also used a different logical minibatch from the matched recipe.
The matched timing cost approximately USD 0.20.

<a name="december-4-l4-optimization"></a>

## Cheaper preparation without a new model

Batching numeric readings once per live node kind per chunk cut collection
preparation by 23–27% across all six L4 cells. Active time improved in both
block orders in five cells. At w160l8 and 64 rows it was 0.934× eager in
one block and 1.006× in the other. The preparation trial cost an estimated
USD 0.55. Chunk-wide readings now serve collection, learning and checkpoint
evaluation, and the tested old checkpoint round-tripped with identical
CPU logits and values.

| Model | Execution rows | Active ms/row, eager → chunk-wide | Collection prep ms/row, eager → chunk-wide |
| --- | ---: | ---: | ---: |
| w64l2 | 16 | 6.501 → 6.323 | 0.699 → 0.540 |
| w64l2 | 64 | 3.127 → 2.729 | 0.715 → 0.523 |
| w64l2 | 128 | 2.894 → 2.650 | 0.709 → 0.543 |
| w160l8 | 16 | 11.756 → 11.405 | 0.697 → 0.520 |
| w160l8 | 64 | 5.607 → 5.442 | 0.706 → 0.527 |
| w160l8 | 128 | 5.154 → 5.121 | 0.681 → 0.516 |

The original RunPod L4 w64l2 preparation gate passed before and after fused
Adam (maximum critic error 0.001953125). A later Colab L4 check on the
adopted path found pre-Adam value errors of 0.0078125 at w64l2 and 0.0048828125
at w160l8, above the 0.002 tolerance. The discrepancy was not isolated.
On one fixture, substituting the learner's printing vectors removed the
score gap. Disabling cuDNN TF32 nearly eliminated packed-GRU state error,
but w160l8 still had a 0.00390625 value gap even with fixed printing vectors.
Another fixed-input probe traced internal drift to atomic program pooling.
Deterministic accumulation removed that drift, but the ordinary gate still
missed at both widths. A printing-only fix is insufficient.

| Other candidate | Why it did not reach timing |
| --- | --- |
| Compile Scene blocks | On Blackwell, eight w160l8 gradient elements failed the compiled-versus-eager tolerance. The separate eager w160l8 critic gate also reached 0.015625 after Adam. |
| Chunk packed GRU backward | Blackwell BF16 missed the 0.002 bound for w64l2 gradients (0.00400308) and w160l8 values (0.00292969). |
| Broadcast log-count bias in attention | CPU float32 policy gradients differed by up to 5.7220459e-6 against a 1e-6 limit. |
| Assemble FlashAttention keys directly | Blackwell w160l8 post-Adam collection-to-learner value error reached 0.015625 against 0.002. |

## Playing strength at matched time

Two matched seed pairs trained on 134 TLA trophy decks. Scoring used 64
deck-disjoint, closed-decklist TLA deals per matchup, crossed over seats and
deck assignments. The equal-time check picked the latest Scene checkpoint
within 5% of the v11 budget without exceeding it. Intervals resample whole
deals for each fixed seed pair.

| Seed | Comparison | Scene vs v11 | Scene score (95% CI) |
| --- | --- | --- | ---: |
| 60903 | Equal time | u250 vs u200 | 55.5% [50.4, 60.2] |
| 60904 | Equal time | u235 vs u200 | 52.0% [46.5, 57.4] |
| 60904 | Equal time | u480 vs u400 | 51.6% [46.5, 56.2] |
| 60904 | Equal updates | u400 vs u400 | 49.2% [44.9, 53.1] |

For seed 60903, Scene reached only 93.5% of v11's u400 active-time budget,
so there is no late equal-time score. At equal updates, one leg of deal
40939 timed out for that seed. A diagnostic retry exposed a board with 113
opponent permanents against v11's capacity of 96. Replay of an interrupted
leg is not a completed game, so that panel remains incomplete.

Scene's score against `native-v4` rose from 9.0% and 5.5% at u100 to
16.0% and 15.6% at u400. At u400 both families were in the 15.6–16.4%
range. That is progress, not evidence that stronger individual decisions
drove the head-to-head edge. The complete head-to-head panels recorded no
dropped offers or unreadable games. Etude estimated USD 2.36 after training,
including timing and smoke, and scoring ran locally.

## What to keep and when to revisit

Keep the measured preparation change and eager Scene kernels. Close the
wide BF16 collection-to-learner critic gap (MTG-744) before revisiting
compilation or alternative GRU and attention kernels. Revisit Rust packing
only if profiling isolates enough packing cost from vocabulary binding and
transfer. For playing strength, use more seeds and complete late-budget
pairs before treating the early equal-time edge as a general advantage.

The [declaration](../tla_scene_throughput.py) carries the timing configuration.
With the editorial Etude SDK installed, render the sealed strength tables
with the read-only scorer.

```sh
doppler run -p manabot -c prd -- \
  uv run --no-sync python -m experiments.tla_scene_throughput \
  --source r2://manabot/jobs/tla_scene_throughput
```
