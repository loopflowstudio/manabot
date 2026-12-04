Evaluating a large trained policy on a GPU spent most of its time on padded observation rows that carried no information. Every fixed-weight policy and the training collector each chose their own shapes, so a layout fix had to be repeated in each one. This PR puts all of them on one inference path and one table of the fastest measured layout per device, and makes the compact CUDA layout the default. On an L4, the 384-wide champion plays about 2.5× more replay-verified games per hour end to end (median pair 14,007 → 34,838; play alone 14,713 → 39,772), and the paired score change was 0.00 points (95% interval ±0.78).

<!-- loopflow:task-pr-context:start -->
> [!NOTE]
> **Task:** [Share one policy inference system across evaluation, search and training · MTG-693](https://linear.app/loopflow/issue/MTG-693/share-one-policy-inference-system-across-evaluation-search-and)
> **PR lifecycle:** The pull request is published for review; no Task settlement is requested.
<!-- loopflow:task-pr-context:end -->

## What changes

- **One inference path.** `manabot/policy/inference.py` owns `PolicyEvaluator` for fixed weights (scalar and vector evaluation, pooled search, Academy) and `InferenceLayout`. Live self-play collection uses each backend's `CollectionScope`. Both run the backend's one `forward_inference`, so transfer, masking, timing and readback live in one place per backend. The per-caller loaders in `manabot/eval/agents.py`, `manabot/eval/vector.py` and `manabot/sim/policy_provider.py` are gone.
- **One layout table.** `InferenceLayout.fastest(device, attention_on, rows=...)` is the only place a layout is chosen. CUDA buckets shapes and attends live tokens at every size. Elsewhere, batched forwards (collection, learning, search, vector evaluation) use bucketed extents and one-row play prepares unbucketed. CPU and MLX trim unused attention columns; MPS buckets attention columns and live fact rows.
- **Layouts travel with rows, not models.** `prepare`, `prepare_admitted`, `check_observation` and the inference scopes take a layout; omitted, they use the device's one-row entry. Collection records its layout on each `RolloutBatch`, and the learner, bootstrap and combat probe prepare those rows under the same layout. `ActorCritic`, `load_checkpoint` and `SelfPlay` no longer carry `bucketed_shapes` or `live_tokens`. Old keywords and saved settings still load; the keywords warn and are ignored until 0.4.0.
- **PADDED is only a reference.** `InferenceLayout.PADDED` is used by `manabot.backends.parity`, which compares the layout under test against the padded CPU float32 Torch model, and by `experiments/eval_throughput.py --layout padded` for comparisons with padded-era records.
- **Records.** Paired Etude results record the resolved layout, precision, device and backend for each checkpoint seat in `Result.execution`; training attempts record their collection layout.
- **Diagnostics.** `--profile-inference` writes per-worker forward phases and counters to `performance.json`. CUDA diagnostics synchronize every forward, so use unprofiled runs for games/hour numbers.

## Measured

The full CUDA report is `experiments/reports/eval_throughput.md`.

- **L4, w384l8 champion (bf16):** 2.48–2.55× faster in each of three pairs.
- **L4, w64l2 checkpoint (fp32):** 1.02× faster at the median, which is no meaningful change. It matched the padded reference on all 46,320 Commands.
- **Champion outcomes:** it diverged from padded in 26 of 512 games, at a first decision where the two layouts chose different offers. Four winners changed. The paired score change was 0.00 points (95% interval ±0.78).
- **Training collection, CPU:** a 24-iteration trajectory matched the pre-change build byte for byte (24 saves, 768 commands) after the layout moved from models to rows.
- **MLX, M4 Max, captured self-play rows:** every MLX layout (the table's one-row and batched entries, and live tokens with and without buckets) passed float32 parity against the padded reference at w64 and w160. The current batched entry runs 2.2–4.1× faster than padded (prepare plus forward). Live-token attention was within ±6% of it with no consistent direction, so the MLX entry keeps trimmed columns. See `experiments/reports/eval_throughput.md#mlx-layouts-on-m4-max-mtg-693`.

## Risks and limits

- Champion outputs are not identical to the padded layout. Legal logits differed by up to 0.125, above the 0.001 gate used for the width-64 check. Critic values stayed under the 0.01 gate. The same maxima appeared when the rows were regrouped through the padded profile, so the gap comes from the layout numerics, not from batching. The gap is unresolved.
- CPU and MPS layouts are the table's existing choices; this PR does not time them. MLX timings are local and small (≤64 rows per forward, one attention layer).
- **Parity gates loss arithmetic, not the bf16 end-to-end loss.** The MLX bf16 bucketed loss miss (0.031 against 0.01 at w160) was bf16 critic rounding measured against a loss whose policy and critic terms nearly cancel. Over 48 minibatches the padded layout misses the old gate by more (0.154 at w160, 0.050 at w64). The policy term agrees to 1e-4 everywhere. `manabot.backends.parity` now measures loss differences against the reference's term magnitudes. It gates *loss arithmetic* (the backend's loss against the float32 objective on the backend's own forward outputs, ≤1.8e-5 measured) at 0.1% in every dtype. Bf16 reports the end-to-end loss without gating it. A test shows a 1% loss bug fails the new gate. The bf16 full-gradient cosine has the same weakness on minibatches with near-zero gradients (0.21–0.55 on one w160 minibatch, layout-independent) and is unchanged. See `experiments/reports/eval_throughput.md#mlx-bfloat16-learner-loss-mtg-693`.
- CUDA training-update timings with the shared collection forward are not measured here.
- Experiments that compare against older padded-era records should pass `--layout padded` for a reference run.
