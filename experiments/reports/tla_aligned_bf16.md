# Aligned-head BF16, fused Adam, wide minibatches, and two-epoch screen on Colab L4

**Exploratory.** This run benchmarks aligned-head `bf16` live-token training,
fused CUDA Adam, `torch.compile`, wide packed `minibatch_rows`, and model width
on a two-slot Colab L4 (`<= $1`), then screens `epochs=1` vs `epochs=2` on the
fastest configuration across two paired seeds (`<= $9` cumulative, `$0` eval on
`mini-r2`) against retained `tla_learning_utilization/control@4090{1,2}` float32
checkpoints. Its numbers are directional and are not cited as findings.

## Assumptions

- Retained `tla_learning_utilization/control@40901` and `control@40902`
  checkpoints (commit `c7209b4711a0`) serve as the float32 incumbent control
  without a fresh float32 retrain, so equal-time comparisons carry cross-host
  L4 variance.
- `bf16-5x32` pins `attention_feedforward_dim=1280` so its parameter count
  matches the incumbent `8x20` (`w160l8`) model identically; `w192`/`w256`/`w384`
  keep their derived FFN widths and are compared as larger models.
- `torch.compile` is a time-boxed bench arm only (instance-bound post-guard
  wrapper) and is not adopted into the standing recipe in this run.
- Held-out evaluation uses `EVAL_PRECISION = "bf16"` and
  `HEURISTIC_VERSION = "native-v4"` on `mini-r2` for screen arms only; bench
  arms emit throughput, memory, `behavior_log_ratio_*`, and one-forward SDPA op
  dispatch receipts (`sdpa_receipt.json`).

## Runs

*Pending launch in `experiment-run`.*
