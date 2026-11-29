# MTG-513 · Stacked evaluation defaults

The throughput CLI selects the available accelerator, vector-64, and the
recommended precision for the checkpoint. Fixed-weight MLX evaluation compiles
padded float32 attention. Managed tournaments declare precision once in the
experiment because it enters the tournament identity and checkpoint registration.

## Passes

1. Compiled MLX attention and cache invalidation in `73854661e`. Capture replays saved 0.2% and −1.1% in bf16 and changed greedy choices, so bf16 uses eager attention. Float32 preserved greedy choices in all batches and stays compiled as planned. Whole-forward bucketing is MTG-516.
2. Automatic device, vector runner, precision and up-front validation in `455518515`. Twenty-four focused tests passed. The seeded and trained default CLI smokes both selected MLX / bf16 / vector-64 and each replayed four games. Managed trophy declarations retain their float32 defaults.
3. The M4 Max, L4 and shared Etude full-game panel at `e8abd4db9f` verified 4,608 replays and confirmed the existing precision table. Results and paired traces are in `experiments/reports/eval_throughput.md`. Fresh managed jobs needed a versioned heuristic seat, delivered in `e37ba4f6b4` with seven focused tests and a four-game live smoke.

## Deferred

- Bind the declared agents and deal precision together when cloning or
  building extra trophy jobs. Existing frozen experiments retain their
  definitions. MTG-513 tests the original float32 identity.
- Evaluate training stability before changing the unconfigured MLX training
  width rule.
