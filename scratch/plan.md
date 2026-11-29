# MTG-513 · Stacked evaluation defaults

The throughput CLI selects the available accelerator, vector-64, and the
recommended precision for the checkpoint. Fixed-weight MLX evaluation compiles
padded float32 attention. Managed tournaments declare precision once in the
experiment because it enters the tournament identity and checkpoint registration.

## Passes

1. Compiled MLX attention and cache invalidation in `73854661e`. Capture replays saved 0.2% and −1.1% in bf16 and changed greedy choices, so bf16 uses eager attention. Float32 preserved greedy choices in all batches and stays compiled as planned. Whole-forward bucketing is MTG-516.
2. Automatic device, vector runner, precision and up-front validation in `455518515`. Twenty-four focused tests passed. The seeded and trained default CLI smokes both selected MLX / bf16 / vector-64 and each replayed four games. Managed trophy declarations retain their float32 defaults.
3. Measure the released stack and set the precision table from full games. Use
   trained `tla_trophies_colab_500k_v2/w160l8@40902` raw update-2000 and
   seeded `w384l8`, 32 held-out deals, vector-64. Run float32 and bf16 on both
   MLX and MPS with three interleaved repeats per Apple arm. Record the load
   averages and timing spread. Add the shared-GPU managed `play_many` panel
   in the resolved precision and the L4 CUDA float32 and bf16 panel under
   `--max-usd 5`. Use a CPU scalar float32 reference for each checkpoint.
   Every arm must replay. Compare float32 by action traces and digests, and
   bf16 by paired scores and count of matching traces. Update the MLX and MPS
   rows in `manabot/eval/agent_loader.py` and `docs/evaluation.md` as warranted.
   Report results in `experiments/reports/eval_throughput.md`.

## Measurement inputs and checks

- Local trained bytes at `/tmp/mtg497-local-policy/00002000-raw.safetensors`
  match the report's recorded SHA-256 (`26ff27b76cff…`). The seeded checkpoint
  from the default smoke is `/tmp/mtg513-probe/default-smoke/w384l8.safetensors`.
  Reuse the same checkpoint file across precision and device arms. If those
  files are absent, use the report's Etude fetch command with Doppler or
  generate one seeded checkpoint with the CLI and reuse it.
- First local arm:
  `uv run --no-sync python -m experiments.eval_throughput --output-dir /tmp/mtg513-trained-mlx-f32 --checkpoint /tmp/mtg497-local-policy/00002000-raw.safetensors --device mlx --precision float32`.
  See `.lf/qa/evaluation.md` for the trace comparison and managed fixture.
- Earlier capture logs are in `/tmp/mtg513-probe/replay_compiled.log`. The
  one-minute load range was 4.5–18.9 on 16 cores, versus 34–118 in kickoff
  probes. Compiled float32 timing comparisons changed direction between
  repeats. Retain the range alongside full-game claims.
- The prior L4 panel saw bf16 slow the trained w160l8 with 20-wide heads and
  speed the seeded w384l8 with 48-wide heads. The planned CUDA recommendation
  uses 8-aligned heads from width 160. Aligned w64 remains unmeasured and
  defaults to float32. Retest w64 only if it fits the L4 cap.
- MPS keeps float32 until measured. For new wide tournaments, use
  `PRECISION = recommended_eval_precision("cuda", MODEL)` in both
  `held_out_jobs` and `report`. Stored tournament source and registrations
  stay pinned.

## Deferred

- Bind the declared agents and deal precision together when cloning or
  building extra trophy jobs. Existing frozen experiments retain their
  definitions. MTG-513 tests the original float32 identity.
- Evaluate training stability before changing the unconfigured MLX training
  width rule.
