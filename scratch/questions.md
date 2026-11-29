# Questions and assumptions (MTG-513)

- Managed trophy precision stays explicit (`float32` default); new wide
  experiments pass `recommended_eval_precision("cuda", MODEL)` statically.
  Passed over: optional `model=` on `held_out_jobs`/`report`. For review.
- CUDA bf16 floor `hidden_dim >= 160` (keeps aligned `w64` float32).
  Alternatives: 256 (training's `BF16_MIN_HIDDEN_DIM`) or measure `w64` on L4.
- `eval_throughput --device` defaults to `select_device()`; alternative was
  keeping it required so every command names its hardware.
- Compiling only the padded attention stack is the first cut; whole-forward
  bucket padding is a follow-up only if measurement asks for it.
- Pass 3 needs a quiet M4 Max. Kickoff probes ran at load average 34–118.
- L4 measurement assumed to fit under `--max-usd 5`, as in MTG-497/506.
- The capture replay saved 0.2% at w160l8 and −1.1% at w384l8 in bfloat16.
  Applied the plan's threshold to both widths. Float32 uses compiled attention
  and bfloat16 stays eager. The whole-forward comparison is filed as MTG-516.
