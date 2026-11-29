# Questions and assumptions (MTG-513)

- Fresh managed tournaments pass the same heuristic version to `held_out_jobs`
  and `report`. MTG-506's runner refuses historical unversioned seats. The
  versioned declaration names a fresh tournament and leaves the historical
  declaration available to its writer revision.
- CUDA bf16 floor `hidden_dim >= 160` (keeps aligned `w64` float32).
  Alternatives: 256 (training's `BF16_MIN_HIDDEN_DIM`) or measure `w64` on L4.
- `eval_throughput --device` defaults to `select_device()`; alternative was
  keeping it required so every command names its hardware.
- Compiling only the padded attention stack is the first cut; whole-forward
  bucket padding is a follow-up only if measurement asks for it.
- The scalar references reused completed deals and ran disjoint deal groups
  in separate scalar processes. This reduced elapsed verification time and
  supplies per-deal parity. The report gives throughput for the vector and
  shared-inference arms.
- The capture replay saved 0.2% at w160l8 and −1.1% at w384l8 in bfloat16.
  Applied the plan's threshold to both widths. The full-game panel used
  compiled float32 attention and eager bfloat16. The whole-forward comparison
  is filed as MTG-516.
- Concept review 2026-11-28: deleting compiled MLX attention (1a) over
  keeping it with `inputs=self.state` (1b); rejecting unversioned non-float32
  trophy declarations (2a); MLX bf16 kept unconditional (3a) over a w160 floor.
- An omitted float32 heuristic version selects the stored tournament. An
  explicitly empty string is a declaration error, including for float32.
- Put the alignment check in current recipe builders, where new architectures
  are chosen. Frozen Frontier and Colab both construct the same 20-wide heads
  through ordinary `ModelConfig` and `SelfPlay` calls. This boundary keeps that
  path available without a serialized opt-out or width exception.
- In the sync with MTG-514, all throughput runners use the same automatic
  precision rule. The managed probe passes the resolved value to both the
  loader and the deal. Local probe match keys remain shared across precisions.
- Headless ship review advanced with the alignment check in recipe builders.
  Direct experiment declarations can call the documented validator when they
  choose a new architecture. Moving the check into `SelfPlay` would reject
  frozen 20-wide recipes. MTG-516 already holds whole-forward compilation.
