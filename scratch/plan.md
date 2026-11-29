# MTG-513 · Stacked evaluation defaults

The throughput CLI selects the available accelerator, vector-64, and the
recommended precision for the checkpoint. Managed tournaments declare precision
and heuristic version as literals in the experiment, because both enter the
tournament identity and checkpoint registration.

## Passes

1. Compiled MLX attention and cache invalidation in `73854661e`. Capture replays: float32 −1.5% (w160l8) / +3.1% (w384l8), sign swapped between repeats; bf16 +0.2% / −1.1% and changed greedy choices, so bf16 stayed eager. Whole-forward bucketing is MTG-516.
2. Automatic device, vector runner, precision and up-front validation in `455518515`. Twenty-four focused tests; seeded and trained default CLI smokes selected MLX / bf16 / vector-64 and replayed four games each.
3. M4 Max, L4 and shared Etude full-game panel at `e8abd4db9f`/`fee5415c93`: 4,608 replays verified; results in `experiments/reports/eval_throughput.md`. Versioned heuristic seat for fresh managed jobs in `e37ba4f6b4`.
4. **Next: concept-review fixes** (`scratch/concept-review.html`, 2026-11-28). One pass:
   - **Delete compiled MLX attention** (review Q1, took 1a). Remove `_Static.compiled_attention`, the `mx.compile` block in `prepare_inference()`, the compiled branch in `_attend_objects`, its tests and its caveats in `manabot/backends/mlx.md` and `docs/evaluation.md`. Keep `to()`'s `clear_cache()` (it also guards the programs cache). Why: no verified gain in either precision, never runs on the default bf16 path, adds fusion drift to the float32 reference, and closes over weights so a weight update after `prepare_inference()` silently serves stale attention (reproduced on this host). *For review:* this departs from Outcome 1's wording ("compile MLX inference forward blocks"); the alternative 1b (keep it, compile with `inputs=self.state`) was passed over because it fixes a zero-gain mechanism. Compilation returns only if MTG-516 shows a repeatable gain. The report keeps the measurement.
   - **Frozen literals in tournament declarations** (Q2, took 2a). `docs/evaluation.md` experiment snippet writes `PRECISION = "bf16"` and `HEURISTIC_VERSION = "native-v3"` literals; say `recommended_eval_precision` is for choosing when authoring, never for naming a stored tournament. `experiments/tla_trophies.py` `benchmark_name`/`held_out_jobs` reject `heuristic_version` None or empty when `precision != "float32"`; bare `held_out_jobs(runs)` and any non-empty historical version still work. Test both.
   - **One precision gate** in `manabot/eval/agent_loader.py`: `validate_eval_precision` rejects unknown strings (shared `EvalPrecision` set, e.g. via `etude_compute_class`), so `mlx_logits(path, "fp16")` fails instead of running float32; MPS checks availability before macOS version; `load_torch_policy` calls it in place of Torch's `validate_precision`, giving one CPU message. `load_with_precision(..., device: EvalTarget | None = None)` so `experiments/eval_throughput.py` passes `device=` instead of setting `os.environ["MANABOT_EVAL_DEVICE"]`. Tests for fp16 rejection and the CPU message.
   - Q3 (MLX `hidden_dim >= 160` floor): took 3a, keep unconditional bf16 on MLX; evaluated TLA models are w160+. *For review:* 3b would align with CUDA's floor.
   - Run focused tests: `tests/model/test_mlx_backend.py`, `tests/eval/test_eval_throughput.py`, `tests/eval/test_etude_agents.py`, `tests/eval/test_experiment_files.py`; `scripts/public_api.py check`.

## Deferred findings

- Cloned trophy jobs (`tla_trophies_colab.py`, `tla_trophies_floor.py`) build bare `trophies.Deal(...)` with no check tying loader precision to `Deal.precision`. Separate Task: bind declared agents and deal precision together; frozen experiments keep their definitions.
- Evaluate training stability before changing the unconfigured MLX training width rule.
