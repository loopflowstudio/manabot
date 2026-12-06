# Manabot Python agent guide

## Structure and design

- Design around domain data structures and public APIs; keep orchestration, learning rules, and persistence separate.
- Give substantial modules a brief opening purpose/data-flow note; explain non-obvious invariants, units, tensor shapes, and estimators inline. Keep docstrings concise (no `Args:`/`Returns:` boilerplate) and update comments with behavior.
- Prefer pure functions over orchestration classes (avoid executor/trainer/manager/runner/collector classes). Use classes only for configs/records (enforcing real domain invariants, no arbitrary upper caps or tested-grid `Literal` resource counts, no I/O or execution), `nn.Module`, context-managed resources, guarded invariants, small `Protocol`s (prefer table dispatch over `isinstance`), and typed exceptions. Return next state (document in-place mutation), avoid mutable globals, env reads below entry points, and operator overloading.
- Use named structured types (`dataclass`, Pydantic, `TypedDict`, `Protocol`) over unstructured dicts/tuples or `Any`; validate untyped boundaries once and justify local suppressions. Return `None` only when absence is part of the API, never to hide failures. Apply typing incrementally without weakening types to silence a check.

## Policy input, backends, and models

- `manabot.policy.prepare.Prepared` is the sole policy input in every backend (host admission and integer lookups run once in `prepare`); never add dict-reading forwards or per-framework preparation.
- Compiled forwards branch on `Prepared.bucketed`; the NumPy `bucket_needs` array is host telemetry for collection, and Dynamo cannot guard it under `torch.inference_mode()`.
- Training uses Torch directly. Outside training, library code receives its backend capabilities and **never imports `manabot.backends.*`** outside composition roots (including `manabot/eval/agent_loader.py` and `manabot/sim/policy_provider.py`). Checkpoint admission, CLI `--help`, and scalar games run without importing training or Torch at module load (`tests/test_package_boundaries.py`).
- Keep input columns append-only (do not bump policy input version for layout changes), never learn a `CardDefId` (bind tables by definition key/name), record Rust token renames/removals in `managym/src/cards/token_renames.rs` without reusing retired names, and keep pre-0.3.0 retirements independent.
- Declare each new column's native `ValueLayout` kind (scale/size) — never pass categories/indices as magnitudes, add a Python column table or per-backend scaling, or extend `legacy_readings`. Keep compacted facts in their reading frame unless explicitly gathered.
- When policy input width or scale changes, test projections directly and apply saved readings before projection in dense reference tests while keeping the proving control.
- The engine has no world label; matchup IDs retain `manabot.sim.matchup.SUITE_PREFIX` (`"w17"`) for historical records. Add no new label.
