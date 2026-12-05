# MTG-744: Fix eager Scene GRU critic CUDA BF16 collection-vs-learner parity at w160l8

- **Base revision:** `5f44ebdc4834886f0618a8a5c3abe1e1e563fdea` (`main`)
- **Wave:** `ml-research` (verified playing strength & reliable architectures at declared cost)
- **Local baseline probe:** `F.embedding_bag(..., mode="sum", include_last_offset=True)` with `sort(stable=True)` + `searchsorted` passed forward, backward, empty-bag, and empty-weight checks on CPU and MPS; current MPS BF16 parity on `main` is `val_err = 0.0` at `w64l2` and `w160l8` (confirming CUDA-specific reproduction is required).

---

## User-visible outcome

Eager `ScenePolicy` with the packed GRU program encoder (`encoder="gru"`, and shared paths used by `"transformer"` and `"separate-gru"`) computes consistent critic values and legal log-probabilities between rollout collection (`CollectionScope` / `SceneInference`) and learner updates (`Learner` / `ScenePolicy.forward_distribution`) under CUDA `bf16` at equal weights — across both `w64l2` and `w160l8`, across cold/partial/warm printing caches, across repeated forwards, and before and after fused Adam updates — without regressing Scene training throughput or breaking existing checkpoints.

Downstream Scene training studies (MTG-697, MTG-699, MTG-737, and future Blackwell/L4 runs) stop failing their `0.002` CUDA BF16 collection-vs-learner parity gates intermittently.

---

## Root cause diagnosis (from code audit + prior L4/Blackwell evidence)

Cross-referencing `manabot/backends/torch/scene_policy.py`, `manabot/scene/input.py`, `manabot/backends/torch/precision.py`, and frozen Blackwell/L4 receipts from MTG-697 (`3ab853d3b6`), MTG-699 (`6bc44f390`, `e93dd021f`, `9a01641f0`), and MTG-737 (`021d2f1638`) isolates **three compounding CUDA BF16 defects** on `main` (none of the three prior tasks fixed all three simultaneously):

1. **Non-deterministic CUDA `index_add` scatter-adds in `ScenePolicy`** (`manabot/backends/torch/scene_policy.py`):
   - `pool_programs` (`:325-330`): `pooled.index_add(0, table.pool_rows, states[table.pool_tokens])` uses CUDA `atomicAdd` over repeated row destinations. MTG-699 proved on Blackwell that this alone creates up to `0.0016249` within-mode and `0.0021746` across-mode critic drift, and replacing it with fixed-order `F.embedding_bag` dropped same-preparation drift to `0.0` pre-Adam and `2.38e-7` post-Adam.
   - `encode_printings` (`:346`): `cards.index_add(0, printed.card, programs[printed.text])` uses `atomicAdd` over multi-ability cards.
   - `encode_nodes` (`:351-353`): `text.index_add(0, scene.text_node, programs[scene.node_text])` uses `atomicAdd` over multi-program nodes.
   - `SceneBlock.forward` (`:160-161`): `nodes.index_add(0, edges.target, incoming.to(nodes.dtype))` and `nodes.index_add(0, edges.source, outgoing.to(nodes.dtype))` execute `2 * depth` (`16` at `l8`) atomic scatter-adds per forward. Before step 0, `forward_message.weight` and `reverse_message.weight` are zero-initialized so these are no-ops; **after fused Adam step 1** (and increasingly throughout training), they become non-zero and introduce non-deterministic rounding in every trunk block (explaining MTG-697's post-Adam `0.015625` jump and MTG-699's post-Adam block-1 divergence).
   - `readout` (`:465-469`): `index_add(0, scene.node_games, live * count[:, None])` runs atomic reduction across all nodes per game directly before the critic MLP.
   - *(Verified safe and left untouched: `message_weights` `:62` sums exact integer node counts in float32, exact up to $2^{24}$; `encode_nodes` `:361` scatters strictly disjoint `value_nodes` with zero index collisions.)*

2. **cuDNN TF32 enabled during `bf16` stages** (`manabot/backends/torch/precision.py:16-20`):
   - `packed_gru` (`manabot/backends/torch/packed_gru.py:60-65`) disables autocast so `nn.GRU` runs in FP32, but PyTorch enables `torch.backends.cudnn.allow_tf32 = True` by default and `apply_matmul_precision("bf16")` preserves `_PROCESS_TF32`.
   - Under TF32 (10-bit mantissa), cuDNN selects different GEMM tilings for a warm single-printing cache miss (`SceneInference.encode_printings((d,))`) vs a full learner `CardBatch`, causing `1.23e-5`–`2.03e-5` printing-vector differences that flip downstream BF16 projections and drive critic errors to `0.00251`–`0.00262` (proven on Blackwell in MTG-737 `021d2f1638`).
   - Disabling `cudnn.allow_tf32` for `precision == "bf16"` cuts warm-to-full printing drift by 100× to `<= 1.2e-7` and affects only cuDNN FP32 ops (`manabot/` has zero `nn.Conv*` layers, so this targets `packed_gru` forward and backward cleanly with zero per-call overhead).

3. **BF16 quantization of the final critic MLP** (`manabot/backends/torch/scene_policy.py:472-481`):
   - `readout` already accumulates `live`, `count`, `totals`, and `pooled` in FP32, and `encoded.nodes` leaves `self.norm` in FP32, so `value_input` is already FP32.
   - Running `self.value(value_input)` inside BF16 autocast produces a `torch.bfloat16` scalar whose single-ULP quantization step is `0.00390625` on `[0.5, 1.0)` and `0.0078125` on `[1.0, 2.0)` — strictly larger than the `0.002` parity gate. Any small perturbation straddling a midpoint jumps by `>= 0.00390625` (as observed in MTG-737's `w64` control even with cuDNN TF32 disabled).
   - Running `self.value(value_input)` with `torch.autocast(self.device_type, enabled=False)` keeps the final `[B, 3W] -> [B, W] -> [B, 1]` critic MLP in FP32 at negligible cost.

### Mechanism comparison (why this design, and what was passed over)

- **Chosen:** Deterministic fixed-order CSR reduction via `F.embedding_bag(..., mode="sum", include_last_offset=True)` (replacing all colliding floating-point `index_add` sites) + `torch.backends.cudnn.allow_tf32 = False` for `precision == "bf16"` in `precision.py` + FP32 final critic MLP (`self.value`) in `scene_policy.py`.
- **Passed over — per-printing GRU encoding (`_encode_printing` one card at a time, tried in MTG-699 `9a01641f06`):** MTG-699 measured a **26.5× slowdown** on Blackwell for Packed GRU (`37.213 ms` vs `1.406 ms` for 45 printings) and 16.0× for Transformer. Rejected due to severe throughput regression.
- **Passed over — running `hand_packed_gru` on CUDA:** Python per-timestep launch loop on CUDA is slower than fused cuDNN `nn.GRU` and cuBLAS FP32 GEMM still varies tiling by batch size.
- **Passed over — toggling `torch.backends.cudnn.allow_tf32` inside `packed_gru` forward:** Global cuDNN flags are also read during `loss.backward()` outside `packed_gru`'s `with` block; scoping via `apply_matmul_precision("bf16")` covers both forward and backward with zero per-call overhead and clean restoration in `runtime.scoped`.
- **Risk gate (Pass 1):** Even with `cudnn.allow_tf32 = False`, cuDNN FP32 GEMM can still have `<= 1.2e-7` rounding differences between warm batch-of-1 and full learner bank. Pass 1 tests 10+ seeds and multiple post-Adam steps on Blackwell to prove whether Fixes 1+2+3 keep worst-case critic error well below `0.002` across all seeds. If any seed exceeds `0.002` from residual cuDNN FP32 batch-size rounding, we stop and re-evaluate in `realign` rather than shipping per-printing encoding.

*(Choices made for review in headless mode: (a) fixing all five colliding `index_add` sites rather than only `pool_programs` so post-Adam message passing and readout cannot drift once weights grow; (b) keeping `SceneGraph.text_node` intact and building CSR offsets via `segment_index` on device for `encode_nodes` and `encode_batch` so `shuffle_scene` and existing tests keep working without breaking changes; (c) verifying on `main`'s schema directly without backporting MTG-698's `card_frames` flag — see Exclusions.)*

---

## Source of truth

- `manabot/backends/torch/scene_policy.py`: shared Scene forward, deterministic segment reductions (`pool_programs`, `encode_printings`, `encode_nodes`, `SceneBlock.forward`, `readout`), and FP32 critic MLP.
- `manabot/scene/input.py`: deterministic CSR offsets on `ProgramTable.pool_offsets` and `CardBatch.card_offsets`.
- `manabot/backends/torch/precision.py`: `apply_matmul_precision("bf16")` disabling `torch.backends.cudnn.allow_tf32` while preserving `float32` and `tf32` behavior.

---

## Affected surfaces and consumers

- **Changed internal modules (none in `PUBLIC_MODULES`):**
  - `manabot/scene/input.py`: `ProgramTable.pool_rows` → `ProgramTable.pool_offsets`; `CardBatch.card` → `CardBatch.card_offsets`; remove unused `SceneBatch.node_games`.
  - `manabot/backends/torch/scene_policy.py`: add `segment_index(indices, size)` (`sort(stable=True)` + `searchsorted`, zero CPU-GPU sync, zero atomics); update `Edges` to carry precomputed `(target_edges, target_offsets, source_edges, source_offsets)` once per batch; replace all 5 colliding `index_add` sites with `F.embedding_bag(..., mode="sum", include_last_offset=True)`; wrap `self.value(value_input)` in `torch.autocast(self.device_type, enabled=False)`.
  - `manabot/backends/torch/precision.py`: `apply_matmul_precision("bf16")` sets `torch.backends.cudnn.allow_tf32 = False` (restored by `runtime.scoped` and `apply_matmul_precision("float32")`).
- **Affected tests and callers (must update or keep working):**
  - `tests/training/test_scene_self_play.py`: expand `test_train_mode_collection_and_learner_agree_before_and_after_update` to verify `w64l2` and `w160l8`, repeated forwards, warm/cold printing cache paths, multiple fused Adam steps, `not torch.backends.cudnn.allow_tf32` under CUDA `bf16`, and FP32 critic output.
  - `tests/training/test_precision.py`: update `test_tf32_sets_both_switches_and_float32_restores_the_process_defaults` for `cudnn.allow_tf32 is False` under `"bf16"` and restoration under `"float32"`.
  - `tests/model/test_scene_programs.py` and `tests/model/test_scene_faces.py`: update direct `table.pool_rows` reads to slice via `table.pool_offsets[row] : table.pool_offsets[row + 1]`.
  - `experiments/scene_mode_binding.py`, `tests/model/test_scene_prepared.py`, `tests/model/test_scene_delayed.py`, `tests/model/test_scene_modes.py`: keep working unchanged because `SceneGraph.text_node`, `edge_source`, and `edge_target` remain intact.
  - `manabot/scene/checkpoint.py`, `tests/model/test_scene_checkpoint.py`: zero checkpoint format, parameter name, shape, dtype, or `scene_architecture` / `training_input` digest changes; existing checkpoints reopen and produce identical CPU float32 outputs (`atol=0, rtol=0`).
  - `manabot/backends/torch/runtime.py`, `manabot/backends/torch/placement.py`, `manabot/backends/torch/collection.py`: automatically inherit `cudnn.allow_tf32 = False` via `apply_matmul_precision("bf16")` and restore via `runtime.scoped`.
  - `manabot/README.md` and `manabot/backends/README.md`: update precision note where `apply_matmul_precision("bf16")` / Scene parity is documented (during `write-docs`).

---

## Absent and error states

- **Empty `pool_tokens` / empty program table** (e.g., scene with no runtime programs, or empty `CardBatch` ability list): `pool_offsets` / `card_offsets` have length `rows + 1` filled with zeros; `F.embedding_bag` returns a zero tensor `[rows, width]` with valid autograd even when `states` has shape `[0, width]` (verified locally on CPU and MPS; verify on CUDA in Pass 1).
- **Empty `node_text` or zero edges (`E == 0`)**: `segment_index` returns empty `order` and all-zero `offsets` of length `len(nodes) + 1`; `F.embedding_bag` returns `[len(nodes), width]` zeros with valid gradients.
- **Permuted / non-contiguous `text_node`, `edge_source`, `edge_target`** (e.g., `shuffle_scene` in `experiments/scene_mode_binding.py`): `segment_index` sorts stably by destination index, preserving exact relative edge/program order per node.
- **Non-CUDA devices (`cpu`, `mps`)**: `apply_matmul_precision("bf16")` still sets `cudnn.allow_tf32 = False` harmlessly; `torch.autocast(self.device_type, enabled=False)` is a no-op on CPU float32 and disables BF16 autocast on MPS and CUDA; `F.embedding_bag` runs natively on CPU, MPS, and CUDA.
- **Unscoped direct `CollectionSession`/`Learner` callers**: document and assert in tests that CUDA BF16 stages enter `runtime.scoped` / `apply_matmul_precision("bf16")` (which all training loops and `placement.py` already do).

---

## Operational boundary

- **Parity tolerance (CUDA BF16, eager Scene GRU):**
  - Maximum absolute legal log-probability error: `<= 0.002` (expected `~1e-5`–`5e-5`).
  - Maximum absolute critic value error: `<= 0.002` across both `w64l2` and `w160l8`, across cold/partial/warm printing caches, across repeated forwards (within-mode variation `0.0`), and before and after fused Adam steps (step 0, step 1, and multi-step with non-trivial message weights).
- **Throughput boundary (zero measurable regression):**
  - Matched before (`5f44ebdc48`) vs after CUDA BF16 microbenchmark on Blackwell (`bench-rp-pro6000`):
    - `encode_printings` + `pool_programs` + full forward + backward + fused Adam step at `w64l2` and `w160l8` (batch sizes 16 and 64) must stay within measurement noise (`<= 1.02×` median time, targeting `<= 1.00×`).
    - Full 1-update matched self-play timing on `w160l8` must show no measurable slowdown.
- **GPU budget & rental hygiene:**
  - Total Task GPU spend capped at **USD 1.50** on `bench-rp-pro6000` (short ~5–10 min diagnostic/verification runs only, per Wave GPU packing rules; no solo multi-hour rentals). Confirm rental deletion after every run and record launcher cost receipts.
- **Local host memory:**
  - Local CPU/MPS tests use small shapes (`w16`–`w160`, batch 16, single process) well under 2 GiB RSS.

---

## Security and privacy

No authentication, credentials, outbound telemetry, untrusted external inputs, or deployment paths are modified. Short Blackwell verification runs use existing Doppler-managed Etude/RunPod credentials via CLI without printing or committing secrets. `lf security-review` is not required.

---

## Exclusions

- **`card_frames=True` schema/feature changes:** `card_frames` is not on `main` (`5f44ebdc48`); it lives on MTG-698 (`#742 open`) and MTG-737. Because our fix operates solely on shared Scene pooling, message reduction, `precision.py`, and critic readout, it is orthogonal to `card_frames` and automatically protects both `card_frames=False` and `card_frames=True` once MTG-698/MTG-737 rebase onto `main`. (If MTG-698 lands before our Pass 3 sync, Pass 3 will include both `card_frames=False` and `card_frames=True` in the parity check.)
- **Modernizing the Scene Transformer program encoder** (MTG-737), **Inductor `torch.compile` for Scene** (MTG-697), and **MLX Scene backend** (MTG-700; Scene is Torch-only today).
- **Per-printing encoding** (rejected: 26.5× slower on Blackwell).
- **Public API changes:** `manabot/scene/*`, `scene_policy.py`, and `precision.py` stay off `PUBLIC_MODULES`.

---

## What goes

- **Removed fields:** `ProgramTable.pool_rows`, `CardBatch.card`, `SceneBatch.node_games` in `manabot/scene/input.py`.
- **Removed ops:** All five colliding floating-point `index_add` calls in `manabot/backends/torch/scene_policy.py` (`pool_programs`, `encode_printings`, `encode_nodes` live text, `SceneBlock.forward` incoming/outgoing messages, and `readout` critic pool/totals).
- **What must survive:**
  - `SceneGraph.text_node`, `edge_source`, `edge_target`, `value_nodes` (and `shuffle_scene` compatibility).
  - Exact Scene checkpoint format (`scene_architecture`, `training_input`, parameter names/shapes/dtypes, CPU float32 bit-for-bit reopening).
  - `float32` and `tf32` TF32-switch semantics in `precision.py`.
  - `PUBLIC_MODULES` contract (`scripts/public_api.py check`) and package import boundaries (`tests/test_package_boundaries.py`).

---

## Demo & acceptance check

**Demo (local CPU + MPS):**
```bash
uv run --no-sync --extra dev pytest -qs \
  tests/training/test_scene_self_play.py \
  tests/training/test_precision.py \
  tests/model/test_scene_programs.py \
  tests/model/test_scene_faces.py \
  tests/model/test_scene_vector.py \
  tests/model/test_scene_checkpoint.py \
  tests/model/test_scene_multiplicity.py \
  tests/test_package_boundaries.py
uv run --no-sync python scripts/public_api.py check
```
Expected: all local CPU/MPS tests pass (0 failures) and `public_api.py check` exits 0.

**Acceptance check (CUDA BF16 on Blackwell `bench-rp-pro6000`):**
```bash
uv run --no-sync --with pytest==9.0.2 python -m pytest -qs \
  tests/training/test_scene_self_play.py \
  -k 'train_mode_collection_and_learner_agree and cuda'
```
Expected: passes for both `w64l2` and `w160l8` (and both `card_frames` values if MTG-698 has merged), across repeated forwards, cold/partial/warm printing caches, and before and after fused Adam steps, printing `max legal log-prob error <= 0.002` and `max value error <= 0.002` (expected `<< 0.001`), alongside matched before-vs-after Blackwell timing showing zero measurable throughput regression.

---

## Passes

### Pass 1: Implement shared-op fix and run Blackwell reproduction, isolation, and timing probe (de-risking pass)
*Could prove the plan wrong by exposing either (a) residual `<= 1.2e-7` cuDNN FP32 batch-size rounding crossing `0.002` on any of 10+ seeds/steps, or (b) measurable CUDA slowdown from `segment_index` + `F.embedding_bag` or `cudnn.allow_tf32 = False`.*

1. Implement deterministic CSR pooling and segment reduction in `manabot/scene/input.py` and `manabot/backends/torch/scene_policy.py` (`pool_programs`, `encode_printings`, `encode_nodes`, `SceneBlock.forward`, `readout`), FP32 `self.value` in `readout`, and `cudnn.allow_tf32 = False` for `"bf16"` in `manabot/backends/torch/precision.py`.
2. Update direct `pool_rows` / `precision` test sites (`test_scene_programs.py`, `test_scene_faces.py`, `test_precision.py`) and run all local Scene, precision, checkpoint, multiplicity, stacking, public-API, and package-boundary checks on CPU/MPS.
3. Run one short (~5–10 min, <= USD 1.00) Blackwell probe on `bench-rp-pro6000` that:
   - Reproduces the pre-fix (`5f44ebdc48`) CUDA BF16 critic failure at `w64l2` and `w160l8` (reporting exact errors and isolating `index_add` vs `cudnn.allow_tf32` vs BF16 critic head).
   - Verifies the post-fix code across `w64l2` and `w160l8`, 10+ initialization seeds, repeated forwards (checking within-mode determinism = `0.0`), cold/partial/warm printing caches, empty-edge/empty-span edge cases, and fused Adam steps 0, 1, and 3 (non-zero message weights).
   - Runs matched synchronized CUDA timing (pre-fix vs post-fix on identical prepared batches of 16 and 64 rows at `w64l2` and `w160l8`: program/printing encode, full forward, backward+step, and 1-update self-play timing).
   - Confirms rental deletion and records exact receipts in `.lf/scratch/plan.md`.

### Pass 2: Harden regression tests and update documentation
1. Expand `tests/training/test_scene_self_play.py::test_train_mode_collection_and_learner_agree_before_and_after_update` to parametrize both `(64, 4, 2)` and `(160, 5, 8)` on CUDA BF16, assert `not torch.backends.cudnn.allow_tf32`, check repeated forwards and warm/cold caches before and after multiple fused Adam steps, and assert FP32 critic output dtype.
2. Add focused CPU/MPS unit tests in `tests/model/test_scene_programs.py` (or `test_scene_vector.py`) covering empty `pool_tokens`, empty `node_text`, zero edges (`E == 0`), exact equivalence to `index_add` forward and backward, and `shuffle_scene` permutation invariance.
3. Update `manabot/README.md` / `manabot/backends/README.md` notes on CUDA BF16 `cudnn.allow_tf32` and deterministic Scene reductions.
4. Run full local verification (`verify_plan.py`, `public_api.py check`, `test_package_boundaries.py`, all Scene & precision tests).

### Pass 3: Final Blackwell parity & matched throughput confirmation
1. Re-run the finalized pytest CUDA BF16 parity gate (and matched before/after timing if Pass 2 touched any runtime code) on `bench-rp-pro6000` (<= USD 0.50; cumulative Task spend <= USD 1.50).
2. Confirm rental deletion and record final commit SHA, GPU/Torch/CUDA receipt, max errors, and timing delta.

---

## Done when

- On CUDA BF16 (Blackwell), eager `ScenePolicy` with `encoder="gru"` passes collection-vs-learner parity (`<= 0.002` critic value and legal log-prob, zero within-mode drift) at both `w64l2` and `w160l8` across cold/partial/warm printing caches and before and after fused Adam steps, across multiple seeds.
- Matched before-and-after CUDA timing confirms zero measurable throughput regression on both the affected phases and whole forward/backward updates.
- All local Scene, precision, checkpoint-reopening, stacking, permutation, public-API, and package-boundary checks pass with no checkpoint or model-semantics break.
- No orphaned rentals remain; exact GPU receipts and settled/estimated costs are recorded.
