# MTG-744: Fix eager Scene GRU critic CUDA BF16 collection-vs-learner parity at w160l8

- **Base revision:** `5f44ebdc4834886f0618a8a5c3abe1e1e563fdea` (`main`)
- **Wave:** `ml-research` (verified playing strength & reliable architectures at declared cost)
- **Local baseline probe:** `F.embedding_bag(..., mode="sum", include_last_offset=True)` with `sort(stable=True)` + `searchsorted` passed forward, backward, empty-bag, and empty-weight checks on CPU and MPS; current MPS BF16 parity on `main` is `val_err = 0.0` at w64l2 and 160/5/8, so reproduction must be on CUDA.

---

## User-visible outcome

Eager `ScenePolicy` with the packed GRU program encoder (`encoder="gru"`, and shared paths used by `"transformer"` and `"separate-gru"`) computes consistent critic values and legal log-probabilities between rollout collection (`CollectionScope` / `SceneInference`) and learner updates (`Learner` / `ScenePolicy.forward_distribution`) under CUDA `bf16` at equal weights — on the small (64/4/2), frontier (160/8/8) and grouped (160/5/8) controls, across printing-cache warmth, learner minibatch composition, and before and after fused Adam updates — without regressing Scene training throughput or breaking existing checkpoints.

Downstream Scene training studies (MTG-697, MTG-699, MTG-737, and future Blackwell/L4 runs) stop failing their `0.002` CUDA BF16 collection-vs-learner parity gates intermittently.

---

## What the concept review taught (pre-implementation, `e85fcf182b`)

Review of the kickoff plan at `9f9f55ec8e`; remote `main` `aed6729703` has the same Scene, precision and frontier code. Findings by substance:

- **"w160l8" named two networks.** The frontier recipe (`experiments/tla_frontier.py:386`, `SceneConfig(hidden_dim, num_attention_heads, attention_layers, encoder="gru")`) is **160 / 8 heads / 8 blocks** (MTG-697: 8 of 16 rows failed after Adam, zero error before Adam). The kickoff test used **160 / 5 / 8** (MTG-699 grouped printing encoder: warm path `0.00251` after Adam with an FP32 value MLP already in place). Heads change SDPA width (20→24 vs 32→40), FFN width (`heads * width`), parameters and kernel shapes. A green five-head gate could leave the reported failure intact. Gate on all three named controls (below).
- **The causal story was over-attributed.** What is proven: ordered program-span pooling (`6bc44f3905`) cut same-preparation critic gaps to `<= 2.38e-7`; cuDNN TF32 off cut warm printing-vector deltas from `1.23e-5` to `<= 1.2e-7` (`021d2f1638`), yet a w64 control still differed by `0.00390625` (one BF16 ULP of the value); MTG-697 (`3ab853d3b6`) saw the same `0.00390625` with printings fixed and TF32 off. Not proven: that graph-message or readout `index_add` causes the failing warm delta (a first block-1 difference on the MTG-699 control does not attribute it). The post-Adam cause in the eight-head trunk is open.
- **Graph-wide `embedding_bag` breaks the CPU bit-exact promise.** CPU probe: residual `1` + two FP32 messages of `2^-24` gives `1.0` via `index_add`, `1.0000001192092896` when messages are summed first by `embedding_bag`. Message and readout reductions stay on `index_add` unless the failing row points there, and then only with a residual-first, edge-ordered reduction or a recorded decision (Open questions).
- **The oracle was too kind.** The fixture scores the same ordered sixteen rows (two distinct positions) in both roles; real learner minibatches have different neighbours and sizes, and the fixture discards the final fully-warm response (`tests/training/test_scene_self_play.py:134`).
- **A cuDNN switch in `apply_matmul_precision` is global.** It also changes v11 BF16 (`packed_gru` in the semantic encoder) and evaluation: `placement.torch_forward_context` (`manabot/backends/torch/placement.py:63`) sets process switches on entry with no restore on exit. Restore belongs to the context that mutates; verify a v11 packed-GRU forward/backward timing control.
- **Timing needs pairing.** MTG-697's 64-row end-to-end comparison reversed with block order. One update and a 2% margin cannot resolve it.
- **Checkpoint test is self-referential.** `tests/model/test_scene_checkpoint.py` computes expected scores with the same implementation that reads the file; it cannot prove cross-revision exactness.
- **Kept:** grouped cuDNN printing encode (per-printing is 26.5× slower, `43ae6465b4`, forward + pooling only); collection cache scoped to `CollectionSession.scope` and renewed after each Adam step (persisting detached vectors would cut printing-encoder gradients); no public Scene option, no per-GRU toggle.

### Named CUDA controls

| Control | Width / heads / depth | SDPA width | MLP hidden | Source |
|---|---|---|---|---|
| small | 64 / 4 / 2 | 16 → 24 | 256 | existing regression test |
| frontier | 160 / 8 / 8 | 20 → 24 | 1280 | MTG-697 eager Blackwell, seed 609 row order (post-cast, opening) |
| grouped | 160 / 5 / 8 | 32 → 40 | 800 | MTG-699 grouped printing encoder |

Record width, heads, depth, row identities and weight digests beside every maximum. Use distinct init seeds.

### Candidates (measured separately, then combined)

- **A. Ordered program-span pooling** in `pool_programs` (`scene_policy.py:325-330`): fixed-order reduction over the host's existing consecutive spans (`node_offsets` / span order) — no sort where groups are already consecutive. Proven on MTG-699. `encode_printings` / `encode_nodes` text pooling join A only if they share the consecutive-span shape at no extra sort.
- **B. cuDNN TF32 off for BF16 stages**, owned by the stage precision context (`apply_matmul_precision` + `runtime.scoped`), covering backward; `torch_forward_context` restores what it mutates.
- **C. FP32 final value MLP**: `self.value(value_input)` under `torch.autocast(device_type, enabled=False)` (`scene_policy.py:472-481`). A post-hoc cast of the BF16 scalar cannot recover lost precision.
- **D (conditional).** Only if a failing row remains after A+B+C: replay the first divergent op with identical inputs; swap fixed printings, then fixed program states, to separate cache grouping from board execution; widen to message/readout reduction only if the replay points there, preserving residual-first CPU arithmetic.

Passed over: per-printing encoding (26.5× slower); `hand_packed_gru` on CUDA; toggling cuDNN TF32 inside `packed_gru` (backward reads the global flag outside its block).

## Source of truth

- `manabot/backends/torch/scene_policy.py`: Scene forward, `pool_programs` span reduction, FP32 critic MLP.
- `manabot/backends/torch/precision.py` + `runtime.scoped` + `placement.torch_forward_context`: one owner for BF16 stage switches (matmul and cuDNN TF32), restored on exit including exceptions.
- `tests/training/test_scene_self_play.py`: the collection-vs-learner oracle.

## Affected surfaces and consumers

- Internal only; nothing in `PUBLIC_MODULES`. `manabot/scene/input.py` changes only if A needs offsets the host doesn't already provide (prefer reuse of `node_offsets` / span order).
- v11 `ActorCritic` BF16 runs (semantic encoder `packed_gru`) inherit B — needs its own timing control.
- Evaluation via `placement.torch_forward_context` — gains a restore.
- Tests: `test_scene_self_play.py` (oracle), `test_precision.py` (switch + restore, nested eval, exceptional exit), `test_scene_programs.py` / `test_scene_faces.py` only if `pool_rows` changes, `test_scene_multiplicity.py:94` stacked-vs-expanded fixture must keep passing, `test_scene_checkpoint.py` plus a cross-revision exactness fixture.
- Docs (drafted in place): `manabot/backends/README.md` (Torch precision table + CUDA BF16 switch/scoping/Scene note) and `docs/training.md` (`### Reduced precision` `bf16` row). `manabot/README.md` does not state BF16 switch semantics and stays unchanged.

## Absent and error states

- Empty program table / empty spans: span pooling returns zeros with valid autograd (CPU, MPS, CUDA).
- Zero edges, permuted `text_node` (`shuffle_scene` in `experiments/scene_mode_binding.py`): unchanged while messages stay on `index_add`.
- CPU / MPS: B is harmless; C disables BF16 autocast on MPS for the value MLP only.
- Unscoped direct `CollectionSession` / `Learner` callers: tests assert CUDA BF16 stages run inside `runtime.scoped`.

## Operational boundary

- **Parity tolerance (CUDA BF16, eager Scene GRU):**
  - Maximum absolute legal log-probability error: `<= 0.002` (expected `~1e-5`–`5e-5`).
  - Maximum absolute critic value error: `<= 0.002` on all three named controls, across empty/partial/fully-warm printing caches, a reordered learner minibatch with different neighbours and a short tail, and before and after fused Adam steps (0, 1, 3).
  - Within-mode drift (repeated forwards at fixed weights) reported separately from cross-mode maxima. Zero within-mode drift stays a target until decided (Open questions).
- **Throughput boundary (no measurable regression):** on one allocation, warm both base (`5f44ebdc48`) and candidate, alternate their order, synchronize measured phases, compare equal rows with identical work. Report paired times and spread, work counts, and peak device memory for collection and learning; cold startup separately. Include sorting, temporary buffers and autograd in end-to-end time. Controls: Scene frontier + small, and a v11 packed-GRU forward/backward at fixed settings (for B). If spread spans the boundary, record "inconclusive" within the cap.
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

- The atomic `index_add` in `pool_programs`.
- BF16 autocast on the final value MLP.
- Must survive: `SceneGraph` fields and `shuffle_scene`; checkpoint format and digests; CPU float32 outputs of existing checkpoints bit-for-bit across revisions (default; see Open questions); `float32`/`tf32` switch semantics; `PUBLIC_MODULES` and package boundaries.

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
Expected: passes for small, frontier and grouped controls (and both `card_frames` values if MTG-698 has merged), printing per-control max legal log-prob and value errors with weight digests, alongside paired before/after Blackwell timing.

---

## Passes

### Pass 1 complete: Local parity oracle and candidate implementation

The three-control oracle landed in `cc6d306aa5`, scoped TF32 in `18acdd2843` (B), ordered spans in `ec0fa7e995` (A), and the float32 critic in `f8acd8e1aa` (C). The [local verification](mtg-744/verification.md) records checkpoint exactness and the overlapping-span gradient result.

### Pass 2: Reproduce and attribute the eight-head failure on Blackwell

Which candidate accounts for the frontier critic drift at equal weights? The prediction is that the float32 value MLP removes the largest rounding jumps and that the combined arm meets the `0.002` bound. Measure v11 timing separately to test the cost of disabling cuDNN TF32.

1. Build the probe from `tests/training/test_scene_self_play.py`. Preserve seed 609, post-cast/opening row order, and the partial-cache sampling stream. Use the individual candidate commits as probe arms and capture the base weights after 0, 1 and 3 fused Adam steps so every arm scores identical weights. Confirm the probe and the bounded recipe locally before launching.
2. Run on `bench-rp-pro6000` (≤ USD 1.00, ~10 min). On the base, retain a failing frontier decision and its inputs and weights. Compare base, A, B, C and A+B+C, including the small and grouped controls. If the combined arm still exceeds `0.002`, replay with fixed printings and then fixed program states to identify the first divergent operation (D).
3. Pair and alternate base and candidate timing for Scene frontier and small and the v11 packed-GRU control. Report work counts, spread and peak GPU memory under the throughput boundary. Confirm rental deletion and record the receipt.

A gathers token occurrences before the bag reduction because the direct bag changed accumulation for overlapping-span gradients on CPU. Include the gather and its allocation in paired timing. Judge whether the candidates suffice for the eight-head model and whether the CUDA cuDNN policy is affordable for v11.

### Pass 3: Finalize tests, docs, and the CUDA gate
1. Keep the arms Pass 2 justified and remove temporary probe code. If D was needed, add the narrowest reduction with residual-first CPU arithmetic, or block for the exactness decision.
2. Retain the local regression tests that cover the selected arms. Check `shuffle_scene` invariance and cross-revision CPU exactness after any follow-up model change.
3. Reconcile `manabot/backends/README.md` and `docs/training.md` with the selected arms.
4. Re-run the CUDA gate and paired timing on Blackwell (≤ USD 0.50; Task total ≤ USD 1.50); record final SHA, GPU/Torch/CUDA receipt, maxima per control, timing deltas.

## Review targets

The next review passes when:

1. The CUDA BF16 oracle names all three controls (64/4/2, 160/8/8, 160/5/8) and records heads and weight digests beside each maximum.
2. The oracle includes a reordered learner minibatch with different neighbours and a short tail, checks empty/partial/fully-warm caches without discarding the final response, and renews the collection scope after each Adam step.
3. Blackwell results show base vs A, B, C and A+B+C at matched weights on the frontier control, with a captured failing base row — or an explicit replay locating the remaining divergence.
4. Every BF16 precision mutation is restored by the context that made it (scoped training, nested evaluation, exceptional exit), tested.
5. Existing-checkpoint CPU float32 outputs match the base revision bit-for-bit via a cross-revision fixture, or the plan records a person's decision to relax that.
6. Paired, order-alternated timing reports spread and peak memory for Scene and a v11 packed-GRU control; inconclusive is stated as such.

## Deferred findings

- None yet. (Review finding "persisting detached cache vectors for learning" is a non-change: kept scoped; no action.)

## Open questions (for a person; defaults taken)

- **Exact CPU reproduction of existing checkpoints across revisions?** Plan says yes; default preserves it, which keeps message/readout reductions on `index_add`. Relaxing it would allow graph-wide fixed-order reductions.
- **Zero within-mode drift as an independent requirement** when every cross-mode error meets `0.002`? Default keeps it as a reported target. If Pass 2 shows message-scatter drift after Adam, this decision determines whether D's wider reductions are required.

## Done when

- On CUDA BF16 (Blackwell), eager `ScenePolicy` with `encoder="gru"` passes collection-vs-learner parity (`<= 0.002` critic value and legal log-prob) on the small, frontier (160/8/8) and grouped (160/5/8) controls, across empty/partial/warm caches, a reordered learner minibatch, and before and after fused Adam steps, across multiple seeds; within-mode drift reported.
- Paired before-and-after CUDA timing shows no measurable regression for Scene and v11 BF16 (or is recorded inconclusive within the cap).
- All local Scene, precision, checkpoint (including cross-revision exactness), stacking, permutation, public-API and package-boundary checks pass.
- No orphaned rentals remain; exact GPU receipts and settled/estimated costs are recorded.
