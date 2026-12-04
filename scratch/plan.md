# MTG-697: Optimize Scene L4 training throughput and run an equal-time comparison against v11

## Outcome

Scene (`w64l2`, BF16 on NVIDIA L4) closes its per-row training throughput gap against v11 on the same TLA frontier workload through strictly behavior-preserving systems and kernel optimizations (no representation, weight, or checkpoint-format changes, so parallel sibling tasks MTG-698 and MTG-699 merge cleanly):

- **Matched L4 throughput:** Post-R14 Scene is re-timed and kernel-profiled on L4 against v11 on the identical 16-stream TLA workload (and profiled at 64–256-row execution chunks plus a `w160l8` spot check for MTG-699). Optimized Scene reduces active training time per retained row from the pre-R14 `7.84–7.97 ms/row` baseline (`1.58×–1.98×` v11) to **`≤ 1.15×` v11** (targeting **`≤ 4.5 ms/row`** at 16 streams and **`≤ 1.8 ms/row`** at wide chunks).
- **Equal-time playing-strength readout:** A fresh paired L4 comparison (2 Scene seeds + 2 v11 seeds on matched L4 hosts, tighter `checkpoint_every=25` spacing) scores Scene against v11 at equal active training time, equal updates (`u400`), and against `native-v4` across **64 held-out TLA trophy deals** (256 crossed games per pair, Command-replayed), published in `experiments/reports/tla_scene_throughput.md`.
- **Zero compatibility or API regressions:** Existing Scene checkpoints load and score identically (within float32/BF16 numerical tolerance), train-mode collection and learner forwards agree before and after fused Adam, and `scripts/public_api.py check` plus package-boundary tests stay green.

## De-risking findings (local probes on `50dd3c8fa9`)

Direct inspection and local TLA rollout profiling (`streams=4, 599 rows`, 16-row and 64-row chunks, M4 Max CPU + `cProfile` + `torch._dynamo.explain`) answered the key unknowns and killed one tempting bad idea:

1. **Unchunked 622-step `packed_gru` in `ScenePolicy.encode_program_tokens` (`manabot/backends/torch/scene_policy.py:303`).**
   - In the installed catalog (`1,727` definitions, `2,982` unique printed programs), printed program lengths have `p50=46`, `p95=149`, `max=1,155`, with `921` programs exceeding 64 tokens. On a real TLA 16-row rollout, `card_gru_steps` is **`p50=622, max=622`** (`rt_gru_steps` `p50=68, max=624`).
   - v11's `SemanticCardEncoder._encode_programs` (`manabot/backends/torch/semantic_cards.py:161-184`) chunks `packed_gru` at 64 steps because cuDNN's packed GRU backward copies a packed-input-sized slice gradient at every timestep. Scene calls `packed_gru` unchunked across all 622–1,155 steps.
2. **Host preparation (`manabot/scene/input.py`) dominates both collection prep AND "learner forward and loss".**
   - `update_damped_iteration` (`manabot/training/updates/damped_policy.py:350-360`) calls `admitted.rows(rows_host, device)` **inside** `with track("Forward and loss"):`.
   - On M4 Max, `prepare_rows` takes `0.173 ms/row` (inference) and `0.269 ms/row` (learner: `bind_rows=0.177`, `prepare_card_batch=0.105`, `pack_nodes=0.008`). RunPod's single-thread EPYC ran `5.1×` slower (`0.883 ms/row` collection prep in `experiments/reports/tla_scene_parity.md`), implying **`~1.35 ms/row`** of Scene's `1.71 ms/row` "Learner forward and loss" was pure Python host preparation (`2.3M` Python calls per `1,280` rows: `read_numeric` called per-scene `4,590` times instead of once per kind per chunk, `prepare.py:pack()` looping `622` times in Python per chunk, and `PackedScenes.program()` allocating Python tuples of tuples).
   - `PreparedScene` also lacks a `slab_type` (`manabot/backends/torch/arrays.py:201-207`), forcing `array_fields` to recurse through every `int` in `node_lengths`, `gru_sizes`, and `card_definitions` and `torch.cat` arrays on the host before H2D transfer.
3. **Raw CUDA indexing instead of `F.embedding` (`scene_policy.py:154-155, 328, 346, 350, 352, 428-430`).**
   - MTG-338 (`experiments/reports/ppo_cuda.md`) proved raw `tensor[idx]` on CUDA triggers atomic contention in `indexing_backward_kernel` (fixing it with `F.embedding` gave a `2.17×` PPO backward speedup).
   - On real TLA rows, Scene's zero-index repeat rates are massive: **`edge_label==0`: 88.2%**, **`edge_literal==0`: 70.4%**, **`edge_span==0`: 60.4%**, **`printed_text==0`: 6.2%** (plus heavy repeats of basic lands, common cards, and hub nodes like `Turn`, `Player`, and the acting holder).
4. **Killed optimization: hoisting `self.source`/`self.target` to `[N, D]` in `SceneBlock` (`scene_policy.py:154-155`).**
   - Local TLA measurement shows `nodes mean=63.5 (p50=63, p95=86)` vs **`edges mean=8.0` (`E/N = 0.13`)**, `offers mean=2.9`. Because `E << N`, applying `self.source`/`self.target` to gathered `[E, D]` endpoints does **~8× fewer FLOPs** than projecting all `[N, D]` nodes first. Keep edge-indexed projection; optimize it with `F.embedding` on CUDA grad and `torch.compile` fusion.
5. **Per-call `torch.stack` of 40–100 tiny CUDA tensors in `SceneInference.encode_printings` (`scene_policy.py:496-503`).**
   - Even at 100% cache hit, every collection forward runs a Python loop over `definitions` and launches a multi-tensor `torch.stack` over ~46–100 1D tensors (`[64]`) instead of a single contiguous `card_bank[card_ids]` gather.
6. **`torch.compile` graph-break analysis (`torch._dynamo.explain`).**
   - `encode_program_tokens` breaks at `packed_gru` (`nn.GRU` over `PackedSequence`).
   - Everything downstream (`encode_nodes` + `encode_batch` + `SceneBlock` × depth + `readout`) has **zero Python/control-flow graph breaks** other than CPU jagged SDPA fallback — and `experiments/reports/tla_aligned_bf16.md` already verified `nested_tensor_from_jagged` + `F.scaled_dot_product_attention` compiles cleanly under `torch.compile(..., backend="inductor", dynamic=True)` on L4 in Torch 2.15 (giving a `3.0×` inference speedup on v11).
   - **Critical guard trap caught:** `SceneBlock.forward` takes `lengths: tuple[int, ...]` and calls `max(lengths)` (`scene_policy.py:150`). Passing a variable-length tuple of per-game node counts into a compiled function forces Dynamo to guard on every tuple element and recompile on every batch. Passing only `num_games: int` and a bucketed upper bound `max_nodes: int` (rounded up to a multiple of 32, clamped to `total_nodes`, matching `live_tokens.py:82`'s `min(max_length, q.shape[0])`) eliminates tuple guards on CUDA while keeping MPS's split path untouched.
7. **Batch-size amortization (`16-row` vs `64-row` chunks).**
   - Moving from `16` to `64` rows on the same rollout kept `unique_cards` flat (`37 → 37`), cutting `card_gru` `4.06×` (`0.422 → 0.104 ms/row`) and total CPU learner forward+backward `2.77×` (`3.71 → 1.34 ms/row`). Profiling both `16`-row (exact MTG-609 workload) and `64`/`128`/`256`-row chunks on L4 separates kernel/prep speedups from batch-size utilization.

## Architecture and design choices

### 1. Rust-native Scene host preparer with contiguous dtype slabs *(choice made for review)*

- **Chosen:** Add a schema-agnostic Rust batch preparer in `managym/src/scene/prepare.rs` exposed as a private `_ScenePreparer` class via `setattr` on `managym._managym` (never in `managym/__init__.pyi`).
  - Constructed once per `Vocabulary` from `(words, card_bank, columns, viewer_column)`. Pre-expands and pre-binds the static printed `card_bank` once in Rust.
  - Given a `SceneRows` selection's `PackedScenes` table references + row indices, `encoder`, and `prepare_cards`, Rust performs in one call:
    1. Program interning, definition expansion, word/number binding, `signed_log`, and GRU/transformer length packing (eliminating the 622-step Python `pack()` loop).
    2. Batched numeric column reading per node kind (reusing the reading math from `managym/src/policy_input/readings.rs` directly on flat `values`).
    3. Direct rebased `SceneBatch` construction (no per-scene `SceneNodes` allocation + `pack_nodes` concatenation) plus precomputed topology-only `forward_weight`, `reverse_weight`, and `log_count` (removing 17 eager GPU ops/forward from `encode_batch`).
    4. Writes all numeric/index/mask outputs into 3 contiguous dtype slabs (`i64`, `f32`, `u8`, reusing `managym/src/policy_input/slabs.rs`) so `PreparedScene` sets `slab_type` and `arrays.py::transfer` copies 3 contiguous pinned blocks with zero `array_fields` traversal over integer metadata tuples.
  - Because `_ScenePreparer` receives `vocabulary.columns` dynamically at init, MTG-698 adding card-frame columns to `Object` works automatically with zero merge conflicts.
  - **Passed over:** Pure Python/NumPy optimization in `manabot/scene/input.py`. Even vectorized, Python per-node/per-edge interning and `PackedScenes.program()` tuple creation remain ~0.25–0.40 ms/row on RunPod's slow single-thread EPYCs, whereas Rust preparation targets `< 0.05 ms/row` (~20× faster on RunPod) and directly mirrors v11's `managym/src/policy_input/`.
  - Keep `prepare_many` / `SceneInput` (used only by unit tests and directed probes) on the thin Python path so unit tests double as a cross-check oracle against `_ScenePreparer`.

### 2. GPU forward/backward kernel optimizations in `manabot/backends/torch/scene_policy.py`

1. **Chunked `packed_gru` (64-step chunks, full BPTT):** Add a 64-step chunking helper in `manabot/backends/torch/packed_gru.py` (or inside `ScenePolicy.encode_program_tokens`) that returns the exact concatenated packed step outputs `[N, H]` across chunks by threading `state[:batch[0]]` across chunk boundaries, matching `SemanticCardEncoder._encode_programs` (`semantic_cards.py:161-184`). Exact math on CPU (`atol=1e-6`), removes the 622-step cuDNN packed-backward slice-copy penalty on CUDA.
2. **`F.embedding` for differentiable repeated-index gathers on CUDA:** Route all repeated-index reads of differentiable tables (`programs[printed_text]`, `programs[node_text]`, `programs[edge_span]`, `programs[edge_label]`, `programs[edge_literal]`, `programs[printed.text]`, `state[edges.source]`, `state[edges.target]`, and `readout` node/binding gathers) through a shared `gather_rows(table, index)` helper using `F.embedding(index, table)` when `table.is_cuda and torch.is_grad_enabled() and table.requires_grad`, else `table[index]`.
3. **Contiguous `SceneInference` printing bank:** Replace `self.printings: dict[int, Tensor]` + `torch.stack(...)` with a lazily populated contiguous `[len(vocabulary.printed), width]` GPU tensor (`self.card_bank`) and a boolean/host cached set. Cache misses call `self.policy.encode_printings(missing)` (preserving the exact lazy-miss contract tested in `test_train_mode_collection_and_learner_agree_before_and_after_update`) and scatter into `self.card_bank`; hits execute a single `self.card_bank.index_select(0, card_ids)` with zero Python list or `torch.stack`.
4. **Host-precomputed graph weights + `torch.compile` on CUDA graph body:**
   - Move `message_weights` (`forward_weight`, `reverse_weight`) and `log_count` onto `SceneBatch` (computed in Rust during prep; `encode_batch` keeps fallback computation only if a test constructs `SceneBatch` via `pack_nodes`).
   - Refactor `ScenePolicy` so `encode_programs` (eager cuDNN chunked `packed_gru` + `pool_programs` + `card_bank`) produces `programs`, and a clean `_score_graph(graph, programs)` method runs `encode_nodes` → edge bindings → `SceneBlock` × depth → `readout` using `num_games: int` and bucketed `max_nodes: int` (no `node_lengths` tuple on CUDA).
   - Enable `torch.compile(..., backend="inductor", dynamic=True)` on `_score_graph` for CUDA training/collection via an instance-dict wrapper (matching `experiments/tla_aligned_bf16.py:389-409` so `named_parameters()`, `state_dict()`, checkpoints, and `deepcopy(ema)` remain untouched). Gate separate inference vs training compile flags during Pass 3 ablation so if compiled backward regresses or fails parity, compiled inference still ships independently.
   - Verify `multiplicity_keys` under Inductor (or write directly into a single preallocated `[L, H, padded]` tensor if eager/compiled profiling shows `cat`+`pad` overhead) and record a CUDA `sdpa_receipt.json` confirming `_flash_attention_forward` (`bf16`) across all blocks.

### 3. Keep shared `damped_policy.py` untouched unless Pass 2 shows prep still stalls GPU *(choice made for review)*

- **Chosen:** Do NOT add background prefetching to shared `manabot/training/updates/damped_policy.py` unless Pass 2 L4 profiling shows Scene host prep still exceeds `5%` of active update time.
- **Rationale:** Rust preparation is expected to drop learner prep from `~1.35 ms/row` to `< 0.05 ms/row` (<2% of update). Keeping `damped_policy.py` untouched avoids the shared-training CUDA+MLX paired benchmarking requirement and keeps v11's update loop byte-for-byte unchanged.
- **Passed over:** Enabling `AdmittedRollout.minibatches` prefetching in `damped_policy.py` up front.

### 4. Equal-time comparison design (`experiments/tla_scene_throughput.py`) *(choice made for review)*

- **Chosen:** Run a fresh paired L4 equal-time comparison of **optimized Scene vs v11** at `w64l2` BF16 on the **134-deck TLA frontier corpus** (`tla_frontier.corpus()`, open decklists — continuous with MTG-609's `tla_scene_parity.py` and exercising Scene's harder open-decklist `pool` nodes):
  - **2 fresh Scene seeds + 2 fresh v11 seeds** on the same RunPod L4 hardware class, same commit, **`checkpoint_every=25`** (doubling checkpoint density over MTG-609's 50-update grid so equal-time pairs land within `≤ 5%` active time instead of leaving 700–970 s unused!).
  - **Batch sizing choice (for review):** Default the paired equal-time runs to **`streams=16, collection_rows=16, learner_rows=16, minibatch_rows=None`** so the learning curve and per-row ms compare 1:1 with MTG-609's `tla_scene_parity` baseline; **however**, if Pass 1+3 L4 benchmarking shows that `streams=16` leaves the L4 mostly launch-bound for both families and a matched wider setting (e.g. `streams=64, collection_rows=64, learner_rows=64, minibatch_rows=64`) is clearly faster for both without hurting u100 learning, promote the matched wider setting for BOTH arms in Pass 4 (documented before launching Pass 4).
  - **Evaluation (64 held-out TLA deals = 256 crossed games per matchup, >50 required):** Score using `manabot/eval/tla_trophy_deals.py` (`held_out_deal(0..63)` over `pools-v2/corpus.json` `held_out` split, closed decklists, Torch float32, Command-replayed):
    1. **Equal-time H2H:** Each Scene seed's latest checkpoint at or before its matched v11 seed's `u200` and `u400` active training seconds (and vice versa if Scene finishes faster!).
    2. **Equal-update H2H:** Scene `u400` vs v11 `u400` on each seed.
    3. **Absolute strength curve:** Both Scene and v11 at `u100`, `u200`, `u300`, `u400` (plus the equal-time partner) vs `native-v4` heuristic (`trophy_heuristic("native-v4")`).
- **Passed over:** Reusing R11 v11 controls (`40903`/`40904`) without fresh v11 runs. R11 controls only exported every 50 updates (leaving 700–970 s unused in R14's fixed-time readout) and ran on older hosts/commits. Fresh matched v11 runs cost only `~$1.50` total for 2 seeds on L4 and eliminate both confounds.

## Source of truth

- **Prepared input contract:** `PreparedScene` / `SceneBatch` / `ProgramTable` in `manabot/scene/input.py` and native flat tables in `managym/src/scene/packed.rs`.
- **Model & checkpoint contract:** `ScenePolicy` (`manabot/backends/torch/scene_policy.py`) and `scene_architecture()` (`manabot/scene/checkpoint.py`) — parameter names, shapes, and architecture receipt remain invariant.
- **Throughput & strength evidence:** Etude run records (`training_seconds`, profiler phase medians per retained row, `sdpa_receipt.json`) and Command-replayed Etude evaluation tables on `held_out_deal(0..63)`.

## Affected surfaces and consumers

- **Engine (`managym`):** New `managym/src/scene/prepare.rs` (private `_ScenePreparer` registered via `setattr` on `managym._managym` in `managym/src/python/bindings.rs`; reuses `managym/src/policy_input/{slabs,readings}.rs`). No change to `managym/__init__.pyi`, `Observation`, `ObservationBatch`, or `PackedScenes` wire layout.
- **Scene Python (`manabot/scene/input.py`, `manabot/scene/rows.py`):** `prepare_rows` delegates to `_ScenePreparer` (cached per `Vocabulary`); `PreparedScene` exposes `slab_type` for zero-copy grouped CUDA transfer in `manabot/backends/torch/arrays.py`. `manabot/scene/evaluation.py`, `manabot/scene/checkpoint.py`, and `manabot/training/state/training_setup.py` continue calling `prepare_rows` / `program_vocabulary` with zero API changes.
- **Torch backend (`manabot/backends/torch/scene_policy.py`, `manabot/backends/torch/packed_gru.py`, `manabot/backends/torch/collection.py`):** Chunked `packed_gru`, `F.embedding` gather helper, contiguous `SceneInference.card_bank`, `_score_graph` compilation hook, `max_nodes` bucketed bound for `attend_jagged`.
- **Training & evaluation (`experiments/tla_scene_throughput.py`, `experiments/reports/tla_scene_throughput.md`):** New L4 micro-bench + equal-time comparison experiment and report.
- **Unchanged consumers verified to keep working:** Scalar & vector evaluation (`manabot/scene/evaluation.py`), mixed Scene/v11 games (`tests/eval/test_vector_eval.py`), Academy Scene serving (`managym/policy.py`), v11 training/evaluation (`ActorCritic`), and checkpoint admission (`manabot/scene/checkpoint.py`).
- **Parallel tasks (zero-conflict design):** MTG-698 (card stats/types/evergreen columns) and MTG-699 (`w160l8+` scaling & Transformer encoder). Keeping `_ScenePreparer` column-driven and `ScenePolicy` parameter-invariant ensures clean merges; Pass 3 also spot-checks `w160l8` throughput for MTG-699.

## Absent and error states

- **Unadmitted program word or definition reference:** `_ScenePreparer` raises the exact same `ValueError("unadmitted Scene program word ...")` / `ValueError("unadmitted Scene definition reference ...")` as Python `Vocabulary.bind` / `expand_word`, so unreadable-game recovery (`GameOutcome="unreadable"`, `test_scene_trains_on_complete_tla_games`) behaves identically.
- **Empty optional tables:** Decisions with 0 runtime programs, 0 long (>2) programs, 0 card definitions, 0 edges of a given kind, or 0 nodes of a given kind (e.g. no `Effect` nodes) produce valid empty slices (`shape=(0, ...)`) in the slabs without divide-by-zero or empty-tensor CUDA errors.
- **`torch.compile` unavailable / non-CUDA / parity failure:** Compilation is strictly CUDA-only (CPU and MPS stay eager). If Inductor fails parity (`test_train_mode_collection_and_learner_agree_before_and_after_update` at `atol=2e-3` in BF16) or causes recompilations (`> 8` graph compilations over 10 updates), disable compiled training while retaining compiled inference (or revert compilation and record the exact failure in the report).
- **L4 capacity / lost rental:** Etude runs use rolling saves and `max_attempts=2` on smoke; if RunPod L4 stock is unavailable, fall back to configured Vast/Modal/other L4 provider (or L40S only for matched-pair comparisons where both Scene and v11 run on identical hardware) and record provider/host CPU model in the report.

## Operational boundary

- **Per-row throughput target (L4, `w64l2`, BF16, 16-stream TLA frontier):**
  - Baseline (pre-R14, `tla_scene_parity.md`): `7.84–7.97 ms/row` (`1.58×–1.98×` v11).
  - Target: **`≤ 4.5 ms/row`** and **`≤ 1.15×` v11** active time per row on matched L4 hosts (host prep `< 0.08 ms/row`, collection fwd `< 1.0 ms/row`, learner fwd `< 0.8 ms/row`, learner bwd `< 1.1 ms/row`).
- **Memory:** Peak CUDA VRAM `< 4 GiB` at `w64l2` (`< 10 GiB` at `w160l8` wide-batch spot check); host RSS flat across 400 updates (no growing slab/cache leak).
- **Numerics:** CPU bitwise/float32 parity `≤ 1e-6` before and after fused Adam; CUDA BF16 collection-vs-learner parity `≤ 2e-3` before and after fused Adam; `behavior_log_ratio_selected_abs_max ≤ 1e-2`; zero nonfinite steps.
- **Budget cap:** Whole Task paid spend **`≤ USD 18`** (well within the USD 25 autonomous cap):
  - Pass 1 L4 re-timing + CUDA profile (Scene + v11, 10 updates each): `≤ USD 1.50`
  - Pass 2/3 L4 optimization & `torch.compile` + wide-batch + `w160l8` ablation bench: `≤ USD 3.50`
  - Pass 4 Equal-time comparison (2 Scene + 2 v11 runs to u400/matched budget on L4 + 10-update smoke): `≤ USD 10.00`
  - Evaluation (64 held-out TLA deals): `$0` on local CPU/MPS (or `≤ USD 2.00` on `cpu32` if local wall time exceeds ~1 hour).

## Security and privacy

No authentication, credentials, outbound telemetry, untrusted user input, or deployment surfaces change. `lf security-review` is not required.

## Exclusions

- Adding explicit card stats, types, or evergreen columns to Scene nodes (MTG-698).
- Scaling Scene to `w160l8+` for full training or comparing Transformer vs GRU program encoders for playing strength (MTG-699) — Pass 3 only runs a cheap 5-update `w160l8` throughput spot check to verify our optimizations transfer to larger models.
- MLX `ScenePolicy`, Search rollouts, Scene history/events, or Academy `DecisionView` migration (MTG-700).
- Changing Scene's ontology, node/edge schema, checkpoint metadata, or RL algorithm hyperparameters (learning rate, damping, advantage filter).
- Changing v11's architecture or shared `damped_policy.py` (unless Pass 2 proves host prep remains a bottleneck).

## What goes

- **Replaced/removed in `manabot/scene/input.py`:** Per-scene Python `prepare_nodes` + `pack_nodes` + `ProgramRanges` hot path inside `prepare_rows` (replaced by Rust `_ScenePreparer`; `prepare_many`/`SceneInput` stays for probe/unit-test compatibility and cross-checking).
- **Replaced/removed in `manabot/backends/torch/scene_policy.py`:**
  - `SceneInference.printings: dict[int, Tensor]` and per-call `torch.stack` (replaced by contiguous `card_bank` tensor).
  - Unchunked `packed_gru` call in `encode_program_tokens` (replaced by 64-step chunked `packed_gru`).
  - Raw `tensor[idx]` reads of differentiable tables on CUDA (replaced by `gather_rows` using `F.embedding` under CUDA grad).
  - GPU-side `message_weights` / `log_count` recomputation on `PreparedScene` forwards (precomputed on host in Rust).
  - `node_lengths` tuple passed into CUDA `SceneBlock` forward (replaced by `num_games` + bucketed `max_nodes`).
- **Must survive unchanged:** Every existing `tests/model/test_scene*.py` and `tests/training/test_scene_self_play.py` behavior, existing saved Scene checkpoints (`experiments/reports/tla_scene_parity.md` digests), v11 checkpoints and replays, `scripts/public_api.py check`, `tests/test_package_boundaries.py`.

## Passes

### Pass 1: Re-time post-R14 Scene vs v11 on L4 and capture CUDA kernel profile *(de-risking pass — could prove assumptions wrong)*

- **What it builds:** A compact L4 profiling/timing harness in `experiments/tla_scene_throughput.py` that runs matched 10-update `w64l2` BF16 TLA runs for **post-R14 Scene** and **v11** on the **same L4 pod** (eliminating host variance), records per-row profiler phase medians (updates 2–10), captures a CUDA `torch.profiler` top-op breakdown (collection forward, learner forward, learner backward) plus `sdpa_receipt.json` (verifying FlashAttention dispatch on `multiplicity_keys` padded `head_dim=24`), and logs GPU utilization and peak VRAM.
- **What it proves/falsifies:**
  - Exact L4 speedup already achieved by R14 batched heads (`7.9 ms/row → ?`) vs matched v11 on the exact same GPU/CPU.
  - Exact split of remaining time between host prep (`prepare_rows`), H2D transfer (`on_device`), `packed_gru` forward/backward, `indexing_backward_kernel`, `SceneBlock` attention/message-passing kernels, and Python/CUDA launch overhead.
  - Confirms whether `multiplicity_keys` (`head_dim=24`) dispatches `_flash_attention_forward` on L4 or falls back to math/mem-efficient SDPA.
  - Re-ranks Passes 2–3 if the real CUDA flamegraph reveals an unexpected hotspot.

### Pass 2: Rust-native Scene host preparation + slab transfer + GPU kernel fixes

- **What it builds:**
  1. `managym/src/scene/prepare.rs` (`_ScenePreparer`) + contiguous dtype slabs (`slab_type` on `PreparedScene`), precomputed `forward_weight` / `reverse_weight` / `log_count`, and pre-bound static `card_bank`.
  2. Unit tests verifying bitwise/float32 equivalence (`≤ 1e-6`) between Rust `_ScenePreparer` and Python `prepare_many` across TLA rollout rows, empty edge/node/program/card edge cases, and unadmitted token/definition error parity.
  3. Chunked 64-step `packed_gru` (full BPTT), `F.embedding` CUDA gather helper (`gather_rows`), contiguous `SceneInference.card_bank`, and `max_nodes` bucketed bound (removing `node_lengths` tuple from CUDA `SceneBlock`).
  4. CPU + CUDA equivalence tests (`test_train_mode_collection_and_learner_agree_before_and_after_update`, `tests/model/test_scene*.py`, `tests/training/test_scene_self_play.py`, `scripts/public_api.py check`, `tests/test_package_boundaries.py`).
- **What it shows:** Local M4 Max host prep drops `> 10×`, and on L4 (same 10-update harness from Pass 1) host prep drops from `~0.88 ms/row` (coll) + `~1.35 ms/row` (lrn) to `< 0.08 ms/row`, `packed_gru` backward and `indexing_backward_kernel` time collapse, and reopened MTG-609 Scene checkpoints score identically.

### Pass 3: `torch.compile` for Scene graph trunk + L4 ablation & scaling bench

- **What it builds:**
  1. Instance-bound `torch.compile(..., backend="inductor", dynamic=True)` wrapper around `ScenePolicy._score_graph` on CUDA (separately toggleable for inference vs training during benching, keeping `state_dict()`, checkpoints, and `deepcopy(ema)` untouched).
  2. L4 ablation bench in `experiments/tla_scene_throughput.py` on one L4 pod (`≤ USD 3.50`) comparing:
     - Eager post-Pass-2 Scene vs compiled-inference vs compiled-full Scene on the 16-stream `w64l2` workload (measuring ms/row, compile count, warmup time, `sdpa_receipt.json`, `behavior_log_ratio_selected_abs_max`, and CUDA fused-Adam parity).
     - Matched wide-batch scaling arms (`streams=64, rows=64, mb=64` and `streams=128/256, rows=128/256, mb=128/256`) for both Scene and v11.
     - One 5-update `w160l8` Scene spot check (informing MTG-699).
  3. Promote every verified win (meets parity + zero recompile storm + net wall-time win) to Scene's default CUDA execution path.

### Pass 4: Equal-time comparison against v11 on L4 (64 held-out TLA deals) + report

- **What it builds:**
  1. Commit the opening prediction paragraph in `experiments/reports/tla_scene_throughput.md` before scoring: question, numeric prediction (equal-time H2H score, active-time ratio `≤ 1.15×` v11, and `native-v4` curve on 64 held-out deals), refuting result, and cost cap.
  2. Launch the paired L4 runs (`2 Scene seeds + 2 v11 seeds`, `w64l2` BF16, `checkpoint_every=25`, `400` updates or matched active-time budget so equal-time checkpoints exist within `≤ 5%` active time for every milestone) via Etude, verify clean rental deletion, and record exact launcher cost once.
  3. Evaluate all equal-time pairs, equal-update `u400` pairs, and `u100/u200/u300/u400` vs `native-v4` on **64 held-out TLA deals** (`held_out_deal(0..63)`, 256 crossed games per pair, Command-replayed, whole-deal 95% bootstrap intervals).
  4. Write the complete report in `experiments/reports/tla_scene_throughput.md` (before/after L4 phase table, `torch.compile` and wide-batch ablation table, equal-time and equal-update scores, held-out `native-v4` curves, replay/error/cutoff receipts, and launcher cost).

## Demo and acceptance check

**Local acceptance check (headless, runs after Pass 2/3 without a GPU):**
```bash
uv run python -m pytest -qs tests/model/test_scene_vector.py tests/model/test_scene_checkpoint.py tests/training/test_scene_self_play.py tests/test_package_boundaries.py && uv run python scripts/public_api.py check
```
Expected: all Scene preparation, checkpoint, parity, self-play, and boundary tests pass with zero warnings/errors, and `public_api.py check` reports zero surface changes.

**End-to-end L4 throughput & equal-time demo:**
```bash
uv run etude check experiments/tla_scene_throughput.py
uv run etude report experiments/tla_scene_throughput.py --source r2://manabot/jobs
```
Expected: `etude check` validates the benchmark and equal-time comparison jobs offline; the generated report and `experiments/reports/tla_scene_throughput.md` show:
1. Side-by-side L4 per-row phase timings (pre-R14 baseline → post-R14 → post-Rust-prep+kernels → post-`torch.compile` vs matched v11) with Scene `≤ 1.15×` v11 active time/row.
2. Equal-time and equal-update head-to-head scores and `native-v4` curves across 64 held-out TLA deals with 100% Command-replayed games, whole-deal 95% CIs, checkpoint digests, and total spend within cap.

## Done when

Derived from `ml-research` `GOAL.md` (verified playing strength and faster learning at declared cost) and MTG-697:

1. **Measured post-R14 and optimized L4 throughput against v11:** Matched single-pod L4 phase timings (encode, host prep, collection forward, learner forward, learner backward, whole active update in ms/retained row) and CUDA kernel/SDPA receipts are recorded for post-R14 Scene, optimized Scene, and v11 on the same 16-stream TLA workload, plus wide-batch (`64–256`) and `w160l8` spot-check timings.
2. **Throughput gap closed:** Optimized Scene achieves **`≤ 1.15×` v11** active training time per retained row on matched L4 hardware (or, if a hard architectural floor remains after closing host prep, `packed_gru`, `F.embedding`, and `torch.compile`, that floor is pinpointed to specific CUDA kernels with measured ms/row).
3. **Behavior-preserving parity:** Existing Scene checkpoints reopen and score identically within float32/BF16 tolerance; CUDA BF16 collection-vs-learner parity (`atol=2e-3`) holds before and after fused Adam; zero nonfinite steps or unreadable-game regressions.
4. **Equal-time comparison on 50+ held-out TLA deals:** Fresh paired L4 Scene and v11 runs with `checkpoint_every=25` are scored at equal active training time (`≤ 5%` time gap), equal updates (`u400`), and against `native-v4` across **64 held-out TLA deals** (256 crossed games per pair), with 100% valid Command replays and whole-deal 95% bootstrap intervals in `experiments/reports/tla_scene_throughput.md`.
5. **Clean integration:** `scripts/public_api.py check`, `tests/test_package_boundaries.py`, and the Scene unit/integration suites pass, with zero representation/schema changes that conflict with MTG-698 or MTG-699, and total rental spend recorded once within the USD 18 cap.
