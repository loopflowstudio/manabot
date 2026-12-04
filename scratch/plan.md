# MTG-697: Optimize Scene L4 training throughput and run an equal-time comparison against v11

## Outcome

Scene (`w64l2`, BF16 on NVIDIA L4) closes its per-row training throughput gap against v11 on the same TLA frontier workload through strictly behavior-preserving systems and kernel optimizations (no representation, weight, or checkpoint-format changes, so parallel sibling tasks MTG-698 and MTG-699 merge cleanly):

- **Matched L4 throughput:** Post-R14 Scene is re-timed and kernel-profiled on L4 against v11 on the identical 16-stream TLA workload (and probed at 64–256-row execution chunks plus a `w160l8` spot check for MTG-699). Optimized Scene reduces warm median active time per retained row from the pre-R14 rental baseline (`7.971` / `7.835 ms/row` against v11 `3.664` / `4.261`, i.e. **`2.18×` / `1.84×`** per row, different hosts; the `1.98×`/`1.58×` figures are total active seconds to u400, a different quantity) to **`≤ 1.15×` v11 on the same host** (targeting **`≤ 4.5 ms/row`** at 16 streams). Old rental figures are labelled historical; the before/after comparison re-times the old scorer on the same L4.
- **Equal-time playing-strength readout:** A fresh paired L4 comparison (2 Scene seeds + 2 v11 seeds, the unchanged 16-stream recipe, dense raw milestones) scores Scene against v11 at equal active training time (anchored on v11 `u200`/`u400`), equal updates (`u400`), and against `native-v4` across **64 frozen deck-disjoint held-out TLA deals** (256 crossed games per pair, Command-replayed), published in `experiments/reports/tla_scene_throughput.md`.
- **Zero compatibility or API regressions:** Existing Scene checkpoints load and score identically (within float32/BF16 numerical tolerance), train-mode collection and learner forwards agree before and after fused Adam, and `scripts/public_api.py check` plus package-boundary tests stay green. The Scene writing layout (node columns) is frozen for this study.

## Review targets

From the concept review at `7ab41bf4e` (`scratch/concept-review.html`). The next pass must make each of these checkably true:

1. **Deck-disjoint deal list is frozen in the experiment before any scoring.** `experiments/tla_scene_throughput.py` declares the 64 held-out pairs as explicit ordered indices `0..73` minus `{5, 6, 8, 15, 26, 27, 30, 35, 38, 49}`, records the corpus digest (prefix `fcf307a50640`), the training roster (`tla_frontier.corpus()`), and stages `corpus_input()` with the evaluation job. A test asserts no selected main deck has the same card counts as any training main deck. Every checkpoint, seed and `native-v4` panel uses this one list with seed-specific seatings; local workers pin Torch CPU float32 for every matchup (never the `eval/batch_play.py:170` auto-selector routing v11 to MLX).
2. **Three quantities, three denominators.** The report and harness keep (a) same-host warm median ms per retained row (16 streams) for the `≤ 1.15×` target, (b) cumulative `Counts.training_seconds` at each raw checkpoint for strength pairing, (c) launcher spend recorded once against the USD 18 cap.
3. **Equal-time pairing is predeclared and admissible.** Anchors are v11 `u200` and `u400`; raw milestones export densely (start at every 5 updates, size from the smoke); Scene trains through `u400` and the needed time within cap; a pair is admitted only when `0.95 × budget ≤ partner seconds ≤ budget`; an unreached milestone is reported missing; no weight interpolation or score-based selection.
4. **The 16-stream learning recipe is the only strength arm.** Strength runs keep `streams=16`, 16-row execution chunks and original logical minibatches (`learning.minibatch_rows=None`). 64–256-row and `w160l8` settings appear only as throughput probes reporting rows per forward, optimizer steps, cold compile and warm ms/row.
5. **Timing is same-host, serial, alternating.** Each paired timing comparison runs both arms serially on one physical L4, alternating order, recording settings/host/row counts; unprofiled complete updates are timed separately from the CUDA trace; before/after kernel attribution replays identical retained decisions and weights. Nested timers are never summed.
6. **One production Scene preparer.** If native preparation ships, the same owner prepares selected-row programs *and* printing-only cache misses (`ScenePolicy.encode_printings` → `prepare_card_batch`); definition expansion has one owner preserving original token-span boundaries and the ancestor-cycle marker (`scene/input.py:63,239`); it accepts `SceneRows.select/concatenate` selections including repeated rows from another packed batch; interning scratch is per call.
7. **Transfer describes storage.** Each private prepared layout names its Python-owned extra arrays (empty for an all-slab Scene batch) and buffer owner in `backends/torch/arrays.py`, with no v11 `memory`/`belief` fields added to Scene; dense leaves stay distinct from CPU metadata (GRU sizes); the copy/byte counters show one copy per occupied slab.
8. **Kernels shared with v11; compiled scoring bound to actual weights.** The repeated-index gather reuses `SemanticCardEncoder.lookup` (`backends/torch/semantic_cards.py:186`); chunked recurrence shares chunk boundary/state propagation with v11 (v11 keeps completed suffixes, Scene per-token outputs) with a test that a span after step 64 gets gradients to earlier tokens; MPS keeps its single-call path. Compiled scoring takes the module as an explicit argument (or execution state is attached after each clone), never the `__deepcopy__ → None` wrapper from `tla_aligned_bf16.py:401-409`; tests cover EMA (`loops/self_play.py:688`) and reopened raw forwards, eager vs compiled outputs and gradients on the same weights, and the jagged bound clamped to the packed token count including a short last chunk. A contiguous printing bank ships only if measured repeated hits pay for it.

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
  - **Review correction (`7ab41bf4e`):** Gate this on the Pass 1 L4 trace — build it only if host prep is a measured bottleneck there. The preparer must also own printing-only cache misses (`ScenePolicy.encode_printings` → `prepare_card_batch`), so there is one production packing path. Do **not** feed it the already-expanded `Vocabulary.card_bank` and re-expand: that reinterprets the ancestor-cycle marker. One owner expands definitions and keeps the original token-span boundaries. It accepts `SceneRows.select/concatenate` selections (repeated rows, mixed owners) because scalar and vector evaluation both go through `SceneSpec.prepare`.
  - **Transfer (review correction):** Adding only `slab_type` to `PreparedScene` fails (`'PreparedScene' object has no attribute 'memory'`) because `arrays.py:199-207` assumes v11's `(programs, memory, belief)` extras. Let each private prepared layout name its own extras and buffer owner instead of adding v11 fields to Scene.

### 2. GPU forward/backward kernel optimizations in `manabot/backends/torch/scene_policy.py`

1. **Chunked `packed_gru` (64-step chunks, full BPTT):** Add a 64-step chunking helper in `manabot/backends/torch/packed_gru.py` (or inside `ScenePolicy.encode_program_tokens`) that returns the exact concatenated packed step outputs `[N, H]` across chunks by threading `state[:batch[0]]` across chunk boundaries, matching `SemanticCardEncoder._encode_programs` (`semantic_cards.py:161-184`). Exact math on CPU (`atol=1e-6`), removes the 622-step cuDNN packed-backward slice-copy penalty on CUDA.
2. **`F.embedding` for differentiable repeated-index gathers on CUDA:** Route all repeated-index reads of differentiable tables (`programs[printed_text]`, `programs[node_text]`, `programs[edge_span]`, `programs[edge_label]`, `programs[edge_literal]`, `programs[printed.text]`, `state[edges.source]`, `state[edges.target]`, and `readout` node/binding gathers) through a shared `gather_rows(table, index)` helper using `F.embedding(index, table)` when `table.is_cuda and torch.is_grad_enabled() and table.requires_grad`, else `table[index]`.
3. **Contiguous `SceneInference` printing bank:** Replace `self.printings: dict[int, Tensor]` + `torch.stack(...)` with a lazily populated contiguous `[len(vocabulary.printed), width]` GPU tensor (`self.card_bank`) and a boolean/host cached set. Cache misses call `self.policy.encode_printings(missing)` (preserving the exact lazy-miss contract tested in `test_train_mode_collection_and_learner_agree_before_and_after_update`) and scatter into `self.card_bank`; hits execute a single `self.card_bank.index_select(0, card_ids)` with zero Python list or `torch.stack`.
4. **Host-precomputed graph weights + `torch.compile` on CUDA graph body:**
   - Move `message_weights` (`forward_weight`, `reverse_weight`) and `log_count` onto `SceneBatch` (computed in Rust during prep; `encode_batch` keeps fallback computation only if a test constructs `SceneBatch` via `pack_nodes`).
   - Refactor `ScenePolicy` so `encode_programs` (eager cuDNN chunked `packed_gru` + `pool_programs` + `card_bank`) produces `programs`, and a clean `_score_graph(graph, programs)` method runs `encode_nodes` → edge bindings → `SceneBlock` × depth → `readout` using `num_games: int` and bucketed `max_nodes: int` (no `node_lengths` tuple on CUDA).
   - Enable `torch.compile(..., backend="inductor", dynamic=True)` on `_score_graph` for CUDA training/collection via an instance-dict wrapper (matching `experiments/tla_aligned_bf16.py:389-409` so `named_parameters()`, `state_dict()`, checkpoints, and `deepcopy(ema)` remain untouched). Gate separate inference vs training compile flags during Pass 3 ablation so if compiled backward regresses or fails parity, compiled inference still ships independently.
   - Verify `multiplicity_keys` under Inductor (or write directly into a single preallocated `[L, H, padded]` tensor if eager/compiled profiling shows `cat`+`pad` overhead) and record a CUDA `sdpa_receipt.json` confirming `_flash_attention_forward` (`bf16`) across all blocks.

**Review corrections to §2 (`7ab41bf4e`):** (1) and (2) share code with v11 rather than adding parallel helpers: `SemanticCardEncoder.lookup` already is the repeated-index gather (row 0 still gets gradients); the chunk boundary/state threading becomes one helper both encoders call. (3) The contiguous bank is conditional on measured hit reuse — a fresh `SceneInference` scope owns new vectors after Adam or restore. (4) The `tla_aligned_bf16.py` `_CompiledBody.__deepcopy__ → None` trick leaves the EMA copy (`deepcopy(agent)` at `loops/self_play.py:688`) with a non-callable attribute (reproduced); compile a function that takes the scoring module explicitly. Head width 24 flash dispatch, host-side degree weights and any residual architectural floor are hypotheses the Pass 1 profile resolves.

### 3. Keep shared `damped_policy.py` untouched unless Pass 2 shows prep still stalls GPU *(choice made for review)*

- **Chosen:** Do NOT add background prefetching to shared `manabot/training/updates/damped_policy.py` unless Pass 2 L4 profiling shows Scene host prep still exceeds `5%` of active update time.
- **Rationale:** Rust preparation is expected to drop learner prep from `~1.35 ms/row` to `< 0.05 ms/row` (<2% of update). Keeping `damped_policy.py` untouched avoids the shared-training CUDA+MLX paired benchmarking requirement and keeps v11's update loop byte-for-byte unchanged.
- **Passed over:** Enabling `AdmittedRollout.minibatches` prefetching in `damped_policy.py` up front.

### 4. Equal-time comparison design (`experiments/tla_scene_throughput.py`) *(revised after review; marked for review)*

- **Training:** `frontier.train_input_comparison` for both arms (BF16 CUDA, live-token v11, current-self play, both seats, complete games, common schedule, open decklists) on `tla_frontier.corpus()`. **2 fresh Scene + 2 fresh v11 seeds**, same commit, same L4 class, **unchanged 16-stream recipe** (`streams=16`, 16-row chunks, `learning.minibatch_rows=None`). Raw milestone exports dense (start every 5 updates; size from the smoke). Scene trains through `u400` and whatever extra time equal-time pairing needs, within cap.
  - *Passed over:* promoting a matched wider setting (`streams=64`, `minibatch_rows=64`) for both arms. It changes games per iteration, selection groups and the Adam schedule — a different learning question outside the behavior-preserving scope. Wider settings stay throughput probes.
- **Equal time:** anchors are v11 `u200`/`u400` cumulative `Counts.training_seconds`; the Scene partner is the latest raw checkpoint with `0.95 × budget ≤ seconds ≤ budget`; a missing partner is reported missing. (A 25-update grid can leave 8% unused even at near-equal speed, hence the dense export; `tla_control.comparable_time`'s 15% and `checkpoint_hours`' wall timestamps are not used.) If Scene turns out faster, the anchors still stay on v11.
- **Evaluation:** 64 frozen deck-disjoint held-out deals — `held_out_deal(i)` for `i in 0..73` minus `{5, 6, 8, 15, 26, 27, 30, 35, 38, 49}` (128 distinct main decks, 0 exact main-deck overlaps with the training roster; the first 64 indices had 11 overlaps across 10 deals). Corpus digest prefix `fcf307a50640`, `corpus_input()` staged with the eval job. Closed decklists, Torch CPU float32 pinned for every matchup, Command-replayed, 256 crossed games per matchup.
  1. Equal-time H2H at v11 `u200`/`u400` anchors, per seed pair.
  2. Equal-update H2H: Scene `u400` vs v11 `u400`, per seed pair.
  3. `native-v4` curve at `u100/u200/u300/u400` and the equal-time partners, seed-specific seatings, same deals.
- **Reporting:** attempted/valid/replayed/cutoff games per matchup; whole-deal bootstrap (64 deals) per seed pair with both seed outcomes shown — the interval is conditional on the trained pairs, not across training seeds. Raw checkpoint digests recorded.
- *Passed over:* reusing R11 v11 controls (50-update grid, other hosts) and the plain first-64 split (training-deck overlap).

## Source of truth

- **Prepared input contract:** `PreparedScene` / `SceneBatch` / `ProgramTable` in `manabot/scene/input.py` and native flat tables in `managym/src/scene/packed.rs`.
- **Model & checkpoint contract:** `ScenePolicy` (`manabot/backends/torch/scene_policy.py`) and `scene_architecture()` (`manabot/scene/checkpoint.py`) — parameter names, shapes, and architecture receipt remain invariant.
- **Throughput & strength evidence:** Etude run records (`training_seconds`, profiler phase medians per retained row, `sdpa_receipt.json`) and Command-replayed Etude evaluation tables on the 64 frozen deck-disjoint deals (`held_out_deal(i)` for `i in 0..73` excluding `{5, 6, 8, 15, 26, 27, 30, 35, 38, 49}`).
- **Pre-implementation docs:**
  - `experiments/reports/tla_scene_throughput.md` — pre-registered opening paragraph (question, ≤ 1.15× same-host throughput prediction, refuting result, exploratory equal-time playing-strength framing, confounds, USD 18 cap), Timing/Training/Scoring protocol (matched seeds `60903`/`60904`, smoke `60901`), and `etude check`/`etude report` commands.
  - `manabot/backends/README.md` — documents shared 64-step chunked `packed_gru` recurrence and `SemanticCardEncoder.lookup` repeated-index gathers across v11 and Scene.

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
  - Baseline (pre-R14 rentals, historical, `tla_scene_parity.md`): `7.835–7.971 ms/row` warm median (`1.84×–2.18×` v11 per row, different hosts).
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

- Reopening old pilots across a Scene representation change: the writing layout is frozen here (`scene/checkpoint.py:113` checks exact columns); a column-driven preparer accepting wider layouts is MTG-698's compatibility design.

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

### Pass 1a: Freeze evaluation — `8b57f7bb9` declares the 64 deck-disjoint deals, raw milestone jobs, equal-time admission, and Torch CPU scoring. The local smoke reopened raw u1 and replayed all four legs of one deal.

### Pass 1b: Same-host timing harness — `4d58d6616` added the single-L4 job, paired retained-row traces, and wide probes. CPU smoke passed.

### Pass 1c: Same-host L4 timing — `tla_scene_throughput/timing@60901` on `01c7b73f35e3` delivered all 13 readings and three digest-verified CUDA traces. The L4 fused-Adam parity test and paired Scene trace parity passed. The [experiment report](../experiments/reports/tla_scene_throughput.md) records timings, spend, and rental cleanup.

### Realign before changing the runtime

The ordered optimization passes assumed post-R14 Scene was slower than v11
at the matched setting. On one L4, eager post-R14 Scene measured **3.202
ms/row**, versus **4.431** pre-R14 and **3.824** for v11. The post-R14 ratio
of **0.837×** clears the 1.15× target in both block orders. The historical
cross-host gap cannot justify optimizing the measured strength recipe.

1. Proceed to review and realign the remaining passes around equal-time
   strength on the existing 16-stream recipe. Use the 10-update L4 smoke to
   size Scene's endpoint and raw milestone spacing. Matched active medians
   of 11.35 and 13.55 seconds per update suggest planning capacity for about
   478 Scene updates to reach the v11 u400 anchor. The smoke and actual
   checkpoint times govern seating. No strength runs or strength scores exist.
2. If review retains an optimization pass, prioritize native preparation.
   Collection preparation is 0.389 ms/row, and preparation alone took 0.381
   ms/row in the separate 16-row learner trace. Keep the single-owner and
   exact parity requirements. Scene already transfers its batch in three
   copies. Evaluate packing and transfer together with the preparer.
3. Probe shared chunked GRU next for wider execution chunks. Current cuDNN
   recurrent backward cost was 1.295 ms exclusive device time per 16-row
   trace, compared with 0.218 ms in indexed updates. Repeated-index gathers
   and compiled scoring need a measured end-to-end win before promotion.
   Keep printing-bank and graph-degree changes conditional on their own
   measurements. The collected profiles cover the learner, with flash
   dispatch at width 16. Collection kernel attribution and width-20/24
   dispatch remain open.

Passes 2 and 3 below are the original implementation order, pending review.

### Pass 2: Fix the measured bottlenecks (shared kernels, preparer if justified, transfer)

- Use `timing.json` and `profiles/*/sdpa_receipt.json` from Pass 1c as the baseline for any optimization retained after review.
- Chunked recurrence and repeated-index gather shared with v11 (target 8); native preparer as the single production owner if Pass 1 justifies it (target 6); per-layout transfer extras (target 7); contiguous printing bank only if measured. Equivalence tests: Rust vs Python reference math (`≤ 1e-6`), error parity for unadmitted words/definitions, empty tables, post-64-step span gradients, `test_train_mode_collection_and_learner_agree_before_and_after_update`, MTG-609 checkpoint rescoring, public API and boundaries. L4 re-time with the Pass 1 harness.

### Pass 3: `torch.compile` for the Scene graph trunk

- Compile a function taking the scoring module explicitly (target 8), CUDA only, inference and training separately toggleable; verify EMA and reopened forwards, eager vs compiled outputs and gradients, compile counts, SDPA dispatch, amortized time. Promote only verified net wins. `≤ USD 3.50` with Pass 2's L4 time.

### Pass 4: Equal-time runs, scoring and report

- Smoke, then 2+2 seeds per §4; verify rental deletion; record launcher cost once. Score per §4 on the frozen 64 deals. Report: same-host phase table (historical figures labelled), compile/probe table, equal-time/equal-update scores, `native-v4` curves, replay/error/cutoff receipts, cost. `≤ USD 10` training, eval local CPU float32 (or `≤ USD 2` on `cpu32`).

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
2. **Throughput gap closed:** Optimized Scene achieves **`≤ 1.15×` v11** warm median active time per retained row at 16 streams on the same physical L4 (or, if a hard architectural floor remains after closing host prep, `packed_gru`, `F.embedding`, and `torch.compile`, that floor is pinpointed to specific CUDA kernels with measured ms/row).
3. **Behavior-preserving parity:** Existing Scene checkpoints reopen and score identically within float32/BF16 tolerance; CUDA BF16 collection-vs-learner parity (`atol=2e-3`) holds before and after fused Adam; zero nonfinite steps or unreadable-game regressions.
4. **Equal-time comparison on 50+ held-out TLA deals:** Fresh paired L4 Scene and v11 runs on the unchanged 16-stream recipe with dense raw milestones are scored at equal active training time (v11 `u200`/`u400` anchors, one-sided 5% window), equal updates (`u400`), and against `native-v4` across **64 frozen deck-disjoint held-out TLA deals** (256 crossed games per pair), with 100% valid Command replays and whole-deal 95% bootstrap intervals in `experiments/reports/tla_scene_throughput.md`.
5. **Clean integration:** `scripts/public_api.py check`, `tests/test_package_boundaries.py`, and the Scene unit/integration suites pass, with zero representation/schema changes that conflict with MTG-698 or MTG-699, and total rental spend recorded once within the USD 18 cap.

## Deferred findings

Head-width-24 flash dispatch, the value of host-side degree weights, and
collection printing-cache behavior remain unmeasured. The matched eager run
cleared the throughput target without isolating those costs.

## Open questions for review (headless choices)

The review asked the experiment owner three questions; this run took the recommended answer for each, reversible until scoring starts:
1. Adopt the 64 verified deck-disjoint pairs for every strength panel (replaces 10 of the original first-64 pairs before any outcome is scored).
2. Keep the 16-stream recipe as the only strength comparison; wider settings are throughput probes.
3. Anchor equal time on v11 `u200`/`u400` with the one-sided 5% window and dense raw milestones, even if Scene becomes faster.
4. Frame the equal-time/equal-update playing-strength comparison as exploratory while keeping the ≤ 1.15× same-host per-row throughput ratio and numerical parity as the falsifiable prediction (no representation or learning-rule changes are made), using fresh matched seeds `60903`/`60904` (smoke `60901`).
