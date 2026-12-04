# CUDA self-play forward compilation

This experiment evaluates `torch.compile(backend="inductor", dynamic=True)` on `ActorCritic._forward_distribution_body` for CUDA self-play training with 256-row optimizer minibatches and Rust host preparation, targeting 400–2,000+ update runs on medium (~1M) to large (50M+) parameter models.

**Enable Inductor compilation by default for CUDA training and cached CUDA evaluation.** Across 0.97M to 56.17M parameters on a dedicated L4, the integrated implementation (`manabot/backends/torch/compile.py`, `compile_cache.py`, `Learner(..., compile_forward=True)`, `runtime.prepare_teacher`, and `agent_loader.load_torch_policy` on CUDA) delivers **1.30×–1.75× steady-state speedup** with **zero rejected or skipped steps** and flat CUDA VRAM. Speedup grows with model size and crossover arrives within 11–41 updates, saving **0.7–4.0 hours per 400-update run** and **3.7–20.6 hours per 2,000-update run** on an L4 (with larger relative gains expected on faster GPUs such as L40S and G4). CPU, MPS, and debug forwards remain eager; `eager_forward()` and `MANABOT_TORCH_COMPILE=0` select eager explicitly.

### Two-tier portable Inductor cache (`manabot/backends/torch/compile_cache.py`)

To amortize cold compilation across machines, restarts, and entry points (training and evaluation) without keeping idle GPUs alive, `compile_cache.py` wraps PyTorch's portable MegaCache (`torch.compiler.save_cache_artifacts` / `load_cache_artifacts`) in a SHA-256-verified envelope across two tiers:
- **Local machine-wide disk cache:** `~/.cache/manabot/torch-compile/` (or `MANABOT_COMPILE_CACHE_DIR`), shared across processes, exits, and entry points.
- **Shared R2 cache:** `r2://manabot/cache/torch-compile` when R2 credentials are present (or `MANABOT_COMPILE_CACHE_URI`). First use on a fresh machine downloads from R2 and persists atomically to local disk so all later processes hit local disk directly; misses compile once, save atomically locally, and best-effort publish to R2 (monotonic artifact-count updates at exit; non-fatal on R2 errors).
- **Automatic invalidation:** every cache key hashes schema version, Python/Torch/CUDA/Triton versions, GPU capability + SKU name, precision + TF32 state, execution mode (`train` / `eval` / `inference`), model + observation configs, `bucketed_shapes` + `live_tokens`, catalog/reading widths, and the SHA-256 of all Torch forward source files on disk. Different checkpoint weights, seeds, and decks reuse the same cache key. Set `MANABOT_COMPILE_CACHE=0` for cold-cache benchmarks.

## Integrated scale benchmark (0.97M – 56.17M parameters)

Run `tla_compile/integrated-scale@0` at frozen commit `525d7d658dd3` compared the integrated CUDA training default against `eager_forward()` across four model sizes on RunPod L4 `mtg689-l4-48faea591bd5` (CPython 3.13, Torch `2.15.0+cu132`, Triton `3.9.0`, seed `40901`, 8 updates per cell, fresh process and cold compiler cache per cell, default Inductor thread cap of 4). All 8/8 benchmark cells completed with zero rejected and zero skipped steps. Receipts are under `r2://manabot/jobs/tla_compile/integrated-scale@0/out/`. Etude confirmed deletion of the L4 and reported approximately USD 0.84.

| Size | Architecture | Params | Precision | Eager u3–8 (s/u) | Compiled u3–8 (s/u) | Speedup | Games/h (E → C) | Inf. u3–8 (E → C) | Learn u3–8 (E → C) | Compile u1–2 overhead | Crossover | 400u / 2,000u saved | Peak VRAM (E → C) | Peak RSS (E → C) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small` | `w64l4` (4×16, FFN 256) | 0.97M | float32 | 24.17 | **17.31** | **1.40×** | 38,253 → **53,437** | 10.25 → **4.48 s** | 5.67 → **5.00 s** | +267 s | ~u41 | 0.69 h / 3.74 h | 1.24 → 1.16 GiB | 3.08 → 6.68 GiB |
| `v2` | `w160l8` (5×32, FFN 1280) | 6.87M | bf16 | 37.64 | **29.05** | **1.30×** | 24,662 → **32,038** | 12.67 → **4.94 s** | 17.70 → **16.87 s** | +263 s | ~u33 | 0.88 h / 4.70 h | 2.58 → 2.66 GiB | 3.30 → 7.01 GiB |
| `v3` | `w384l8` (6×64, FFN 1536) | 25.35M | bf16 | 52.99 | **34.14** | **1.55×** | 17,403 → **27,065** | 22.13 → **8.59 s** | 22.89 → **17.41 s** | +289 s | ~u17 | 2.01 h / 10.39 h | 6.61 → 6.14 GiB | 3.62 → 6.96 GiB |
| `large` | `w512l12` (8×64, FFN 2048) | 56.17M | bf16 | 86.81 | **49.65** | **1.75×** | 10,643 → **18,611** | 35.85 → **13.23 s** | 37.68 → **28.09 s** | +346 s | ~u11 | 4.03 h / 20.55 h | 10.15 → 10.50 GiB | 5.86 → 7.55 GiB |

Notes on the integrated scale run:
- `v2` continued warming through u3–5 (`42.9, 31.6, 30.3 s/u`) and settled to `25.2, 22.5, 21.7 s/u` on u6–8 (versus eager `37.9, 34.5, 32.4 s/u`, ~1.5×–1.6× late-window speedup).
- Wrapping `packed_gru` / `packed_gru_schedule`, `SemanticCardEncoder._encode_programs`, and `DecisionMemory._encode_gru` with `@torch.compiler.disable` plus caching compiled callables separately for `grad_enabled=False` and `grad_enabled=True` eliminated all `packed_gru`, `records.py`, and `facts.py` recompile-limit hits (down from 4–5 functions hitting `recompile_limit=8` in the earlier monkeypatch run to 1), cutting `v3` u1–2 cold startup from 417–478 s to **387 s** and improving `v3` u3–8 steady state from 36.1–42.2 s/u to **34.14 s/u**.
- Peak summed process-tree RSS remained 6.68–7.55 GiB across all four sizes (well under the 24 GiB two-slot limit), and peak reserved VRAM stayed within ±0.5 GiB of eager (`large` 56.17M peaked at 9.62 GiB allocated / 10.50 GiB reserved with `learner_rows=256`).
- After the 8 benchmark cells completed, the trailing `verify_cuda_features` helper failed in its eager update 1 because its synthetic `max_decision_reference_details=512` capacity was too small for a TLA deck (`705 > 512`); the capacity has been raised to `2048`, and GRU decision-memory + `exact-quota` + EMA + continuation resume contracts are verified by `tests/model/test_torch_compile.py`.

## Earlier monkeypatch measurements and fixed-row numerics

Before integrating first-class support in `manabot/backends/torch/`, two preliminary L4 runs measured the raw `patch.object(ActorCritic, "_forward_distribution_body", ...)` prototype and fixed-input numerical differences (total prior spend ~$1.84 across Colab and RunPod, keeping cumulative MTG-689 spend at ~$2.68 of the USD 10 approval):

### Preliminary solo timing (`tla_compile/solo-timing@0`)

Frozen commit `86765084374102714a740276f7fdec6accaa6d4d`, RunPod L4 `mtg689-l4-8d236262746c` (~USD 1.61). Receipts under `r2://manabot/jobs/tla_compile/solo-timing@0/`.

| Model | Seed | Cell | Execution | u1–2 active s | u3–8 active s/update | u3–8 games/active h | u1–8 active s | Elapsed s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| v3 | 40901 | 1 | Eager | 102.9 | 55.79 | 16,563 | 437.6 | 454.9 |
| v3 | 40901 | 2 | Inductor | 448.7 | 36.06 | 25,691 | 665.1 | 689.9 |
| v3 | 40901 | 3 | Inductor | 416.7 | 36.90 | 25,042 | 638.1 | 662.1 |
| v3 | 40901 | 4 | Eager | 98.0 | 58.55 | 15,761 | 449.3 | 466.4 |
| v3 | 40902 | 1 | Eager | 104.0 | 54.83 | 16,863 | 433.0 | 452.2 |
| v3 | 40902 | 2 | Inductor | 477.9 | 35.94 | 25,740 | 693.6 | 717.5 |
| v3 | 40902 | 3 | Inductor | 465.3 | 42.21 | 21,905 | 718.6 | 742.2 |
| v3 | 40902 | 4 | Eager | 105.1 | 51.46 | 17,909 | 413.8 | 430.0 |
| v2 | 40901 | 1 | Eager | 85.7 | 42.04 | 22,136 | 337.9 | 349.3 |
| v2 | 40901 | 2 | Inductor | 414.8 | 121.92 | 7,618 | 1,146.3 | 1,170.9 |
| v2 | 40901 | 3 | Inductor | 422.5 | 43.56 | 21,309 | 683.9 | 737.8 |
| v2 | 40901 | 4 | Eager | 84.6 | 40.05 | 23,114 | 324.9 | 335.8 |
| v2 | 40902 | 1 | Eager | 87.1 | 44.28 | 20,949 | 352.8 | 366.2 |
| v2 | 40902 | 2 | Inductor | 403.9 | 39.70 | 23,289 | 642.1 | 672.4 |
| v2 | 40902 | 3 | Inductor | 391.2 | 45.76 | 20,295 | 665.8 | 689.4 |
| v2 | 40902 | 4 | Eager, stopped | 84.4 |  |  |  | 1,265.2 |

All 28 completed sampled journals from the eight `v3` timing cells replayed to their recorded final state and winner through `managym.replay.walk`. That run's Dynamo recompile logs exposed the `packed_gru` `len(sizes)` and `grad_mode` recompile storms resolved in the integrated implementation.

### Same-row v3 numerical check (`tla_compile/v3-parity-rerun@40901`)

Frozen commit `4cd8e2b30fd3`, RunPod L4 `mtg689-l4-b18aeb67576f` (~USD 0.08; `parity.json` SHA-256 `db34665575d517521a1bc3d192d5fa864325bc43bce6e5b600a7ba87b4f0e2fa`). Both arms preserved exact legal action masks, produced finite logits/values/gradients, completed the clipped Adam step with zero skipped or rejected steps, and replayed all four completed capture journals (1,242 actions). Differences are small BF16 kernel-fusion rounding:

| Maximum absolute difference (BF16 v3) | Input rows | Eager repeat | Inductor vs. eager |
|---|---:|---:|---:|
| Collection call 0 legal logits | 256 | 0 | 0 |
| Collection call 31 legal logits | 256 | 0 | 7.63e-5 |
| Collection call 127 legal logits | 228 | 0 | 9.16e-5 |
| Collection critic outputs (3 calls) | 740 | 0 | 3.91e-3 |
| Learner legal logits | 256 | 0 | 7.63e-5 |
| Learner critic outputs | 256 | 0 | 3.91e-3 |
| Learner selected-action log ratios | 256 | 0 | 4.58e-5 |
| Learner unclipped gradient elements | 256 | 0 | 2.07e-3 |
| Learner minibatch loss | 256 | 0 | 2.95e-5 |

See the [comparison plan](../../scratch/plan.md) and the [historical timing receipts](tla_aligned_bf16.md).
