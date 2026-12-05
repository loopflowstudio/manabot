# CUDA self-play forward compilation

**Decision: Promote `torch.compile(backend="inductor", dynamic=True)` as the CUDA training default.**

Target workload: 400–2,000+ update runs on medium (~1M) to large (50M+) parameter models on CUDA (including L40S and G4). Slight BF16 Inductor fusion rounding (`7.6e-5` logits, `3.9e-3` critic, `2.1e-3` unclipped grad, `4.6e-5` log-ratio) is acceptable.

## Implemented integration (`manabot/backends/torch/`)

- [manabot/backends/torch/compile.py](../../../manabot/backends/torch/compile.py) & [manabot/backends/torch/compile_cache.py](../../../manabot/backends/torch/compile_cache.py): per-module `WeakKeyDictionary` cache of compiled `type(agent)._forward_distribution_body` split by execution mode, backed by a two-tier portable MegaCache (`~/.cache/manabot/torch-compile/` + `r2://manabot/cache/torch-compile`) with SHA-256-verified envelopes, atomic writes, and automatic invalidation on version, GPU SKU, precision, model/observation config, layout, catalog/readings, and forward source bytes. Keeps `state_dict()`, `deepcopy(ema)`, optimizer parameter identities, checkpoint export/reload, continuation resume, and `PolicyInference` guards untouched. Caps default Inductor compile workers at 4 unless `TORCHINDUCTOR_COMPILE_THREADS` is set. Provides `eager_forward()`, `MANABOT_TORCH_COMPILE=0`, and `MANABOT_COMPILE_CACHE=0`.
- [manabot/backends/torch/policy.py](../../../manabot/backends/torch/policy.py), [manabot/backends/torch/learner.py](../../../manabot/backends/torch/learner.py), [manabot/backends/torch/runtime.py](../../../manabot/backends/torch/runtime.py), & [manabot/eval/agent_loader.py](../../../manabot/eval/agent_loader.py): `Learner(..., compile_forward=True)`, `prepare_teacher(..., compile_forward=True)`, and `load_torch_policy(..., device="cuda")` enable `_compile_forward` on CUDA only (covering student, EMA, kickstarting teacher, and CUDA eval). CPU, MPS, and `debug=True` stay eager. Published API (`scripts/public_api.py check`) is unchanged.
- [manabot/backends/torch/packed_gru.py](../../../manabot/backends/torch/packed_gru.py), `facts.py`, `records.py`, `semantic_cards.py`, `decision_memory.py`: `@torch.compiler.disable` around `packed_gru` / `packed_gru_schedule`, `_encode_programs`, and `_encode_gru` eliminates Dynamo `len(sizes)` recompile storms across variable packed GRU schedules.

## Verified L4 scale results (`tla_compile/integrated-scale@0`, commit `525d7d658dd3`)

All 8/8 paired cells completed on RunPod L4 (~USD 0.84; cumulative MTG-689 GPU spend ~USD 2.68 of USD 10 approved) with zero rejected/skipped steps and flat CUDA VRAM:

- `small` (`w64l4`, 0.97M, float32): `24.17 → 17.31 s/u` (**1.40×**, 38,253 → 53,437 games/h, crossover ~u41, saves 0.69h/400u, 3.74h/2000u)
- `v2` (`w160l8`, 6.87M, bf16): `37.64 → 29.05 s/u` (**1.30×** over u3–8; u6–8 `25.2, 22.5, 21.7 s/u`, crossover ~u33, saves 0.88h/400u, 4.70h/2000u)
- `v3` (`w384l8`, 25.35M, bf16): `52.99 → 34.14 s/u` (**1.55×**, 17,403 → 27,065 games/h, crossover ~u17, saves 2.01h/400u, 10.39h/2000u)
- `large` (`w512l12`, 56.17M, bf16): `86.81 → 49.65 s/u` (**1.75×**, 10,643 → 18,611 games/h, crossover ~u11, saves 4.03h/400u, 20.55h/2000u; peak VRAM 9.62/10.50 GiB, peak RSS 7.55 GiB)

Full tables, phase breakdowns, and earlier prototype/parity receipts are in [experiments/reports/tla_compile.md](../../../experiments/reports/tla_compile.md).
