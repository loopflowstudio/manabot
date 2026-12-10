# JAX Backend on NVIDIA L4: Optimization, Throughput, and 50-Update Learnability

> The JAX backend (`manabot/backends/jax/`), tests, and experiment script
> (`experiments/jax_l4.py`) are archived rather than merged into `main`; the
> final commit with the code is `95bc5c630` (tag `archive/jax-l4`; benchmark
> and 50-update runs executed at `5c67ad7ca`).

**Exploratory report.** This note records building a JAX framework backend
(`manabot/backends/jax/`), running six targeted XLA/GPU optimization passes on
RunPod NVIDIA L4s, measuring same-machine throughput against PyTorch, and
checking 50-update learnability and held-out playing strength against retained
PyTorch controls.

- **Archived commits:** initial backend `bdfcadeaa`, final Pass 6 executed
  commit `5c67ad7ca`, final archived code snapshot `95bc5c630` (tag
  `archive/jax-l4`, including `manabot/backends/jax/`, `experiments/jax_l4.py`,
  and `tests/model/test_jax_backend.py`).
- **Workload:** aligned `w160l8` (`hidden_dim=160`, `ffn_dim=640`,
  `attention_layers=8`, `num_attention_heads=5`, `head_dim=32`,
  `focus_film=True`, `stream_norm=True`, **5,324,802** trainable parameters) in
  `bf16` on the 7,859-pool TLA trophy split (`streams=256`, `transitions=64`,
  `rows=512`, `epochs=2`, `minibatch=64`, `workers=4`, `threads=2`,
  `tau_scale=0.1`, `schedule_steps=2000`).
- **Launcher cost:** RunPod NVIDIA L4 (24 GB VRAM) at USD 0.69/hr; total spend
  across all exploratory optimization, profiling, benchmark, and 50-update runs
  was about USD 1.85 (key final pods: `jax-l4-04523d62a187` USD 0.27 for
  `jax-l4-bench`, `jax-l4-ba3f22eabdfd` USD 0.51 for `jax-l4-learn`). Local
  held-out evaluations cost USD 0.00.

## Summary

1. **Speed on NVIDIA L4:** Six optimization passes cut JAX's per-update time
   **9.0×** (from `981.3 s` cold in Pass 2b to **`108.8 s/upd`** / **`33.41 up/h`**
   fully warmed over `u8–50`). Even after eliminating recompiles, memory blowups,
   and Python AD overhead, fully warmed JAX remains **2.06× slower** than
   same-machine eager PyTorch `bf16-5x32` (**`52.8 s/upd`**, **`69.25 up/h`**)
   and roughly **2.7–3.0× slower** than PyTorch's fastest compiled + fused L4
   stack (`torch.compile` + `mb256` + `fused=True` Adam).
2. **Where the gap lives:** Collection is close (`policy_inference` `18.07 s`
   vs eager Torch `15.13 s`, `1.19×`), and JAX's fused XLA Adam step is faster
   than eager Torch (`0.23–0.37 s` vs `0.52 s`). The structural gap is
   **`time/learning` (`74.03 s` vs `26.19 s`, `2.83×` slower)**, driven by
   Manabot's three variable-length GRUs (catalog programs `T=773`, `effects`,
   and `fact_programs`): PyTorch dispatches to cuDNN's native C++
   `pack_padded_sequence` GRU kernel, whereas JAX runs `jax.lax.scan` over
   static padded bands. Ragged dynamic shapes from 25% advantage filtering also
   force static buckets and fixed object tables, leaving JAX at **6.14 GB** peak
   VRAM vs PyTorch's **1.38 GB** and imposing a `~500 s` `u1` XLA compile tax.
3. **Learnability and fidelity:** Cross-backend checkpoint fidelity on
   `jax_u50.safetensors` matches PyTorch to float32 rounding
   (`max|logit_diff| = 2.384e-6`, `max|value_diff| = 2.682e-7` over 32
   decisions). Training over 50 updates completed with **0** nonfinites and
   **0** rejected steps, tracking PyTorch's `explained_variance` (`0.937` at
   `u50` vs `0.926–0.934` in retained controls) and `reference_kl` (`0.582` vs
   `0.429–0.591`). On 64 paired held-out TLA trophy games per matchup at `u50`,
   JAX matches both retained PyTorch controls against Heuristic (`15.6%` vs
   `17.2%` and `15.6%`) and plays within sampling noise head-to-head (`48.4%`
   vs `fp32` control, `42.2%` vs `bf16-5x32`, both 95% Wilson CIs spanning
   `50%`, even with JAX using a 1.23× smaller FFN).

## 1. Optimization Progression (RunPod L4)

All optimization runs used `jax-bf16-5x32@40901` on RunPod L4 with
`experiments/jax_l4.py`.

| Pass | Commit | Etude run | Change | Key outcome |
|---|---|---|---|---|
| 0 | `bdfcadeaa` | `jax-l4-opt` | Initial JAX backend, monolithic JIT | Hung at `u0` seq 239 (239+ compiles from unbucketed dynamic shapes) |
| 1 | `2d76a585f` | `jax-l4-opt2` | 6-stage `@jax.jit`, `_fixed_tables()`, cuDNN FlashAttention-2 (`MaskType.PADDING`), batched H2D | `u0` collection finished cleanly; learning OOM'd (`16.58 GiB` flat `[773, 1209, 480]` catalog GRU) |
| 2b | `9e190cc10` | `jax-l4-opt2b` | Width-halving `banded_gru_scan` (`934k → 178k` cells, 224 MB compiled), pre-projected `V=4,614` tokens, `MEM_FRACTION=0.85` | `u1` succeeded cleanly: `981.3 s` cold (`222.2 s` collect + `759.1 s` learn), `4.21 GB` VRAM |
| 3 | `a1af6423e` | `jax-l4-opt3` | Exact `64/256/512` batch bucket, collapsed `effects`/`fact_programs` axes, fused RL checks, merged tiny GRU bands (`<= 32`) | `batch_transfer_and_behavior_checks` `10.6 s → 1.73 s`; exposed `minibatch_diagnostics` recompile storm and `unroll=4` compile bloat |
| 4 | `0232a0ee1` | `jax-l4-opt4` | Bucketed `rl.py` and `collection.py` kernels with dynamic `b_real` masks; reverted `unroll=4 → 1` | `u2` warm collection `51.0 s` (`27.0 s` inference); learning remained `260.6 s` |
| 5 | `ba7368473` | `jax-l4-opt5` | Fixed `prepare(..., select_programs=False)` returning `tables.full_programs` (bypassing banded GRU); dropped `@jax.checkpoint` from `banded_gru_scan` | Warm `full_vg` dropped **5.2×** (`1,129 ms → 217 ms/mb`); `u4–5` `146–149 s/upd` (`24.6 up/h`); `--profile` + `[jax-diag]` exposed 442 compiles/update in `rl_cprob`/`rl_clogs` |
| 6 | `5c67ad7ca` | `jax-l4-bench`, `jax-l4-learn` | Deferred concrete RL checks outside `JVPTrace` (`deferred_checks()`), scoped each of 9 stages to its own parameter subset (AD leaves `1,809 → ~210`), dropped small GRU remat | **Zero cache growth over 50 updates** (~11,000 minibatches); warmed `u8–50` **`108.8 s/upd` (`33.41 up/h`)** |

After 50 full updates (~11,000 minibatches) in `jax-l4-learn`, final XLA
compile counts were:

```text
policy={'programs': 1, 'objects': 2, 'facts': 2, 'fact_programs': 8,
        'effects': 7, 'relations': 2, 'attend_live': 7, 'attend_dense': 0, 'heads': 3}
col={'col_logs': 2, 'col_val': 0, 'col_sample': 2}
rl={'rl_logs': 2, 'rl_cprob': 2, 'rl_clogs': 2, 'rl_kl': 2, 'rl_ent': 2, 'rl_cf': 2, 'rl_smean': 2}
```

## 2. Throughput: Same-Machine L4 Comparison

The same-machine pair ran sequentially on RunPod L4 pod `jax-l4-04523d62a187`
at commit `5c67ad7ca` (`jax-l4-bench`). Because JAX still hit occasional unseen
`effects`/`fact_programs` shape buckets through `u5–7`, the table also reports
JAX's true fully-warmed steady state (`u8–50`, 43 updates) from `jax-l4-learn`
on an identical RunPod L4 (`jax-l4-ba3f22eabdfd`, same commit and config).

| Metric | Torch eager `bf16-5x32` (`u2–6`, same pod) | JAX `bf16-5x32` (`u2–5`, same pod) | JAX `bf16-5x32` (`u8–50`, fully warmed) | Warmed JAX vs Torch |
|---|---:|---:|---:|---:|
| Updates / hour | **69.25** | 21.75 | 33.41 | 0.48× (**2.06× slower**) |
| Games / hour | **17,919** | 5,688 | 8,937 | 0.50× |
| Total sec / update | **52.8 s** | 166.5 s | 108.8 s | 2.06× |
| `u1` cold update | **53.4 s** | 560.1 s | — | 10.5× compile tax |
| `time/collection` | **26.62 s** | 47.05 s | 34.75 s | 1.31× |
| `policy_inference` | **15.13 s** | 25.58 s | 18.07 s | 1.19× |
| `obs_preparation` | 6.21 s | — | **5.29 s** | 0.85× |
| `env_step` | 3.72 s | — | **2.48 s** | 0.67× |
| `time/learning` | **26.19 s** | 119.49 s | 74.03 s | **2.83×** |
| `fwd + bwd` | **24.48 s** (incl. clip) | — | 66.99 s (+2.22 s clip, +2.28 s diag) | ~2.83× |
| `optimizer_step` (Adam) | 0.52 s | **0.27 s** | **0.23–0.37 s** | **~1.5–2.2× faster** |
| Peak GPU VRAM | **1.38 GB** | 5.41 GB | 6.14 GB | 4.45× |

**Context against optimized PyTorch on L4 (`tla_aligned_bf16`, `19cf5408d`):**
The same-machine `torch-bf16-5x32` arm above ran eager PyTorch without
`torch.compile` or `mb=256`. On 2-slot Colab L4 with the larger `ffn=1280`
(6.56M-parameter) model, `tla_aligned_bf16/screen-ep1` (`fused=True` CUDA Adam
+ `mb=256`, 1 epoch) ran `~62 s/upd` (`13.0–13.5 s` learning), and
`bf16-5x32-compiled` (`torch.compile`, `mb=64`) cut inference 3.0× (`40.4 s →
13.5 s`) and halved learning (`64.5 s → 34.0 s`). Combining `torch.compile`,
`mb=256`, and `fused=True` projects `~35–40 s/upd` on L4, placing fully warmed
JAX (`108.8 s/upd`) roughly **2.7–3.0× slower** than PyTorch's best L4 stack.

### Stage Microbenchmark & Structural Bottleneck

On L4 (`jax-l4-opt5 --profile`, `B=128` real minibatch):

- `programs_fwd (full banded)`: `7.38 ms`
- `programs_vg (full, jitted)`: `55.58 ms` (`98.06 ms` outer un-jitted)
- `full_vg (uncached prog)`: `216.99 ms/mb`

At `~110` minibatches per epoch × `2` epochs (`~220` minibatches/update),
`~300 ms/mb` accounts directly for `~67 s` of `fwd + bwd` per update. Roughly
half of that (`~56 ms/mb` × 220 ≈ `12–22 s`) is the catalog `programs` GRU
backward pass alone, and the remainder is `effects` and `fact_programs`
`jax.lax.scan` GRUs plus padded `482`-object activations. PyTorch sidesteps
both: `pack_padded_sequence` dispatches directly to cuDNN's fused C++ packed
GRU kernel (zero padding work, fast backward) and ragged live-object batches
avoid fixed `482`-object table padding.

## 3. Learnability and Held-Out Playing Strength (`u50`)

### Training Dynamics (`jax-l4-learn/jax-bf16-5x32@40901`)

`jax-l4-learn` completed 50/50 updates with `0` nonfinites and `0` rejected
steps. Cross-backend numerical fidelity on `jax_u50.safetensors` (JAX fp32 vs
Torch fp32 on 32 collected decisions) verified `max|logit_diff| = 2.384e-6` and
`max|value_diff| = 2.682e-7`.

| Run | Precision / Model | Params | `explained_variance` (`u1 → u10 → u25 → u50`) | `reference_kl` (`u50`) |
|---|---|---:|---|---:|
| `jax-l4-learn/jax-bf16-5x32@40901` | JAX `bf16` `5×32`, `ffn=640` | 5,324,802 | `-0.011 → 0.860 → 0.928 → 0.937` | `0.582` |
| `tla_aligned_bf16/screen-ep2@40901` | Torch `bf16` `5×32`, `ffn=1280` | 6,557,442 | `-0.262 → 0.904 → 0.925 → 0.934` | `0.429` |
| `tla_learning_utilization/control@40901` | Torch `fp32` `8×20`, `ffn=1280` | 6,555,682 | `— → 0.907 → 0.906 → 0.926` | `0.591` |
| `tla_learning_utilization/control@40902` | Torch `fp32` `8×20`, `ffn=1280` | 6,555,682 | `— → 0.835 → 0.922 → 0.927` | — |

### Held-Out Playing Strength at `u50`

Each matchup played **16 held-out TLA trophy deck pairs × 4 cross-seat games =
64 paired games** (320 games total, closed decklists, `heuristic_actions=64`,
seeds `40900..40915`) locally at USD 0.00. End-to-end local evaluation via
`backend_name="jax"` was also smoke-tested on pair 0 (`1W-3L-0D / 4 games`,
`47.2 s` including CPU XLA compile); the full 320-game sweep ran on Torch CPU
after verifying `max|logit_diff| = 2.384e-6` between JAX and Torch on
`jax_u50.safetensors`.

| Matchup | Score | 95% Wilson CI | W-L-D (64 games) |
|---|---:|---|---:|
| `JAX u50` vs `Heuristic` | **15.6%** | `[8.7%, 26.4%]` | `10-54-0` |
| `Torch bf16-5x32 (ep2) u50` vs `Heuristic` | **17.2%** | `[9.9%, 28.2%]` | `11-53-0` |
| `Torch fp32 (control) u50` vs `Heuristic` | **15.6%** | `[8.7%, 26.4%]` | `10-54-0` |
| `JAX u50` vs `Torch bf16-5x32 (ep2) u50` | **42.2%** | `[30.9%, 54.4%]` | `27-37-0` |
| `JAX u50` vs `Torch fp32 (control) u50` | **48.4%** | `[36.6%, 60.4%]` | `31-33-0` |

All three `u50` policies score identically against Heuristic (`10–11` wins out
of 64) and JAX sits within the 95% Wilson interval of `50%` head-to-head
against both PyTorch controls (`31–33` vs `fp32` control, `27–37` vs
`bf16-5x32`), with no sign of a JAX learning-quality regression.

### Confounds & Caveats

- **FFN width difference against retained controls:** `jax_l4.py` used
  `model("w160l8")` on `main` (`ffn_dim=640`, 5.32M params) for both the JAX
  run and the same-machine PyTorch speed control. The earlier retained PyTorch
  controls (`tla_aligned_bf16/screen-ep2@40901` and
  `tla_learning_utilization/control@40901`) used `ffn_dim=1280` (6.56M params,
  1.23× larger FFN).
- **Single seed (`40901`), early horizon (`u50`):** This exploratory screen
  tests whether the JAX backend learns normally without divergence or silent
  gradient bugs, not a multi-seed strength claim.

## 4. Takeaway

The JAX backend is **correct, numerically faithful (`2.38e-6`), and stable over
50 updates**, and the complete implementation is preserved at commit
`95bc5c630` (tag `archive/jax-l4`) rather than maintained on `main`.
**PyTorch remains the clear choice for NVIDIA GPU training on Manabot's current
architecture**:

- On L4 `w160l8`, JAX is **2.06× slower** than eager PyTorch and **~2.7–3.0×
  slower** than compiled+fused PyTorch, uses **4.4× more VRAM**, and pays a
  `~500 s` `u1` compile tax.
- The bottleneck is architectural rather than incidental: variable-length
  semantic/effect/fact GRUs favor cuDNN's native `pack_padded_sequence` kernel
  and dynamic shapes favor eager/jagged execution over XLA's static-shape
  compilation.
- JAX would only become competitive if (a) the architecture replaced
  variable-length GRUs with fixed-depth dense/attention encoders or moved to
  much wider transformers where cuDNN FlashAttention + XLA fusion dominate, or
  (b) training targeted TPUs, where XLA is the native stack.
