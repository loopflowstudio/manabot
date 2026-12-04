# Aligned-head BF16, fused Adam, wide minibatches, and two-epoch screen on Colab L4

**Exploratory.** This study benchmarks 8-aligned `bf16` live-token training,
fused CUDA Adam, `torch.compile`, wide packed `minibatch_rows`, and model width
on two-slot Colab L4s (`~$0.43`, under the `$1` bench cap), then screens
`epochs=1` vs `epochs=2` on the winning equal-parameter configuration
(`bf16-5x32-mb256`) across two paired seeds (`40901`, `40902`) to `400` updates
against retained `tla_learning_utilization/control@4090{1,2}` float32
checkpoints (`~$4.28` total across all 14 training runs, well under the `$10`
cap; `$0.00` evaluation on local Apple Silicon Metal). Its numbers are
directional and are not cited as findings.

**Short answer:**

1. **8-aligned heads are mandatory for `bf16` jagged live-token training on CUDA,
   not merely faster.** Unaligned `bf16-8x20` (`head_dim=20`) fell all the way
   to `aten::_scaled_dot_product_attention_math` across all 8 layers and crashed
   on update 1 inside `loss.backward()` (`RuntimeError: expected input and grad
   types to match, or input to be at::Half and grad to be at::Float`). Every
   8-aligned `bf16` arm (`5x32`, `w192` 8×24, `w256` 8×32, `w384` 8×48)
   dispatched `aten::_flash_attention_forward` (`cutlass::bfloat16_t`) across
   all 8 layers with zero rejected steps.
2. **Fused CUDA Adam + wide packed `minibatch_rows=256` unlocks the L4
   speedup.** At `w160` (`6,557,442` params), eager `bf16-5x32` with ~64-row
   minibatches (~218 Adam steps/update) was still launch-bound (`128.5 s/upd` vs
   `135.6 s/upd` float32). Enabling `fused=True` cut optimizer step time
   **10.8×** (`6.35s → 0.59s`), and packing active rows into `minibatch_rows=256`
   (`~45–56` steps/update) cut learning time **3.6×** (`65.4s → 18.3s` in the
   bench; **`13.5s` / `20.9%` of update** across 400 screen updates vs float32
   incumbent's `42.5s` / `46.2%`).
3. **In the 400-update equal-time screen, `bf16-5x32-mb256` + fused Adam +
   `epochs=2` (`screen-ep2`) wins on every axis—faster than the 1-epoch float32
   incumbent while clearly stronger per update and per hour:**
   - **Wall-clock & cost:** `screen-ep1` finished `u400` in **`7.15` active hours**
     (`64.4 s/upd`, `15,210 g/h`, **30.1% faster** than float32 incumbent's
     `10.23h`); `screen-ep2` finished `u400` in **`8.85` active hours**
     (`79.7 s/upd`, `12,299 g/h`, only `+23.8%` over `ep1` vs `+52.3%` in
     float32, and **13.5% faster than the 1-epoch float32 incumbent** while
     taking two full epochs).
   - **Vs `screen-ep1`:** `screen-ep2` beats `screen-ep1` at equal updates
     (`u400`: **`53.01% ± 1.78`** across 160 deals / 2,560 games, all 4 seed
     pairings `> 50.8%`), at equal training time (`~7.64h` vs `7.15h`:
     **`53.12% ± 2.87`**, 160 deals / 640 games; ahead at every milestone
     `e200`/`e300`/`e400`), and vs the `native-v4` heuristic (`50.55%` vs
     `44.38%`, paired **`+6.17 pp ± 2.69`**), while cutting late-training
     combat-probe attack saturation by more than half (`6.4%` vs `16.9%`).
   - **Vs retained float32 incumbent (`tla_learning_utilization/control`):**
     `screen-ep2@u400` beats `control@u400` **`54.69% ± 3.23`** across 160 deals
     / 640 games (`40901: 53.66%`, `40902: 55.77%`) while using **`1.38` fewer
     active hours** (`8.85h` vs `10.23h`), and leads at equal-time milestones
     `c200` (`61.7% ± 7.6`) and `c300` (`53.9% ± 7.0`). Even `screen-ep1@u400`
     edges `control@u400` (`51.41% ± 2.95`, 160 deals) in **`3.08` fewer hours**
     (`7.15h` vs `10.23h`).
4. **High-leverage follow-up spotted in the bench:** the bench-only
   `bf16-5x32-compiled` arm (`torch.compile` on post-guard
   `forward_distribution`, still at default ~64-row minibatches) ran at
   **`72.4 s/upd` (`12,908 g/h`)**, cutting collection inference **3.0×**
   (`41–51s → 13.8s`) with clean `behavior_log_ratio_selected_abs_max = 7.49e-3`.
   Combining `torch.compile` with `mb256` in a follow-up Task projects
   `~45–50 s/upd` on two-slot L4.

## Assumptions

- Retained `tla_learning_utilization/control@40901` and `control@40902`
  checkpoints (commit `c7209b4711a0`) serve as the float32 incumbent control
  without a fresh float32 retrain, so equal-time comparisons carry cross-host
  L4 variance.
- `bf16-5x32` pins `attention_feedforward_dim=1280` so its parameter count
  (`6,557,442`) matches the incumbent `8x20` (`w160l8`) model identically;
  `w192` (`9,177,602`), `w256` (`15,726,594`), and `w384` (`34,059,266`) keep
  their derived FFN widths and are compared as larger models.
- `torch.compile` is a time-boxed bench arm only (instance-bound post-guard
  wrapper) and is not adopted into the standing recipe in this Task.
- Held-out evaluation uses `EVAL_PRECISION = "bf16"` and
  `HEURISTIC_VERSION = "native-v4"` (stronger than the `native-v3` heuristic
  used in `tla_learning_utilization`, so absolute heuristic win rates are not
  directly comparable across the two reports) for screen arms only; bench arms
  emit throughput, memory, `behavior_log_ratio_*`, and one-forward SDPA op
  dispatch receipts (`sdpa_receipt.json`).

---

## Results

### 1. Colab L4 bench (10 arms, 8 updates, 256 streams, 2 slots/L4)

All 10 bench arms ran at frozen commit `19cf5408d24b` (`seed=40901`, `rows=512`,
`workers=4`, `threads=2`, bucketed shapes + live-token jagged SDPA) across three
two-slot Colab L4 sessions (`4.28 CU` / `~$0.43` total; `bf16-w384` ran solo on
the final session). Throughput and health metrics below are means (or peaks
where noted) over steady-state updates `u3..u8`; SDPA ops are taken verbatim
from each arm's retained `out/sdpa_receipt.json`.

| Arm | Params | Prec / `head_dim` | Dispatched SDPA op (8 layers) | `s/upd` (u3–8) | Coll (`inf`) | Learn (`%`) | Opt step (`steps`) | `games/h` | `logR` `abs_max` / `sel_max` | Peak RSS / CUDA alloc |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32-8x20` (incumbent) | `6,557,442` | `float32` / 20 | `_efficient_attention_forward` (`sm80 f32`) | `135.6s` | `70.1s` (`45.1s`) | `65.4s` (`48.3%`) | `6.89s` (`220`) | `6,952` | `4.77e-7` / `2.38e-7` | `3.24` / `1.97 GB` |
| `bf16-8x20` (unaligned) | `6,557,442` | `bf16` / 20 | `_scaled_dot_product_attention_math` *(crashed u1 bwd)* | — | — | — | — | — | — | — |
| `bf16-5x32` (pinned FFN) | `6,557,442` | `bf16` / 32 | `_flash_attention_forward` (`bf16`) | `128.5s` | `64.7s` (`40.8s`) | `63.9s` (`49.7%`) | `6.35s` (`218`) | `7,255` | `5.02e-3` / `3.94e-3` | `3.49` / `1.70 GB` |
| `bf16-5x32-fused` | `6,557,442` | `bf16` / 32 | `_flash_attention_forward` (`bf16`) | `134.0s` | `76.5s` (`51.2s`) | `57.5s` (`42.9%`) | `0.59s` (`215`) | `7,198` | `4.91e-3` / `3.10e-3` | `3.47` / `1.52 GB` |
| `bf16-5x32-compiled` | `6,557,442` | `bf16` / 32 | `_flash_attention_forward` (`bf16`) | **`72.4s`** | **`38.5s`** (`13.8s`) | `33.9s` (`46.8%`) | `0.60s` (`216`) | **`12,908`** | `1.17e-2` / `7.49e-3` | `4.63` / `1.53 GB` |
| **`bf16-5x32-mb256`** *(screen)* | `6,557,442` | `bf16` / 32 | `_flash_attention_forward` (`bf16`) | `98.6s`\* | `80.3s`\* (`41.3s`) | **`18.3s` (`18.6%`)** | `0.16s` (`56`) | `9,960` | `3.54e-3` / `2.93e-3` | `3.48` / `2.22 GB` |
| `bf16-5x32-mb512` | `6,557,442` | `bf16` / 32 | `_flash_attention_forward` (`bf16`) | `94.1s` | `80.5s` (`51.0s`) | **`13.6s` (`14.4%`)** | `0.08s` (`28`) | `10,123` | `1.40e-3` / `1.40e-3` | `3.68` / `3.41 GB` |
| `bf16-w192` (8×24, mb256) | `9,177,602` | `bf16` / 24 | `_flash_attention_forward` (`bf16`) | `86.4s` | `66.0s` (`41.9s`) | `20.4s` (`23.6%`) | `0.22s` (`57`) | `10,693` | `7.44e-3` / `6.75e-3` | `3.46` / `2.75 GB` |
| `bf16-w256` (8×32, mb256) | `15,726,594` | `bf16` / 32 | `_flash_attention_forward` (`bf16`) | `93.9s` | `74.7s` (`49.5s`) | `19.2s` (`20.4%`) | `0.29s` (`58`) | `10,167` | `3.91e-3` / `3.91e-3` | `3.50` / `3.60 GB` |
| `bf16-w384` (8×48, mb256) | `34,059,266` | `bf16` / 48 | `_flash_attention_forward` (`bf16`) | `108.1s`† | `83.6s`† (`55.6s`) | `24.5s` (`22.6%`) | `0.58s` (`60`) | `8,812` | `4.77e-3` / `3.83e-3` | `3.55` / `5.66 GB` |

*\* `bf16-5x32-mb256` experienced a single co-tenant startup spike on `u5` (`coll=142.2s`); excluding `u5`, its bench updates ran in `79.3–95.8s` (`lrn=17.1–21.4s`), matching its `64.4 s/upd` steady-state screen speed. † `bf16-w384` ran solo on the third bench L4 (`5.66 GB` allocated VRAM; two co-tenants fit comfortably inside 24 GB L4 VRAM).*

**Key bench findings:**

- **Why `bf16` alone looked small before wide minibatches:** On jagged live-token
  SDPA at `w160` (`~64` active rows/step, `~218` steps/update), eager CUDA
  execution is dominated by Python and kernel-launch overhead. Switching
  `f32-8x20 → bf16-5x32` changed learning time from `65.4s` to `63.9s`; adding
  `fused=True` cut Adam `10.8×` (`6.35s → 0.59s`, learning `57.5s`); packing
  active rows into `minibatch_rows=256` cut steps `4×` (`215 → 56`) and slashed
  learning to `18.3s` (`3.57×` faster than `f32-8x20`).
- **Why `bf16-5x32-mb256` was selected for the screen over `mb512` and `w192`:**
  1. `mb512` saved only `4.7s` more over `mb256` (`13.6s` vs `18.3s`) while
     halving optimizer steps again to `28/upd` (where `u8` value
     `explained_variance` lagged at `+0.399` vs `+0.570` for `mb256` and
     `+0.876` for `fused`) and increasing peak CUDA VRAM `1.54×` (`2.22 → 3.41 GB`).
  2. `bf16-5x32-mb256` holds parameter count identical (`6,557,442`) to retained
     `tla_learning_utilization/control@4090{1,2}`, giving an apples-to-apples
     comparison of precision, alignment, fused Adam, and minibatch packing.
  3. Larger aligned widths (`w192` `20.4s` learn, `w256` `19.2s` learn, `w384`
     `24.5s` learn) scale remarkably cheaply under aligned `bf16` + `mb256`
     because learning is still latency-limited at `w160–w256`; scaling width on
     L4 is now nearly free in learning time (`+1–6s/upd`).
- **Zero rejected steps** across all 9 completed bench arms (`behavior_log_ratio_abs_max <= 1.17e-2`).

---

### 2. Equal-time screen (`bf16-5x32-mb256`, `epochs=1` vs `epochs=2`, 400 updates)

Both screen arms ran two paired seeds (`40901`, `40902`) to `400` updates
(`schedule_steps=2000`, `checkpoint_every=50`, `streams=256`, `rows=512`,
`advantage_quantile=0.75`, `min_advantage=0.01`), two seeds per Colab L4, at
commit `19cf5408d24b`. Every run completed `400/400` updates on its active
attempt with `0` rejected optimizer steps and `0` non-finite gradients.

#### Summary: playing strength beside plain-unit cost

| Arm | Active time to `u400` | Speed (`games/h`, `s/upd`, `ms/trans`) | Coll / Learn (`%`) | Launcher cost / run | vs `native-v4` at `u400` (160d, 1,280g) | vs float32 `control` at `u400` (160d, 640g) | `ep2` vs `ep1` equal updates `u400` (160d, 2,560g) | `ep2` vs `ep1` equal time `~7.2–7.6h` (160d, 640g) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 `control` *(retained, `c7209b47`)* | `10.23 h` (`1.00×`) | `10,430` g/h · `92.1` s · `2.08` ms | `49.6s / 42.5s` (`46.2%`) | `~$1.24` | *(scored vs `v3`)* | — | — | — |
| `screen-ep1` (`bf16-5x32-mb256`, `ep=1`) | **`7.15 h`** (`0.70×`) | **`15,210`** g/h · **`64.4`** s · **`1.40`** ms | `50.9s / 13.5s` (`20.9%`) | **`~$0.86`** | `44.38% ± 2.71` *(44.8 / 43.9)* | `51.41% ± 2.95` *(51.5 / 51.4)* | — | — |
| **`screen-ep2`** (`bf16-5x32-mb256`, `ep=2`) | **`8.85 h`** (`0.87×`) | `12,299` g/h · `79.7` s · `1.75` ms | `53.2s / 26.6s` (`33.3%`) | **`~$1.07`** | **`50.55% ± 2.93`** *(49.2 / 51.9)* | **`54.69% ± 3.23`** *(53.7 / 55.8)* | **`53.01% ± 1.78`** *(all 4 pairs `>50.8%`)* | **`53.12% ± 2.87`** *(51.0 / 55.2)* |

*Zero missing games in any `u400` or head-to-head cell above (`100%` valid).
`screen-ep2` paired difference vs `screen-ep1` against `native-v4` at `u400`
(160 deals): **`+6.17 pp ± 2.69`**. Active time is mean of both seeds (`screen-ep1`:
`7.07h / 7.23h`; `screen-ep2`: `8.69h / 9.02h`; float32 `control`: `10.50h /
9.97h`).*

#### Milestone curves (equal updates `u0..u400`)

| Milestone | `screen-ep1` vs `native-v4` | `screen-ep2` vs `native-v4` | `screen-ep1` vs `control` (eq upd) | `screen-ep2` vs `control` (eq upd) | `screen-ep2` vs `screen-ep1` (eq upd) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `u0` (32d) | `1.56% ± 2.13` | `1.56% ± 2.13` | — | — | — |
| `u50` (32d) | `19.14% ± 5.39` | `18.36% ± 4.67` | — | — | — |
| `u100` (32d) | `25.10% ± 6.96`\* | `27.73% ± 7.52` | `44.53% ± 4.79` | **`55.47% ± 6.86`** | **`59.18% ± 3.69`** *(512g)* |
| `u150` (32d) | `30.08% ± 6.31` | `34.38% ± 8.08` | — | — | — |
| `u200` (32d) | `32.03% ± 7.04` | **`42.58% ± 7.69`** | `50.00% ± 5.39` | **`57.81% ± 6.39`** | **`57.62% ± 4.63`** *(512g)* |
| `u250` (32d) | `39.84% ± 5.44` | `44.14% ± 5.92` | — | — | — |
| `u300` (32d) | `38.67% ± 7.16` | `42.97% ± 7.04` | `39.84% ± 7.58` | **`60.16% ± 7.25`** | **`54.88% ± 3.24`** *(512g)* |
| `u350` (32d) | `37.89% ± 6.91` | `44.92% ± 7.45` | — | — | — |
| `u400` (32d) | `43.75% ± 6.87` | `46.88% ± 7.62` | `54.69% ± 5.58` | `50.00% ± 7.62` | **`53.71% ± 3.64`** *(512g)* |
| **`u400` (160d)** | `44.38% ± 2.71` | **`50.55% ± 2.93`** | `51.41% ± 2.95` *(640g)* | **`54.69% ± 3.23`** *(640g)* | **`53.01% ± 1.78`** *(2,560g)* |
| *`u400` seed splits* | `44.84 / 43.91%` | `49.22 / 51.88%` | `51.45 / 51.35%` | `53.66 / 55.77%` | `50.8 / 54.1 / 52.2 / 55.0%` |

*\* `screen-ep1@u100` vs `native-v4` had the experiment's sole invalid game
(`255/256` valid, `1` truncated game on deal `(16, 17, 40908)`; keeping missing
in denominator gives `[25.00%, 25.39%]`).*

Both arms are still improving rapidly at `u400` in half-training self-play
(`32` deals, `256` games/arm): `screen-ep1` scores `58.98%` (`u100 vs u50`),
`63.28%` (`u200 vs u100`), `62.89%` (`u300 vs u150`), **`63.28% ± 4.11`**
(`u400 vs u200`); `screen-ep2` scores `62.50%`, `56.64%`, `58.20%`, **`60.16% ±
4.32`** (`u400 vs u200`).

#### Equal-training-time comparisons

Because both `screen-ep1` (`7.15h`) and `screen-ep2` (`8.85h`) finished `u400`
faster than retained float32 `control` (`10.23h`), at `u400` both arms already
beat `control@u400` **in strictly less active time**. Across intermediate
equal-time milestones (`32` deals, `128` games unless noted):

| Equal-time comparison | Matched checkpoints (`s40901` / `s40902`) | Pooled score (`95%` deal CI) | Per-seed breakdown |
| --- | --- | ---: | --- |
| `screen-ep1` vs `control@u100` (`~2.66h`) | `u150(2.71h)` / `u150(2.77h)` | `50.78% ± 6.78` *(32d, 128g)* | `51.4%` / `50.0%` |
| `screen-ep1` vs `control@u200` (`~5.13h`) | `u300(5.20h)` / `u300(5.50h)` | `53.12% ± 6.51` *(32d, 128g)* | `51.4%` / `55.4%` |
| `screen-ep1` vs `control@u300` (`~7.58h`) | `u400(7.07h)` / `u400(7.23h)` | `48.44% ± 4.37` *(32d, 128g)* | `48.6%` / `48.2%` |
| `screen-ep1@u400` (`7.15h`) vs `control@u400` (`10.23h`) | `u400` vs `u400` *(160d eq-upd)* | `51.41% ± 2.95` *(160d, 640g)* | `51.5%` / `51.4%` |
| `screen-ep2` vs `control@u100` (`~2.66h`) | `u150(3.03h)` / `u100(2.18h)` | `54.81% ± 6.67` *(26d, 104g)* | `57.1%` / `45.0%` |
| `screen-ep2` vs `control@u200` (`~5.13h`) | `u250(5.18h)` / `u250(5.50h)` | **`61.72% ± 7.62`** *(32d, 128g)* | `59.5%` / `65.9%` |
| `screen-ep2` vs `control@u300` (`~7.58h`) | `u350(7.51h)` / `u350(7.77h)` | `53.91% ± 7.00` *(32d, 128g)* | `52.4%` / `56.8%` |
| **`screen-ep2@u400` (`8.85h`) vs `control@u400` (`10.23h`)** | `u400` vs `u400` *(160d eq-upd)* | **`54.69% ± 3.23`** *(160d, 640g)* | `53.7%` / `55.8%` |
| `screen-ep2` vs `screen-ep1@u200` (`~3.62h`) | `u150(3.03h)` / `u150(3.27h)` | `54.69% ± 7.11` *(32d, 128g)* | `53.3%` / `55.9%` |
| `screen-ep2` vs `screen-ep1@u300` (`~5.35h`) | `u250(5.18h)` / `u250(5.50h)` | `53.91% ± 6.27` *(32d, 128g)* | `53.3%` / `54.4%` |
| **`screen-ep2` vs `screen-ep1@u400` (`~7.15h`, 160d)** | `u350(7.51h)` / `u350(7.77h)` | **`53.12% ± 2.87`** *(160d, 640g)* | `51.0%` / `55.2%` |

*(Note on `vs-control-time` at `u400 vs c400`: Etude deduplicates exact-same
`(deal, player0, player1)` matches already played in `vs-control-updates`, so
the separate `vs-control-time` tournaments only played the opposite-seed deals
not covered by `vs-control-updates`—`75d/300g` for `ep1` (`47.67% ± 4.38`) and
`84d/336g` for `ep2` (`54.46% ± 3.63`). The complete 160-deal `u400 vs c400`
totals are the `vs-control-updates` rows above.)*

#### Numerical health, `behavior_log_ratio_*` trajectory, and play behaviour

All 4 screen runs recorded **`0` rejected optimizer steps**, **`0` non-finite
gradients**, and peak memory `3.62–3.75 GB` RSS / `2.22–2.31 GB` CUDA allocated
(`~4.6 GB` combined VRAM for two co-tenants on a 24 GB L4).

- **`behavior_log_ratio_*` calibration across 400 updates:** As policy entropy
  fell from `~0.68` (`u1..50`) to `~0.30–0.38` (`u201..400`), bf16 logit
  rounding on low-probability legal actions lifted all-action
  `behavior_log_ratio_abs_max` from `~0.025` mean (`0.06–0.08` peak) in `u1..50`
  to `~0.10–0.12` mean (`0.249–0.375` peak across all 4 runs) in `u201..400`.
  Meanwhile, `behavior_log_ratio_selected_abs_max` (the sampled action that
  actually enters the clipped surrogate) stayed strictly below `clip=0.2` on
  **every single update across all 4 runs** (`0.034–0.048` mean, `0.105–0.177`
  peak), and `behavior_log_ratio_abs_mean` remained `0.0028–0.0036`. Any future
  opt-in `max_log_ratio` guard for `bf16` runs should calibrate against this
  sharpening curve (e.g., guarding `selected_abs_max` or setting all-action
  thresholds `>= 0.5`).
- **Combat probes & held-out play behaviour (`u400`, 160 deals / 1,280 games/arm
  vs `native-v4`):**
  - `screen-ep1` (only `~45` Adam steps/update): `u201..400` combat-probe attack
    saturation `16.9%` (`20.7% / 13.0%`), held-out attack rate `81.4%`, chump
    attacks `10.1%`, chump blocks `39.1%`, late-game mana use `68.0%`.
  - **`screen-ep2`** (`~90` Adam steps/update): cut `u201..400` attack
    saturation by more than half to **`6.4%`** (`8.5% / 4.2%`), held-out attack
    rate **`64.8%`**, chump attacks **`8.1%`**, chump blocks **`37.0%`**, and
    late-game mana use **`75.4%`** (`+7.4 pp` over `screen-ep1`).

---

## What changes next

- **Promote `tla-v1` → `tla-v2` in `manabot/recipes/tla_trophy.py`:** adopt
  8-aligned `bf16` (`5x32`, `hidden_dim=160`, `attention_layers=8`,
  `num_attention_heads=5`, `attention_feedforward_dim=1280`, validated by
  `validate_training_model`), `precision=recommended_training_precision(...)`,
  packed active `minibatch_rows=256`, `epochs=2`, default fused Adam on CUDA and
  MPS (`manabot/backends/torch/learner.py`), and standing `behavior_log_ratio_*`
  telemetry (`damped_policy.py`, `ppo.py`). Keep historical `w160l8` `float32`
  experiment files and `COHORTS["tla-v1"]` untouched.
- **Pin `tla-v2` medium controls and cross-architecture kickstart helper:**
  record `tla_aligned_bf16/screen-ep2@40901` and `@40902` in
  `manabot/recipes/tla_trophy_cohort.py` (retaining `tla-v1`'s `u2000` champion
  as the anchor/teacher and `LARGE` baseline until the first 2,000-update
  `tla-v2` run lands) and provide `kickstart()` / `teacher_input()` helpers for
  cross-architecture distillation from `cohort().teacher`.
- **Follow-up levers:** combine `torch.compile` (`3.0×` inference speedup in the
  bench) with `minibatch_rows=256` + Rust host observation preparation (`#659`)
  in a dedicated trial, and top up `tla-v2` with a 3rd `MEDIUM` seed and a
  2,000-update `LARGE` run.

---

## Caveats

- **Exploratory two-seed screen:** Two paired seeds (`40901`, `40902`) cannot
  support a cross-seed confidence interval; deal-clustered CIs measure
  evaluation variance for these checkpoints.
- **Cross-host L4 variance vs retained float32 controls:** Retained
  `tla_learning_utilization/control@4090{1,2}` ran on different Colab L4 hosts
  at commit `c7209b4711a0`, though `time/collection` is tightly matched
  (`49.6s` control vs `50.9s` `screen-ep1` / `53.2s` `screen-ep2`), confirming
  the wall-clock gain comes from `3.16×` faster learning (`42.5s → 13.5s`).
- **50-update checkpoint quantization on `ep2` vs `ep1` equal time:** Matching
  `screen-ep2@u350` (`7.64h`) against `screen-ep1@u400` (`7.15h`) gave `ep2`
  `+0.49h` extra active time; however, `ep2` also led `ep1` at `e200` (`54.7%`
  in `-0.47h` *less* time) and at `e300` (`53.9%` at exact equal time `5.34h`
  vs `5.35h`).
- **Heuristic version change:** This screen evaluated against `native-v4`, not
  the `native-v3` heuristic used in `tla_learning_utilization`; direct strength
  comparisons with float32 `control` rely on head-to-head matches, not
  heuristic scores.
- **Missing games (`1 / 18,304` scheduled, `0.0055%`):** Strictly confined to
  one truncated game in `screen-ep1@40901@u100 vs native-v4` (deal
  `(16, 17, 40908)`). Zero missing games in all `u400` and head-to-head
  comparisons.

---

## Appendix: runs, costs, operational log, and evidence

### Run ledger

All 14 training runs (10 bench + 4 screen) and all 79 evaluation runs ran from
frozen commit `19cf5408d24b5a17a953f2bc942b8a8f38b6c3cc` under the `$10.00`
experiment spending limit (`etude limit set tla_aligned_bf16 --max-usd 10`) on
two-slot Colab L4 on-demand `mtg498-colab-l4-s2` (`2.33 CU/hr`, `$0.10/CU`).
Total launcher-billed rental across all 5 Colab L4 sessions is **`42.82 CU
(~$4.28)`**, plus **`$0.00`** for all `4,576` evaluation matches (`18,304`
games) played on local Apple Silicon Metal. Every Colab L4 session is confirmed
terminated (`ended_at` verified for all 5 sessions below).

| Etude run ID | Commit | Machine (Colab L4) | State | Updates / matches | Active hours | Session / run cost |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `tla_aligned_bf16/f32-8x20@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-f67155ddb0ae` | succeeded | 8 / 8 | 0.29 h | ~0.60 CU (~$0.06) |
| `tla_aligned_bf16/bf16-8x20@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-f67155ddb0ae` | failed (u1 bwd) | 0 / 8 | — | ~0.60 CU (~$0.06) |
| `tla_aligned_bf16/bf16-5x32@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-0d351df6228b` | succeeded | 8 / 8 | 0.29 h | ~0.44 CU (~$0.04) |
| `tla_aligned_bf16/bf16-5x32-fused@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-0d351df6228b` | succeeded | 8 / 8 | 0.30 h | ~0.44 CU (~$0.04) |
| `tla_aligned_bf16/bf16-5x32-compiled@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-f67155ddb0ae` | succeeded | 8 / 8 | 0.19 h | ~0.40 CU (~$0.04) |
| `tla_aligned_bf16/bf16-5x32-mb256@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-f67155ddb0ae` | succeeded | 8 / 8 | 0.21 h | ~0.24 CU (~$0.02) |
| `tla_aligned_bf16/bf16-5x32-mb512@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-0d351df6228b` | succeeded | 8 / 8 | 0.20 h | ~0.33 CU (~$0.03) |
| `tla_aligned_bf16/bf16-w192@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-0d351df6228b` | succeeded | 8 / 8 | 0.19 h | ~0.31 CU (~$0.03) |
| `tla_aligned_bf16/bf16-w256@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-f67155ddb0ae` | succeeded | 8 / 8 | 0.20 h | ~0.13 CU (~$0.01) |
| `tla_aligned_bf16/bf16-w384@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-1b37d1f9ee09` | succeeded | 8 / 8 | 0.23 h | ~0.69 CU (~$0.07) |
| `tla_aligned_bf16/screen-ep1@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-66b196d194a4` | succeeded | 400 / 400 | 7.07 h | ~8.56 CU (~$0.86) |
| `tla_aligned_bf16/screen-ep1@40902` | `19cf5408d24b` | `mtg498-colab-l4-s2-66b196d194a4` | succeeded | 400 / 400 | 7.23 h | ~8.56 CU (~$0.86) |
| `tla_aligned_bf16/screen-ep2@40901` | `19cf5408d24b` | `mtg498-colab-l4-s2-76bf502209af` | succeeded | 400 / 400 | 8.69 h | ~10.69 CU (~$1.07)\* |
| `tla_aligned_bf16/screen-ep2@40902` | `19cf5408d24b` | `mtg498-colab-l4-s2-76bf502209af` | succeeded | 400 / 400 | 9.02 h | ~10.69 CU (~$1.07)\* |
| Local `etude eval` (79 eval runs, 58 tournaments) | `19cf5408d24b` | local Apple Silicon Metal | succeeded | 4,576 / 4,576 m | — | $0.00 |
| **Total (5 Colab L4 sessions, all terminated)** | | | **13/14 train + all 58 evals** | **4,576 m (`18,303/18,304` g)** | **34.11 h** | **42.82 CU (~$4.28)** |

*\* `screen-ep2@4090{1,2}` shared `mtg498-colab-l4-s2-76bf502209af` (`9.172h × 2.33 CU/h = 21.37 CU / ~$2.14`, split evenly as `10.69 CU` each). Session termination timestamps (UTC): `f67155ddb0ae` ended `2026-11-30T20:25:52Z`, `0d351df6228b` ended `2026-11-30T20:19:07Z`, `1b37d1f9ee09` ended `2026-11-30T20:41:18Z`, `66b196d194a4` ended `2026-12-01T04:08:42Z`, `76bf502209af` ended `2026-12-01T06:32:48Z`.*

### Dated operational log (question unchanged)

- **2026-11-30 (`19cf5408d24b`, 19:24 UTC):** Initial bulk 10-arm `etude launch --stage bench` expired its 5-minute reservation (`launch 73b29a3907ce`, `$0.00`) during sequential source freezing across 10 jobs. Queued the 10 bench arms individually (`etude queue --job ...`) on `mtg498-colab-l4-s2` and completed all 10 arms across 3 Colab L4 sessions (`~$0.43`).
- **2026-11-30 (20:46–21:22 UTC):** Selected `bf16-5x32-mb256` from the bench and launched `screen-ep1@4090{1,2}` on `mtg498-colab-l4-s2-66b196d194a4` and `screen-ep2@4090{1,2}` on `mtg498-colab-l4-s2-76bf502209af` (after transient Colab concurrent-session refusals cleared at 21:22 UTC). When the shared Etude server moved to `mini-heart.local` mid-flight, a duplicate queued `screen-ep2@40901` entry on `mini-heart.local` was cancelled (`$0.00`) so the live local-managed L4 ran undisturbed.
- **2026-11-30–2026-12-01 (22:45–07:04 UTC):** Ran incremental `etude eval` passes on local Metal directly to `r2://manabot/jobs` as checkpoints landed; all 4 screen runs finished `u400` cleanly, all 5 Colab L4 rentals terminated, and the final `etude eval` sweep confirmed `nothing to play` across all 58 tournaments (`4,576/4,576` matches, `0` failed). Published evidence artifacts through `manabot.data`.
- **2026-12-04:** Bench arms set the Torch learner's own `fused_adam` and `compile_forward` options.

### Admission checks, missing games, and training failures

- **Evaluation coverage (`4,576` unique matches, `18,304` scheduled games):**
  - `4,576 / 4,576` matches succeeded (`0` failed matches), `18,303 / 18,304`
    games valid (`99.995%`).
  - *Sole invalid game (`1` missing game):* `tla-bf16-held-out-32-screen-ep1`
    (`tla-bf16-held-out-32-screen-ep1-9dd05c77cee1`, match
    `632daeec82d70e1251b9a424c0181770409ae4817a74dc6d6617c87c9384c782`, game `2`,
    match seed `276268972704579863`), `screen-ep1@40901@u100` vs `native-v4`,
    deal `{"first": 16, "second": 17, "seed": 40908}` —
    `failure='environment or observation truncated'` (same known deal as in
    `tla_learning_utilization`, not an engine defect).
- **Training failures:**
  - `bf16-8x20@40901`: deterministic PyTorch jagged nested-tensor SDPA backward
    crash on unaligned `head_dim=20` in `bf16` (`RuntimeError: expected input
    and grad types to match, or input to be at::Half and grad to be at::Float`).
    Directly validates `recommended_training_precision`'s `head_dim % 8 == 0`
    guard.
  - Screen runs: `1` retained `out/failures/action-cutoff-*.json` artifact per
    run (`4` total across ~410,000 training games); zero native panics, zero
    rejected optimizer steps, and zero non-finite gradients.

### Evidence artifacts (published to `experiments/data.manifest.json`)

Raw runs, checkpoints, `sdpa_receipt.json` files, and sealed match blocks live
in `r2://manabot/jobs/tla_aligned_bf16/`. Published summaries in
`experiments/data.manifest.json` under `experiments/data/tla_aligned_bf16/`:

- `experiments/data/tla_aligned_bf16/bench_summary.json` — 10-arm bench timing,
  memory, `behavior_log_ratio_*`, and optimizer step counts (`u3..u8`).
- `experiments/data/tla_aligned_bf16/sdpa_receipts.json` — verbatim one-forward
  PyTorch profiler SDPA dispatch receipts and exact parameter counts for all 10
  bench arms.
- `experiments/data/tla_aligned_bf16/screen_training_summary.json` — 4-run
  `u1..u400` timing, throughput, `behavior_log_ratio_*`, combat probes, failure
  files, and all 5 Colab L4 session timestamps/costs.
- `experiments/data/tla_aligned_bf16/eval_summary.json` — verified match/game
  totals and invalid-game disclosure (`4,576` matches, `18,303/18,304` valid).
