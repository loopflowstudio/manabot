# RunPod vs Modal GPU Packing and Scaling Benchmark (`tla-v3`)

**Exploratory.** This study benchmarks end-to-end self-play training throughput
(rollout collection + learning) of the standing `tla-v3` recipe (`w384l8`,
24.62M params, `attention_qk_norm=True`, `logit_z_loss=1e-4`, `bf16`, fused
CUDA Adam, `minibatch_rows=256`, `epochs=1`, `streams=256`, `rows=512`,
bucketed shapes + live-token jagged SDPA) across **RunPod Secure Cloud** and
**Modal** on **L4**, **L40S**, **A100** (`40GB` and `80GB`), and **RTX PRO 6000
Blackwell (96 GB / "G4")**. It measures both **multi-slot packing** (concurrent
independent runs sharing one GPU with cgroup-aware CPU/worker sizing) and
**single-run scaling** (`streams=256/512` × `minibatch_rows=256/512`) to
determine what maximizes aggregate throughput **per hour** and **per dollar**.

## Short answer

1. **Best throughput per dollar: RunPod L40S packed at 4–6 slots — `47.0k–49.5k games/$` (`10.5–11.3M dec/$`) at `$1.09/hr` all-in.**
   - **Close runner-up & best overall speed-efficiency trade-off: RunPod RTX PRO 6000 Blackwell (G4) at 6–8 slots — `42.5k–44.2k games/$` (`9.7–10.0M dec/$`) at `$2.69/hr`** — within ~11% of L40S per dollar while delivering **2.20× the throughput per hour** (`118.8k` vs `53.9k g/h`) and **2× faster per-seed wall clock** (`48.5s/upd` at 6 slots vs `103.3s/upd`).
   - **RunPod L40S beats RunPod L4 on both axes:** `53.9k` vs `23.9k games/hr` (**2.26× faster**) and `49.5k` vs `34.6k games/$` (**1.43× cheaper per game**).
   - **RunPod RTX PRO 6000 dominates RunPod A100-80GB PCIe on both axes:** +97% more throughput/hr (`118.8k` vs `60.2k g/h`) and +54% more games/$ (`44.2k` vs `28.8k g/$`) at `$2.69/hr` vs `$2.09/hr`.
   - **RunPod beats Modal by ~1.7–2.2× per dollar across every GPU tier:** Modal's higher base GPU rates plus separate per-second CPU and RAM billing keep Modal's best per-dollar points (`L40S` at `~24.5k g/$`, `RTX PRO 6000` at `~21.9k–26.8k g/$`) at roughly half of RunPod L40S (`49.5k g/$`) and RunPod PRO 6000 (`44.2k g/$`).
2. **Best throughput per hour (per GPU): RunPod RTX PRO 6000 Blackwell at 6–8 slots — `114.5k–118.8k games/hr` (`7,278–7,466 dec/s`), followed by Modal RTX PRO 6000 at 8 slots — `104.9k games/hr` (`6,661 dec/s`).**
   - On Blackwell (188 SMs, 95 GiB VRAM, PCIe Gen5, paired on RunPod with an EPYC 9355 Zen5 CPU), even **1 solo slot** ran at `22.9 s/upd` (`40.4k g/h`, `lrn=6.1s`, `29%` GPU util) — **2.8× faster wall-clock** than RunPod L40S solo (`64.7 s/upd`). Packing **6–8 slots** pushed GPU util to `96–97%` (`114.5k–118.8k g/h`), plateauing at 10 slots (`117.3k g/h`, `98%` GPU).
   - Among non-Blackwell cards, Modal L40S (6 slots) and Modal A100-SXM4-80GB (6–8 slots) led at **`63.6k–67.4k games/hr` (`4,009–4,276 dec/s`)**, ahead of RunPod A100-80GB PCIe (`60.2k g/h` at 8 slots) and RunPod L40S (`53.9k g/h` at 6 slots).
3. **Multi-slot packing dominates single-run scaling by >2×.**
   - Solo `tla-v3` leaves 70–81% of L40S/A100/PRO 6000 idle (`19–30%` GPU util) because ~73–79% of wall time is collection (`rows=1..256` kernel-launch overhead + host stepping/prep).
   - Widening a single run on Modal L40S from `streams=256, mb=256` (`23.4k g/h`, 29% GPU) to `streams=512, rows=1024, mb=512` reaches **`29.8k g/h` (+27%, 37% GPU)** — useful when wall-clock speed on one seed is the priority, and `minibatch_rows=512` cleanly cuts learning time 25–37% (`10.6s → 8.0s` on L40S; `12.3s → 7.8s` on A100-40GB). Still, 4–6 packed runs on L40S reach **`61–67k g/h` (86–95% GPU)** — over **2×** single-run throughput.

---

## Method and provenance

- **Codebase & freeze:** Clean branch off `main@7b115505fe` with shared harness [`experiments/gpu_packing_bench.py`](../gpu_packing_bench.py) at commit `353318ad062e` (reusable Modal launcher added in [`scripts/modal_gpu_bench.py`](../../scripts/modal_gpu_bench.py)).
- **Workload:** Standing `tla-v3` ([`manabot/recipes/tla_trophy.py`](../../manabot/recipes/tla_trophy.py)): `w384l8` (`hidden_dim=384`, 8 layers, 6×64 heads, `ffn=1536`, `focus_film=True`, `stream_norm=True`, `attention_qk_norm=True`, `logit_z_loss=1e-4`), `bf16` CUDA, fused Adam, `epochs=1`, `minibatch_rows=256`, `streams=256`, `transitions=64`, `rows=512`, `bucketed_shapes=True`, `live_tokens=True`, closed-decklist 7,859-pool TLA trophy corpus.
- **Contention-pure timing:** Each multi-slot arm spawns `N` independent `tla-v3` processes (`seed = 68001 + slot`), executes 1 warmup update, synchronizes all `N` slots at a `multiprocessing.Barrier`, measures 3 steady-state updates (`u2..u4`, ~768 complete games / ~140k learner transitions per slot), and keeps finished slots executing extra updates until the slowest sibling reports `u4` so there is zero solo-tail distortion. A 1 Hz `nvidia-smi` monitor records whole-GPU utilization and total VRAM.
- **Smart CPU/worker sizing:** Each machine reads its Linux cgroup CPU quota (`effective_vcpus`) and assigns per-slot `workers = clamp(int(effective_vcpus / slots), 1, 4)` and `threads = 2 if effective_vcpus / slots >= 6 else 1` (preventing OpenMP/Rust oversubscription on 6-vCPU pods).
- **Run records & spend:**
  - **RunPod (via Etude `gpu_packing_bench`):** `runpod-l4@68001` (`bench-rp-l4-a746f04b98d7`, `$0.48`), `runpod-l40s@68001` (`bench-rp-l40s-f3d790a4f6d7`, `$0.70`), `runpod-a100@68001` (`bench-rp-a100-pcie-9fda77eaff54`, `$1.23`), and `runpod-pro6000@68001` (`bench-rp-pro6000-745e9940228e`, `$1.99`, commit `0326afb9ab8a`) — **`$4.40` total** across all 4 RunPod pods.
  - **Modal (profile `jack-84670`):** packing run `ap-iKaVdlc2SzSvkGnqlnJo4F` (6 containers across L4, L40S, A100), single-run scaling follow-up `ap-kvHZ8uqR6Zild9hPOoE90Z` (4 containers across L4, L40S, A100-40GB, A100-80GB), and RTX PRO 6000 runs `ap-Ctd0dvKIUCNhB95YmqnFiN` (`pack-s1`) and `ap-Qvg9tnsSC2CtlpdnwthDM9` (`pack-s2..s8`).
- **Pricing basis:**
  - **RunPod Secure Cloud (observed billed rates from Etude run cost / elapsed hours):** L4 `$0.69/hr`, L40S `$1.09/hr`, A100-80GB PCIe `$2.09/hr`, RTX PRO 6000 Blackwell `$2.69/hr` (all-in with bundled vCPUs and RAM).
  - **Modal (published per-second rates converted to hourly):** GPU (`L4 $0.74/hr`, `L40S $1.99/hr`, `A100-40GB $2.19/hr`, `A100-80GB $2.69/hr`, `RTX PRO 6000 $3.03/hr`) + physical CPU (`$0.04716/core/hr`) + RAM (`$0.007992/GiB/hr`). Effective container rates: `L4 (4c/32G) = $1.19/hr`, `L4 (8c/48G) = $1.55/hr`, `L40S (8c/48G) = $2.75/hr`, `L40S (16c/64G) = $3.26/hr`, `A100-40GB (16c/64G) = $3.46/hr`, `A100-80GB (16c/64G) = $3.96/hr`, `RTX PRO 6000 (16c/128G) = $4.80/hr` (or `~$3.92/hr` if trimmed to `8c/64G`).

---

## Results

### 1. Peak packed throughput comparison (per hour vs per dollar)

| Provider & GPU | Host CPU / Effective vCPU | Hourly Rate | Best Slots | Per-slot `s/upd` | Agg `games/hr` | Agg `dec/s` | `games / $` | `M dec / $` | GPU Util | Peak GPU VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RunPod L40S** | EPYC 7702 / 27.2 vCPU | **$1.09/hr** | **6** | `103.3s` | 53,936 | 3,418 | **49,483** | **11.29** | 95% | 43.0 / 44.4 GiB |
| **RunPod L40S** *(sweet spot)* | EPYC 7702 / 27.2 vCPU | **$1.09/hr** | **4** | `72.8s` | 51,283 | 3,179 | **47,049** | **10.50** | 85% | 29.5 / 44.4 GiB |
| **RunPod RTX PRO 6000 (G4)** | EPYC 9355 Zen5 / 13.6 vCPU | **$2.69/hr** | **8** | `62.4s` | **118,773** | **7,466** | **44,154** | **9.99** | 97% | 58.3 / 95.0 GiB |
| **RunPod RTX PRO 6000 (G4)** *(6-slot)* | EPYC 9355 Zen5 / 13.6 vCPU | **$2.69/hr** | **6** | `48.5s` | **114,454** | **7,278** | **42,548** | **9.74** | 96% | 43.4 / 95.0 GiB |
| **RunPod L4** | EPYC 9254 / 5.1 vCPU | $0.69/hr | **3** | `116.3s` | 23,889 | 1,497 | 34,622 | 7.81 | 95% | 20.2 / 22.0 GiB |
| **RunPod A100-80G PCIe** | EPYC 7763 / 26.4 vCPU | $2.09/hr | **8** | `123.4s` | 60,174 | 3,765 | 28,791 | 6.49 | 96% | 56.4 / 79.3 GiB |
| **Modal L40S** (`8c/48G`) | Fast host / 24 vCPU burst | ~$2.75/hr | **6** | `101.8s`\* | 67,440\* | 4,276\* | 24,524\* | 5.60\* | 95% | 43.0 / 44.4 GiB |
| **Modal L40S** (`8c/48G`) | Fast host / 24 vCPU burst | ~$2.75/hr | **4** | `60.7s` | 61,429 | 3,844 | 22,338 | 5.03 | 86% | 28.0 / 44.4 GiB |
| **Modal RTX PRO 6000 (G4)** (`16c/128G`) | 32 vCPU burst | ~$4.80/hr‡ | **8** | `71.1s` | **104,883** | **6,661** | 21,851‡ | 5.00‡ | 91% | 60.6 / 95.0 GiB |
| **Modal L40S** (`16c/64G`) | Fast host / 32 vCPU burst | ~$3.26/hr | **6** | `87.3s` | 63,629 | 4,009 | 19,518 | 4.43 | 93% | 42.6 / 44.4 GiB |
| **Modal L4** (`4c/32G`) | 20 vCPU burst | ~$1.19/hr | **3** | `119.2s` | 23,327 | 1,462 | 19,603 | 4.42 | 93% | 19.7 / 22.1 GiB |
| **Modal A100-SXM4-80G** (`16c/64G`, fast CPU)† | 32 vCPU burst | ~$3.96/hr | **6–8** | `100.5–113.6s` | 65,204–66,159 | 4,081–4,216 | 16,466–16,707 | 3.71–3.83 | 94% | 43.6–54.9 / 79.3 GiB |
| **Modal A100-SXM4-80G** (`16c/64G`, std CPU)† | 32 vCPU burst | ~$3.96/hr | **8** | `122.3s` | 60,744 | 3,770 | 15,339 | 3.43 | 94% | 56.2 / 79.3 GiB |

*\* The `modal-l40s-c8` `pack-s6` arm (`67,440 g/h`) and one `A100` `pack-s6` arm (`66,159 g/h`) showed an RSS spike to `18.1 GiB/slot` with higher slot-to-slot timing spread; `modal-l40s-c16` `pack-s6` (`63,629 g/h`, `87.3 s/upd`, clean `6.24 GiB/slot` RSS) is the cleaner steady-state L40S 6-slot reference (`~23.1k g/$` at `8c/48G` pricing). † During the packing run, both Modal `A100-40GB` and `A100-80GB` requests were placed on `A100-SXM4-80GB` hardware; pricing the 6-slot point at `A100-40GB` (`$3.46/hr` with 16c/64G) yields `~16.1–19.1k g/$`. ‡ At a leaner Modal `8c/64G` request (`~$3.92/hr`), Modal RTX PRO 6000 at 8 slots yields `~26.8k games/$` (`6.12M dec/$`).*

---

### 2. Full multi-slot packing curves & RunPod phase breakdowns

#### RunPod Secure Cloud (complete JSON phase breakdowns)

| GPU (`$/hr`) | Slots (`w`/`t`) | `s/upd` | Agg `g/h` | Agg `dec/s` | `g / $` | `coll` (`step` / `prep` / `inf` / `rec`) | `lrn` (`opt`) | GPU Util | VRAM (`total` / `slot`) | RSS/slot |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: |
| **L4** (`$0.69`) | 1 (`4`/`1`) | `54.5s` | 17,025 | 1,062 | 24.7k | `32.6s` (`3.6` / `3.2` / `24.3` / `0.3`) | `21.9s` (`0.40`) | 62% | 6.6G / 6.0G | 3.22G |
| **L4** (`$0.69`) | 2 (`2`/`1`) | `84.6s` | 21,881 | 1,350 | 31.7k | `42.7s` (`5.4` / `3.3` / `31.4` / `0.3`) | `41.9s` (`0.81`) | 85% | 13.4G / 6.4G | 3.19G |
| **L4** (`$0.69`) | **3** (`1`/`1`) | `116.3s` | **23,889** | **1,497** | **34.6k** | `52.8s` (`7.8` / `3.4` / `40.0` / `0.3`) | `63.4s` (`1.25`) | 95% | 20.2G / 6.4G | 3.18G |
| **L4** (`$0.69`) | 4 (`1`/`1`) | — | *CUDA OOM* | — | — | *22.0 GiB VRAM exhausted* | — | — | — | — |
| **L40S** (`$1.09`) | 1 (`4`/`2`) | `64.7s` | 14,311 | 895 | 13.1k | `51.0s` (`8.8` / `7.0` / `32.6` / `0.5`) | `13.7s` (`0.19`) | 20% | 8.3G / 7.6G | 3.16G |
| **L40S** (`$1.09`) | 2 (`4`/`2`) | `63.2s` | 29,368 | 1,824 | 26.9k | `48.2s` (`8.1` / `6.2` / `31.0` / `0.5`) | `15.0s` (`0.21`) | 50% | 15.3G / 7.6G | 3.21G |
| **L40S** (`$1.09`) | 3 (`4`/`2`) | `69.9s` | 39,792 | 2,529 | 36.5k | `46.6s` (`7.5` / `5.5` / `31.3` / `0.4`) | `23.3s` (`0.45`) | 73% | 23.7G / 7.8G | 3.33G |
| **L40S** (`$1.09`) | **4** (`4`/`2`) | `72.8s` | **51,283** | **3,179** | **47.0k** | `44.7s` (`7.8` / `5.5` / `29.0` / `0.4`) | `28.1s` (`0.59`) | 85% | 29.5G / 7.6G | 3.21G |
| **L40S** (`$1.09`) | **6** (`4`/`1`) | `103.3s` | **53,936** | **3,418** | **49.5k** | `53.2s` (`7.5` / `5.7` / `37.5` / `0.4`) | `50.1s` (`1.17`) | 95% | 43.0G / 7.5G | 3.20G |
| **A100-80G PCIe** (`$2.09`) | 1 (`4`/`2`) | `65.7s` | 14,033 | 866 | 6.7k | `51.3s` (`7.1` / `6.8` / `34.4` / `0.5`) | `14.3s` (`0.16`) | 19% | 6.7G / 6.1G | 3.18G |
| **A100-80G PCIe** (`$2.09`) | 2 (`4`/`2`) | `59.4s` | 31,039 | 1,933 | 14.9k | `42.8s` (`5.6` / `5.6` / `29.2` / `0.4`) | `16.6s` (`0.17`) | 54% | 13.5G / 6.3G | 3.27G |
| **A100-80G PCIe** (`$2.09`) | 4 (`4`/`2`) | `74.9s` | 49,424 | 3,094 | 23.6k | `46.2s` (`5.5` / `5.7` / `32.5` / `0.4`) | `28.6s` (`0.33`) | 85% | 27.5G / 6.2G | 3.24G |
| **A100-80G PCIe** (`$2.09`) | 6 (`4`/`1`) | `100.7s` | 55,212 | 3,459 | 26.4k | `55.5s` (`6.9` / `6.1` / `39.8` / `0.4`) | `45.1s` (`0.57`) | 95% | 42.9G / 7.6G | 3.26G |
| **A100-80G PCIe** (`$2.09`) | **8** (`3`/`1`) | `123.4s` | **60,174** | **3,765** | **28.8k** | `63.1s` (`7.4` / `6.3` / `46.6` / `0.4`) | `60.2s` (`0.79`) | 96% | 56.4G / 7.6G | 3.22G |
| **RTX PRO 6000** (`$2.69`) | 1 (`4`/`2`) | `22.9s` | 40,391 | 2,475 | 15.0k | `16.8s` (`2.2` / `2.3` / `11.2` / `0.2`) | `6.1s` (`0.10`) | 29% | 7.2G / 6.2G | 3.63G |
| **RTX PRO 6000** (`$2.69`) | 2 (`4`/`2`) | `25.0s` | 74,008 | 4,584 | 27.5k | `16.5s` (`2.2` / `2.3` / `10.9` / `0.2`) | `8.5s` (`0.14`) | 65% | 14.2G / 6.2G | 3.57G |
| **RTX PRO 6000** (`$2.69`) | 4 (`3`/`1`) | `36.6s` | 101,254 | 6,376 | 37.6k | `20.1s` (`3.1` / `2.3` / `13.5` / `0.2`) | `16.5s` (`0.33`) | 89% | 29.5G / 6.9G | 3.61G |
| **RTX PRO 6000** (`$2.69`) | **6** (`2`/`1`) | `48.5s` | **114,454** | **7,278** | **42.5k** | `23.3s` (`3.5` / `2.3` / `16.2` / `0.2`) | `25.2s` (`0.59`) | 96% | 43.4G / 6.4G | 3.62G |
| **RTX PRO 6000** (`$2.69`) | **8** (`1`/`1`) | `62.4s` | **118,773** | **7,466** | **44.2k** | `28.4s` (`5.5` / `2.3` / `19.2` / `0.2`) | `34.0s` (`0.81`) | 97% | 58.3G / 6.6G | 3.61G |
| **RTX PRO 6000** (`$2.69`) | 10 (`1`/`1`) | `78.9s` | 117,274 | 7,412 | 43.6k | `36.6s` (`5.6` / `2.5` / `27.2` / `0.2`) | `42.2s` (`1.02`) | 98% | 74.1G / 6.9G | 3.61G |

**What the RunPod phases reveal:**
- At 1 slot, L40S and A100 spend **78–79%** of the update in collection (`51s` vs `14s` learning), leaving the GPU 80% idle. RunPod's L4 actually ran *faster* solo (`54.5s` vs `64.7s`) because that L4 pod landed on a Zen4 EPYC 9254 while the L40S pod landed on a Zen2 EPYC 7702.
- From `1 → 4` slots on L40S, collection time actually *dropped* (`51.0s → 44.7s`) while learning only doubled (`13.7s → 28.1s`), yielding **3.58×** aggregate throughput (`14.3k → 51.3k g/h`). By 6 slots, GPU util hits 95% and learning scales linearly with contention (`50.1s`).

#### Modal multi-slot packing progression

| Container Spec (`$/hr`) | 1 slot | 2 slots | 3 slots | 4 slots | 6 slots | 8 slots |
| --- | --- | --- | --- | --- | --- | --- |
| **L4** `4c/32G` (`$1.19`) | `11.6k g/h` (38%) | `20.6k g/h` (81%) | **`23.3k g/h`** (93%) | *CUDA OOM* | — | — |
| **L4** `8c/48G` (`$1.55`) | — | `21.1k g/h` (79%) | — | — | — | — |
| **L40S** `8c/48G` (`$2.75`) | `21.6k g/h` (30%) | `40.0k g/h` (58%) | `54.8k g/h` (74%) | `61.4k g/h` (86%) | **`67.4k g/h`*** (95%) | — |
| **L40S** `16c/64G` (`$3.26`) | — | `38.9k g/h` (55%) | — | `58.2k g/h` (85%) | **`63.6k g/h`** (93%) | *CUDA OOM* |
| **A100-SXM4-80G** `16c/64G` (fast host) | `21.7k g/h` (26%) | `37.5k g/h` (62%) | — | `57.9k g/h` (88%) | **`66.2k g/h`*** (94%) | **`65.2k g/h`** (94%) |
| **A100-SXM4-80G** `16c/64G` (std host) | `14.1k g/h` (20%) | `26.8k g/h` (49%) | — | `49.3k g/h` (81%) | `55.6k g/h` (92%) | **`60.7k g/h`** (94%) |
| **RTX PRO 6000 (G4)** `16c/128G` (`$4.80`) | `33.9k g/h` (21%) | `37.4k g/h` (34%) | — | `66.5k g/h` (69%) | `89.9k g/h` (85%) | **`104.9k g/h`** (91%) |

---

### 3. Single-run scaling (`streams=256/512` × `minibatch_rows=256/512`, Modal, `seed=68101`)

| GPU (Actual Hardware) | Arm (`streams` / `rows` / `mb`) | `s/upd` | `games/hr` | `dec/s` | `coll` (`step` / `prep` / `inf`) | `lrn` (`opt`) | GPU Util | VRAM | RSS | `logR_sel_max` |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| **Modal L4** (22.1G) | `s1-st256-mb256` | `89.5s` | 10,326 | 632 | `64.5s` (`6.3`/`7.2`/`47.6`) | `24.9s` (`0.44`) | 36% | 7.3G | 6.1G | `0.00196` |
| **Modal L4** (22.1G) | `s1-st512-mb512` | `132.7s` | **13,955** (+35%) | **865** | `90.8s` (`12.2`/`12.4`/`60.1`) | `41.8s` (`0.46`) | 47% | 10.0G | 7.2G | `0.00233` |
| **Modal L40S** (44.4G) | `s1-st256-mb256` | `39.5s` | 23,390 | 1,442 | `28.9s` (`3.6`/`4.3`/`19.3`) | `10.6s` (`0.18`) | 29% | 6.1G | 6.0G | `0.00195` |
| **Modal L40S** (44.4G) | `s1-st256-mb512` | `36.2s` | 25,527 (+9%) | 1,562 | `28.2s` (`3.5`/`4.2`/`18.9`) | **`8.0s`** (`0.09`) | 29% | 10.1G | 6.3G | `0.00098` |
| **Modal L40S** (44.4G) | `s1-st512-mb256` | `65.1s` | 28,566 (+22%) | 1,730 | `44.2s` (`7.4`/`7.5`/`25.9`) | `20.9s` (`0.36`) | 37% | 6.5G | 7.1G | `0.00250` |
| **Modal L40S** (44.4G) | `s1-st512-mb512` | `62.1s` | **29,823** (+27%) | **1,845** | `45.9s` (`11.0`/`7.5`/`24.3`) | **`16.1s`** (`0.18`) | 37% | 9.9G | 7.5G | `0.00324` |
| **Modal A100-SXM4-40GB** | `s1-st256-mb256` | `48.2s` | 19,240 | 1,157 | `35.9s` (`4.8`/`5.0`/`24.0`) | `12.3s` (`0.15`) | 27% | 6.1G | 6.1G | `0.00246` |
| **Modal A100-SXM4-40GB** | `s1-st256-mb512` | `57.1s` | 16,150 | 982 | `49.3s` (`5.7`/`5.8`/`35.3`) | **`7.8s`** (`0.07`) | 23% | 9.3G | 6.3G | `0.00163` |
| **Modal A100-SXM4-40GB** | `s1-st512-mb256` | `79.3s` | **23,293** (+21%) | **1,455** | `53.8s` (`8.9`/`8.6`/`32.0`) | `25.5s` (`0.31`) | 32% | 7.2G | 7.2G | `0.00310` |
| **Modal A100-SXM4-40GB** | `s1-st512-mb512` | `80.9s` | 22,887 (+19%) | 1,430 | `64.9s` (`11.0`/`9.4`/`39.9`) | **`16.0s`** (`0.15`) | 29% | 10.3G | 7.3G | `0.00196` |
| **Modal A100-SXM4-80GB** | `s1-st256-mb256` | `69.3s` | 13,337 | 828 | *slower host CPU* | `14.0s` | 20% | 6.0G | 6.1G | — |
| **Modal A100-SXM4-80GB** | `s1-st256-mb512` | `54.8s` | 16,827 (+26%) | 1,036 | *slower host CPU* | **`7.9s`** | 20% | 9.2G | 6.2G | — |
| **Modal A100-SXM4-80GB** | `s1-st512-mb256` | `105.0s` | 17,619 (+32%) | 1,081 | `77.1s` | `27.9s` | 24% | 6.6G | 7.4G | — |
| **Modal A100-SXM4-80GB** | `s1-st512-mb512` *(u2 only)* | `100.3s` | **18,490** (+39%) | **1,132** | `83.5s` (`13.8`/`10.3`/`53.5`) | **`16.7s`** | — | 9.8G | 7.5G | — |

All completed scaling arms recorded `0` rejected steps, `0` nonfinite values, and clean `behavior_log_ratio_selected_abs_max <= 0.00324`.

---

## Operational findings and recommendations

1. **Default training recommendation:**
   - **Maximum games per dollar:** **RunPod L40S (`$1.09/hr`, ≥12 vCPU, ≥48 GB RAM) with `--slots 4`** (`51.3k g/h`, `47.0k g/$`, `72.8 s/upd`) or **`--slots 6`** (`53.9k g/h`, `49.5k g/$`).
   - **Maximum games per hour (and fastest per-seed wall clock at near-L40S unit cost):** **RunPod RTX PRO 6000 Blackwell (`$2.69/hr`, ≥16 vCPU, ≥64 GB RAM) with `--slots 6`** (`114.5k g/h`, `42.5k g/$`, `48.5 s/upd` per seed) or **`--slots 8`** (`118.8k g/h`, `44.2k g/$`, `62.4 s/upd` per seed; plateaus at 10 slots). It completely supersedes RunPod A100-80GB PCIe (`1.97×` faster/hr and `+54%` more games/$).
2. **When to use Modal:** When zero cold-start burst capacity or fast parallel fan-out across many short experiments matters more than unit cost (Modal's cached image started 6 GPUs in parallel in seconds with zero Rust/uv build per container). On Modal, keep CPU requests lean (`cpu=4` on L4, `cpu=8` on L40S/A100/PRO 6000) because Modal automatically bursts vCPUs up to 20–32 cores, and budget **≥10 GiB RAM per packed slot** (64–128 GiB total for 6–8 slots) because Modal RSS ran ~2× higher than RunPod (`6.1–6.5 GiB/slot`, spiking to `18 GiB` on two 6-slot runs).
3. **Why `streams=512` on `seed=68001` stalled in pass 1:** Streams `256..511` of `seed=68001` at random initialization hit a long `complete-games` tail (up to `max_game_actions=40,000`), stalling all 7 GPUs identically because every machine ran the same seed. Switching the scaling sweep to `seed=68101` eliminated the stall completely; `experiments/gpu_packing_bench.py` now defaults single-run scaling arms to `seed=68101`.
4. **Blackwell scaling ceiling:** On RunPod RTX PRO 6000 (95 GiB VRAM), packing beyond 8 slots gave zero additional throughput (`118.8k` at 8 slots / 97% GPU → `117.3k` at 10 slots / 98% GPU, while `pack-s12` stalled past 25 minutes). Keep RTX PRO 6000 packed at **6–8 slots** (`43–58 GiB` VRAM, leaving ample headroom).

---

## Reproducing or extending this benchmark

- **RunPod (via Etude):**
  ```bash
  etude ondemand add bench-rp-l40s --provider runpod --gpu "NVIDIA L40S" \
    --vcpus 12 --memory-gb 48 --disk-gb 50 --max 1 --max-usd-per-hour 1.75 \
    --startup-seconds 900 --delivery-seconds 300
  etude queue experiments/gpu_packing_bench.py --job runpod-l40s --rent bench-rp-l40s --source r2
  ```
- **Modal (parallel cached image):**
  ```bash
  uv run --no-project --with modal modal run scripts/modal_gpu_bench.py --mode pack
  uv run --no-project --with modal modal run scripts/modal_gpu_bench.py --mode scale
  ```
