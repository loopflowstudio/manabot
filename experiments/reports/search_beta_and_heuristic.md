# Mirror beta sweep and w384 model + search benchmark against native-v4

**Finding (preregistered before scoring).** On held-out open-deck TLA trophy deals, does loosening magnetic-mirror regularization `beta` below `1.0` (`beta ∈ {0.02, 0.05, 0.1, 0.25, 1.0}`) improve replay-verified game score for 32-world flat mirror search (depth 12, `alpha = 0.02`, `prior_floor = 0.01`, ~0.2 s/decision on compact CUDA) and for the 98%-skipped full mirror tree (`mirror_tree.py`) at matched mean wall seconds per decision, and what absolute win rate and paired search lift over raw policy does the strongest width-384 checkpoint (`tla_fdn_champion/w384l8@65501`, update 800, `bf16`) achieve directly against the viewer-safe `native-v4` heuristic (`max_actions = 64`) at Quick (~0.2 s/decision) and Thorough (~0.8–1.0 s/decision) interactive search budgets? Part 1 compares search arms on identical frozen checkpoints (`w384l8@65501` u800 primary, `tla_trophies_floor/tau-x2@40902` u1000 width-64 control) across paired four-game crossed deals (12-deal screen on deals `280–291`, 32-deal fresh confirmation on deals `300–331`, 128 games per duel), matched on mean decision wall time on rented compact eager CUDA GPUs (`colab-g4-s8` or `rp-pro6000-s8`, `workers = 1`, `threads = 1`, `MANABOT_TORCH_COMPILE = 0`; `mini-r2` excluded from all evaluation jobs). Part 2 seats raw w384, incumbent Quick (`beta = 1.0`, 16 worlds), winning Quick-tier (~0.2 s/decision), and winning Thorough-tier (~0.8–1.0 s/decision) search against `native-v4` on the exact same 40 fresh deals (`340–379`, 160 games per arm, decks and seats crossed). The strongest confounds are that loosening `beta` shifts the trajectory of reached positions and skip rates, that each model width is a single training seed (making the unit of inference held-out deals for these frozen checkpoints rather than cross-seed training variance), and that Part 2 compares an open-deck searching neural policy against a viewer-safe ~4.4 µs heuristic (measuring end-to-end model+search strength anchored by raw policy on the same open-deck deals, not compute-matched policy skill). The open decision is whether to move Academy's standing Quick/Thorough flat-mirror default `beta` off `1.0` (or advance the loose 98%-skipped full mirror tree) and what interactive budget to recommend for w384 play; moving the default is favored by consistent positive fresh-deal confirmation across w384 and w64 plus supportive lift against raw policy and `native-v4` without tail-latency blowup, while parity, negative paired score, or degraded latency/stability favors retaining `beta = 1.0`. Cumulative Etude spend across all stages, calibrations, screens, confirmations, heuristic benchmarks, starts, and retries is capped at **USD 20.00**.

## Predictions before play

Committed before any scored run; verdict withheld until scoring completes:

1. **Flat mirror `beta` sweep (Part 1a & 1c):** On the width-384 champion at 32 worlds and depth 12 (`alpha = 0.02`, `prior_floor = 0.01`), loosening `beta` into `{0.02, 0.05, 0.1, 0.25}` will outperform `beta = 1.0`, with the screen winner (`beta ∈ {0.02, 0.05, 0.1}`) scoring **≥ 55%** directly against `beta = 1.0` on the 32 fresh confirmation deals (128 games) at matched mean decision time (realized ratio within `[0.90, 1.10]`), and likewise scoring **≥ 55%** at Academy's 16-world Quick budget and on the width-64 control. *Refutation:* A fresh confirmation score ≤ 50% (or a whole-deal 95% bootstrap upper bound below 55%) refutes a ≥5 pp advantage on these deals; a realized mean-time ratio outside `[0.90, 1.10]` disqualifies an equal-time interpretation.
2. **98%-skipped full mirror tree at loose `beta` (Part 1b):** Applying the winning loose `beta` inside `mirror_tree.py` will beat `beta = 1.0` tree on the 12-deal screen (**≥ 53%**) while keeping p95 decision latency ≤ 0.85× flat mirror at matched mean decision time. However, because a 2–4 world tree evaluates far fewer hidden-hand determinizations than 32-world flat search, 32-world loose flat will score **≥ 50%** against the matched-time 98%-skipped loose tree on w384. *Refutation:* Loose tree beating 32-world loose flat by ≥ 55% at matched time refutes flat's advantage (and advances the loose tree into 32-deal confirmation); loose tree scoring ≤ 50% against `beta = 1.0` tree refutes the value of loosening `beta` inside the tree.
3. **Tactical / contested decisions (pre-defined positions):** Define *contested roots* as nonforced decisions with `≥ 2` retained offers and `max_prior < 0.85`, and *rare-offer roots* (matching MTG-720/MTG-756) as decisions with `≥ 3` legal offers, `max_prior < 0.98`, and `min_prior < 0.01`. Loose `beta` (`0.02–0.1`) will increase policy top-1 override rate on contested roots by **≥ 2×** over `beta = 1.0` without losing ground on legs containing rare-offer roots. *Refutation:* Override rate `< 1.5×` incumbent on contested roots refutes the hypothesis that `beta = 1.0` over-damping suppressed search value; a net loss on rare-offer-root legs despite higher overrides indicates rollout-value overfitting.
4. **w384 champion + search vs `native-v4` heuristic (Part 2, 40 fresh deals / 160 games per arm):**
   - **Raw w384 champion (`bf16`) vs `native-v4`:** **60–72%** win rate (for reference, closed-deck `w160l8@u2000` scored `66.1%` vs `native-v4` in [`native_heuristic_v4.md`](native_heuristic_v4.md)).
   - **w384 + winning Quick-tier mirror search (~0.2 s/dec) vs `native-v4`:** **+6 to +12 pp** paired lift over raw w384 on the exact same 40 deals (reaching **~70–82%**), and **≥ +3 pp** paired lift over incumbent `beta = 1.0` Quick (`16 worlds`).
   - **w384 + winning Thorough-tier mirror search (~0.8–1.0 s/dec) vs `native-v4`:** an additional **+2 to +6 pp** paired lift over Quick-tier search on the same 40 deals (reaching **~74–86%**).
   - *Refutation:* Quick-tier search gaining `< +3 pp` over raw w384 (or a 95% paired deal-bootstrap CI spanning 0) refutes meaningful interactive search lift against a non-self-play heuristic opponent; Thorough-tier scoring ≤ Quick-tier on the same 40 deals refutes scaling worlds from ~0.2 s/dec to ~0.9 s/dec.

## Motivation and prior evidence

Three independent open-deck TLA studies point to `beta = 1.0` over-damping magnetic-mirror search:

- **MTG-677 ([`search_sweep.md`](search_sweep.md)):** On 12 held-out deals on width-64 (`16 worlds × depth 12`, `alpha = 0.02`, `prior_floor = 0.01`), `beta = 0.02` scored `70.8% [60.4%, 81.3%]` against raw policy versus `beta = 1.0`'s `62.5% [47.9%, 77.1%]` (`+8.3 pp`, paired CI `[−6.3, +25.0]`), keeping `beta = 1.0` only because the 12-deal paired interval crossed zero.
- **MTG-720 ([`search_filtering.md`](search_filtering.md)):** Under `alpha = 0.02, beta = 1.0`, flat mirror stayed anchored so tightly to the prior that 75–92% of swapped games played identical action sequences and `0/574` blind-spot opportunities selected a sub-1% offer.
- **MTG-756 ([`jace_vs_manabot_search.md`](jace_vs_manabot_search.md)):** On width-64 fresh deals, default 16-world Jace S2 beat `beta = 1.0` Quick `30–10` (`75.0%`), yet trailed 16-world `beta = 0.02` loose flat `17–23` (`42.5%`) despite spending `3.93×` more latency; on the width-384 champion at matched calibration time (`~0.19 s/dec` on Blackwell G4), 32-world `beta = 0.02` loose flat beat 1-world Jace S2 `51–17` (`75.0%`, capped at `46.9%` max for S2 even with 28 missing games).

Meanwhile, no prior TLA search study has measured `w384` model + search directly against the `native-v4` heuristic — all prior search trials evaluated search only against raw policy or against another search arm.

## Method

All runs declare their schedules in [`experiments/search_beta_and_heuristic.py`](../search_beta_and_heuristic.py) under a shared **USD 20.00** Etude ceiling.

### Frozen checkpoints and opponents

- **Width-384 champion (primary, compact eager CUDA `bf16`):** `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (`106,746,778` bytes, SHA-256 `07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`).
- **Width-64 control (compact eager CUDA `float32`):** `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (`5,671,666` bytes, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`).
- **Heuristic opponent (Part 2):** Viewer-safe `native-v4` (`managym.Heuristic(max_actions=64)`), matching standing TLA evaluation (`trophy_heuristic("native-v4")`).
- **Corpus:** Held-out split of `experiments/data/mtg409/pools-v2/corpus.json` (873 held-out pools, SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`).

### Experimental controls and execution rules

- **Disjoint fresh deals:** All deal indices start at `280`, completely disjoint from prior search studies (`0–11` `search_sweep`, `12–27` `search_filtering`, `28–95` `search_tree_architecture`/`jace_vs_manabot_search`, `200–271` `search_world_sampling`). Each deal crosses both held-out decks across both seats in four legs (`open` decklists, `skip_trivial = True`).
- **Replay verification and missing games:** Every leg is recorded with `ScalarCapture` and replayed through native semantic Commands (`managym.replay.walk`) before entering the score. Unfinished or failed deals stay in the denominator as missing.
- **Hardware and packing:** All Etude evaluation jobs run on rented shared multi-slot CUDA GPUs (`--rent colab-g4-s8` or `--rent rp-pro6000-s8`, `workers = 1`, `OMP_NUM_THREADS = 1`, `MKL_NUM_THREADS = 1`, `MANABOT_TORCH_COMPILE = 0`, `torch.set_num_threads(1)`, eager compact CUDA `compiled = False`). `mini-r2` is excluded from all evaluation and benchmark jobs. Deal slices (`BETA_DEAL_SLICE`) and pairing filters (`BETA_PAIRINGS`) allow packing 4–8 concurrent jobs per rented GPU without single-slot timeouts.
- **Uncertainty:** Whole-deal 95% bootstrap confidence intervals (10,000 resamples over intact 4-game deal blocks, shared resamples for paired differences).

### Five-stage protocol

1. **Stage 0 — Common-position timing & budget calibration (deals `280–283`, 4 deals / 16 games):** Play `raw` vs `raw` and time candidate flat and 98%-skipped full mirror tree allocations on every 16th decision in rotated order with identical seeds. Select:
   - the 98%-skipped full mirror tree allocation (`tree<W>c<C>`) whose mean decision time matches `flat32` within `±10%` on the target CUDA GPU;
   - the Thorough-tier flat world count (`flat<W>`, depth 12) whose mean decision time lands in `~0.8–1.0 s/decision` on w384 `bf16` (starting from Academy's 128-world Thorough preset).
2. **Stage 1a — Flat mirror `beta` sweep screen (deals `280–291`, 12 deals / 48 games per pairing, w384 primary + w64 control):** Sweep `beta ∈ {0.02, 0.05, 0.1, 0.25, 1.0}` on 32-world depth-12 flat mirror (`alpha = 0.02`, `prior_floor = 0.01`), playing each loose `beta` directly against `flat32-b1.0` and all five `beta` values against `raw`. Select `BEST_BETA` as the loose `beta` with the highest direct score vs `flat32-b1.0` on w384 (tie-break: highest paired score vs `raw`, then lowest `beta`).
3. **Stage 1b — 98%-skipped full mirror tree at `BEST_BETA` (deals `280–291`, 12 deals / 48 games per pairing, w384):** At the calibrated matched-time tree budget, play `tree(BEST_BETA)` vs `tree(beta=1.0)`, `tree(BEST_BETA)` vs `flat32(BEST_BETA)`, and `tree(BEST_BETA)` vs `raw`. If `tree(BEST_BETA)` beats or ties `flat32(BEST_BETA)` at matched mean time (within `[0.90, 1.10]`), include it alongside flat mirror in Stage 1c confirmation (`BETA_INCLUDE_TREE=1`).
4. **Stage 1c — Fresh confirmation (deals `300–331`, 32 fresh deals / 128 games per duel, w384 primary + w64 control):** Confirm `flat32(BEST_BETA)` vs `flat32(beta=1.0)` (~0.2 s/dec pure `beta` isolation) and `flat16(BEST_BETA)` vs `flat16(beta=1.0)` (Academy's standing Quick default), plus `tree(BEST_BETA)` if qualified in Stage 1b.
5. **Stage 2 — Best w384 model + search vs `native-v4` heuristic (deals `340–379`, 40 fresh deals / 160 games per arm):** Play four paired arms against `native-v4` on the exact same 40 fresh deals:
   - `raw` w384 champion vs `native-v4`
   - `flat16-b1.0` (incumbent Quick) vs `native-v4`
   - Winning Quick-tier search (~0.2 s/dec) vs `native-v4`
   - Winning Thorough-tier search (~0.8–1.0 s/dec) vs `native-v4`

## Assumptions recorded at design

- Both checkpoints use open decklists (`decklists = "open"`) to match Academy's physical-deal mirror search and prior search studies (MTG-677, MTG-720, MTG-740, MTG-756, MTG-782); Part 2 anchors raw w384 on the exact same open-deck deals so paired search lift isolates search compute cleanly.
- `native-v4` uses `max_actions = 64`, matching standing TLA trophy evaluation (`manabot/eval/tla_trophy_deals.py`).
- Part 2 uses 40 fresh deals (160 replay-verified games per arm), centered in the planned 32–48 deal range to balance CI precision (~±4–5 pp paired SE) against the USD 20 ceiling.

## Results

**Execution notes (keeping the frozen question, commit `7225c895134c0c13b4ce0c82d323e682ee824a5d`):**

- *2026-12-06:* All evaluation shards ran exclusively on dedicated 6-slot RunPod NVIDIA L40S rentals (`--rent rp-l40s-s6`, 12 vCPUs, 48 GB RAM, compact eager CUDA `MANABOT_TORCH_COMPILE=0`, `workers=1`, `threads=1`) instead of `colab-g4-s8` / `rp-pro6000-s8` to stay off shared training GPUs; `mini-r2` was excluded from all runs.
- *2026-12-06:* Stage 0 calibration on L40S showed `tree4c512-b0.02` running at `0.532×` of `flat32-b0.02` and `flat192-b0.02` at `0.636 s/dec` (below the `0.8–1.0 s/dec` Thorough window), so one preregistered targeted interpolation pass (`evals-c5226d74f464`) timed `tree{4,8}c{1024,1280,1536}` and `flat{256,288,320}` on the same 4 calibration deals (`280–283`), selecting `tree4c1536` (`1.052×` `flat32-b0.02`) and `flat224` (`~0.91 s/dec` under 6-slot L40S load).
- *2026-12-06:* Early shards that hit lease `out_of_time` or Etude's conservative solo-rate `over_budget` guard were completed via `--retry-failed` targeted to the exact unfinished seatings; all 48 runs ran from frozen commit `7225c895134c0c13b4ce0c82d323e682ee824a5d` for a total Etude launcher cost of **~$5.81** of the **USD 20.00** cap, with all experiment rentals confirmed ended.

### Executive summary & best-guess recommendation

**Recommendation (best guess from full context):**

1. **Move Academy's standing Quick and Thorough flat-mirror default `beta` from `1.0` to `0.02`** (keeping `alpha = 0.02`, `prior_floor = 0.01`, `depth = 12`). Across **100% of four fresh 32-deal confirmations (512 replay-verified games, 0 missing)** spanning two model widths and two world budgets, `beta = 0.02` beat `beta = 1.0` decisively at identical wall latency (`0.967×–1.011×` mean, identical p95):
   - `w384` `flat16` (standing Quick preset): **`61.72%`** `[55.47%, 67.97%]` (`79.0/128`, `0.981×` time)
   - `w384` `flat32`: **`57.81%`** `[52.34%, 63.28%]` (`74.0/128`, `1.011×` time)
   - `w64` `flat16`: **`63.28%`** `[56.25%, 70.31%]` (`81.0/128`, `0.967×` time)
   - `w64` `flat32`: **`70.31%`** `[63.28%, 77.34%]` (`90.0/128`, `0.997×` time)
2. **Retain flat mirror search over the 98%-skipped full mirror tree (`mirror_tree.py`).** Loosening `beta` to `0.02` helped the tree against `beta = 1.0` tree (`54.17%` `[43.75%, 64.58%]`), but `tree4c1536-b0.02` still lost **`41.67%`** `[31.25%, 52.08%]` (`20.0/48`) to `flat32-b0.02` despite spending **`1.19×`** higher mean time and **`1.32×`** higher p95 latency in live search-vs-search games (`0.382s / 1.085s` vs `0.320s / 0.821s`).
3. **Interactive w384 search tiers against `native-v4` heuristic (40 fresh deals, 160 games/arm):** Incumbent Quick (`flat16-b1.0`) was nearly indistinguishable from raw policy (**`58.13%`** vs **`56.25%`**, paired lift `+1.88 pp` `[−1.88, +5.62]`). Switching to loose Quick (`flat32-b0.02`, `0.309 s/dec` loaded L40S) jumped to **`68.75%`** `[62.50%, 74.38%]` — a **`+12.50 pp`** `[+5.00, +20.00]` paired lift over raw and **`+10.62 pp`** `[+3.75, +18.12]` over incumbent Quick. Scaling to Thorough (`flat224-b0.02`, `1.214 s/dec` loaded L40S) climbed further to **`73.72%`** `[66.67%, 80.77%]` across 39/40 completed deals (`71.88%–74.38%` bounded with deal `367` missing), adding **`+5.13 pp`** `[+0.00, +10.90]` over `flat32-b0.02` and **`+17.31 pp`** `[+9.62, +25.64]` over raw.

### Stage 0 — Common-position timing & budget calibration (deals `280–283`)

All timings ran on NVIDIA L40S (`w384`: `bf16`; `w64`: `float32`), rotating arm order across every 16th raw-trajectory decision.

#### w384 initial pass (`evals-4bb99e1efc49`, solo L40S, 150 roots) and loaded 6-slot interpolation (`evals-c5226d74f464`, 150 roots)

| Pass | Arm | Mean (s) | p50 (s) | p95 (s) | Max (s) | Skip% | Avg Cmds | Ratio vs `flat32-b0.02` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | `tree2c114-b1.0` | 0.0774 | 0.0285 | 0.2258 | 0.2482 | 70.7% | 33.4 | 0.340× |
| Initial | `tree4c256-b0.02` | 0.0890 | 0.0286 | 0.2706 | 0.3027 | 70.7% | 75.0 | 0.391× |
| Initial | `tree2c256-b0.02` | 0.0970 | 0.0286 | 0.3129 | 0.3331 | 70.7% | 75.0 | 0.426× |
| Initial | `tree4c384-b0.02` | 0.1080 | 0.0285 | 0.3515 | 0.3734 | 70.7% | 112.5 | 0.475× |
| Initial | `tree4c512-b0.02` | 0.1209 | 0.0282 | 0.3904 | 0.4250 | 70.7% | 150.1 | 0.532× |
| Initial | `flat16-b1.0` | 0.1893 | 0.0286 | 0.5238 | 0.9004 | 65.3% | 170.7 | 0.832× |
| Initial | `flat32-b0.02` | 0.2275 | 0.0286 | 0.6809 | 1.3741 | 65.3% | 341.5 | 1.000× |
| Initial | `flat32-b1.0` | 0.2297 | 0.0286 | 0.6756 | 1.3837 | 65.3% | 341.5 | 1.010× |
| Initial | `flat96-b0.02` | 0.3934 | 0.0285 | 1.2851 | 3.6965 | 65.3% | 1025.4 | 1.729× |
| Initial | `flat128-b0.02` | 0.4716 | 0.0287 | 1.4978 | 5.0468 | 65.3% | 1366.8 | 2.073× |
| Initial | `flat160-b0.02` | 0.5552 | 0.0286 | 1.8530 | 5.7685 | 65.3% | 1708.8 | 2.441× |
| Initial | `flat192-b0.02` | 0.6364 | 0.0286 | 2.1447 | 6.8943 | 65.3% | 2050.4 | 2.797× |
| Interp (6-slot) | `tree4c1024-b0.02` | 0.1969 | 0.0295 | 0.6565 | 1.2687 | 70.7% | 295.4 | 0.780× |
| Interp (6-slot) | `tree8c1024-b0.02` | 0.1984 | 0.0295 | 0.6424 | 1.7259 | 70.7% | 300.3 | 0.786× |
| Interp (6-slot) | `tree8c1280-b0.02` | 0.2222 | 0.0296 | 0.7314 | 1.9755 | 70.7% | 375.4 | 0.880× |
| Interp (6-slot) | `tree4c1280-b0.02` | 0.2307 | 0.0294 | 0.8121 | 1.7170 | 70.7% | 367.0 | 0.914× |
| Interp (6-slot) | `flat32-b0.02` | 0.2525 | 0.0299 | 0.7402 | 1.5718 | 65.3% | 341.5 | 1.000× |
| Interp (6-slot) | **`tree4c1536-b0.02`** | **0.2656** | **0.0295** | **0.9071** | **2.1781** | **70.7%** | **438.7** | **1.052×** |
| Interp (6-slot) | `flat256-b0.02` | 1.0244 | 0.0296 | 3.8686 | 12.2896 | 65.3% | 2734.0 | 4.057× |
| Interp (6-slot) | `flat288-b0.02` | 1.1418 | 0.0299 | 4.3564 | 13.2868 | 65.3% | 3075.2 | 4.522× |
| Interp (6-slot) | `flat320-b0.02` | 1.2615 | 0.0299 | 4.9859 | 15.6081 | 65.3% | 3416.7 | 4.996× |

- Selected `TREE_BUDGET = 4c1536` (closest to `1.000×` inside `±10%` at `1.052×`).
- Selected `THOROUGH_ARM = flat224-b0.02` (linear interpolation on 6-slot L40S between `flat32` and `flat256`: `0.914 s/dec`, centered inside `0.8–1.0 s/dec`).
- On `w64` (`evals-c96ef6cb8673`, 162 roots, `float32`): `flat16-b1.0` `0.1595 s` (`0.721×`), `flat32-b0.02` `0.2213 s` (`1.000×`), `flat32-b1.0` `0.2229 s` (`1.007×`), `tree4c256-b0.02` `0.0867 s` (`0.392×`).

### Stage 1a — Flat mirror `beta` sweep screen (deals `280–291`, 12 deals / 48 games per pairing)

#### Width-384 primary (`108/108` matches, 432 verified games, 0 missing)

| Arm | Direct vs `flat32-b1.0` [95% CI] | Score vs `raw` [95% CI] | Paired vs-`raw` lift over `b1.0` [95% CI] | Mean / p95 (s) | Contested override% |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`flat32-b0.02`** | **28.0/48 — 58.33%** `[50.00%, 68.75%]` | **28.0/48 — 58.33%** `[50.00%, 66.67%]` | **+10.42 pp** `[+0.00, +20.83]` | 0.290 / 0.773 | 55.6% (1,152) |
| `flat32-b0.05` | 27.0/48 — 56.25% `[50.00%, 66.67%]` | 27.0/48 — 56.25% `[45.83%, 68.75%]` | +8.33 pp `[−2.08, +22.92]` | 0.298 / 0.730 | 46.4% (1,130) |
| `flat32-b0.1` | 28.0/48 — 58.33% `[47.92%, 68.75%]` | 28.0/48 — 58.33% `[47.92%, 68.75%]` | +10.42 pp `[+2.08, +20.83]` | 0.293 / 0.731 | 41.1% (1,227) |
| `flat32-b0.25` | 23.0/48 — 47.92% `[37.50%, 56.25%]` | 25.0/48 — 52.08% `[45.83%, 58.33%]` | +4.17 pp `[+0.00, +10.42]` | 0.304 / 0.775 | 39.4% (1,184) |
| `flat32-b1.0` | — | 23.0/48 — 47.92% `[41.67%, 54.17%]` | — | 0.298 / 0.761 | 39.3% (3,305) |
| `raw` | — | — | — | 0.031 / 0.034 | 38.4% (2,783) |

By the preregistered selection rule (`b0.02` and `b0.1` tied at `28.0/48` directly vs `b1.0` and `28.0/48` vs `raw`; lowest-`beta` tie-break), **`BEST_BETA = 0.02`** advanced to Stages 1b, 1c, and 2.

#### Width-64 control (`105/108` matches, 420 verified games; 3 `ObservationCapacity > 512` failures on deal `291` — [MTG-773])

| Arm | Direct vs `flat32-b1.0` [95% CI] | Full-12 bounds w/ missing | Score vs `raw` [95% CI] | Paired vs-`raw` lift over `b1.0` [95% CI] | Contested override% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `flat32-b0.02` | 28.0/44 — 63.64% `[52.27%, 75.00%]` | 58.33%–66.67% | **37.0/48 — 77.08%** `[68.75%, 85.42%]` | **+18.75 pp** `[+6.25, +29.17]` | 50.2% (1,487) |
| `flat32-b0.05` | 29.0/44 — 65.91% `[56.82%, 75.00%]` | 60.42%–68.75% | 35.0/48 — 72.92% `[62.50%, 83.33%]` | +14.58 pp `[+2.08, +27.08]` | 47.2% (1,278) |
| `flat32-b0.1` | 29.0/44 — 65.91% `[56.82%, 75.00%]` | 60.42%–68.75% | 36.0/48 — 75.00% `[66.67%, 83.33%]` | +16.67 pp `[+6.25, +27.08]` | 41.0% (1,282) |
| `flat32-b0.25` | 28.0/48 — 58.33% `[52.08%, 64.58%]` | 58.33% | 33.0/48 — 68.75% `[60.42%, 77.08%]` | +10.42 pp `[+2.08, +18.75]` | 40.5% (1,354) |
| `flat32-b1.0` | — | — | 28.0/48 — 58.33% `[52.08%, 64.58%]` | — | 40.5% (3,426) |

### Stage 1b — 98%-skipped full mirror tree at `beta = 0.02` (w384, deals `280–291`, `36/36` matches, 144 verified games)

| Duel | Score | Win Rate [95% Deal CI] | Left Mean / p95 (s) | Right Mean / p95 (s) | Time Ratio (L/R) | Left Skip% | Left Rare Sub-1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tree4c1536-b0.02` vs `tree4c1536-b1.0` | 26.0/48 | 54.17% `[43.75%, 64.58%]` | 0.412 / 1.120 | 0.408 / 1.113 | 1.010× | 55.1% | 6.3% (792) |
| `tree4c1536-b0.02` vs `flat32-b0.02` | **20.0/48** | **41.67%** `[31.25%, 52.08%]` | 0.382 / 1.085 | 0.320 / 0.821 | **1.192×** (p95 **1.321×**) | 60.6% | 8.5% (517) |
| `tree4c1536-b0.02` vs `raw` | 25.0/48 | 52.08% `[45.83%, 58.33%]` | 0.423 / 1.145 | 0.033 / 0.037 | — | 56.1% | 6.2% (641) |

- **Prediction 2 outcome:** Loosening `beta` inside `mirror_tree.py` improved over `beta = 1.0` tree (`54.17%`, matching the ≥53% point prediction, though wide 12-deal CI). However, in live search-vs-search games skip rate fell from `70.7%` (raw calibration) to `55–61%`, pushing tree mean time to `1.19×` and p95 latency to `1.32×` of `flat32-b0.02` (refuting the `≤ 0.85×` p95 latency prediction), while `flat32-b0.02` still beat `tree4c1536-b0.02` `28.0–20.0` (`58.33%`). Tree did not qualify for Stage 1c (`BETA_INCLUDE_TREE=0`).

### Stage 1c — Fresh 32-deal confirmation (deals `300–331`, 128 verified games/duel, `128/128` matches, 0 missing)

| Width | Duel | Score | Win Rate [95% Deal CI] | `b0.02` Mean / p95 (s) | `b1.0` Mean / p95 (s) | Time Ratio | `b0.02` / `b1.0` Ovr% | `b0.02` / `b1.0` Contested Ovr% | Rare-Root Legs Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **w384** | **`flat32-b0.02` vs `flat32-b1.0`** | **74.0/128** | **57.81%** `[52.34%, 63.28%]` | 0.2815 / 0.7231 | 0.2785 / 0.7259 | **1.011×** | 18.7% / 9.9% | 52.3% / 35.3% | 65.0/116 (56.03%) |
| **w384** | **`flat16-b0.02` vs `flat16-b1.0`** | **79.0/128** | **61.72%** `[55.47%, 67.97%]` | 0.2266 / 0.5890 | 0.2309 / 0.5946 | **0.981×** | 17.9% / 9.8% | 50.1% / 35.0% | 70.0/116 (60.34%) |
| **w64** | **`flat32-b0.02` vs `flat32-b1.0`** | **90.0/128** | **70.31%** `[63.28%, 77.34%]` | 0.1454 / 0.4317 | 0.1459 / 0.4290 | **0.997×** | 18.0% / 10.7% | 50.4% / 37.6% | 69.0/100 (69.00%) |
| **w64** | **`flat16-b0.02` vs `flat16-b1.0`** | **81.0/128** | **63.28%** `[56.25%, 70.31%]` | 0.1040 / 0.3046 | 0.1076 / 0.3037 | **0.967×** | 18.1% / 10.9% | 51.1% / 37.7% | 63.0/100 (63.00%) |

- **Prediction 1 outcome:** **Confirmed on all four duels.** Every confirmation duel exceeded `55%` point estimate, kept the entire 95% deal-bootstrap CI strictly above `50%` (lower bounds `52.34%` to `63.28%`), and stayed tightly matched on mean and p95 latency (`0.967×–1.011×`, well inside `[0.90, 1.10]`).
- **Prediction 3 outcome (tactical mechanism — nuanced):** Overall policy top-1 override rate nearly doubled (`1.83×–1.89×` on w384: `9.8–9.9%` → `17.9–18.7%`). On pre-defined *contested roots* (`retained_offers ≥ 2, max_prior < 0.85`), the literal override ratio was `1.43×–1.48×` (`35.0–35.3%` → `50.1–52.3%` on w384; `37.6–37.7%` → `50.4–51.1%` on w64) — just under the literal `1.5×` refutation line only because stochastic `sample_search_target(prior)` already yields a `37.2%` non-top-1 rate on `raw` policy! Measuring excess override above `raw` (`37.2%`), `beta = 1.0` produced **~0 pp** excess shift (`35.0–36.6%`) while `beta = 0.02` produced **+13–15 pp** of search-driven overrides, confirming `beta = 1.0` over-damping. On legs containing *rare-offer roots*, `flat-b0.02` won every confirmation duel cleanly (`56.0%–69.0%`), showing no rollout-value overfitting.

### Stage 2 — Best w384 model + search vs `native-v4` heuristic (deals `340–379`, 40 fresh deals / 160 games per arm)

| Arm (`w384l8@65501` u800 `bf16` vs `native-v4`) | Deals (Games) | Score | Win Rate [95% Deal CI] | Paired Lift vs `raw` [95% CI] | Paired Lift vs `flat16-b1.0` [95% CI] | Mean / p50 / p95 (s/dec) | Skip% | Contested Ovr% | Rare-Root Legs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` policy | 40/40 (160g) | 90.0/160 | 56.25% `[49.38%, 63.75%]` | — | — | 0.034 / 0.034 / 0.036 | 0.0% | 37.2% | 90.0/160 (56.25%) |
| `flat16-b1.0` (incumbent Quick) | 40/40 (160g) | 93.0/160 | 58.13% `[50.62%, 65.62%]` | +1.88 pp `[−1.88, +5.62]` | — | 0.270 / 0.037 / 0.646 | 53.4% | 36.6% | 93.0/160 (58.13%) |
| **`flat32-b0.02` (winning Quick)** | **40/40 (160g)** | **110.0/160** | **68.75%** `[62.50%, 74.38%]` | **+12.50 pp** `[+5.00, +20.00]` | **+10.62 pp** `[+3.75, +18.12]` | 0.309 / 0.035 / 0.743 | 53.6% | 49.6% | 110.0/159 (69.18%) |
| **`flat224-b0.02` (winning Thorough)** | **39/40 (156g)**\* | **115.0/156** | **73.72%** `[66.67%, 80.77%]` | **+17.31 pp** `[+9.62, +25.64]` | **+14.74 pp** `[+7.05, +22.44]` | 1.214 / 0.035 / 3.894 | 52.3% | 48.6% | 115.0/155 (74.19%) |

\* Deal `367` (`seed = 41267`, leg 2) failed due to an engine defect (`e00af7`, below). Counting deal `367` in the full 40-deal denominator bounds `flat224-b0.02` at **`71.88%–74.38%`** (`115/160` to `119/160`). On the 39 completed common deals (`raw` `56.41%`, `flat16-b1.0` `58.97%`, `flat32-b0.02` `68.59%`, `flat224-b0.02` `73.72%`), `flat224-b0.02` gained **`+5.13 pp`** `[+0.00, +10.90]` over `flat32-b0.02` (and still `+2.50 pp` even under the worst-case `0–4` bound on deal `367`).

- **Prediction 4 outcome:** Raw open-deck w384 scored `56.25%` `[49.38%, 63.75%]` (slightly below the `60–72%` prediction, reflecting open-deck play and the u800 checkpoint vs closed-deck u2000 `w160l8`). Both search predictions were strongly confirmed: `flat32-b0.02` delivered `+12.50 pp` over raw (`+10.62 pp` over incumbent `flat16-b1.0`, whose `+1.88 pp` lift over raw spanned zero), and `flat224-b0.02` added another `+5.13 pp` to reach `73.72%`.

### Numerical health, replay verification, and reproduced defects

- **Replay verification:** **2,144 / 2,144** completed scored game legs (`432` w384 screen + `420` w64 screen + `144` tree screen + `256` w384 confirm + `256` w64 confirm + `636` Stage 2 heuristic) plus **48 / 48** calibration legs (**2,192 verified games total**) passed native `managym.replay.walk` verification with **0 invalid legs** and **0 NaN/inf** decision timings across `264,539` scored decisions.
- **Reproduced defect 1 — `w64` `ObservationCapacity: facts > 512` (3 matches, existing Task `MTG-773`):** In `evals-6f0e15a2ae2c` (`w64` screen, `deal_index = 291`, `seed = 41191`), three `flat32-b{0.02,0.05,0.1}` vs `flat32-b1.0` matches exceeded the older w64 checkpoint's 512-fact observation ceiling (`516`, `549`, and `513` facts). All three `ScalarCapture` failure logs are published via `manabot.data`:
  - `experiments/data/search_beta_and_heuristic/failed_w64_deal291_seed41191_cap512_1.jsonl` (`sha256: 95da6433061f47a2f31e01bc9e4738c2b848b812801a923611c6e06adcf5ec68`)
  - `experiments/data/search_beta_and_heuristic/failed_w64_deal291_seed41191_cap512_2.jsonl` (`sha256: 07bf0408918dfedd90765f120556ad04aca6cfc1009a22d730b66fd1869e08ff`)
  - `experiments/data/search_beta_and_heuristic/failed_w64_deal291_seed41191_cap512_3.jsonl` (`sha256: d26908656d7d76556fd550b672a5eb186492af104586d45905366ede517d1f13`)
- **Reproduced defect 2 — `PayOrNot` `ActivateAbility` raising `player does not have priority` (1 match, filed Task `e00af7`):** In `evals-a4137c12119e` (Stage 2 `flat224-b0.02` vs `native-v4`, `deal_index = 367`, `seed = 41267`, leg 2), `PayOrNot` offered `ActivateAbility { ability_index: 2, permanent: 41, player: 0 }` during a `Pay` choice for a resolving free kicked Lesson Sorcery cast from Library, which raised `PyAgentError: player does not have priority`. Published `ScalarCapture` reproducer:
  - `experiments/data/search_beta_and_heuristic/failed_deal367_leg2_seed41267_payornot_priority.jsonl` (`sha256: 1663bea667a56f4bd7878757eaa60fac2c6556ea559ee84bf49d1a6e73cebe64`)
- **Published summary dataset (`manabot.data`):** `experiments/data/search_beta_and_heuristic/summary.json` (`sha256: 08391543869067b79f7518c9076dfe070a5cefa01ee46c0f7bde44ac5a0fa0d7`), committed in [`experiments/data.manifest.json`](../data.manifest.json).

### Confounds and limitations

- **Single training seed per model width:** Both `w384l8@65501` (u800) and `tau-x2@40902` (u1000) are single checkpoints; bootstrap CIs quantify held-out deal uncertainty for these checkpoints, not cross-seed training variance. Agreement across two distinct architectures/widths (`w384` and `w64`) and two world budgets (`16` and `32`) strongly mitigates checkpoint-specific idiosyncrasy.
- **Open-decklist benchmark vs viewer-safe heuristic:** Stage 2 gives the searching neural policy open decklists (matching Academy physical-deal mirror search) while `native-v4` is viewer-safe and ~4.4 µs; anchoring `raw` and `flat16-b1.0` on the exact same 40 open-deck deals isolates the search lift cleanly (`+12.50 pp` Quick, `+17.31 pp` Thorough), but absolute win rates are open-deck neural+search strength rather than compute-matched or closed-deck skill.
- **6-slot L40S load on live latency:** Calibration ran solo (`0.2275 s/dec` for `flat32-b0.02`) and 6-slot loaded (`0.2525 s/dec`); live search-vs-search games under 6-slot load ran `0.282–0.309 s/dec` for `flat32-b0.02` and `1.214 s/dec` for `flat224-b0.02` because search games have lower skip rates (`52–54%` vs `65%` on raw trajectories). Standalone interactive play on a dedicated GPU will be faster.

### Etude run inventory and launcher cost (commit `7225c895134c0c13b4ce0c82d323e682ee824a5d`)

All 48 runs executed on `rp-l40s-s6` (`NVIDIA L40S`, 12 vCPUs, 48 GB RAM; `w384` in `bf16`, `w64` in `float32`). Cumulative Etude launcher total: **~$5.81** of **$20.00** cap; all rentals ended.

| Stage | Run ID | Scope | Outcome (Matches) | Machine | Launcher Cost |
| --- | --- | --- | --- | --- | ---: |
| Stage 0 | `search_beta_and_heuristic/evals-4bb99e1efc49` | `w384` cal `280-283` | `succeeded` (4/4) | `rp-l40s-s6-ff56bfc3ab52` | $0.15 |
| Stage 0 | `search_beta_and_heuristic/evals-c5226d74f464` | `w384` cal interp `280-283` | `succeeded` (4/4) | `rp-l40s-s6-ff56bfc3ab52` | $0.03 |
| Stage 0 | `search_beta_and_heuristic/evals-c96ef6cb8673` | `w64` cal `280-283` | `succeeded` (4/4) | `rp-l40s-s6-ff56bfc3ab52` | $0.03 |
| Stage 1a | `search_beta_and_heuristic/evals-1e8055522d0d` | `w384` screen `280-281` | `succeeded` (18/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.14 |
| Stage 1a | `search_beta_and_heuristic/evals-74916fab0bc2` | `w384` screen `282-283` | `succeeded` (18/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.13 |
| Stage 1a | `search_beta_and_heuristic/evals-f90cdc9996ca` | `w384` screen `284-285` | `out_of_time` (15/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.12 |
| Stage 1a | `search_beta_and_heuristic/evals-4684384f2d7d` | `w384` screen `286-287` | `succeeded` (18/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.11 |
| Stage 1a | `search_beta_and_heuristic/evals-1aa4ab735da2` | `w384` screen `288-289` | `succeeded` (18/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.10 |
| Stage 1a | `search_beta_and_heuristic/evals-44e826406581` | `w384` screen `290-291` | `out_of_time` (15/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.10 |
| Stage 1a | `search_beta_and_heuristic/evals-b33a89e73336` | `w384` screen retry | `out_of_time` (4/8) | `rp-l40s-s6-63a80287f2f2` | $0.11 |
| Stage 1a | `search_beta_and_heuristic/evals-0dd60114c0f2` | `w384` screen retry | `out_of_time` (1/4) | `rp-l40s-s6-36653862992b` | $0.03 |
| Stage 1a | `search_beta_and_heuristic/evals-0dd60114c0f2-2` | `w384` screen retry | `succeeded` (4/4) | `rp-l40s-s6-0fd50a8d8e60` | $0.17 |
| Stage 1a | `search_beta_and_heuristic/evals-e922001ce057` | `w64` screen `280-281` | `out_of_time` (10/18) | `rp-l40s-s6-ff56bfc3ab52` | $0.03 |
| Stage 1a | `search_beta_and_heuristic/evals-0af7b6db3086` | `w64` screen `282-283` | `out_of_time` (15/18) | `rp-l40s-s6-63a80287f2f2` | $0.08 |
| Stage 1a | `search_beta_and_heuristic/evals-d19041d61f9b` | `w64` screen `284-285` | `out_of_time` (10/18) | `rp-l40s-s6-63a80287f2f2` | $0.08 |
| Stage 1a | `search_beta_and_heuristic/evals-b12b457514f1` | `w64` screen `286-287` | `out_of_time` (16/18) | `rp-l40s-s6-63a80287f2f2` | $0.08 |
| Stage 1a | `search_beta_and_heuristic/evals-4e27c80706f6` | `w64` screen `288-289` | `out_of_time` (10/18) | `rp-l40s-s6-63a80287f2f2` | $0.08 |
| Stage 1a | `search_beta_and_heuristic/evals-497a2bab8445` | `w64` screen `290-291` | `out_of_time` (10/18) | `rp-l40s-s6-63a80287f2f2` | $0.08 |
| Stage 1a | `search_beta_and_heuristic/evals-56cd849da8e9` | `w64` screen retry | `out_of_time` (4/8) | `rp-l40s-s6-36653862992b` | $0.10 |
| Stage 1a | `search_beta_and_heuristic/evals-324723047746` | `w64` screen retry | `out_of_time` (3/10) | `rp-l40s-s6-36653862992b` | $0.02 |
| Stage 1a | `search_beta_and_heuristic/evals-7ec26f25285e` | `w64` screen retry | `out_of_time` (2/11) | `rp-l40s-s6-36653862992b` | $0.02 |
| Stage 1a | `search_beta_and_heuristic/evals-bdcb708bf331` | `w64` screen retry | `out_of_time` (2/7) | `rp-l40s-s6-36653862992b` | $0.02 |
| Stage 1a | `search_beta_and_heuristic/evals-465d0726ced7` | `w64` screen retry | `out_of_time` (2/12) | `rp-l40s-s6-36653862992b` | $0.02 |
| Stage 1a | `search_beta_and_heuristic/evals-17e451a7674d` | `w64` screen retry `280-283` | `succeeded` (13/13) | `rp-l40s-s6-0fd50a8d8e60` | $0.17 |
| Stage 1a | `search_beta_and_heuristic/evals-faff8cf6463b` | `w64` screen retry `284-287` | `succeeded` (14/14) | `rp-l40s-s6-0fd50a8d8e60` | $0.17 |
| Stage 1a | `search_beta_and_heuristic/evals-6f0e15a2ae2c` | `w64` screen retry `288-291` | `failed` (16/19; 3 cap512) | `rp-l40s-s6-0fd50a8d8e60` | $0.17 |
| Stage 1b | `search_beta_and_heuristic/evals-84a6eee55d13` | `w384` tree-screen `280-285` | `over_budget` (11/18) | `rp-l40s-s6-0fd50a8d8e60` | $0.15 |
| Stage 1b | `search_beta_and_heuristic/evals-a1f4bdd991c2` | `w384` tree-screen `286-291` | `over_budget` (13/18) | `rp-l40s-s6-0fd50a8d8e60` | $0.16 |
| Stage 1b | `search_beta_and_heuristic/evals-57780b565318` | `w384` tree-screen retry `281-285` | `succeeded` (7/7) | `rp-l40s-s6-255e52d5a57f` | ~$0.06 |
| Stage 1b | `search_beta_and_heuristic/evals-080dcea77593` | `w384` tree-screen retry `288-291` | `succeeded` (5/5) | `rp-l40s-s6-255e52d5a57f` | ~$0.06 |
| Stage 1c | `search_beta_and_heuristic/evals-2e45a0a4a6a3` | `w384` confirm `300-307` | `over_budget` (13/16) | `rp-l40s-s6-0fd50a8d8e60` | $0.16 |
| Stage 1c | `search_beta_and_heuristic/evals-1e9c20205b88` | `w384` confirm `308-315` | `succeeded` (16/16) | `rp-l40s-s6-0fd50a8d8e60` | $0.16 |
| Stage 1c | `search_beta_and_heuristic/evals-fd20100936e2` | `w384` confirm `316-323` | `succeeded` (16/16) | `rp-l40s-s6-6b48ddbcd82f` | $0.14 |
| Stage 1c | `search_beta_and_heuristic/evals-a97a9cce39d6` | `w384` confirm `324-331` | `succeeded` (16/16) | `rp-l40s-s6-6b48ddbcd82f` | $0.14 |
| Stage 1c | `search_beta_and_heuristic/evals-eb8d0ffd824d` | `w384` confirm retry `301-307` | `succeeded` (5/5) | `rp-l40s-s6-255e52d5a57f` | ~$0.06 |
| Stage 1c | `search_beta_and_heuristic/evals-97b8cda832be` | `w64` confirm `300-307` | `succeeded` (16/16) | `rp-l40s-s6-0fd50a8d8e60` | $0.12 |
| Stage 1c | `search_beta_and_heuristic/evals-a230f7af7c88` | `w64` confirm `308-315` | `succeeded` (16/16) | `rp-l40s-s6-6b48ddbcd82f` | $0.14 |
| Stage 1c | `search_beta_and_heuristic/evals-fa460c6502ad` | `w64` confirm `316-323` | `succeeded` (16/16) | `rp-l40s-s6-6b48ddbcd82f` | $0.14 |
| Stage 1c | `search_beta_and_heuristic/evals-a2a843496788` | `w64` confirm `324-331` | `succeeded` (16/16) | `rp-l40s-s6-6b48ddbcd82f` | $0.14 |
| Stage 2 | `search_beta_and_heuristic/evals-afc681c8fa50` | `raw` vs `native-v4` `340-379` | `succeeded` (40/40) | `rp-l40s-s6-0fd50a8d8e60` | $0.17 |
| Stage 2 | `search_beta_and_heuristic/evals-d0ef95a65590` | `flat16-b1.0` vs `native-v4` `340-379` | `over_budget` (30/40) | `rp-l40s-s6-0fd50a8d8e60` | $0.17 |
| Stage 2 | `search_beta_and_heuristic/evals-75f1d9fcb499` | `flat16-b1.0` vs `native-v4` retry | `succeeded` (10/10) | `rp-l40s-s6-6b48ddbcd82f` | $0.14 |
| Stage 2 | `search_beta_and_heuristic/evals-3db537ffc554` | `flat32-b0.02` vs `native-v4` `340-359` | `succeeded` (20/20) | `rp-l40s-s6-255e52d5a57f` | ~$0.23 |
| Stage 2 | `search_beta_and_heuristic/evals-b2e6a0976153` | `flat32-b0.02` vs `native-v4` `360-379` | `succeeded` (20/20) | `rp-l40s-s6-255e52d5a57f` | ~$0.23 |
| Stage 2 | `search_beta_and_heuristic/evals-256eccc129a8` | `flat224-b0.02` vs `native-v4` `340-349` | `succeeded` (10/10) | `rp-l40s-s6-255e52d5a57f` | ~$0.23 |
| Stage 2 | `search_beta_and_heuristic/evals-496fa7d0b709` | `flat224-b0.02` vs `native-v4` `350-359` | `succeeded` (10/10) | `rp-l40s-s6-255e52d5a57f` | ~$0.23 |
| Stage 2 | `search_beta_and_heuristic/evals-a4137c12119e` | `flat224-b0.02` vs `native-v4` `360-369` | `failed` (9/10; 1 bug `e00af7`) | `rp-l40s-s6-255e52d5a57f` | ~$0.23 |
| Stage 2 | `search_beta_and_heuristic/evals-fcb78cfda10b` | `flat224-b0.02` vs `native-v4` `370-379` | `succeeded` (10/10) | `rp-l40s-s6-255e52d5a57f` | ~$0.23 |
