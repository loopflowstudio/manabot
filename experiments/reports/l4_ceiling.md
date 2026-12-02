# L4 model-size ceiling study on TLA trophies

## Exploratory

**Exploratory.** Four BF16 model sizes from 23.9M to 91.2M parameters trained
on Google Colab L4s (`l4_ceiling_s2`, two runs per 2-slot L4,
`$15.75` launcher-estimated spend under the `$25` cap). The runs stopped between
update 381 and update 826 of a planned 1,200. Evaluation used 3,712
policy-only games on 32 held-out deals. The smallest scaled size, `w384l8`,
was the strongest model at every comparable point. No larger size showed a
per-update advantage over it, and at width 512 eight layers beat twelve. The
question this study set out to answer, which size reaches the highest
ceiling, is still open: no run got past 826 updates, and the strongest model
still loses to the update-2,000 checkpoint of the 6.0M `w160l8` anchor.

- **Best model:** `w384l8` reached `58.6% ± 7.8` against the `native-v4`
  heuristic at update 600 and `53.1% ± 9.1` at update 800. Against the
  `w160l8` update-2,000 anchor it climbed from `29.7%` (u400) to `39.1%` (u600)
  and `46.1% ± 6.5` (u800, 95% CI `[39.6%, 52.6%]`). It was still improving:
  it scored `67.2% ± 8.4` against itself at u400.
- **Depth hurts per update at width 512:** `w512l12` trailed `w512l8` by
  `−9.4 ± 8.2` points (u200) and `−10.9 ± 8.5` points (u400) in paired scores
  against the heuristic. In direct play the 12-layer model scored `43.8%` and
  `46.1%`, inside the noise. At u600 it trailed `w384l8` by `−15.6 ± 8.5`
  points against the heuristic.
- **More width gave nothing measurable:** `w512l8` and `w384l8` were level in
  direct play (`53.9%` at u200, `49.2%` at u400). `w768l8` matched `w384l8` at
  u200 (`47.7% ± 7.0`) and then crashed at u381, before its u400 checkpoint.
- **Cost on L4:** Sharing an L4 two ways, `w384l8` cost `116.7 s/update`.
  `w512l8` cost 8% more, and `w512l12` and `w768l8` cost 28% more. Peak
  reserved VRAM was `3.0–8.2 GB` of 24 GB. At matched active training time,
  the cheaper `w384l8` led `w512l12` by `+21.1 ± 8.6` points (~19 h vs ~17 h)
  and by `+10.2 ± 9.1` points (~26 h vs ~25 h) against the heuristic.

This is an exploratory report. Its numbers are directional and will not be
cited as findings without a dedicated replicated study.

## Question

On the complete TLA trophy recipe, which BF16 model size above `w160l8`
(6.0M) trains to a clearly higher playing-strength ceiling on a Colab L4? The
study separates per-update learning (equal updates) from cost (equal L4
time). It also asks whether depth or width is the better use of parameters at
this scale. Because this was exploratory, no prediction or decision threshold
was committed before scoring.

## Method

All sizes are declared in [`experiments/l4_ceiling.py`](../l4_ceiling.py) and
share the trophy default recipe (`experiments/tla_trophies.py` with
`tau_scale=0.1`). The recipe uses policy input v11 and the complete 7,859-pool
TLA trophy training split with closed decklists. It sets `focus_film=True`,
`stream_norm=True`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`,
`threads=2`, bucketed shapes and live tokens, and runs `bf16` on CUDA. Every
size has `head_dim=64` and an explicit 4× FFN. The damped schedule was
`IterationSchedule(steps=2000)` while training stopped at `updates=1200`, so
a winning size could continue cleanly to u2000. Raw checkpoints were written
every 200 updates. Training used seed `40902` and one run per size.

| Size | `hidden_dim` | Layers | Heads (`d/H`) | `ff_dim` | Params | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `w384l8` | 384 | 8 | 6 (64) | 1536 | 23.92M | ~4× `w160l8`, reference for the ladder |
| `w512l8` | 512 | 8 | 8 (64) | 2048 | 41.53M | ~7×, wider 8-layer |
| `w512l12` | 512 | 12 | 8 (64) | 2048 | 54.14M | ~9×, deeper at the same width |
| `w768l8` | 768 | 8 | 12 (64) | 3072 | 91.19M | ~15×, upper L4 probe |

**Evaluation.** Every match is policy-only, using raw checkpoints, BF16
inference and no search. Every point uses the same 32 held-out TLA trophy
deals, each played as four games crossing both decks and both seats, for 128
games per point. Each trained checkpoint plays four kinds of opponent:

1. the `native-v4` heuristic;
2. its own run at half the updates;
3. `w384l8` at the same update, plus the depth-vs-width pairs `w512l12`
   vs `w512l8` and `w768l8` vs `w512l12`;
4. from u400, the frozen `tla_trophies_colab_500k_v2/w160l8@40902` update-2,000
   checkpoint.

That anchor checkpoint scores `66.1%` against `native-v4` over 640 games
([native heuristic v4](native_heuristic_v4.md)). Intervals are two-sided 95%
t-intervals clustered across the 32 deals (`df = 31`, `t = 2.040`). Paired
differences take the per-deal difference between two checkpoints' scores on
the same deals and opponent. All 928 scheduled matches (3,712 games)
completed. Every game finished as a win or a loss, with no draws, timeouts or
invalid games.

## Results

### 1. Strength against the heuristic

`w384l8` is the strongest model at every update where a larger size has a
checkpoint. It is also the only size that has crossed `50%` against
`native-v4`. Its u600 and u800 checkpoints pooled score `55.9% ± 7.8`
(256 games).

| Updates (128 games/pt) | `w384l8` (23.9M) | `w512l8` (41.5M) | `w512l12` (54.1M) | `w768l8` (91.2M) |
| --- | ---: | ---: | ---: | ---: |
| u200 | `35.2% ± 7.9` | `36.7% ± 6.9` | `27.3% ± 7.4` | `34.4% ± 8.8` |
| u400 | `43.0% ± 8.6` | `48.4% ± 10.0` | `37.5% ± 7.6` | — *(crashed at u381)* |
| u600 | **`58.6% ± 7.8`** | — *(crashed at u507)* | `43.0% ± 8.0` | — |
| u800 | `53.1% ± 9.1` | — | — *(stopped at u604)* | — |

Paired differences against `w384l8` at the same update, using scores against
the heuristic over the same 32 deals:

| Comparison | u200 | u400 | u600 |
| --- | ---: | ---: | ---: |
| `w512l8 − w384l8` | `+1.6 ± 7.2` | `+5.5 ± 7.8` | — |
| `w512l12 − w384l8` | `−7.8 ± 8.1` | `−5.5 ± 7.1` | **`−15.6 ± 8.5`** |
| `w768l8 − w384l8` | `−0.8 ± 9.0` | — | — |

Within `w384l8`, strength against the heuristic rose `+7.8 ± 6.2` points from
u200 to u400 and `+15.6 ± 9.6` points from u400 to u600. It then moved
`−5.5 ± 6.8` points from u600 to u800, which is within noise. The direct
games against itself and against the `w160l8` anchor show u800 stronger than
u600 (sections 3 and 4).

### 2. Depth against width at equal updates

Direct head-to-head scores put every scaled pair within noise. Scores against
the heuristic separate depth from width at width 512:

| Pairing (first model's score, 128 games/pt) | u200 | u400 | u600 |
| --- | ---: | ---: | ---: |
| `w512l8` vs `w384l8` (pure width, 8 layers) | `53.9% ± 5.7` | `49.2% ± 7.4` | — |
| `w768l8` vs `w384l8` (pure width, 8 layers) | `47.7% ± 7.0` | — | — |
| `w512l12` vs `w384l8` | `43.0% ± 6.2` | `51.6% ± 7.2` | `53.1% ± 5.9` |
| `w512l12` vs `w512l8` (pure depth, width 512) | `43.8% ± 7.2` | `46.1% ± 7.6` | — |
| `w768l8` vs `w512l12` (width vs depth) | `55.5% ± 5.9` | — | — |

- **Depth at fixed width:** `w512l12` scored below `w512l8` against the
  heuristic by `−9.4 ± 8.2` points (u200, `[−17.6, −1.2]`) and `−10.9 ± 8.5`
  points (u400, `[−19.5, −2.4]`). Its direct games against `w512l8` lean the
  same way (`43.8%`, `46.1%`), but those intervals include `50%`. On one
  seed, 12 layers learned more slowly per update than 8 layers. That is the
  opposite of the per-update depth gain that would have justified a `w384l16`
  or `w512l16` follow-up.
- **Width at fixed depth:** Going from `w384l8` to `w512l8` gave
  `+1.6` and `+5.5` points against the heuristic and `53.9%` and `49.2%` in
  direct play, all within noise. `w768l8` was level with `w384l8` at u200.
- **`w512l12` against `w384l8`:** The direct score drifted from `43.0%` to
  `53.1%` between u200 and u600 while `w512l12` fell further behind against
  the heuristic (`−15.6` points at u600). The two measures disagree, so this
  pairing does not show `w512l12` catching up.

### 3. Self-improvement against half the updates

Every run was still improving when it stopped:

| Run | Latest vs half | Score | 95% CI |
| --- | --- | ---: | ---: |
| `w384l8` | u400 vs u200 | `56.2% ± 6.1` | `[50.2%, 62.3%]` |
| `w384l8` | **u800 vs u400** | **`67.2% ± 8.4`** | `[58.8%, 75.6%]` |
| `w512l8` | u400 vs u200 | `59.4% ± 6.4` | `[53.0%, 65.8%]` |
| `w512l12` | u400 vs u200 | `61.7% ± 7.2` | `[54.5%, 69.0%]` |

`w768l8` has no half-training point because its run produced no checkpoint
after u200.

### 4. Against the `w160l8` update-2,000 anchor

No scaled model has caught the 6.0M anchor yet. `w384l8` gained about 7–9
points per 200 updates and reached `46.1%` at u800, 40% of the anchor's
update count.

| Checkpoint (128 games/pt) | Score vs `w160l8@u2000` | 95% CI |
| --- | ---: | ---: |
| `w384l8` u400 | `29.7% ± 5.8` | `[23.9%, 35.5%]` |
| `w384l8` u600 | `39.1% ± 6.8` | `[32.2%, 45.9%]` |
| `w384l8` u800 | **`46.1% ± 6.5`** | `[39.6%, 52.6%]` |
| `w512l8` u400 | `29.7% ± 6.2` | `[23.4%, 35.9%]` |
| `w512l12` u400 | `28.1% ± 5.9` | `[22.2%, 34.1%]` |
| `w512l12` u600 | `35.9% ± 6.8` | `[29.1%, 42.8%]` |

The paired differences at matched updates against the anchor were all small:
`w512l8 − w384l8` was `+0.0 ± 7.6` points at u400, and `w512l12 − w384l8` was
`−1.6 ± 6.8` (u400) and `−3.1 ± 8.2` (u600). Measured against the anchor,
`w384l8` improved `+9.4 ± 8.8` points from u400 to u600 and `+7.0 ± 7.7`
points from u600 to u800.

### 5. Throughput, memory and cost on a shared L4

Each L4 ran two jobs: first `w384l8` with `w512l8` and `w512l12` with
`w768l8`, then `w384l8` with `w512l12` and `w512l8` with `w768l8` for the
final attempts. The timings below are per job while sharing one GPU. They
are not comparable with the solo probe further down.

| Size | Updates reached | Active training | s / update | Games (games/h at end) | Peak VRAM alloc / reserved | Peak RSS | Launcher cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w384l8` | 826 | 26.8 h | **116.7** | 219,041 (6,285) | 2.36 / 2.97 GB | 3.86 GB | ~50.9 CU (`$5.09`) |
| `w512l8` | 507 | 17.7 h | 125.8 | 133,964 (5,847) | 3.50 / 5.15 GB | 3.86 GB | ~29.6 CU (`$2.96`) |
| `w512l12` | 604 | 25.0 h | 149.0 | 160,230 (6,545) | 4.02 / 5.05 GB | 3.82 GB | ~49.1 CU (`$4.91`) |
| `w768l8` | 381 | 15.8 h | 149.5 | 101,137 (4,554) | 5.65 / 8.19 GB | 3.97 GB | ~27.9 CU (`$2.79`) |

Every run logged zero non-finite values and zero rejected optimizer steps.
At about equal active training time, `w384l8` beat `w512l12` against the
heuristic by `+21.1 ± 8.6` points (u600 at 19.1 h vs u400 at 17.0 h,
`[+12.5, +29.7]`). It also led by `+10.2 ± 9.1` points (u800 at 25.9 h vs u600
at 24.9 h, `[+1.0, +19.3]`). For reference, the packed 2-slot `w160l8` anchor
run took 21.0 active hours to reach u800 (~95 s/update,
[TLA trophies on Colab](tla_trophies_colab.md)).

#### Earlier 6-update solo probe (`l4_ceiling_probe`, 2026-11-27)

All four sizes ran solo on Colab L4s (12 vCPU, 53.0 GiB RAM, 24 GiB VRAM,
`2.33 CU/hr`) at `e5a506993` for **3.06 CU total (~$0.31)**, with zero
non-finite values and zero rejected steps. The table gives medians over
updates 2–6 (~62.4k–64.8k rows per update):

| Size | Params | Median s/upd | `step` | `prep` | `inf` | `learn` | GPU % | RSS | Peak VRAM (alloc / res) | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w160l8` *(earlier fp32 solo reference)* | 6.03M | 143–145 s | 10–12 s | 36–45 s | ~83–116 s *(inf+learn)* | | ~66% | 15.8 GiB | 1.46 GiB | — |
| `w384l8` | 23.92M | **127.7 s** | 6.9 s | 15.1 s | 36.8 s | 63.8 s | 79% | 3.44 GiB | 2.40 / 3.11 GiB | 0.67 CU |
| `w512l8` | 41.53M | **136.4 s** | 6.8 s | 15.3 s | 39.9 s | 70.0 s | 81% | 3.45 GiB | 3.19 / 3.34 GiB | 0.69 CU |
| `w512l12` | 54.14M | **169.5 s** | 8.1 s | 17.0 s | 50.0 s | 88.5 s | 82% | 3.49 GiB | 3.89 / 4.26 GiB | 0.86 CU |
| `w768l8` | 91.19M | **180.8 s** | 7.5 s | 16.5 s | 56.4 s | 94.7 s | 84% | 3.49 GiB | 5.29 / 6.08 GiB | 0.84 CU |

Solo, `w768l8` has 3.8× the parameters of `w384l8` but took only 1.42× as long
per update. Width was cheaper than depth: `w768l8` (8 layers) was only 6.7%
slower than `w512l12` (12 layers) with 68% more parameters.

## What this supports

- **`w384l8` is the L4 size to carry forward.** It was the strongest and
  cheapest scaled model, the only one above `50%` against `native-v4`, and
  still improving (`67.2%` at u800 vs u400). It is closing on the
  `w160l8@u2000` anchor (`46.1%` at u800).
- **On this recipe, extra depth does not pay at 8–12 layers.** At width 512,
  12 layers learned more slowly per update than 8 layers against the
  heuristic, and each update cost 18% more on a shared L4. This seed gives no
  reason to try a 16-layer size.
- **Width beyond 384 showed no measurable per-update benefit by u400.**
  Where checkpoints exist, `w512l8` and `w768l8` were level with `w384l8`.
- **What these runs cannot settle:** the actual ceiling. No size reached
  u1200, let alone u2000. Larger models might pull ahead late in training,
  and one seed per size, 128 games per point and the `±6–10` point intervals
  cannot separate sizes closer than about 10 points.

## Recommendation

1. **Finish `w384l8` to u2000** before testing another size. The retained
   u826 state resumes only at its original revision `ba4e3ad5e`, which still
   has the terminal-step capacity bug described under Caveats. Prefer a warm
   start from `w384l8@u800` at current `main`, using the same schedule
   (`IterationSchedule(steps=2000)`). Then compare it with `w160l8@u2000` at
   update 2,000.
2. **Make `w384l8` the default L4 model size** for USD10–100 trophy runs, in
   place of the larger `w512`/`w768` candidates. Keep `w160l8` as the anchor
   until `w384l8` beats it in direct play.
3. **Revisit larger widths only on faster hardware** (H100/G4, see
   [H100 throughput](h100_throughput.md)), with at least two seeds and 160
   deals per point. On an L4, a later advantage for `w512l8` or `w768l8`
   would have to overcome their 8–28% higher cost per update.

## Caveats

- **Unequal and truncated horizons:** The runs stopped at u826, u507, u604
  and u381 out of a planned 1,200. The two `w512l8`/`w768l8` crashes cut off
  the larger sizes earliest, so the widest model has only one evaluated
  checkpoint (u200).
- **Two jobs per GPU:** The partner job changed between attempts, so the
  s/update figures include contention from whichever partner shared the L4.
  The solo probe gives the clean relative costs.
- **One training seed per size.** Single-seed differences under about 10
  points are within the deal-clustered noise.
- **Anchor comparison:** The `w160l8` anchor trained under the earlier
  float32 recipe (`tla_trophies_colab_500k_v2`). Its `66.1%` score against
  `native-v4` comes from a separate 640-game run, not from this study's 32
  deals.
- **`w768l8` policy entropy:** Its last logged update (u380) had a mean
  policy entropy of `0.018` nats, against `0.11–0.26` for the other sizes. A
  single-update reading cannot distinguish early sharpening from collapse,
  and no u400 checkpoint exists to evaluate.
- **Failures and resumes:** `w512l8` (u507) and `w768l8` (u381) crashed with
  `_managym.ObservationCapacity: damage relations 65 > 64` on a terminal step.
  This is the bug fixed in `cad7ffa3ee7b`, which is not an ancestor of the
  training revision `ba4e3ad5e`. Their resumes at `10a8086b2e91` were refused
  because the newer input readings differ from the saved run's (`actions.division`,
  `agent_permanents.blocked`, and 20 more). Each run used 4 of 8 attempts.
  `w384l8` and `w512l12` ended `out_of_time (machine_lost)` after four Colab
  sessions.

---

## Appendix: runs, costs and provenance

### Run-to-cost ledger

Launcher estimates total **`$15.75`** (~157.5 CU) against the `$25`
`l4_ceiling_s2` limit. All evaluation was charged `$0.00`: it ran on owned
`mini-r2` or on Colab L4 with no observed CU rate.

| Etude run ID | Commit | Machines (attempts) | Outcome | Launcher cost |
| --- | --- | --- | --- | ---: |
| `l4_ceiling_s2/w384l8@40902` | `ba4e3ad5e` | `mtg498-colab-l4-s2` ×4 (`9b73336a`, `39d01d0a`, `2bc1cc9e`, `8f275d40`) | out of time (machine lost), u826 | ~50.91 CU (`$5.09`) |
| `l4_ceiling_s2/w512l8@40902` | `ba4e3ad5e` → `10a8086b2` | ×4 (`9b73336a`, `39d01d0a`, `2bc1cc9e`, `9ee6bbed`) | failed (capacity at u507; resume refused) | ~29.59 CU (`$2.96`) |
| `l4_ceiling_s2/w512l12@40902` | `ba4e3ad5e` | ×4 (`a6cc1d4a`, `a17655c2`, `cf431a0f`, `8f275d40`) | out of time (machine lost), u604 | ~49.09 CU (`$4.91`) |
| `l4_ceiling_s2/w768l8@40902` | `ba4e3ad5e` → `10a8086b2` | ×4 (`a6cc1d4a`, `a17655c2`, `cf431a0f`, `9ee6bbed`) | failed (capacity at u381; resume refused) | ~27.93 CU (`$2.79`) |
| `l4_ceiling_s2/evals-df2c21b60d70` | `478e6e40c` | `mini-r2` (owned) | cancelled: 342/928 done, 586 failed | `$0.00` |
| `l4_ceiling_s2/evals-cdb6ef665edf` | `3e8074acb` | `colab-l4-24b74e45` | succeeded: the remaining 586/586 | `$0.00` recorded |
| `l4_ceiling_probe/*` (4 runs) | `e5a506993` | `colab-l4-4x` solo L4s | succeeded, 6 updates each | 3.06 CU (`~$0.31`) |
| **Total (`l4_ceiling_s2` training)** | | | | **`$15.75`** |

An earlier `l4_ceiling` launch at `2031354f4` was cancelled before it ran,
at `$0.00`. Earlier evaluation passes (`evals-3211f35a78a7`, `-7bed9c731987`,
`-ff2619ed998d` and `-7c4117556dc6`) scored against the `native-v3`
heuristic without BF16 evaluation precision. Those were superseded by the
`native-v4` BF16 tournaments above and are not used in this report.

### Provenance

- **Artifact store:** `r2://manabot/jobs/l4_ceiling_s2/`. It holds the four
  training runs (raw and EMA checkpoints every 200 updates, metric blocks and
  failure records) and the evaluation tournaments. These are
  `l4-ceiling-held-out-v4-bf16-32-*`, `l4-ceiling-half-training-bf16-32-*`,
  `l4-ceiling-vs-w384l8-bf16-32-*`, `l4-ceiling-vs-w160l8-u2000-bf16-32-*`,
  `l4-ceiling-w512l12-vs-w512l8-bf16-32` and
  `l4-ceiling-w768l8-vs-w512l12-bf16-32`.
- **Anchor checkpoint:** `r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors`
  (SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`,
  `27,688,498` bytes).
- **Evaluation coverage:** There are 928 matches (3,712 games). All of them
  are `win_loss`; none are draws, timeouts or invalid. Each point has 128
  games on the 32 held-out deals (seeds `40900–40931`).
- **Capacity failure records:** `w512l8@40902/out/failures/d623e806bb6f40cb8a00798621cf8d1a.jsonl`
  and `w768l8@40902/out/failures/4ae4c37dcba941e7b3b3a81e7cd11b95.jsonl`.
  Each run also kept 1–4 action-cutoff recovery records, which
  `GameErrorPolicy` handled.

### Dated change log

- **2026-11-27 (`e5a506993`):** 6-update solo probe of all four sizes
  (`l4_ceiling_probe`, 3.06 CU).
- **2026-11-28 19:47 UTC (`ba4e3ad5e`):** Launched `l4_ceiling_s2` with
  `--updates 1200 --checkpoint-every 200`, two runs per `mtg498-colab-l4-s2`
  L4, under the `$25` limit.
- **2026-11-29 20:45–20:54 UTC:** `w768l8` (u381) and `w512l8` (u507) hit the
  terminal-step `ObservationCapacity` bug.
- **2026-11-30 05:39–05:47 UTC (`10a8086b2`):** Their resumes were refused for
  changed input readings, and both runs were marked failed.
- **2026-11-30 18:27 UTC:** `w384l8` (u826) and `w512l12` (u604) lost their
  last Colab session and were marked out of time.
- **2026-11-30 19:23–21:08 UTC (`478e6e40c`, `3e8074acb`):** Evaluated against
  `native-v4` with BF16 inference, adding direct games against
  `w160l8@u2000`. The `mini-r2` pass completed 342 of 928 matches; the
  remaining 586 completed on a Colab L4.
- **2026-12-01:** Read every game and training summary from R2, computed the
  32-deal clustered intervals and paired differences, and finalized this
  report.
