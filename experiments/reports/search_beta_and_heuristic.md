# Mirror beta sweep and w384 model + search against native-v4

**Finding.** Loosening flat mirror search's `beta` from `1.0` to `0.02` wins at
the same latency on both model widths, and it is what makes search worth
running against the `native-v4` heuristic: the width-384 champion gains about
2 points from today's Quick search and about 12 points from loose search.
Academy's Quick and Thorough presets now use `beta = 0.02`.

## Question

Frozen before scoring at commit `7225c895134c0c13b4ce0c82d323e682ee824a5d`:

**Finding (preregistered before scoring).** On held-out open-deck TLA trophy deals, does loosening magnetic-mirror regularization `beta` below `1.0` (`beta ∈ {0.02, 0.05, 0.1, 0.25, 1.0}`) improve replay-verified game score for 32-world flat mirror search (depth 12, `alpha = 0.02`, `prior_floor = 0.01`, ~0.2 s/decision on compact CUDA) and for the 98%-skipped full mirror tree (`mirror_tree.py`) at matched mean wall seconds per decision, and what absolute win rate and paired search lift over raw policy does the strongest width-384 checkpoint (`tla_fdn_champion/w384l8@65501`, update 800, `bf16`) achieve directly against the viewer-safe `native-v4` heuristic (`max_actions = 64`) at Quick (~0.2 s/decision) and Thorough (~0.8–1.0 s/decision) interactive search budgets? Part 1 compares search arms on identical frozen checkpoints (`w384l8@65501` u800 primary, `tla_trophies_floor/tau-x2@40902` u1000 width-64 control) across paired four-game crossed deals (12-deal screen on deals `280–291`, 32-deal fresh confirmation on deals `300–331`, 128 games per duel), matched on mean decision wall time on rented compact eager CUDA GPUs (`colab-g4-s8` or `rp-pro6000-s8`, `workers = 1`, `threads = 1`, `MANABOT_TORCH_COMPILE = 0`; `mini-r2` excluded from all evaluation jobs). Part 2 seats raw w384, incumbent Quick (`beta = 1.0`, 16 worlds), winning Quick-tier (~0.2 s/decision), and winning Thorough-tier (~0.8–1.0 s/decision) search against `native-v4` on the exact same 40 fresh deals (`340–379`, 160 games per arm, decks and seats crossed). The strongest confounds are that loosening `beta` shifts the trajectory of reached positions and skip rates, that each model width is a single training seed (making the unit of inference held-out deals for these frozen checkpoints rather than cross-seed training variance), and that Part 2 compares an open-deck searching neural policy against a viewer-safe ~4.4 µs heuristic (measuring end-to-end model+search strength anchored by raw policy on the same open-deck deals, not compute-matched policy skill). The open decision is whether to move Academy's standing Quick/Thorough flat-mirror default `beta` off `1.0` (or advance the loose 98%-skipped full mirror tree) and what interactive budget to recommend for w384 play; moving the default is favored by consistent positive fresh-deal confirmation across w384 and w64 plus supportive lift against raw policy and `native-v4` without tail-latency blowup, while parity, negative paired score, or degraded latency/stability favors retaining `beta = 1.0`. Cumulative Etude spend across all stages, calibrations, screens, confirmations, heuristic benchmarks, starts, and retries is capped at **USD 20.00**.

## Method

Every arm plays paired four-game deals: both held-out TLA decks, each seat,
open decklists, native trivial-decision skipping, replay-verified through
`managym.replay.walk`. Unfinished games stay in the denominator as missing.
Intervals are whole-deal 95% bootstraps (10,000 resamples, shared across arms
for paired differences). Deal indices start at `280`, disjoint from every
earlier search study.

### Frozen checkpoints and opponents

- **Width-384 champion (primary, compact eager CUDA `bf16`):** `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (`106,746,778` bytes, SHA-256 `07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`).
- **Width-64 control (compact eager CUDA `float32`):** `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (`5,671,666` bytes, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`).
- **Heuristic opponent (Part 2):** Viewer-safe `native-v4` (`managym.Heuristic(max_actions=64)`), matching standing TLA evaluation (`trophy_heuristic("native-v4")`).
- **Corpus:** Held-out split of `experiments/data/mtg409/pools-v2/corpus.json` (873 held-out pools, SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`).

All search is flat mirror search (depth 12, `alpha = 0.02`, `prior_floor = 0.01`)
unless named as the tree. `flat32-b0.02` means 32 worlds per searched offer at
`beta = 0.02`; Academy's Quick preset is 16 worlds and Thorough is 128. Stages:

1. **Timing** on deals `280–283` picked a tree budget matched to 32-world flat
   search (4 worlds, 1,536 Commands; `1.05×`) and a Thorough-tier world count
   near 0.9 s/decision (224 worlds).
2. **Screen** on deals `280–291`: each `beta ∈ {0.02, 0.05, 0.1, 0.25}` against
   `beta = 1.0` and against raw policy, width 384 and width 64. `0.02` won the
   preregistered selection rule.
3. **Tree screen** on the same 12 deals: the loose tree against the `beta = 1.0`
   tree, 32-world loose flat search and raw policy.
4. **Confirmation** on 32 fresh deals (`300–331`, 128 games per duel):
   `beta = 0.02` against `beta = 1.0` at 16 and 32 worlds on both widths.
5. **Heuristic benchmark** on 40 fresh deals (`340–379`, 160 games per arm):
   raw w384, today's Quick (`flat16-b1.0`), loose 32-world and loose 224-world
   search, each against `native-v4`.

All 48 runs used 6-slot RunPod L40S rentals with eager CUDA, one worker and one
thread per slot (w384 `bf16`, w64 `float32`), for about **USD 5.81** of the USD 20 cap.
Latencies below are measured under that 6-slot load; a dedicated GPU is faster.

## Results

### Does loosening beta win at the same latency?

Yes, on every confirmation duel. On 32 fresh deals, `beta = 0.02` beat
`beta = 1.0` by **8 to 20 points** above even, with every interval clear of
50% and decision time within 3% of the incumbent. On the width-384 champion at
the Quick budget, loose search won 61.7% `[55.5%, 68.0%]` of games.

| Model | Worlds | Loose wins | Win rate [95% CI] | Seconds per decision (loose / today) | p95 (loose / today) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width 384 | 16 (Quick) | 79.0 / 128 | **61.7%** [55.5, 68.0] | 0.227 / 0.231 | 0.59 / 0.59 |
| Width 384 | 32 | 74.0 / 128 | **57.8%** [52.3, 63.3] | 0.282 / 0.279 | 0.72 / 0.73 |
| Width 64 | 16 (Quick) | 81.0 / 128 | **63.3%** [56.3, 70.3] | 0.104 / 0.108 | 0.30 / 0.30 |
| Width 64 | 32 | 90.0 / 128 | **70.3%** [63.3, 77.3] | 0.145 / 0.146 | 0.43 / 0.43 |

No games were missing. The 12-deal screen agreed: on width 384, `0.02`, `0.05`
and `0.1` scored 56–58% against `beta = 1.0` and `0.25` scored 48%
(appendix).

**Why it wins.** `beta = 1.0` barely moves search off the prior. On contested
roots (two or more retained offers, top prior below 0.85), the sampled policy
already picks something other than its top choice 37% of the time; `beta = 1.0`
search did so 35–38% of the time, `beta = 0.02` search 50–52%. Loose search
also won the legs that contained rare offers (56–69%), so the extra overrides
are not rollout noise.

### Does the 98%-skipped mirror tree beat flat search once loosened?

No. Loosening helped the tree a little against its own `beta = 1.0` version,
but the loose tree lost to loose flat search while running slower. In live
search-against-search games the tree skipped fewer roots (55–61%) than its
calibration on raw trajectories (71%), so matched-at-calibration became
`1.19×` the mean time and `1.32×` the p95.

| Duel (width 384, 12 deals) | Tree wins | Win rate [95% CI] | Tree / opponent seconds per decision | Tree / opponent p95 |
| --- | ---: | ---: | ---: | ---: |
| Loose tree vs `beta = 1.0` tree | 26.0 / 48 | 54.2% [43.8, 64.6] | 0.412 / 0.408 | 1.12 / 1.11 |
| Loose tree vs loose 32-world flat | 20.0 / 48 | **41.7%** [31.3, 52.1] | 0.382 / 0.320 | 1.09 / 0.82 |
| Loose tree vs raw policy | 25.0 / 48 | 52.1% [45.8, 58.3] | 0.423 / 0.033 | 1.15 / 0.04 |

The tree did not advance to confirmation.

### How strong is the w384 champion with search against native-v4?

Raw policy wins 56.3% against `native-v4`. Today's Quick search adds
**+1.9 points** `[−1.9, +5.6]`: indistinguishable from no search. Loose
32-world search adds **+12.5 points** `[+5.0, +20.0]` over raw and
**+10.6** `[+3.8, +18.1]` over today's Quick, at about 0.31 s per decision.
Loose 224-world search, at about 1.2 s per decision, reaches 71.9%–74.4% with
one deal missing, **+5.1 points** `[+0.0, +10.9]` over loose 32-world search on
the 39 deals both finished.

| Width-384 champion vs native-v4 (40 deals) | Score | Win rate [95% CI] | Gain over raw [95% CI] | Seconds per decision (mean / p95) |
| --- | ---: | ---: | ---: | ---: |
| Raw policy | 90.0 / 160 | 56.3% [49.4, 63.8] | — | 0.034 / 0.036 |
| Today's Quick: 16 worlds, `beta = 1.0` | 93.0 / 160 | 58.1% [50.6, 65.6] | +1.9 [−1.9, +5.6] | 0.270 / 0.65 |
| Loose 32 worlds, `beta = 0.02` | 110.0 / 160 | **68.8%** [62.5, 74.4] | **+12.5** [+5.0, +20.0] | 0.309 / 0.74 |
| Loose 224 worlds, `beta = 0.02` | 115.0 / 160, 4 missing | **71.9%–74.4%** | +17.3 [+9.6, +25.6] on 39 deals | 1.214 / 3.89 |

The missing deal (`367`) stopped on an engine error (Task `e00af7`); counting
its four games as all losses or all wins gives the range shown. On the 39
completed deals the 224-world arm scored 73.7% `[66.7, 80.8]`.

Search here sees both decklists while `native-v4` is viewer-safe and runs in
microseconds, so these are open-deck model-plus-search strengths, not
compute-matched skill. The search gains are paired on the same open-deck deals
and do not share that confound.

## What the results support

- The preregistered `beta` prediction held: every confirmation duel cleared
  55% with its interval above 50% at `0.97×–1.01×` time, on two widths and two
  world counts.
- The tree prediction held in its main claim (32-world loose flat beats the
  matched loose tree) and failed on latency: the tree's p95 was `1.32×`, not
  `≤ 0.85×`, of flat search.
- The override prediction failed as written: contested-root overrides rose
  `1.43×–1.48×`, under the `1.5×` refutation line. The mechanism still shows
  once raw policy's own 37% sampling rate is subtracted (`beta = 1.0` adds
  about nothing, `beta = 0.02` adds 13–15 points), but that reading was chosen
  after the data.
- The heuristic prediction split: raw w384 scored below the predicted
  60–72%; loose Quick-tier lift (+12.5) landed at the top of the predicted
  +6 to +12; Thorough's further +5.1 landed inside the predicted +2 to +6.
- Before this study, Quick search with `beta = 1.0` gave the champion no
  measurable strength against an outside opponent. The search Academy offered
  was mostly latency.

## Recommendation

**Use `beta = 0.02` for Academy's Quick and Thorough presets** (applied in
`academy/ui/src/lib/components/SearchControl.svelte` and
[docs/academy.md](../../docs/academy.md#search)). The 16-world Quick preset was
measured directly (61.7% against `beta = 1.0` on w384, 63.3% on w64) at the
same latency. The 128-world Thorough preset was not measured head-to-head, but
the effect held at both world counts tested head-to-head (16 and 32) on both
widths, and loose 224-world search was the strongest arm against `native-v4`;
keeping Thorough at `beta = 1.0` would leave it as damped as today's Quick.

Keep the world counts. The heuristic benchmark measured loose search at 32
worlds, not 16, and no duel put 16 loose worlds against 32; moving Quick to 32
worlds would cost about 1.25× the latency for an unmeasured difference. Keep flat mirror search over the mirror tree.

`managym.search.SearchConfig` and `regularized_update` keep `beta = 1` as their
library defaults: they also serve depth-1 and teacher searches this study did
not measure.

What would change this: a `beta = 0.02` loss at the 128-world Thorough budget,
or a closed-deck benchmark where loose search stops gaining over raw policy.

## Caveats

- **One training seed per width.** Intervals cover held-out deals for these
  two frozen checkpoints, not training-seed variance. Two widths and two world
  counts agreeing is the closest replication available.
- **Open decklists.** Every search arm sampled the opponent's real decklist.
  Closed-deck search may gain less.
- **Selection on the screen.** `0.02` was chosen on the same 12 deals that
  screened it; `0.05` and `0.1` were within noise. Only `0.02` was confirmed.
- **Shared-GPU latency.** All timings are under 6-slot L40S load. Search games
  skip fewer roots than raw-policy trajectories (52–57% vs 65%), so live search
  ran 10–30% slower than calibration.
- **Two engine failures** removed games: three width-64 screen games that
  overflowed its 512-fact observation (Task `MTG-773`) and one Thorough-tier
  heuristic deal (Task `e00af7`). Both are recorded as missing.

## Appendix

### Dated changes keeping the question

- *2026-12-06:* All evaluation ran on 6-slot RunPod L40S rentals
  (`--rent rp-l40s-s6`, 12 vCPUs, 48 GB RAM, eager CUDA, `workers=1`,
  `threads=1`) instead of `colab-g4-s8` / `rp-pro6000-s8`, to stay off shared
  training GPUs; `mini-r2` ran nothing.
- *2026-12-06:* The first timing pass found no tree budget within `±10%` of
  `flat32-b0.02` and no flat budget in the 0.8–1.0 s Thorough window, so the
  preregistered interpolation pass (`evals-c5226d74f464`) timed
  `tree{4,8}c{1024,1280,1536}` and `flat{256,288,320}` on the same deals and
  selected `tree4c1536` (`1.052×`) and `flat224` (about 0.91 s by interpolation).
- *2026-12-06:* Shards stopped by lease `out_of_time` or Etude's `over_budget`
  guard were completed with `--retry-failed` on the exact unfinished seatings.

### Predictions committed before play

Committed before any scored run; verdict withheld until scoring completes:

1. **Flat mirror `beta` sweep (Part 1a & 1c):** On the width-384 champion at 32 worlds and depth 12 (`alpha = 0.02`, `prior_floor = 0.01`), loosening `beta` into `{0.02, 0.05, 0.1, 0.25}` will outperform `beta = 1.0`, with the screen winner (`beta ∈ {0.02, 0.05, 0.1}`) scoring **≥ 55%** directly against `beta = 1.0` on the 32 fresh confirmation deals (128 games) at matched mean decision time (realized ratio within `[0.90, 1.10]`), and likewise scoring **≥ 55%** at Academy's 16-world Quick budget and on the width-64 control. *Refutation:* A fresh confirmation score ≤ 50% (or a whole-deal 95% bootstrap upper bound below 55%) refutes a ≥5 pp advantage on these deals; a realized mean-time ratio outside `[0.90, 1.10]` disqualifies an equal-time interpretation.
2. **98%-skipped full mirror tree at loose `beta` (Part 1b):** Applying the winning loose `beta` inside `mirror_tree.py` will beat `beta = 1.0` tree on the 12-deal screen (**≥ 53%**) while keeping p95 decision latency ≤ 0.85× flat mirror at matched mean decision time. However, because a 2–4 world tree evaluates far fewer hidden-hand determinizations than 32-world flat search, 32-world loose flat will score **≥ 50%** against the matched-time 98%-skipped loose tree on w384. *Refutation:* Loose tree beating 32-world loose flat by ≥ 55% at matched time refutes flat's advantage (and advances the loose tree into 32-deal confirmation); loose tree scoring ≤ 50% against `beta = 1.0` tree refutes the value of loosening `beta` inside the tree.
3. **Tactical / contested decisions (pre-defined positions):** Define *contested roots* as nonforced decisions with `≥ 2` retained offers and `max_prior < 0.85`, and *rare-offer roots* (matching MTG-720/MTG-756) as decisions with `≥ 3` legal offers, `max_prior < 0.98`, and `min_prior < 0.01`. Loose `beta` (`0.02–0.1`) will increase policy top-1 override rate on contested roots by **≥ 2×** over `beta = 1.0` without losing ground on legs containing rare-offer roots. *Refutation:* Override rate `< 1.5×` incumbent on contested roots refutes the hypothesis that `beta = 1.0` over-damping suppressed search value; a net loss on rare-offer-root legs despite higher overrides indicates rollout-value overfitting.
4. **w384 champion + search vs `native-v4` heuristic (Part 2, 40 fresh deals / 160 games per arm):**
   - **Raw w384 champion (`bf16`) vs `native-v4`:** **60–72%** win rate (for reference, closed-deck `w160l8@u2000` scored `66.1%` vs `native-v4` in [`native_heuristic_v4.md`](native_heuristic_v4.md)).
   - **w384 + winning Quick-tier mirror search (~0.2 s/dec) vs `native-v4`:** **+6 to +12 pp** paired lift over raw w384 on the exact same 40 deals (reaching **~70–82%**), and **≥ +3 pp** paired lift over incumbent `beta = 1.0` Quick (`16 worlds`).
   - **w384 + winning Thorough-tier mirror search (~0.8–1.0 s/dec) vs `native-v4`:** an additional **+2 to +6 pp** paired lift over Quick-tier search on the same 40 deals (reaching **~74–86%**).
   - *Refutation:* Quick-tier search gaining `< +3 pp` over raw w384 (or a 95% paired deal-bootstrap CI spanning 0) refutes meaningful interactive search lift against a non-self-play heuristic opponent; Thorough-tier scoring ≤ Quick-tier on the same 40 deals refutes scaling worlds from ~0.2 s/dec to ~0.9 s/dec.

### Prior evidence

- **MTG-677 ([`search_sweep.md`](search_sweep.md)):** on 12 width-64 deals, `beta = 0.02` scored `70.8%` against raw policy and `beta = 1.0` `62.5%` (paired `+8.3` points `[−6.3, +25.0]`).
- **MTG-720 ([`search_filtering.md`](search_filtering.md)):** at `beta = 1.0`, 75–92% of swapped games played identical moves and `0/574` blind-spot opportunities chose a sub-1% offer.
- **MTG-756 ([`jace_vs_manabot_search.md`](jace_vs_manabot_search.md)):** 16-world `beta = 0.02` flat search beat default Jace S2 `23–17` on width 64; 32-world `beta = 0.02` flat search beat one-world S2 `51–17` on width 384.

### Timing calibration (deals `280–283`)

w384 first pass `evals-4bb99e1efc49` (solo L40S, 150 roots) and interpolation `evals-c5226d74f464` (6-slot load, 150 roots), arm order rotated across every 16th raw-trajectory decision:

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

### Beta screen (deals `280–291`, 48 games per pairing)

#### Width 384 primary (`108/108` matches, 432 verified games, 0 missing)

| Arm | Direct vs `flat32-b1.0` [95% CI] | Score vs `raw` [95% CI] | Paired vs-`raw` lift over `b1.0` [95% CI] | Mean / p95 (s) | Contested override% |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`flat32-b0.02`** | **28.0/48 — 58.33%** `[50.00%, 68.75%]` | **28.0/48 — 58.33%** `[50.00%, 66.67%]` | **+10.42 pp** `[+0.00, +20.83]` | 0.290 / 0.773 | 55.6% (1,152) |
| `flat32-b0.05` | 27.0/48 — 56.25% `[50.00%, 66.67%]` | 27.0/48 — 56.25% `[45.83%, 68.75%]` | +8.33 pp `[−2.08, +22.92]` | 0.298 / 0.730 | 46.4% (1,130) |
| `flat32-b0.1` | 28.0/48 — 58.33% `[47.92%, 68.75%]` | 28.0/48 — 58.33% `[47.92%, 68.75%]` | +10.42 pp `[+2.08, +20.83]` | 0.293 / 0.731 | 41.1% (1,227) |
| `flat32-b0.25` | 23.0/48 — 47.92% `[37.50%, 56.25%]` | 25.0/48 — 52.08% `[45.83%, 58.33%]` | +4.17 pp `[+0.00, +10.42]` | 0.304 / 0.775 | 39.4% (1,184) |
| `flat32-b1.0` | — | 23.0/48 — 47.92% `[41.67%, 54.17%]` | — | 0.298 / 0.761 | 39.3% (3,305) |
| `raw` | — | — | — | 0.031 / 0.034 | 38.4% (2,783) |

By the preregistered selection rule (`b0.02` and `b0.1` tied at `28.0/48` directly vs `b1.0` and `28.0/48` vs `raw`; lowest-`beta` tie-break), **`BEST_BETA = 0.02`** advanced to Stages 1b, 1c, and 2.

#### Width 64 control (`105/108` matches, 420 verified games; 3 `ObservationCapacity > 512` failures on deal `291`, Task `MTG-773`)

| Arm | Direct vs `flat32-b1.0` [95% CI] | Full-12 bounds w/ missing | Score vs `raw` [95% CI] | Paired vs-`raw` lift over `b1.0` [95% CI] | Contested override% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `flat32-b0.02` | 28.0/44 — 63.64% `[52.27%, 75.00%]` | 58.33%–66.67% | **37.0/48 — 77.08%** `[68.75%, 85.42%]` | **+18.75 pp** `[+6.25, +29.17]` | 50.2% (1,487) |
| `flat32-b0.05` | 29.0/44 — 65.91% `[56.82%, 75.00%]` | 60.42%–68.75% | 35.0/48 — 72.92% `[62.50%, 83.33%]` | +14.58 pp `[+2.08, +27.08]` | 47.2% (1,278) |
| `flat32-b0.1` | 29.0/44 — 65.91% `[56.82%, 75.00%]` | 60.42%–68.75% | 36.0/48 — 75.00% `[66.67%, 83.33%]` | +16.67 pp `[+6.25, +27.08]` | 41.0% (1,282) |
| `flat32-b0.25` | 28.0/48 — 58.33% `[52.08%, 64.58%]` | 58.33% | 33.0/48 — 68.75% `[60.42%, 77.08%]` | +10.42 pp `[+2.08, +18.75]` | 40.5% (1,354) |
| `flat32-b1.0` | — | — | 28.0/48 — 58.33% `[52.08%, 64.58%]` | — | 40.5% (3,426) |

On width 384, `0.02` and `0.1` tied at 28.0/48 both against `beta = 1.0` and against raw; the lowest-`beta` tie-break selected `0.02`.

### Replay verification, failures and data

- **Replay verification:** 2,144 of 2,144 completed scored legs and 48 of 48 calibration legs (2,192 games) verified through native replay with 0 invalid legs and 0 NaN or infinite timings across 264,539 scored decisions.
- **Reproduced defect 1 — `w64` `ObservationCapacity: facts > 512` (3 matches, existing Task `MTG-773`):** In `evals-6f0e15a2ae2c` (`w64` screen, `deal_index = 291`, `seed = 41191`), three `flat32-b{0.02,0.05,0.1}` vs `flat32-b1.0` matches exceeded the older w64 checkpoint's 512-fact observation ceiling (`516`, `549`, and `513` facts). All three `ScalarCapture` failure logs are published via `manabot.data`:
  - `experiments/data/search_beta_and_heuristic/failed_w64_deal291_seed41191_cap512_1.jsonl` (`sha256: 95da6433061f47a2f31e01bc9e4738c2b848b812801a923611c6e06adcf5ec68`)
  - `experiments/data/search_beta_and_heuristic/failed_w64_deal291_seed41191_cap512_2.jsonl` (`sha256: 07bf0408918dfedd90765f120556ad04aca6cfc1009a22d730b66fd1869e08ff`)
  - `experiments/data/search_beta_and_heuristic/failed_w64_deal291_seed41191_cap512_3.jsonl` (`sha256: d26908656d7d76556fd550b672a5eb186492af104586d45905366ede517d1f13`)
- **Reproduced defect 2 — `PayOrNot` `ActivateAbility` raising `player does not have priority` (1 match, filed Task `e00af7`):** In `evals-a4137c12119e` (Stage 2 `flat224-b0.02` vs `native-v4`, `deal_index = 367`, `seed = 41267`, leg 2), `PayOrNot` offered `ActivateAbility { ability_index: 2, permanent: 41, player: 0 }` during a `Pay` choice for a resolving free kicked Lesson Sorcery cast from Library, which raised `PyAgentError: player does not have priority`. Published `ScalarCapture` reproducer:
  - `experiments/data/search_beta_and_heuristic/failed_deal367_leg2_seed41267_payornot_priority.jsonl` (`sha256: 1663bea667a56f4bd7878757eaa60fac2c6556ea559ee84bf49d1a6e73cebe64`)
- **Published summary dataset (`manabot.data`):** `experiments/data/search_beta_and_heuristic/summary.json` (`sha256: 08391543869067b79f7518c9076dfe070a5cefa01ee46c0f7bde44ac5a0fa0d7`), committed in [`experiments/data.manifest.json`](../data.manifest.json).

### Etude runs (commit `7225c895134c0c13b4ce0c82d323e682ee824a5d`)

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
