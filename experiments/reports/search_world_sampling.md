# Hidden-world sampling in open-deck TLA mirror search

Would a different distribution of hands or library orders improve a frozen policy's game score at the same mean decision time? This finding compares each change head-to-head with its own physical-deal mirror incumbent on held-out TLA trophy pools. The strongest confound is that replacing duplicate hands also replaces independent future draws, and an expensive sampler can afford fewer worlds. We first measure the estimators on identical positions, then play fresh four-game blocks at calibrated budgets. The cumulative Etude ceiling is **USD 15**, including setup, retries and any replication. Width 64 runs on the free mini-r2. The unit of inference is the deal for this checkpoint.

**Answer: keep the standing physical-deal mirror search incumbents.** Exact hand strata, the screen finalist, scored **51.6% (+1.6 percentage points, 95% interval −7.0 to +10.2 points; 66–0–62)** against uniform physical deals across 32 fresh deals (128 games) at matched decision time (**0.060 vs. 0.057 s/decision**, 1.05×; 326 games/hour full match on one worker). That leaves a useful strength gain possible, but the measured Q-gap variance rose to **5.91×** at 0–3 unknown cards because one tail draw absorbed most of the probability mass. Sharing one library order per world across root actions cut Q-gap variance by **21%** against independent library orders at the same measured time (**0.118 s/decision**), meeting its pre-play variance prediction, though the four-deal screen could not settle game strength. Refreshing interior library orders in two-ply trees cost **1.56×** the decision time at four worlds for an 18% variance reduction and tied **8–0–8 (50.0%)** when cut to two worlds. One-pass behavioral weighting was eligible on only **8.4%** of searched calibration moves, barely moved Q gaps (effective sample size 15.2 of 16 where weights were applied), and missed matched time on its four-deal screen (0.88×). Total rental spend was **~$0.25** of the USD 15 ceiling.

## Question

This study asks four paired questions about hidden-information sampling in open-deck TLA mirror search at matched mean decision time on a single frozen width-64 policy:

1. **Exact hand strata (0–3 unknown cards) vs. uniform physical deals:** Does replacing duplicate opposing hands with exact hypergeometric hand strata (spending spare draws on independent conditional libraries) lower Q-gap variance and raise playing strength against uniform physical deals?
2. **Shared vs. independent library order across root actions:** In flat mirror rollouts, how much does sharing one library permutation per world across root actions reduce Q-gap variance and change playing strength compared with shuffling unknown library slots independently per root action?
3. **Refreshed vs. frozen interior library order in two-ply mirror trees:** At two-ply tree roots, does averaging two conditional library orders of the same hidden hand *before* updating the interior chooser beat locking one frozen library order per world?
4. **One-pass behavioral weighting vs. uniform physical deals:** Immediately after a public opponent priority pass, does importance-weighting physical worlds by the frozen policy's pass probability improve game score at matched decision time?

### Predictions before play

Committed before scoring at `81b6c94444`:

- At roots with 0–3 unknown opposing cards, exact hand strata will reduce the variance of the flat search's top-two action-value difference by at least 20% versus i.i.d. physical draws. With zero unknown cards, both methods still need independent library orders.
- Sharing one library order across root actions will reduce that variance by at least 15% versus independent orders of the same sampled hand. I expect the shared-order flat incumbent to score at least 50% head-to-head.
- At two-ply tree roots, averaging two orders of the same hidden hand **before** updating the interior chooser will gain at least 5 percentage points above 50% against the frozen-order tree. I expect weighting physical worlds by the frozen opponent policy's probability of an observed pass to gain less than 5 points against flat physical search.

An observed effect below a predicted minimum misses that prediction. A deal-bootstrap 95% interval wholly below the minimum rules out that magnitude here. Reverse the direction for the predicted upper bound. A wide interval spanning even and a useful gain leaves the choice open.

## Method

All four comparisons are declared in [`experiments/search_world_sampling.py`](../search_world_sampling.py) using the hosted width-64 policy (`tla_trophies_floor/tau-x2`, training seed `40902`, raw update 1000). No new policy is trained. Both seats and all simulated choosers use the same frozen weights, so one training seed supports a checkpoint-specific finding; replicating on a wider model would also change the policy.

Earlier uniform mirror search gained 12.5–17.4 points over a raw w13 policy ([Mirror search](search-mirror.md)). The open-TLA Quick study kept beta 1 after its 12-deal comparison ([Quick comparison](https://github.com/loopflowstudio/manabot/pull/723)). The INT-17 materializer study found quadratic cost from repeatedly enumerating hand supports ([Materialization cost](int-17-belief-calibration.md)). The closed-TLA hand predictor improved log-likelihood mostly after turn six ([Hand likelihood](hand_belief.md)). None of those studies tested the four hidden-world sampling contrasts below.

| Comparison | Incumbent | Candidate |
| --- | --- | --- |
| Exact hand strata (0–3 unknown cards) | Uniform physical deals, 16 shuffles (Quick, depth 12, floor 0.01, alpha 0.02, beta 1) | For 0–3 unknown cards, reserve known hand and library copies, assign multivariate hypergeometric mass, cover small supports exactly with remaining draws on independent conditional libraries, or take the most probable hands plus one conditional tail draw carrying all remaining mass. Fall back to uniform physical deals outside count-only roots or at 4+ unknown cards. |
| Independent library order per action | Shared library order, 16 shuffles (one native permutation per world shared across offers) | Restore each root action from the same sampled hand with an independent native shuffle of unknown library slots while keeping rollout RNG paired per world and offer. |
| Refreshed interior library order (two-ply tree) | Frozen-order two-ply tree, 4 worlds (full legal support, alpha 0.02, beta 1, both levels expanded) | After each root action, evaluate every interior offer on both the original library order and a fresh conditional order with the same hands, averaging values before the chooser-relative mirror update. Terminal branches use the native winner; native shuffling pins scries, visible tops, and pending selections. |
| One-pass behavioral weights | Uniform physical deals, 16 shuffles | At a viewer decision immediately after a public opponent priority pass, sample from the pre-pass physical state from the viewer's perspective, score the opponent's pass probability in each hypothetical acting view, advance that offer, condition on the resulting viewer state and offers, and pool surviving worlds with normalized pass probabilities. Fall back to ordinary physical deals elsewhere and record availability, particle ESS (`1 / sum(w²)`), distinct hand count, hand-level ESS, zero likelihoods, and a same-particle equal-weight Q-gap diagnostic. |

**Separating learned skill, deck strength, rules/exposure, and search compute:**

- **Search-assisted compute only (fixed policy):** Model weights never change; every comparison isolates search-time hidden-world sampling on identical raw-policy weights at matched mean decision time, keeping policy-only play (the common raw trajectory used for calibration) separate from search-assisted head-to-head play.
- **Deck strength and seat order:** Each deal plays a complete four-leg crossed block (both deck assignments × both seat assignments) with replay-verified terminal outcomes (`1` win, `0.5` draw, `0` loss), cancelling deck strength and play/draw bias within each deal block. Uncertainty uses 95% bootstrap intervals resampling intact deal blocks.
- **Rules and exposure:** Every arm uses the same held-out open-deck TLA trophy pools, native trivial-decision skipping (`skip_trivial=True`), a 120-second per-decision timeout, and identical rollout depth, pruning floor, and mirror update coefficients.

**Two-stage calibration, screen, and confirmation:**

1. **Calibration and estimator variance (deals 200–203, 16 games, 3,060 decisions):** Evaluate all six samplers on the same raw-policy trajectories, timing full decisions (world construction, belief work, and confidence skips; stopping the clock right after action sampling, outside replay and diagnostic hand counting). Calibrate each candidate's world count to the closest mean wall time within ±10% of its family incumbent. Measure within-root Q-gap variance between the two highest-prior offers across four independent search seeds on the first searched root per leg in every combination of unknown hand size (`0`, `1`, `2`, `3`, `4+`), immediately preceding opponent pass, and turn `7+`.
2. **Screen (deals 200–203, 16 games per contrast) and confirmation (deals 240–271, 32 fresh deals / 128 games):** Freeze calibrated integer world counts before head-to-head screening on deals `200–203`. Advance the eligible candidate with the highest head-to-head score above 50% (breaking ties by table order) to fresh deals `240–271`, keeping screen and confirmation deals completely disjoint. Recheck ±10% timing on played decisions and withhold any matched-time claim if an arm misses ±10%. Keep any missing or failed games in the denominator. Decide adoption by reading the evidence against the incumbent — weighing strength, uncertainty, variance, and runtime cost — rather than applying a mechanical cutoff.

## Results

All three scored stages delivered 100% of planned deal blocks with **zero missing games**, **zero non-finite timings or Q gaps**, and **208 of 208 games replayed to completion** with matching terminal winners:

- **Calibration (`mini-r2`, MLX float32):** 4 / 4 deal blocks (16 games, 3,060 decisions, mean 191.2 decisions/game). Flat search skipped 52.8% of decisions at the 0.01 confidence floor; two-ply trees kept full support (0% skip).
- **Screen (`mini-r2`, MLX float32):** 16 / 16 deal blocks (64 games, four contrasts × four deals). Candidate vs. incumbent confidence-skip rates were 57.2% vs. 50.2% for strata, 56.1% vs. 51.9% for independent order, 0% vs. 0% for refresh, and 57.1% vs. 50.3% for one-pass weights.
- **Confirmation (`colab-g4-s8` shared slot, eager CUDA float32):** 32 / 32 deal blocks (128 games, mean 181.4 decisions/game). Strata skipped 56.0% of decisions vs. 55.8% for uniform deals.

### 1. Does exact hand strata beat uniform physical deals at matched decision time?

**The confirmation did not establish a gain.** On 32 fresh confirmation deals (128 games, Colab G4 eager CUDA), exact hand strata scored **51.6%** (**+1.6 percentage points**, 95% deal-block interval **−7.0 to +10.2 points**; 66–0–62) against uniform physical deals at matched decision time: **0.060 s/decision** (p95 0.150 s, searched mean 0.128 s) vs. **0.057 s/decision** (p95 0.137 s, searched mean 0.121 s), a **1.05×** ratio (1.06× searched mean, 1.10× p95). Full match throughput on one worker was **326 games/hour** (implied single-arm decision-only rate **331 vs. 348 games/hour**). Individual deal-block scores clustered around parity: two blocks at 0.00, seven at 0.25, twelve at 0.50, nine at 0.75, and two at 1.00. Earlier on the four-deal `mini-r2` screen, strata scored **62.5% (+12.5 points, 95% interval −12.5 to +37.5 points; 10–0–6)** at **0.117 vs. 0.124 s/decision** (0.95×; 147 games/hour wall-clock). One-pass weights tied its score but missed the timing band, leaving strata as the highest-scoring eligible candidate.

The estimator measurement shows a precision penalty in the condition this method targeted. In confirmation, 64.1% of strata's searched moves had 0–3 unknown cards. Rather than cutting Q-gap variance by the predicted ≥20% at 0–3 unknown cards, exact hand strata **increased variance 5.91×** across the 84 paired calibration roots with 0–3 unknown cards (**3.17×** across all 121 roots; action disagreement 2.2% vs. 1.8%). Across the predeclared unknown-card slices:

- **0 unknown cards (19 roots):** 1.64× variance; 1 unique hand, particle ESS 16.0 in both arms (Monte Carlo noise from separate RNG streams).
- **1 unknown card (23 roots):** 1.19× variance; unique hands rose from 9.0 to 15.0 and hand-level ESS rose from 6.5 to 9.0, while particle ESS fell from 16.0 to 11.1.
- **2 unknown cards (19 roots):** **9.01×** variance; mean particle ESS collapsed to **2.62** of 16.
- **3 unknown cards (23 roots):** **9.87×** variance; mean particle ESS collapsed to **1.42** of 16.
- **4+ unknown cards (37 roots):** **1.00×** variance; particle ESS 16.0 (exact fallback to uniform physical deals).

With two or three unknown cards, the hand support exceeds 16 hands. Spending 15 slots on the top 15 exact hands leaves one conditional tail draw carrying almost all remaining hypergeometric mass, creating extreme importance weights that multiply Q-gap variance nearly tenfold.

| Setting and stage | Head-to-head score (Δ vs. 50%, 95% CI) | Mean s/decision (p95) | Games/hour (1 worker) | Q-gap variance ratio (0–3 unknown) |
| --- | --- | ---: | ---: | ---: |
| Uniform physical deals, 16 shuffles (calibration, `mini-r2`) | Reference | 0.118 (0.343) | 160\* | 1.00× (1.00×) |
| Exact hand strata, 16 shuffles (calibration, `mini-r2`) | Reference | 0.123 (0.347) | 153\* | 3.17× (5.91×) |
| Exact hand strata vs. uniform, 16 shuffles (4-deal screen, `mini-r2`) | 62.5% (+12.5 pp, −12.5 to +37.5) · 10–0–6 | 0.117 vs. 0.124 (0.362 vs. 0.329) | 147 | — |
| Exact hand strata vs. uniform, 16 shuffles (32-deal confirmation, Colab G4) | **51.6% (+1.6 pp, −7.0 to +10.2) · 66–0–62** | **0.060 vs. 0.057 (0.150 vs. 0.137)** | **326** | — |

*\*Calibration games/hour are implied single-arm rates from decision time alone on the 16 raw games; screen and confirmation games/hour are measured wall-clock match rates including game stepping and replay verification.*

### 2. Does sharing one library order across root actions beat independent library shuffles?

**Yes on estimator variance at zero extra cost; game strength remains unsettled on four deals.** Across all 121 paired calibration roots on `mini-r2`, sharing one library permutation per world cut Q-gap variance by **21%** relative to independent library orders per root action (`1 / 1.273 = 0.786`), **meeting the pre-play prediction of at least 15% reduction**. Equivalently, independent library shuffles raised Q-gap variance to **1.27×** overall and **1.52×** at 0–3 unknown cards (**1.49×** at 0 unknown, **1.20×** at 1, **1.66×** at 2, **1.70×** at 3, and **1.08×** at 4+ unknown cards) — showing that common random numbers matter most once the hidden hand shrinks and future draws dominate rollout noise. Mean decision time was identical (**0.118 vs. 0.118 s/decision**, 1.00×; ~160 decision-only games/hour) and action disagreement barely differed (1.7% vs. 1.8%).

On the four-deal screen (16 games, `mini-r2`), independent library orders scored **56.2%** (**+6.2 points**, 95% interval **−25.0 to +37.5 points**; 9–0–7; deal scores 0.25, 1.00, 0.75, 0.25) at **0.116 vs. 0.120 s/decision** (0.97×; 161 wall-clock games/hour on one worker). Read from the shared-order incumbent's perspective, shared order scored **43.8%** (**−6.2 points**, 95% interval **−37.5 to +25.0 points**; 7–0–9). That four-deal interval spans more than 60 points and cannot confirm or refute a playing-strength edge.

| Setting and stage | Head-to-head score (Δ vs. 50%, 95% CI) | Mean s/decision (p95) | Games/hour (1 worker) | Q-gap variance ratio (0–3 unknown) |
| --- | --- | ---: | ---: | ---: |
| Shared library order, 16 shuffles (incumbent, calibration, `mini-r2`) | Reference | 0.118 (0.343) | 160\* | 1.00× (1.00×) |
| Independent library order, 16 shuffles (calibration, `mini-r2`) | Reference | 0.118 (0.339) | 160\* | 1.27× (1.52×) |
| Independent vs. shared library order, 16 shuffles (4-deal screen, `mini-r2`) | 56.2% (+6.2 pp, −25.0 to +37.5) · 9–0–7 | 0.116 vs. 0.120 (0.365 vs. 0.330) | 161 | — |

*\*Implied decision-only rate in calibration; wall-clock match rate in screen. Shared-order incumbent's screen complement is 43.8% (−6.2 pp, −37.5 to +25.0).*

### 3. Does refreshing interior library orders improve two-ply mirror trees?

**Not at affordable cost in this design.** At four worlds on `mini-r2`, averaging two conditional library orders per interior offer lowered Q-gap variance by **18%** across 142 paired tree roots (**0.82×**; action disagreement 3.4% vs. 4.8%) but cost **1.56×** the frozen-order tree's mean decision time (**0.070 vs. 0.045 s/decision**; **270 vs. 421** decision-only games/hour) and **1.73×** its p95 latency (**0.164 vs. 0.095 s**). Almost all variance reduction occurred at 4+ unknown cards (**0.48×**, 43 roots; disagreement 10.1% vs. 14.7%); at 0–3 unknown cards the ratio was **0.94×** (99 roots: 0.74× at 0, 1.00× at 1, 0.99× at 2, 0.88× at 3), and on the predeclared late-game slice (turn 7+ with 0–1 unknown cards, 44 roots) it was **0.97×** with 0.0% action disagreement in both arms.

Because 1.56× missed the ±10% calibration band, a local CPU timing sweep over deals 200 and 203 (440 decisions) checked integer world counts and reproduced the 1.57–1.58× ratio at four worlds while measuring **1.23×** at three worlds and **0.87×** at two. No count tested fit the band on CPU, and two worlds was closest. On the four-deal `mini-r2` screen, two-world interior refresh tied the four-world frozen-order tree **8–0–8 (50.0%, 0.0 points, 95% interval −18.8 to +18.8 points**; deal scores 0.25, 0.75, 0.50, 0.50) at **0.039 vs. 0.041 s/decision** (0.96×; p95 0.092 vs. 0.078 s; **483 wall-clock games/hour** on one worker). That meets the screen's mean-time band at different world counts, but does not isolate the playing-strength effect of refresh at equal world count or settle whether selective refresh would help.

| Setting and stage | Head-to-head score (Δ vs. 50%, 95% CI) | Mean s/decision (p95) | Games/hour (1 worker) | Q-gap variance ratio (turn 7+, 0–1 unknown) |
| --- | --- | ---: | ---: | ---: |
| Frozen-order two-ply tree, 4 worlds (incumbent, calibration, `mini-r2`) | Reference | 0.045 (0.095) | 421\* | 1.00× (1.00×) |
| Refreshed interior order, 4 worlds (calibration, `mini-r2`) | Reference | 0.070 (0.164) | 270\* | 0.82× (0.97×) |
| Refreshed interior order (2 worlds) vs. frozen tree (4 worlds) (4-deal screen, `mini-r2`) | 50.0% (0.0 pp, −18.8 to +18.8) · 8–0–8 | 0.039 vs. 0.041 (0.092 vs. 0.078) | 483 | — |

*\*Implied decision-only rate in calibration; wall-clock match rate in screen.*

### 4. Does one-pass behavioral weighting beat uniform physical deals?

**Unsettled on game strength, and too weak and infrequent to move decisions materially here.** In calibration on `mini-r2`, an immediate public opponent priority pass occurred on only **121 of 1,444 searched decisions (8.4%)**. Pre-pass conditioning yielded surviving weighted worlds on **110 of those 121 roots (90.9%)** with a mean of **15.4 of 16** survivors and **zero** zero-likelihoods; the remaining 11 roots (9.1%) had zero survivors and fell back to equal-weight physical deals. On the 110 weighted roots, particle ESS remained **15.2 of 16** (15.3 across all 121 after-pass roots; hand-level ESS **6.1**, mean 6.8 unique hands), so the frozen policy's pass probabilities barely perturbed world weights: the same-particle diagnostic `|weighted Q gap − equal-weight Q gap|` averaged **0.0049** (p95 0.0029, max 0.367). Q-gap variance rose slightly to **1.04×** across all 121 paired roots (**1.11×** at 0–3 unknown cards; **1.27×** on the 32 paired roots immediately after an opponent pass) at matched calibration time (**0.117 vs. 0.118 s/decision**, 1.00×; ~160 decision-only games/hour).

On the four-deal `mini-r2` screen, one-pass weights scored **62.5%** (**+12.5 points**, 95% interval **−12.5 to +37.5 points**; 10–0–6; deal scores 0.25, 1.00, 0.75, 0.50; **150 wall-clock games/hour** on one worker), with pass weighting active on only **7.7%** of searched moves (54 of 702; 50 with surviving worlds, mean particle ESS 15.05, zero zero-likelihoods). It missed the ±10% matched-time check on played decisions (**0.112 vs. 0.127 s/decision**, **0.88×**) because its trajectories searched fewer moves (42.9% vs. 49.7%), while searched-decision mean time was **1.02×** (0.257 vs. 0.252 s). No matched-time claim is made, and four deals cannot test the pre-play `< +5` point upper bound.

| Setting and stage | Head-to-head score (Δ vs. 50%, 95% CI) | Mean s/decision (p95) | Games/hour (1 worker) | Q-gap variance ratio (after pass) |
| --- | --- | ---: | ---: | ---: |
| Uniform physical deals, 16 shuffles (incumbent, calibration, `mini-r2`) | Reference | 0.118 (0.343) | 160\* | 1.00× (1.00×) |
| One-pass behavioral weights, 16 shuffles (calibration, `mini-r2`) | Reference | 0.117 (0.336) | 160\* | 1.04× (1.27×) |
| One-pass weights vs. uniform, 16 shuffles (4-deal screen, `mini-r2`)† | 62.5% (+12.5 pp, −12.5 to +37.5) · 10–0–6 | 0.112 vs. 0.127 (0.341 vs. 0.348) | 150 | — |

*\*Implied decision-only rate in calibration; wall-clock match rate in screen. †Missed ±10% timing on played decisions (0.88× overall due to 42.9% vs. 49.7% search rate; searched-decision mean 1.02×).*

## What they support

- **Sharing one library order across root actions is a verified variance reduction at zero cost.** In flat 16-shuffle mirror search on open-deck TLA width-64, shared library order reduced Q-gap variance by 21% across all roots and by 34% at 0–3 unknown cards relative to independent library orders, with 1.00× decision time.
- **Top-15-plus-one-tail-draw exact hand strata harms estimator precision.** Putting the entire hypergeometric tail onto one sampled hand collapsed particle ESS to 1.4–2.6 at 2–3 unknown cards and multiplied Q-gap variance by 5.91× across 0–3 unknown cards (9–10× at 2–3 unknown cards). On 32 fresh deals at matched time (1.05×), it scored +1.6 points (−7.0 to +10.2), which is too uncertain to justify the added code and measured latency.
- **Unconditionally doubling interior library orders in two-ply trees is too expensive per world.** At four worlds it added 56% mean latency (73% p95) for an 18% variance reduction concentrated at 4+ unknown cards, with virtually no variance gain (0.97×) on the late-game 0–1 unknown-card slice where topdeck peeking would be sharpest.
- **One-pass raw-policy likelihood reweighting rarely applied and usually moved Q gaps little.** Pass evidence was available on ~8% of searched calibration moves. With surviving worlds, no likelihood was zero and particle ESS was 15.2 of 16. The mean absolute Q-gap shift was 0.0049, with a maximum of 0.367.
- **Noise floor and what the numbers cannot settle:** Four-deal screens carry 95% intervals of ±19 to ±31 percentage points and cannot distinguish modest strength changes from parity. Even 32 confirmation deals (128 games) leave a 95% noise floor of ±8.6 points (−7.0 to +10.2 pp), ruling out >10-point gains or >7-point losses for exact hand strata but leaving effects inside roughly ±7 points unresolved. The data do not settle: (1) playing-strength differences for independent library order, matched-time interior refresh, or one-pass weights beyond four deals; (2) behavior on other training seeds or wider checkpoints (such as `w384l8` `tla-v3`); (3) a strata allocator that devotes multiple draws to the tail instead of one heavy tail hand; or (4) multi-action or learned behavioral belief models.

## Recommendation

**Keep the standing physical-deal mirror search incumbents unchanged** — uniform physical deals with one shared library order per world (`16` shuffles for flat Quick search) and frozen-order two-ply mirror trees (`4` worlds). No default change is needed: `managym/search.py` already uses uniform physical deals shared across each `Root`'s offers.

**Reasoning:** None of the four candidate changes justified its added code or latency against the incumbent. Shared library order is already the default and earned its keep on variance (−21% at 1.00× time). Exact hand strata failed both on mechanism (5.91× variance from a single heavy tail draw) and on 32-deal confirmation (+1.6 points [−7.0, +10.2] at 1.05× time). Unconditional interior refresh could not stay within ±10% time at four worlds (1.56×) and tied at two worlds. One-pass behavioral weights barely changed action values on ~8% of searched moves.

**What would change this recommendation:**

1. A **multi-draw tail strata estimator** (for example, capping maximum per-world mass or splitting worlds between exact top hands and multiple conditional tail draws so particle ESS stays close to 16) that first demonstrates ≥20% Q-gap variance reduction at 0–3 unknown cards before spending confirmation deals.
2. **Selective or deeper-tree library refresh** (refreshing only after draw-inducing offers or at depth ≥ 3 rather than every interior branch) that stays within ±10% mean decision time and beats the frozen-order tree on ≥24–32 deals.
3. A **multi-step or learned open-deck belief model** that concentrates posterior mass (meaningfully lower ESS with verified calibration) across a larger share of decisions, validated across multiple training seeds or on a stronger width-384 policy.

## Caveats

- **Strongest confound — hand diversity vs. library diversity and sampler cost:** Replacing repeated opposing hands changes how many independent future library orders each high-probability hand receives, and concentrating tail probability onto one hand trades lower hand-sampling bias for much higher importance-weight variance. Any per-world sampler overhead also reduces affordable world count.
- **Single checkpoint and single training seed:** All games use one frozen width-64 policy (`tla_trophies_floor/tau-x2`, seed `40902`, raw update 1000). Claims are checkpoint-specific on open-deck TLA; a stronger or wider policy could have sharper pass likelihoods or different sensitivity to variance.
- **Hardware and backend change between screen and confirmation:** Calibration and screening ran on owned `mini-r2` (`mlx/0.32.4`, float32, `used_columns`), whereas confirmation ran on a shared `colab-g4-s8` slot with eager PyTorch CUDA (`torch/2.15.0+cu132`, float32, `live_tokens`, `bucketed_shapes=True`, `MANABOT_TORCH_COMPILE=0`) after compiled CUDA hit the host-only `bucket_needs` Dynamo guard defect (`c59c67`). Each stage ran both arms identically inside one worker process, and confirmation rechecked timing directly on the G4 (1.05× mean, 1.10× p95), so within-stage comparisons stay paired; cross-stage throughput reflects different hardware and backends.
- **Tree implementation and budget:** The frozen arm uses `mirror_tree`, while refresh backs up batched `rollout_values` cutoffs. The timing comparison is between these implementations, not an isolated charge for a shuffle. At matched mean time, refresh evaluates two interior orders for each of two root worlds, trading breadth at the root for more library orders per interior decision.
- **Policy mismatch in one-pass behavioral weighting:** The raw policy supplied the opponent's pass likelihood even though the head-to-head opponent played with 16-shuffle mirror search.
- **Refutations kept on the record:**
  - *Exact hand strata ≥20% Q-gap variance reduction at 0–3 unknown cards:* **Refuted** — observed 5.91× variance (+491%), driven by single-draw tail weight concentration at 2–3 unknown cards.
  - *Shared library order ≥15% variance reduction and ≥50% head-to-head:* Variance reduction **confirmed** (−21%); head-to-head complement on the four-deal screen was 43.8% (95% interval 12.5%–75.0%), unresolved on four deals.
  - *Refreshed interior order ≥+5 points over frozen-order tree:* **Missed / unresolved** — 1.56× cost at four worlds precluded a matched-time four-world test; at two worlds it tied 50.0% (31.2%–68.8%), spanning both 0 and +5 points.
  - *One-pass behavioral weights < +5 points over flat physical deals:* **Unresolved on score** — four-deal screen scored 62.5% (37.5%–87.5%) at non-matched 0.88× time, though calibration ESS 15.2 and 0.0049 mean Q-gap shift show negligible weight movement.
- **Missing games:** None across any scored stage (calibration 16/16, screen 64/64, confirmation 128/128; zero dropped or incomplete legs). Both failed infrastructure/bug runs (`evals-837b52be8046` and `evals-d4690eaebc2c`) remain in the appendix ledger.

## Appendix

### Run ledger

| Stage | Commit | Etude run ID | Machine and backend | Completion | Match wall time | Launcher cost |
| --- | --- | --- | --- | --- | ---: | ---: |
| Calibration | `778a1e37b00af0ccd4167646e50ad3941c0ee269` | `search_world_sampling/evals-837b52be8046` | `mini-r2` (owned), failed (NumPy scalar in `decisions.ess`) | 0 / 4 blocks | — | $0.00 |
| Calibration retry | `d9a80d5ed72314cbc4d62738df6e68489e3b7d3b` | `search_world_sampling/evals-837b52be8046-2` | `mini-r2` (owned), `mlx/0.32.4` float32 (`used_columns`) | 4 / 4 blocks (16 games) | 36.8 min | $0.00 |
| Screen | `54f7935701d25ab2c10d5e1dd3468617213be0ce` | `search_world_sampling/evals-57f6693e4b51` | `mini-r2` (owned), `mlx/0.32.4` float32 (`used_columns`) | 16 / 16 blocks (64 games) | 20.9 min | $0.00 |
| Confirmation | `7761d9986ea562c770668337a0b2b6b4f78218a9` | `search_world_sampling/evals-d4690eaebc2c` | `colab-g4-s8` (shared slot), failed (Dynamo guard `c59c67`) | 0 / 32 blocks | — | ~$0.01 (0.11 CU, shared by 8 runs) |
| Confirmation retry | `6a3a66870a3c7686e889b21ca5dfed042bb35538` | `search_world_sampling/evals-d4690eaebc2c-2` | `colab-g4-s8` (shared slot), `torch/2.15.0+cu132` eager CUDA float32 (`live_tokens`, `bucketed_shapes=True`) | 32 / 32 blocks (128 games) | 23.6 min | ~$0.24 (2.43 CU, shared by 6 runs) |

### Admission checks, declaration state, and receipts

- **Pinned width-64 checkpoint:** `tla_trophies_floor/tau-x2@40902`, `out/policies/00001000-raw.safetensors` (`updates=1000`), URI `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors`, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`, size `5,671,666` bytes.
- **Pre-run sanity check:** Calibration deals 200–203 resolve to seeds `41100–41103`. On the integrated revision, a one-world CPU check at the opening decision of deal 200 returned a finite Q gap for each of the six modes without scoring a game.
- **Evaluator identity receipts:**
  - `mini-r2` calibration retry and screen: `manabot/0.3.1:884a40a2ce91d4427e9370e5dc2ed950d8da9a5d28756d5557ce72d1f32d6abf:{"attention":"used_columns","bucketed_shapes":false,"facts":"used_columns"}:mlx/0.32.4:mlx:float32`
  - `colab-g4-s8` confirmation retry: `manabot/0.3.1:884a40a2ce91d4427e9370e5dc2ed950d8da9a5d28756d5557ce72d1f32d6abf:{"attention":"live_tokens","bucketed_shapes":true,"facts":"padded"}:torch/2.15.0+cu132:cuda:float32`
- **Tournament names in `r2://manabot/jobs/search_world_sampling/`:**
  - Calibration retry: `search-world-sampling-calibration-022e6dbe7de0-837b52be8046`
  - Screen: `search-world-sampling-screen-52e8dee81b4d-57f6693e4b51`
  - Confirmation retry: `search-world-sampling-confirmation-7fde7d9ceff7-d4690eaebc2c`
- **Declaration state ([`experiments/search_world_sampling.py`](../search_world_sampling.py)):** Exposes confirmation (`CALIBRATION = NOMINAL`, `MATCHED = {strata: 16, independent: 16, refresh: 2, pass: 16}`, `FINALIST = "strata"`, `CONFIRMATION_DEALS = 32` for deals `240–271`, `ARENA = "search-world-sampling"`, `workers = 1`, `max_hours = 8`, `max_usd = Decimal(14)`, `max_attempts = 1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MANABOT_TORCH_COMPILE=0`).
- **Condition-key mapping in code:** `flat` = uniform physical deals, 16 shuffles (shared library order); `strata` = exact hand strata (0–3 unknown cards); `independent` = independent library order per action; `tree` = frozen-order two-ply tree, 4 worlds; `refresh` = refreshed interior library order (two-ply tree); `pass` = one-pass behavioral weights.
- **Artifact store:** Four replay-verified leg records from the rejected first calibration block (`evals-837b52be8046`, seed `41101`, 164 / 240 / 178 / 146 Commands) are published under `experiments/data/search_world_sampling/evals-837b52be8046/leg-{0,1,2,3}.json`, indexed in [`experiments/data.manifest.json`](../data.manifest.json), and untracked in git (`git ls-files experiments/data/` empty). Scored parquet tables (`games`, `decisions`, `timing`, `variance`) and game records for all five runs live in `r2://manabot/jobs/search_world_sampling/`.

### Before the prerequisite merges (2026-12-04)

- **Integrated on `main` / branch at `8456684fb5`:** `manabot/sim/search/mirror_tree.py` (from PR #750) and scalar `managym.search.regularized_update`.
- **Missing at `8456684fb5`:** `managym.search.Root`, `managym.search.physical_search_worlds`, `managym.search.rollout_values`, `managym.search.policy_probabilities`, `managym.search.restrict_prior`, `managym.search.sample_search_target`, and `managym.policy.encode_policy_observations`.
- **Prerequisite PR states verified via GitHub (`2026-12-04`):**
  - [MTG-677 / PR #723](https://github.com/loopflowstudio/manabot/pull/723) ("Batch neural search across worlds, pool it in the arena, and make Academy search presets predictable"): `OPEN` (`mergedAt: null`).
  - [MTG-693 / PR #736](https://github.com/loopflowstudio/manabot/pull/736) ("Run every policy forward through one inference path and layout table"): `OPEN` (`mergedAt: null`).

### Dated change log

- **2026-12-04 (`81b6c94444`):** Pre-play question and predictions committed. MTG-677 and MTG-693 are still open. After both land, run `lf sync main` and check the integrated evaluator before scheduling calibration. Unscored fixtures exercised the batched API from MTG-677, both four-leg worker paths, and the pinned width-64 forward: a constructed single-card-name library gave the same two-ply values under both backups, and an empty unknown hand had hand-level ESS 1 with two library samples.
- **2026-12-04 (`e298c6ab63`):** Added the eval-only Etude module [`experiments/search_world_sampling.py`](../search_world_sampling.py) exposing calibration on held-out deals `200–203` under the USD 15 cap.
- **2026-12-04 (`8456684fb5`):** At `e298c6ab63`, Etude listed zero runs for `search_world_sampling`. Calibration could not start because this revision lacks `managym.search.Root`, `physical_search_worlds`, and `rollout_values`. PR #723 and PR #736 were both open at the launch check. No games were played and no machine was rented.
- **2026-12-04:** Structured the report into the standard reader-first finding format (question, method, results, what they support, recommendation, caveats, closing appendix), re-verified zero Etude runs (`$0.00` spent) and open prerequisite PRs #723 and #736, and left [`experiments/ledger.tsv`](../ledger.tsv) unchanged because unrun levers carry no verdict.
- **2026-12-04:** After syncing PRs #723 and #736, all required symbols imported and Etude validated four calibration matches. The worker installs the MLX extra. Etude queued calibration behind other work on the owned pool under the stored USD 15 ceiling.
- **2026-12-04, calibration delivery fix.** Etude refused a NumPy scalar in `decisions.ess` after the first four-leg block. The worker now emits a Python float, checked with Etude’s table validator. The retry uses Etude’s environment identity in the tournament name so the corrected scorer can submit the same four deals. All four records for seed 41101 replay to completion (164, 240, 178 and 146 Commands) and are published under `experiments/data/search_world_sampling/evals-837b52be8046`. [MTG-739](loopflow://manabot/task/MTG-739)
- **2026-12-05, calibration.** The retry delivered all four blocks on mini-r2 for $0.00. Refresh missed ±10% at four worlds. Two worlds is the closest count from a local CPU timing of the same code, so the screen budgets are strata 16, independent 16, pass 16 and refresh 2. The incumbents stay at flat 16 and tree 4.
- **2026-12-05, screen and machine.** The screen played all 16 blocks on mini-r2 for $0.00; strata is the finalist. Confirmation moves to a slot of the shared 8-slot Colab G4 (`--rent colab-g4-s8`) instead of the mini-r2 queue, with one worker and `OMP_NUM_THREADS=MKL_NUM_THREADS=1`. Both arms keep 16 worlds. The confirmation's per-decision timing on that machine is the recheck: if strata misses ±10% there, its result is reported without a matched-time claim.
- **2026-12-05, CUDA compile fix.** Every confirmation match failed on its first compiled CUDA forward: under inference mode, a Dynamo guard on the host-only `bucket_needs` array failed on the frame that created it. No game was scored. The retry runs the same forwards eagerly (`MANABOT_TORCH_COMPILE=0`), with its job cap lowered to USD 14 so the experiment total stays within USD 15. The defect is [c59c67](loopflow://manabot/task/c59c67), with this run as its reproducer.
- **2026-12-05, confirmation.** The eager retry rented a second G4 from the same on-demand after the shared machine's eight slots filled, played all 32 blocks, and released its slot; other work still holds that machine. Strata is not adopted. The ledger records one row per lever.
- **2026-12-05, final report pass.** Reorganized results into one plain-word answer and compact table per question with games/hour beside seconds/decision, separated `What they support`, `Recommendation`, and `Caveats`, verified every metric directly against the stored R2 parquet tables (separating the 110/121 surviving post-pass roots from the 11 zero-survivor fallbacks), corrected the appendix declaration state and artifact-store receipt, and named the tested regime in all four [`experiments/ledger.tsv`](../ledger.tsv) rows.
