# Hidden-world sampling in open-deck TLA mirror search

Would a different distribution of hands or library orders improve a frozen policy's game score at the same mean decision time? This finding compares each change head-to-head with its own physical-deal mirror incumbent on held-out TLA trophy pools. The strongest confound is that replacing duplicate hands also replaces independent future draws, and an expensive sampler can afford fewer worlds. We first measure the estimators on identical positions, then play fresh four-game blocks at calibrated budgets. The cumulative Etude ceiling is **USD 15**, including setup, retries and any replication. Width 64 runs on the free mini-r2. The unit of inference is the deal for this checkpoint.

**Answer: none of the four changes beats physical-deal mirror search here, and the incumbent stays.** Exact hand strata, the screen's finalist, scored 66–62 against flat physical deals on 32 fresh deals: +1.6 points, 95% interval −7.0 to +10.2, at 1.05 times its decision time. Its estimator had about six times the flat search's Q-gap variance at 0–3 unknown cards, the opposite of the predicted ≥20% reduction. Sharing one library order across root actions cut variance by 21% against independent orders, meeting the predicted ≥15%. The four-deal screens of independent orders, refreshed interior orders and one-pass weights settled nothing. The study spent about USD 0.25 of its USD 15 ceiling.

## Question

This study asks four paired questions about hidden-information sampling in open-deck TLA mirror search at matched mean decision time on a single frozen policy:

1. **Exact hand strata (0–3 unknown cards) vs. uniform physical deals:** Does replacing duplicate opposing hands with hypergeometric hand strata (spending remaining draws on independent conditional libraries) lower Q-gap variance and improve game score against uniform physical deals?
2. **Shared vs. independent library order across root actions:** In flat mirror rollouts, how much does sharing one library permutation per world across root actions reduce variance and change playing strength compared with shuffling unknown library slots independently per root action?
3. **Refreshed vs. frozen interior library order in two-ply mirror trees:** At two-ply tree roots, does averaging two conditional library orders of the same hidden hand *before* updating the interior chooser beat locking one frozen library order per world?
4. **One-pass behavioral weighting vs. uniform physical deals:** When the opponent immediately passed priority, does importance-weighting physical worlds by the frozen policy's pass probability improve game score at matched decision time?

### Predictions before play

Committed before scoring at `81b6c94444`:

- At roots with 0–3 unknown opposing cards, exact hand strata will reduce the variance of the flat search's top-two action-value difference by at least 20% versus i.i.d. physical draws. With zero unknown cards, both methods still need independent library orders.
- Sharing one library order across root actions will reduce that variance by at least 15% versus independent orders of the same sampled hand. I expect the shared-order flat incumbent to score at least 50% head-to-head.
- At two-ply tree roots, averaging two orders of the same hidden hand **before** updating the interior chooser will gain at least 5 percentage points above 50% against the frozen-order tree. I expect weighting physical worlds by the frozen opponent policy's probability of an observed pass to gain less than 5 points against flat physical search.

An observed effect below a predicted minimum misses that prediction. A deal-bootstrap 95% interval wholly below the minimum rules out that magnitude here. Reverse the direction for the predicted upper bound. A wide interval spanning even and a useful gain leaves the choice open.

## Method

All four comparisons are declared in [`experiments/search_world_sampling.py`](../search_world_sampling.py) using the hosted width-64 policy (`tla_trophies_floor/tau-x2`, training seed 40902, raw update 1000). No new policy is trained. Both seats and all simulated choosers use its weights, so one training seed supports a checkpoint-specific finding; a different-width replication would also change the policy.

Earlier uniform mirror search gained 12.5–17.4 points against a raw w13 policy ([Mirror search](search-mirror.md)). The open-TLA Quick study retained beta 1 after its 12-deal comparison ([Quick comparison at its study branch](https://github.com/loopflowstudio/manabot/pull/723)). The INT-17 materializer study found quadratic cost from repeatedly enumerating support ([Materialization cost](int-17-belief-calibration.md)). The closed-TLA hand predictor improved likelihood mostly after turn six ([Hand likelihood](hand_belief.md)). None of those studies measured the four contrasts below.

| Comparison | Incumbent | Candidate |
| --- | --- | --- |
| Exact hand strata (0–3 unknown cards) | Uniform physical deals, 16 shuffles (Quick, depth 12, floor 0.01, alpha 0.02, beta 1) | For 0–3 unknown cards, reserve known hand and library copies, assign multivariate hypergeometric mass, cover small supports exactly with remaining draws on independent conditional libraries, or take the most probable hands plus one conditional tail draw. Use the native physical sampler outside count-only roots. |
| Independent library order per action | Shared library order per world, 16 shuffles (one native permutation per world shared across offers) | Restore each root action from the same hand with an independent native shuffle of unknown library slots while keeping the policy rollout RNG paired per world and offer. |
| Refreshed interior library order (two-ply tree) | Frozen-order two-ply mirror tree, 4 worlds (full legal support, alpha 0.02, beta 1, both levels expanded) | After each root action, evaluate every interior offer on both the original library order and a fresh conditional order with the same hands, averaging values before the chooser-relative mirror update. Terminal branches use the native winner; native shuffling pins scries, visible tops, and pending selections. |
| One-pass behavioral weights | Uniform physical deals, 16 shuffles | At a viewer decision immediately after a public opponent priority pass, sample from the pre-pass physical state from the viewer's perspective, score the opponent's pass probability in each hypothetical acting view, advance that offer, condition on the resulting viewer state and offers, and pool surviving worlds with normalized pass probabilities. Fall back to ordinary physical search elsewhere and record availability, particle ESS (`1 / sum(w²)`), distinct hand count, hand-level ESS, zero likelihoods, and a same-particle equal-weight diagnostic. |

**Separating learned skill, deck strength, rules/exposure, and search compute:**

- **Fixed policy, search-assisted compute only:** No model weights change; every comparison isolates search-time hidden-world sampling on identical raw-policy weights at matched mean decision time, keeping policy-only play (`raw` calibration trajectory) separate from search-assisted head-to-head play.
- **Deck strength and seat advantage:** Each deal plays a complete four-leg crossed block (both deck assignments × both seat assignments) with replay-verified terminal outcomes (`1` for a win, `0.5` for a draw), cancelling deck strength and play/draw bias within each deal block.
- **Rules and exposure:** Every arm uses the same held-out open-deck TLA trophy pool pairing (`managym` native single-legal-action skips enabled, 120-second per-decision timeout) and identical depth, pruning floor, and mirror update coefficients.

**Two-stage calibration, screen, and confirmation:**

1. **Calibration and estimator variance (deals 200–203):** Run all search variants on the same raw-policy trajectories across four crossed deal blocks (16 games). Measure full decision wall time (world construction, belief work, and confidence skips; stopping the clock right after action sampling, outside replay and diagnostic hand counting). Calibrate each candidate's world count to the closest mean wall time within ±10% of its family incumbent, reporting mean, pooled p95, and confidence-skip rate across all decisions plus searched-decision mean separately. Measure within-root variance of the signed Q difference between the two highest-prior offers across four independent search seeds on the first searched root per leg in every combination of unknown hand size (`0`, `1`, `2`, `3`, `4+`), preceding opponent pass, and turn `7+`. Predeclared slices are unknown hand sizes `0`, `1`, `2`, and `3` separately, immediately preceding opponent pass, and tree positions on turn `7+` with `0–1` unknown opposing cards.
2. **Screen (deals 200–203) and confirmation (deals 240–271, or 240–263 if budget allows 24):** Freeze calibrated integer budgets before head-to-head screening on deals `200–203`. Confirm only the eligible candidate with the highest head-to-head score above 50% (breaking ties by table order), or keep the incumbent if none qualifies; the shared-order prediction uses the complement of the independent-order candidate's score. No screen game enters confirmation. Recheck the ±10% timing match on played decisions and withhold any matched-time claim if an arm misses ±10%. Keep failed and incomplete blocks visible in the denominator with best/worst outcome bounds.
3. **Decision criteria:** Report W/D/L, candidate score minus 50%, and a 95% deal-block bootstrap interval. A confirmed positive interval at matched time favors adoption for this regime; a p95 latency penalty over 25% requires at least a +5-point gain with a positive lower bound; an interval excluding +5 points weighs against paying extra cost; a variance reduction alone justifies an estimator finding. Reserve paid width-384 GPU replication for a confirmed gain after recalibrating on compact CUDA.

## Results

Calibration run `search_world_sampling/evals-837b52be8046-2` delivered all four blocks (16 games, 3,060 decisions, each searched by all six modes on the same raw-policy trajectory). Every game replayed to completion with the recorded winner, and no decision recorded a non-finite time or Q gap.

| Stage | Intended deals | Completed blocks | Planned games |
| --- | --- | ---: | ---: |
| Calibration | 200–203 | 4 / 4 | 16 |
| Screen | 200–203 for each of four contrasts | 16 / 16 | 64 |
| Confirmation of strata | 240–271 | 32 / 32 | 128 |

### Time per decision on mini-r2

Mean is over all 3,060 decisions, including those the confidence floor answers without search (52.8% for the flat family; tree roots keep full support and always search). The ratio is against the family incumbent.

| Mode | Worlds | Mean s | p95 s | Searched mean s | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat physical deals (incumbent) | 16 | 0.118 | 0.343 | 0.246 | 1 |
| Exact hand strata | 16 | 0.123 | 0.347 | 0.256 | 1.04 |
| Independent library order | 16 | 0.118 | 0.339 | 0.246 | 1.00 |
| One-pass weights | 16 | 0.117 | 0.336 | 0.245 | 0.99 |
| Frozen-order tree (incumbent) | 4 | 0.045 | 0.095 | 0.045 | 1 |
| Refreshed interior order | 4 | 0.070 | 0.164 | 0.070 | 1.56 |

Refresh at four worlds misses ±10%. A local CPU timing of the same code over two full raw games (deals 200 and 203, 440 decisions) reproduced the 1.57–1.58 ratio at four worlds and gave 1.23 at three and 0.87 at two. No integer count lands within ±10%; two is closest and spends less time than the incumbent. The screen therefore plays refresh at two worlds, and any refresh result is a claim at lower time, not matched time.

### Q-gap variance across four search seeds

Paired on the same roots (first searched root per leg in each slice), ratio of mean variance, candidate over incumbent:

| Contrast | Roots | All roots | 0–3 unknown cards | 2 unknown | 3 unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact hand strata vs flat | 121 | 3.17 | 5.91 | 6.4–10.0 | 6.3–11.3 |
| Independent vs shared order | 121 | 1.27 | 1.52 | 1.5–2.1 | 1.2–2.2 |
| One-pass weights vs flat | 121 | 1.04 | 1.11 | 1.0–1.2 | 1.0–1.3 |
| Refreshed vs frozen order (tree) | 142 | 0.82 | 0.94 | 0.7–1.4 | 0.8–1.0 |

Ranges span the pass and turn slices. Strata's increase follows from the declared estimator: with two or three unknown cards the support exceeds 16 hands, so 15 exact hands carry little mass and one tail hand carries the rest. Mean particle ESS was 2.6 at two unknown cards and 1.4 at three (16 at zero and four or more). The one-pass weights were available at 121 roots after an opponent pass, with mean ESS 15.3, hand-level ESS 6.1 and no zero likelihoods.

### Screen on mini-r2

Screen run `search_world_sampling/evals-57f6693e4b51` played every block; all 64 games replayed to completion and no decision recorded a non-finite value. Score is the candidate's, against its incumbent, with a 95% bootstrap over the four deal blocks. Time ratio is the candidate's mean over its own played decisions against the incumbent's in the same games.

| Candidate (worlds) | Incumbent | W–D–L | Score | 95% interval | Time ratio |
| --- | --- | --- | ---: | --- | ---: |
| Exact hand strata (16) | Flat (16) | 10–0–6 | 0.625 | 0.375–0.875 | 0.95 |
| Independent library order (16) | Flat (16) | 9–0–7 | 0.562 | 0.250–0.875 | 0.97 |
| Refreshed interior order (2) | Frozen tree (4) | 8–0–8 | 0.500 | 0.312–0.688 | 0.96 |
| One-pass weights (16) | Flat (16) | 10–0–6 | 0.625 | 0.375–0.875 | 0.88 |

One-pass weights missed ±10% on played decisions: they searched 43% of their decisions against the incumbent's 50%, while their searched-decision mean was 1.02 times the incumbent's. Strata and one-pass weights tie on score, and strata precedes it in the comparison table, so strata is the finalist. The shared-order prediction reads as the complement of independent's score, 0.438, below the predicted 0.5 but with an interval of 0.125–0.750.

The checkpoint is the raw update 1000 of `tla_trophies_floor/tau-x2@40902`. The four calibration deals resolve to seeds 41100–41103. On the integrated revision, a one-world CPU check at the opening decision of deal 200 returned a finite action-value gap for each of the six modes. This exercised the worker's search entry point without scoring a game.

### Confirmation on a Colab G4

Confirmation run `search_world_sampling/evals-d4690eaebc2c-2` played all 32 blocks with eager CUDA forwards; all 128 games replayed to completion and no decision recorded a non-finite value.

| Candidate | Incumbent | W–D–L | Score | Minus 50% | 95% deal-block interval |
| --- | --- | --- | ---: | ---: | --- |
| Exact hand strata (16) | Flat physical deals (16) | 66–0–62 | 0.516 | +1.6 | 0.430–0.602 |

Deal blocks scored 0, 0.25, 0.5, 0.75 and 1 for 2, 7, 12, 9 and 2 deals. On the G4 both arms skipped 56% of decisions at the confidence floor. Strata's mean decision took 0.060 s against flat's 0.057 s (ratio 1.05), its searched-decision mean 1.06 times and its p95 1.10 times the incumbent's. The matched-time condition holds.

## Interpretation

Calibration misses the strata prediction in the opposite direction: with 0–3 unknown cards the declared strata estimator has 5.9 times the flat search's Q-gap variance. Sharing one library order across actions lowers variance by 21% relative to independent orders (1/1.27), meeting the predicted ≥15%. One-pass weights barely change variance, and refreshed interior orders lower it by 18% at 1.56 times the time. The screen's four deals cannot separate any candidate from its incumbent. On 32 fresh deals, strata's sixfold variance neither cost nor bought measurable strength: the interval rules out gains above about 10 points and losses beyond 7, but spans even and a 5-point gain. Under the decision criteria that leaves strata unadopted. It adds variance and code without a confirmed gain, and the incumbent remains the standing physical-deal search. A strata variant that spends its budget on more tail draws, instead of one heavy tail hand, would be the next estimator to try; this study did not test it. The planned inference applies to one checkpoint. In the pass-weight comparison, the raw policy supplies the pass likelihood even though the head-to-head opponent uses search.

## Run ledger

| Stage | Commit | Etude run ID | Machine | Launcher cost |
| --- | --- | --- | --- | ---: |
| Calibration | `778a1e37b00af0ccd4167646e50ad3941c0ee269` | `search_world_sampling/evals-837b52be8046` | mini-r2 (owned), failed | $0.00 |
| Calibration retry | `d9a80d5ed72314cbc4d62738df6e68489e3b7d3b` | `search_world_sampling/evals-837b52be8046-2` | mini-r2 (owned), succeeded 4/4 | $0.00 |
| Screen | `54f7935701d25ab2c10d5e1dd3468617213be0ce` | `search_world_sampling/evals-57f6693e4b51` | mini-r2 (owned), succeeded 16/16 | $0.00 |
| Confirmation | `7761d9986ea562c770668337a0b2b6b4f78218a9` | `search_world_sampling/evals-d4690eaebc2c` | colab-g4-s8 (shared slot), failed 0/32 | ~$0.01 (0.11 CU, shared by 8 runs) |
| Confirmation retry | `6a3a66870a3c7686e889b21ca5dfed042bb35538` | `search_world_sampling/evals-d4690eaebc2c-2` | colab-g4-s8 (shared slot), succeeded 32/32 | ~$0.24 (2.43 CU, shared by 6 runs) |

### Before the prerequisite merges (2026-12-04)

- **Integrated on `main` / current branch (`8456684fb5`):** `manabot/sim/search/mirror_tree.py` (from PR #750) and scalar `managym.search.regularized_update`.
- **Missing on current branch (`8456684fb5`):** `managym.search.Root`, `managym.search.physical_search_worlds`, `managym.search.rollout_values`, `managym.search.policy_probabilities`, `managym.search.restrict_prior`, `managym.search.sample_search_target`, and `managym.policy.encode_policy_observations`.
- **Prerequisite PR states verified via GitHub (`2026-12-04`):**
  - [MTG-677 / PR #723](https://github.com/loopflowstudio/manabot/pull/723) ("Batch neural search across worlds, pool it in the arena, and make Academy search presets predictable"): `OPEN` (`mergedAt: null`).
  - [MTG-693 / PR #736](https://github.com/loopflowstudio/manabot/pull/736) ("Run every policy forward through one inference path and layout table"): `OPEN` (`mergedAt: null`).

### Pinned checkpoint, declaration state, and artifact store receipts

- **Pinned width-64 checkpoint:** `tla_trophies_floor/tau-x2@40902`, `out/policies/00001000-raw.safetensors` (`updates=1000`), URI `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors`, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`, size `5,671,666` bytes.
- **Declaration state ([`experiments/search_world_sampling.py`](../search_world_sampling.py)):** Exposes the screen (`CALIBRATION = NOMINAL`, `MATCHED = {strata: 16, independent: 16, refresh: 2, pass: 16}`, `FINALIST = "strata"`, `CONFIRMATION_DEALS = 32`, `ARENA = "search-world-sampling"`, `max_hours = 8`, `max_usd = Decimal(15)`, `max_attempts = 1`).
- **Condition-key mapping in code:** `flat` = uniform physical deals, 16 shuffles (shared library order); `strata` = exact hand strata (0–3 unknown cards); `independent` = independent library order per action; `tree` = frozen-order two-ply mirror tree, 4 worlds; `refresh` = refreshed interior library order (two-ply tree); `pass` = one-pass behavioral weights.
- **Artifact store:** Zero result files generated under `experiments/data/`; `experiments/data.manifest.json` unchanged; `git ls-files experiments/data/` empty.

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
