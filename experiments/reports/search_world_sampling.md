# Hidden-world sampling in open-deck TLA mirror search

Would a different distribution of hands or library orders improve a frozen policy's game score at the same mean decision time? This finding compares each change head-to-head with its own physical-deal mirror incumbent on held-out TLA trophy pools. The strongest confound is that replacing duplicate hands also replaces independent future draws, and an expensive sampler can afford fewer worlds. We first measure the estimators on identical positions, then play fresh four-game blocks at calibrated budgets. The cumulative Etude ceiling is **USD 15**, including setup, retries and any replication. Width 64 runs on the free mini-r2. The unit of inference is the deal for this checkpoint.

**Unrun (blocked on prerequisite PRs):** No games have been played yet (`$0.00` spent) because the batched-search and unified-inference prerequisites ([MTG-677 / PR #723](https://github.com/loopflowstudio/manabot/pull/723) and [MTG-693 / PR #736](https://github.com/loopflowstudio/manabot/pull/736)) are still open. No verdict is issued and no lever was added to the [experiment ledger](../ledger.tsv).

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

**No empirical results exist yet.** All four comparisons remain completely unrun (`0` Etude runs recorded, `0` games played, `$0.00` spent) because calibration could not launch on commit `e298c6ab63` or `8456684fb5`: the batched search API (`managym.search.Root`, `physical_search_worlds`, `rollout_values`, `policy_probabilities`, `restrict_prior`, `sample_search_target`) and observation encoder (`managym.policy.encode_policy_observations`) reside in open prerequisite PRs [MTG-677 / PR #723](https://github.com/loopflowstudio/manabot/pull/723) and [MTG-693 / PR #736](https://github.com/loopflowstudio/manabot/pull/736).

1. **Exact hand strata vs. uniform physical deals:** Unmeasured (`0 / 4` calibration deals, `0 / 4` screen deals, `0 / 32` confirmation deals). Both variance reduction on 0–3 unknown opposing cards and matched-time head-to-head strength remain open.
2. **Shared vs. independent library order in flat search:** Unmeasured (`0 / 4` calibration deals, `0 / 4` screen deals, `0 / 32` confirmation deals). Variance ratio and paired score remain open.
3. **Refreshed vs. frozen interior library order in two-ply trees:** Unmeasured (`0 / 4` calibration deals, `0 / 4` screen deals, `0 / 32` confirmation deals). Two-ply score gain and decision latency remain open.
4. **One-pass behavioral weights vs. uniform physical deals:** Unmeasured (`0 / 4` calibration deals, `0 / 4` screen deals, `0 / 32` confirmation deals). Pass-root availability, effective sample size, zero-survivor rate, and head-to-head score remain open.

| Comparison (plain-word arm vs. incumbent) | Calibration deals | Screen deals | Confirmation deals | Score vs. incumbent (95% deal CI) | Seconds per decision | Games per hour | Status |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Exact hand strata (0–3 unknown cards) vs. uniform physical deals, 16 shuffles | `0 / 4` | `0 / 4` | `0 / 32` | unmeasured | unmeasured | unmeasured | Blocked on PR #723, PR #736 |
| Independent library order per action vs. shared library order, 16 shuffles | `0 / 4` | `0 / 4` | `0 / 32` | unmeasured | unmeasured | unmeasured | Blocked on PR #723, PR #736 |
| Refreshed interior library order vs. frozen-order two-ply tree, 4 worlds | `0 / 4` | `0 / 4` | `0 / 32` | unmeasured | unmeasured | unmeasured | Blocked on PR #723, PR #736 |
| One-pass behavioral weights vs. uniform physical deals, 16 shuffles | `0 / 4` | `0 / 4` | `0 / 32` | unmeasured | unmeasured | unmeasured | Blocked on PR #723, PR #736 |

All planned games remain explicitly accounted for as unrun (`0` completed out of `16` planned calibration games, `64` planned screen games across four arms, and `96–128` planned finalist confirmation games).

## What they support

- **Pre-registration and harness readiness only:** The question, numeric predictions, refutation rules, cost cap (`$15.00`), and two-stage Etude module ([`experiments/search_world_sampling.py`](../search_world_sampling.py)) are committed before any scored run. Prior unscored fixtures exercised the expected MTG-677 batched API shape, both four-leg worker paths, and the pinned width-64 forward (verifying identical two-ply values under a single-card-name library and hand-level ESS `1` for an empty unknown hand with two library samples).
- **Nothing about playing strength, variance, or latency:** Zero games ran, so none of the four predictions is supported or refuted, no noise floor is measured, no calibrated world counts are known, and no candidate justifies changing the incumbent.
- **No ledger verdicts:** Per [experiment ledger rules](../../docs/experiments.md#experiment-ledger), unrun protocols teach nothing and are never recorded as `inconclusive` or `unrun` rows in [`experiments/ledger.tsv`](../ledger.tsv).

## Recommendation

1. **Keep the standing physical-deal mirror incumbents unchanged** for both flat search and `mirror_tree.py`, and leave [`experiments/ledger.tsv`](../ledger.tsv) unchanged until scored runs finish.
2. **Wait for [MTG-677 / PR #723](https://github.com/loopflowstudio/manabot/pull/723) and [MTG-693 / PR #736](https://github.com/loopflowstudio/manabot/pull/736) to merge into `main`, then sync and execute calibration on free `mini-r2`:**
   - Run `lf sync main` in this checkout once both PRs land.
   - Verify the integrated symbols (`managym.search.Root`, `physical_search_worlds`, `rollout_values`, `policy_probabilities`, `restrict_prior`, `sample_search_target`, and `managym.policy.encode_policy_observations`) and run `uv run etude check experiments/search_world_sampling.py`.
   - Launch calibration on `mini-r2` under `--max-usd 15`, record matched ±10% world counts in `MATCHED`, run the four-deal screen (`200–203`), freeze `FINALIST`, and run the 24–32 fresh confirmation deals (`240–271` or `240–263`).
   - Consider paid width-384 GPU replication only if a candidate delivers a confirmed matched-time gain on width-64.
3. **What would change this recommendation:** If PR #723 or PR #736 alters the batched search or observation-encoding signatures before merging, adapt [`experiments/search_world_sampling.py`](../search_world_sampling.py) and add a dated change line in the appendix before launching calibration (preserving the pre-play question). If either PR is cancelled or redesigned around a different search architecture, re-scope this study before spending evaluation compute.

## Caveats

- **Zero empirical evidence:** This report documents a blocked pre-registered study, not a finding. No number here may be cited as experimental evidence.
- **Strongest confound (pre-declared):** Replacing duplicate hands also changes independent future library draws, and a slower sampler affords fewer worlds at matched mean decision time.
- **Single training seed and model width (`w64`, seed `40902`, `u1000`):** Once run, the width-64 study supports a checkpoint-specific finding rather than a multi-seed method generalization; a width-384 replication also changes the policy and requires separate compact-CUDA calibration.
- **Opponent-model mismatch in behavioral weighting:** The pass-weight arm scores opponent passes using the raw checkpoint while playing head-to-head against a searching opponent, which can attenuate or erase a real behavioral signal.
- **Unverified integration against merged prerequisites:** [`experiments/search_world_sampling.py`](../search_world_sampling.py) cannot import the missing batched-search symbols on commit `8456684fb5`; end-to-end checks must be rerun after syncing with merged PR #723 and PR #736.

---

## Appendix: run ledger, prerequisite checks, receipts, and dated change log

### Run ledger and costs

Checked `~/.etude/launcher.sqlite` on `2026-12-04`: `0` rows in `runs` and `0` rows in `experiment_limits` for `search_world_sampling`. No machine was rented and no games were played.

| Stage | Commit | Etude run ID | Machine | Matches completed | Launcher cost |
| --- | --- | --- | --- | ---: | ---: |
| Calibration (deals 200–203) | `e298c6ab63` / `8456684fb5` | none (blocked before launch) | none | `0 / 4` | `$0.00` |
| Screen (deals 200–203) | — | none | none | `0 / 16` | `$0.00` |
| Confirmation (deals 240–271) | — | none | none | `0 / 32` | `$0.00` |
| **Total** | | **0 runs** | | **`0` matches (`0` games)** | **`$0.00` / `$15.00` cap** |

### Prerequisite and admission check (2026-12-04)

- **Integrated on `main` / current branch (`8456684fb5`):** `manabot/sim/search/mirror_tree.py` (from PR #750) and scalar `managym.search.regularized_update`.
- **Missing on current branch (`8456684fb5`):** `managym.search.Root`, `managym.search.physical_search_worlds`, `managym.search.rollout_values`, `managym.search.policy_probabilities`, `managym.search.restrict_prior`, `managym.search.sample_search_target`, and `managym.policy.encode_policy_observations`.
- **Prerequisite PR states verified via GitHub (`2026-12-04`):**
  - [MTG-677 / PR #723](https://github.com/loopflowstudio/manabot/pull/723) ("Batch neural search across worlds, pool it in the arena, and make Academy search presets predictable"): `OPEN` (`mergedAt: null`).
  - [MTG-693 / PR #736](https://github.com/loopflowstudio/manabot/pull/736) ("Run every policy forward through one inference path and layout table"): `OPEN` (`mergedAt: null`).

### Pinned checkpoint, declaration state, and artifact store receipts

- **Pinned width-64 checkpoint:** `tla_trophies_floor/tau-x2@40902`, `out/policies/00001000-raw.safetensors` (`updates=1000`), URI `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors`, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`, size `5,671,666` bytes.
- **Declaration state ([`experiments/search_world_sampling.py`](../search_world_sampling.py)):** Exposes `calibration` only (`CALIBRATION = NOMINAL`, `MATCHED = {}`, `FINALIST = None`, `CONFIRMATION_DEALS = 32`, `ARENA = "search-world-sampling"`, `max_hours = 8`, `max_usd = Decimal(15)`, `max_attempts = 1`).
- **Condition-key mapping in code:** `flat` = uniform physical deals, 16 shuffles (shared library order); `strata` = exact hand strata (0–3 unknown cards); `independent` = independent library order per action; `tree` = frozen-order two-ply mirror tree, 4 worlds; `refresh` = refreshed interior library order (two-ply tree); `pass` = one-pass behavioral weights.
- **Artifact store:** Zero result files generated under `experiments/data/`; `experiments/data.manifest.json` unchanged; `git ls-files experiments/data/` empty.

### Dated change log

- **2026-12-04 (`81b6c94444`):** Pre-play question and predictions committed. MTG-677 and MTG-693 are still open. After both land, run `lf sync main` and check the integrated evaluator before scheduling calibration. Unscored fixtures exercised the batched API from MTG-677, both four-leg worker paths, and the pinned width-64 forward: a constructed single-card-name library gave the same two-ply values under both backups, and an empty unknown hand had hand-level ESS 1 with two library samples.
- **2026-12-04 (`e298c6ab63`):** Added the eval-only Etude module [`experiments/search_world_sampling.py`](../search_world_sampling.py) exposing calibration on held-out deals `200–203` under the USD 15 cap.
- **2026-12-04 (`8456684fb5`):** At `e298c6ab63`, Etude listed zero runs for `search_world_sampling`. Calibration could not start because this revision lacks `managym.search.Root`, `physical_search_worlds`, and `rollout_values`. PR #723 and PR #736 were both open at the launch check. No games were played and no machine was rented.
- **2026-12-04:** Structured the report into the standard reader-first finding format (question, method, results, what they support, recommendation, caveats, closing appendix), re-verified zero Etude runs (`$0.00` spent) and open prerequisite PRs #723 and #736, and left [`experiments/ledger.tsv`](../ledger.tsv) unchanged because unrun levers carry no verdict.
