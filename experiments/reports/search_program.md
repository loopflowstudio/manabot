# Search compute-scaling ladder

How much does flat mirror search gain as decision time increases, and does a
mirror tree improve on it at the same time budget? The earlier
[MTG-183 study](search-mirror.md) found diminishing returns from additional
world draws. This program establishes one reusable matched-wall-time harness
([`manabot/eval/search_benchmark.py`](../../manabot/eval/search_benchmark.py),
[`experiments/search_ladder.py`](../search_ladder.py)) that seats every
candidate against both the raw policy and the native-v4 heuristic on the same
open-deck TLA deals, and seeds the living leaderboard on shared RunPod L40S
CUDA (`rp-l40s-s6`). The cumulative Etude rental cap is **USD 20**.

The `beta = 0.02` follow-up asks how much flat mirror gains from `0.1` to `0.5`
to `2.0 s/decision`, including whether search improves the stronger
`w384l8-g4` policy against native-v4. We expect diminishing returns as search
gets more time. Each deployment plays its own raw policy and native-v4 on
the same fresh four-leg TLA deals. Co-tenancy can shift absolute latency, so
pack screens and confirmation by tier on the same shared GPU. An exploratory
compiled/eager probe selects the execution mode before the screens, under
the same cumulative rental cap.

**Summary and recommendation.** On the `w384l8` deployment (eager bf16
CUDA, 16 open-deck screen deals, 384 replay-verified legs across six packed
L40S shards, zero failures or offer cutoffs), `flat_mirror` (budget 96,
`beta = 1.0`) scored **57.8%** `[51.6%, 64.1%]` vs raw (**+7.8 pp** `[+1.6, +14.1]`)
and **57.8%** `[46.9%, 70.3%]` vs native-v4 at **0.3527 s/decision** mean
(`0.0394 s` median, `0.8689 s` p95, 57.3% skips). At nearly identical latency
(**0.3747 s/decision**, 1.06× ratio), `mirror_tree` (budget 256, `beta = 1.0`)
scored **51.6%** `[45.3%, 57.8%]` vs raw (**−6.2 pp** `[−12.5, −1.6]` behind
`flat-96`) and **54.7%** `[43.8%, 65.6%]` vs native-v4 (**−3.1 pp** `[−10.9, +3.1]`
behind `flat-96`). In-match raw opponent seat means (`0.0364 s` in `flat-96`,
`0.0365 s` in `tree-256`) matched the dedicated `raw vs raw` shard (`0.0365 s`)
within **0.3%**, validating the in-match intercept so later screens can drop
dedicated `raw vs raw` shards.

- **Best-guess default:** Keep `flat_mirror` over `mirror_tree` as the standing
  search architecture, and carry forward **`beta = 0.02`** from
  [MTG-794](search_beta_and_heuristic.md) (which beat `beta = 1.0` across all
  four fresh duels and lifted `w384l8` vs native-v4 by +12.5 pp over raw) for
  all subsequent ladder curves rather than spending further confirmation budget
  on `beta = 1.0`. Both built-in harness choosers (`flat_mirror_choice` and
  `mirror_tree_choice` in `manabot/eval/search_benchmark.py`) now default to
  `beta = 0.02` (overridable via `SearchArm(params={"beta": ...})`), while
  `manabot/sim/search/flat_mirror.py` keeps `beta = 1.0` default for MTG-720
  parity.

## Deployments and method

| Deployment | Frozen raw checkpoint | Inference |
| --- | --- | --- |
| w64 | `tla_trophies_floor/tau-x2@40902`, update 1,000 | float32 CUDA |
| w384l8 | `tla_fdn_champion/w384l8@65501`, update 800 | bf16 CUDA |
| w384l8-g4 | `g4_champion_credit/champion-u4000@65501`, update 1,600 | bf16 CUDA |

These are deployment curves, not a causal width ablation: checkpoint,
training seed, update, and precision vary together.

- **Execution parity.** One evaluator worker, one native search thread, one
  OpenMP/MKL thread, and the chosen PyTorch CUDA execution mode per
  shard on `rp-l40s-s6`, packed 4–6 shards per machine. Per-decision timing
  starts before root preparation and ends at legal action selection, including
  skips, world draws, and synchronous leaf inference; independent Command replay
  runs outside the clock.
- **Panels and pairing.** Open-deck TLA trophy deals disjoint from the standing
  control (`0..191`): **screen `192..207`** (16 deals, budget calibration;
  MTG-739 used `200..203`), **confirm `208..271`** (64 deals; 48-deal subset
  labeled preliminary; `240..271` exposed by MTG-739, `208..239` unexposed),
  and **reserve `380..435`** (56 contiguous unexposed promotion deals;
  `search_eval_jobs` keeps `208..435` eligible on `confirm`). Every deal plays
  all four crossed deck/seat legs; only complete four-leg blocks enter
  estimates. Standard ladder search candidates face both raw and native-v4 on
  the same deals, while `raw` faces native-v4 without a redundant `raw vs raw`
  shard (rendered as `50.0% (identity)` vs raw in the anchor table), reported
  on their shared complete deals with 2,000-resample paired whole-deal
  bootstrap 95% CIs (seed 738).
- **Calibration and duel matching.** Integer budgets calibrate on screen
  `192..207` via the affine `t_raw`-subtracted update (step clamped `[0.25, 4.0]`),
  reading `t_raw` from the raw opponent's seat in the candidate-vs-raw match.
  An absolute rung target is met when mean latency is within `[0.90, 1.10]` of
  target. p95 is reported separately, and missed rungs remain labeled at
  observed latency. Direct duels lead with the in-match candidate/incumbent
  latency ratio (matched within `0.90–1.10`) alongside both arms' observed seconds and
  absolute rung compliance.

## Leaderboard — RunPod L40S eager CUDA

Scorer revision `ec9e3f5738` (`l40s-eager-screen-2`), six packed shards on
`rp-l40s-s6-b01375a3852c` (NVIDIA L40S, 12 vCPUs, 48 GB RAM), 16/16 complete
deals (64 replay-verified legs) per shard, zero failed deals, zero retries, zero
root or simulated offer truncations. All runs used `beta = 1.0` (historical
pre-MTG-794 default; built-in harness choosers now default to `beta = 0.02`).

### Strength against both anchors (`w384l8`, screen `192..207`, preliminary)

| Candidate | Budget | Mean / Median / p95 vs raw (s) | Target (0.50 s) | Shared deals | vs raw (95% CI) | vs native-v4 (95% CI) |
| --- | ---: | ---: | --- | ---: | --- | --- |
| `raw` | — | 0.0365 / 0.0359 / 0.0435 | — | 16/16 | 50.0% `[50.0%, 50.0%]` | 57.8% `[45.3%, 70.3%]` |
| `flat_mirror` (`flat-96`) | 96 | 0.3527 / 0.0394 / 0.8689 | missed | 16/16 | 57.8% `[51.6%, 64.1%]` | 57.8% `[46.9%, 70.3%]` |
| `mirror_tree` (`tree-256`) | 256 | 0.3747 / 0.3700 / 0.4816 | missed | 16/16 | 51.6% `[45.3%, 57.8%]` | 54.7% `[43.8%, 65.6%]` |

Paired common-opponent differences on the same 16 screen deals (preliminary):

| Comparison (same opponent) | Difference (95% CI) |
| --- | --- |
| `flat-96` − `raw` (vs raw) | **+7.8 pp** `[+1.6, +14.1]` |
| `tree-256` − `raw` (vs raw) | +1.6 pp `[−4.7, +7.8]` |
| `tree-256` − `flat-96` (vs raw) | **−6.2 pp** `[−12.5, −1.6]` |
| `flat-96` − `raw` (vs native-v4) | +0.0 pp `[−6.2, +6.2]` |
| `tree-256` − `raw` (vs native-v4) | −3.1 pp `[−12.5, +4.7]` |
| `tree-256` − `flat-96` (vs native-v4) | −3.1 pp `[−10.9, +3.1]` |

### Work diagnostics and Etude provenance

| Shard | Etude launch | Mean / p95 (s) | Depth | Leaf ply | Root branches | Commands | Skip rate | Legs / job h | Peak RSS / CUDA (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` vs raw | `search_ladder/evals-c126534013c7` | 0.0365 / 0.0435 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 530 | 2.09 / 1.42 |
| `raw` vs native-v4 | `search_ladder/evals-3321a3c5680e` | 0.0375 / 0.0437 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 719 | 1.95 / 1.42 |
| `flat-96` vs raw | `search_ladder/evals-9158db38e629` | 0.3527 / 0.8689 | 5.04 | 4.96 | 41.01 | 476.44 | 57.3% | 115 | 2.17 / 1.42 |
| `flat-96` vs native-v4 | `search_ladder/evals-86f1ecabbca9` | 0.3886 / 0.8949 | 5.57 | 5.48 | 45.21 | 526.30 | 53.0% | 94 | 2.15 / 1.42 |
| `tree-256` vs raw | `search_ladder/evals-6be22bce9279` | 0.3747 / 0.4816 | 4.85 | 4.43 | 5.75 | 253.44 | 0.0% | 107 | 2.14 / 1.71 |
| `tree-256` vs native-v4 | `search_ladder/evals-0d2609f5c751` | 0.3761 / 0.4732 | 4.77 | 4.34 | 5.99 | 254.47 | 0.0% | 99 | 2.16 / 1.42 |

All six shards verified as `torch cuda bf16 live_tokens/padded/bucketed, rp-l40s-s6 / 1 native thread(s)`.

### Calibration audit and frozen budgets

- **In-match raw intercept validation.** Running `calibrate` on each
  candidate-vs-raw shard alone (omitting `evals-c126534013c7`) measured
  `raw_seconds = 0.03639 s` in `flat-96` (−0.3% vs dedicated `raw vs raw`
  `0.0365 s`) and `0.03655 s` in `tree-256` (+0.1%). Both sit far inside the
  10% validation threshold, so future L40S screens drop the dedicated
  `raw vs raw` shard.
- **Affine budget proposals (`w384l8`, eager L40S).** From `flat-96` (`0.3527 s`)
  and `tree-256` (`0.3747 s`), `calibrate` proposes:
  - `flat_mirror`: **24** (0.10 s, 0.25× clamp), **141** (0.50 s), **384** (2.00 s, 4× clamp).
  - `mirror_tree`: **64** (0.10 s, 0.25× clamp), **351** (0.50 s), **1024** (2.00 s, 4× clamp).
- **Frozen data (`FROZEN` in `experiments/search_ladder.py`).** `FROZEN` stores
  only measured Etude runs (with `observed_seconds` and explicit `params`):
  `("w384l8", 0.5, "flat_mirror") = 96` (`search_ladder/evals-9158db38e629`,
  observed `0.3527 s`, `params={"beta": 1.0}`) and
  `("w384l8", 0.5, "mirror_tree") = 256` (`search_ladder/evals-6be22bce9279`,
  observed `0.3747 s`, `params={"beta": 1.0}`). Unmeasured `w64` starting seeds
  (`32`, `128`) live in `INITIAL` rather than `FROZEN` pending a `beta = 0.02`
  screen.

## Cost, scope, and limits

- **Cumulative spend.** Etude reports **~$3.04 of USD 20.00** total across the
  entire `search_ladder` study (including all L4/G4 probes and earlier runs, and
  ~$0.85 for the six-shard `w384l8` L40S screen above, whose lease terminated on
  completion).
- **Skipped `beta = 1.0` stages.** After [MTG-794](search_beta_and_heuristic.md)
  decisively established `beta = 0.02` over `beta = 1.0` across four fresh
  duels (57.8%–70.3%) and 40 fresh deals vs native-v4 (+12.5 pp over raw), the
  planned `w64` `beta = 1.0` L40S screen and `beta = 1.0` confirmation panel
  were skipped to avoid wasted GPU spend. Future compute-scaling curves start
  from the `beta = 0.02` incumbent.
- **Confounds and limits.**
  1. *Eager CUDA (MTG-759):* The historical L40S screen used eager Torch
     (`MANABOT_TORCH_COMPILE=0`) after earlier compiled `w384l8` runs hit
     Dynamo recompilation limits. The next probe tests compiled CUDA after
     the bucket-axis fix.
  2. *Co-tenancy:* All six shards shared one L40S machine (`rp-l40s-s6`); while
     paired arms and in-match raw intercepts track co-tenant load, absolute
     seconds shift slightly with slot occupancy.
  3. *Preliminary screen power:* 16 deals (64 legs) give ~±6–12 pp 95% CIs and
     resolve large gaps (`flat-96` vs `raw` and vs `tree-256`), not fine effects
     or direct `flat` vs `tree` duels.
  4. *Panel exposure:* [MTG-739](search_world_sampling.md) used deals
     `200..203` (inside `SCREEN`) for its 4-deal `w64` screen and `240..271`
     (32 deals, 128 games, inside `CONFIRM`) for confirmation.
     [MTG-794](search_beta_and_heuristic.md) exposed 84 deals across `280..291`
     (12-deal screen), `300..331` (32-deal confirmation), and `340..379`
     (40-deal `native-v4` benchmark) on the same `w64` and `w384l8` checkpoints
     and `native-v4`, leaving three 8-deal unexposed gaps (`272..279`,
     `292..299`, `332..339`). Contiguous unexposed slices are `208..239` (32
     deals inside `CONFIRM`) and `RESERVE = 380..435` (56 deals); any promotion
     study informed by these reports should use reserve deals `380..435`.
  5. *Deployment coupling:* `w64` and `w384l8` differ in checkpoint, seed,
     update, and precision.

## Research roadmap

| Question | Status / Finding | Task |
| --- | --- | --- |
| Which root and interior filters spend the budget on the strongest alternatives? | Completed (`alpha=0.02`, `prior_floor=0.01`, rollout mass-95 rejected) | [MTG-720](loopflow://manabot/task/MTG-720) |
| Does loosening mirror regularization `beta` beat `beta = 1.0`? | Promoted `beta = 0.02` across 4 fresh duels and 40 deals vs native-v4 ([report](search_beta_and_heuristic.md)) | [MTG-794](loopflow://manabot/task/MTG-794) |
| Do world weights, hand deduplication, or library-order randomization improve estimates? | Completed; uniform shared-order physical deals retained ([report](search_world_sampling.md)) | [MTG-739](loopflow://manabot/task/MTG-739) |
| Do rollout tails, belief-pooled hero nodes, or adaptive budgets strengthen the tree? | Completed; none justified replacing flat mirror ([report](search_tree_architecture.md)) | [MTG-740](loopflow://manabot/task/MTG-740) |
| How much search strength carries over when opponent decklists are hidden? | Next track (closed-deck belief) | [MTG-641](loopflow://manabot/task/MTG-641) |

<details>
<summary>Appendix: Earlier Colab L4 / G4 calibration runs and failed launches</summary>

Earlier placement-exploration runs and operational failures are preserved here
for provenance; none enter the RunPod L40S eager leaderboard above.

- **Colab L4 compiled Dynamo failure (`2d3a0973f2`, Dec 5):**
  `search_ladder/evals-5e5d7c7ea8e3` (w64) and `search_ladder/evals-367e8a369d4a`
  (w384l8) failed all 48 blocks each on Torch 2.15 Dynamo guarding host-only
  `bucket_needs` under inference mode. Repaired in `7777f9dcf6`; the held-run
  reader recovered all 96 original exceptions cleanly.
- **Colab L4 compiled one-deal probes (`8f40c2038e`, Dec 5):**
  `search_ladder/evals-b4c6c4cceb52` (w64) and `search_ladder/evals-cbc8abfa78cf`
  (w384l8) verified 24/24 legs on deal 192 with zero offer truncations.
- **Colab L4 compiled screens (`bd32393fa3`, Dec 5):**
  - First screens (`evals-dd2becd563ac` w64, `evals-e13eba5198d3` w384l8;
    384/384 verified legs): w64 raw `0.0168 s`, flat-32 `0.1048 s` (median
    `0.0104`, p95 `0.2268`, 56% skip), tree-128 `0.1139 s`; w384l8 raw
    `0.0222 s`, flat-32 `0.1472 s`, tree-128 `0.1444 s`.
  - Second screens (`evals-6ec07af45d4b` w64, 32/32 complete; `evals-9d3be3b31347`
    w384l8, 63/64 complete, flat-20 hit a leg deadline on seed 41104 leg 0):
    w64 flat-128 `0.2125 s`, tree-512 `0.2796 s`; w384l8 flat-122 `0.2348 s`,
    flat-128 `0.2421 s`, tree-500 `0.3488 s`.
- **Colab G4 compiled one-deal probes (`f701db935c66`, Dec 6):**
  `search_ladder/evals-fbb46d19b6af` (w64, deal 41092: raw `0.0319 s`, flat-32
  `0.1420 s`, tree-128 `0.0892 s`) and `search_ladder/evals-a407fb4a0444`
  (w384l8, deal 41104: raw `0.1826 s`, flat-20 `0.1317 s`, tree-128 `0.1123 s`;
  replayed seed 41104 cleanly while hitting Torch's recompile limit, MTG-759).
- **L40S source-preparation timeouts (`b210e6d58b6f`, `c3325859cfda`, Dec 6):**
  Queueing all 6 shards in one `etude queue` call exceeded Etude 0.5.3's 5-min
  source-preparation lease during sequential git pushes; no job started and
  nothing was billed. Splitting into three 2-shard `etude queue` calls packed
  all 6/6 slots cleanly onto one L40S lease.
- **L40S compile-label mismatch (`f9dcf52098`, Dec 6):**
  Six `w384l8` shards (`evals-11d2dba53b63`, `-f867814ed3f9`, `-926df10b1742`,
  `-3ff751e84f5f`, `-370b7ab4b139`, `-c31403e3e587`) plus one `w64` raw shard
  (`evals-59b5019d2c65`) completed 16/16 deals each, but `load_evaluator`
  recorded `compiled=True` despite `MANABOT_TORCH_COMPILE=0`, so the held-run
  guard rightly rejected them. Fixed in `f60a1395b8` and re-run cleanly in
  `l40s-eager-screen-2` above.

</details>
