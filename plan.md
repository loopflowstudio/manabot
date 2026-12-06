# MTG-738: Reusable search meta-benchmark and w64/w384 compute-scaling ladder

Brief: "Build the shared meta-search evaluation harness and incumbent ladder so every search-algorithm idea competes systematically on the same matched-wall-time ruler, and establish the initial width-64 and width-384 champion compute-scaling curves."

## Outcome

A researcher evaluating a search idea (`MTG-720`, `MTG-739`, `MTG-740`, `MTG-641`, later ones) writes a small chooser, names it in the shared internal harness `manabot/eval/search_benchmark.py`, and runs it through one open-deck TLA protocol: a 16-deal screen that calibrates its integer budget to a target decision latency, then a frozen confirmation panel scored with paired whole-deal bootstrap 95% CIs. `experiments/reports/search_program.md` is the living leaderboard and roadmap, seeded with the `raw → ~0.1 s → ~0.5 s → ~2.0 s/decision` ladder for two deployments:

- w64 `tla_trophies_floor/tau-x2@40902` u1000, fp32, on shared Colab CUDA (L4 series measured; G4 series next).
  `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (sha256 `e99899b9…0bd`, 5,671,666 B).
- w384l8 `tla_fdn_champion/w384l8@65501` u800, bf16, on shared Colab (L4 series measured; G4 series next) with MTG-693's compact CUDA default.
  `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (sha256 `07581df3…29b`, 106,746,778 B).

These are **two deployment curves**, not a width effect: checkpoint, seed, update and precision differ. A width ablation is a separate study.

**Done when:**
- A non-built-in chooser, registered in a few dozen lines, runs through Etude discovery in a fresh worker, plays four replay-verified crossed legs, calibrates against a target latency and appears in the standard leaderboard tables with paired whole-deal 95% CIs, without a custom Etude runner.
- `experiments/search_ladder.py` discovers through `etude.controller.declarations.read_experiment`, runs offline `smoke` / `summarize`, and stays off the published API (`uv run python scripts/public_api.py check` zero diff).
- The default ladder seats each candidate against raw and native-v4 and reports both 95% intervals on the same complete deals.
- `experiments/reports/search_program.md` holds (a) questions, method, confounds and the **USD 20** cap committed before any scored run (no pre-registered verdicts or thresholds; decide after the data against the incumbent); (b) leaderboard and roadmap linking MTG-720/739/740/641; (c) both deployment curves and a matched-time `flat_mirror` vs `mirror_tree` duel with Etude run IDs, hardware/layout, calibration audits and launcher spend under USD 20; (d) conclusions, including inconclusive ones.
- `experiments/ledger.tsv` records the finding; data under `experiments/data/search_ladder/` is published via `manabot.data publish` (`tests/infra/test_experiment_data_untracked.py` passes).

## Demo

```bash
uv run --extra dev --extra artifacts --extra evaluation python -m pytest tests/eval/test_search_benchmark.py \
  tests/eval/test_experiment_files.py tests/test_package_boundaries.py \
  tests/infra/test_experiment_data_untracked.py -q
uv run python scripts/public_api.py check                   # zero diff
uv run --extra artifacts python -m experiments.search_ladder smoke --deals 1
uv run --extra evaluation python -m experiments.search_ladder summarize --input <stats-dir> --run <held-run>
```

`smoke` plays `raw`, `flat_mirror`, `mirror_tree` and the test chooser on one open-deck deal, four verified legs, printing latency/skip/depth/calibration diagnostics. `summarize` renders leaderboard tables with whole-deal CIs, absolute-target compliance (`[0.90, 1.10]` mean, `≤ 1.25` p95) and the in-duel candidate/incumbent time ratio.

## Starting point

Pass 1 started at `cfc32e3eef`. PRs #723 and #736 are merged, and the
checkout has the shared evaluator, batched physical worlds and rollouts,
and mirror tree. Earlier attempts ended during the dependency sync and
left no harness receipts or deployment scores. The old sync hazard is
recorded in `e76cfa1d25`.

## Design (settled by concept review, 2026-12-04)

- **Chooser contract.** The chooser never sees the live `Env`. The harness gives it a `DecisionContext`: evaluator (`Evaluator.prepare/forward` from MTG-693), viewer prior, legal offers in order, seed, deadline, and a lazy `draw_worlds(n)` backed by MTG-693's seeded clone-and-determinize path (`physical_search_worlds`). A skipped root draws no worlds. It returns an offer plus diagnostics (depth, root branches, simulated Commands). The harness owns the clock, the seeded action convention, the live step and replay. The viewer-hash check is dropped: it cannot detect reading hidden information.
- **Identity.** Experiments seat only serializable config (`algorithm` name + params). The canonical experiment callback binds a small name→chooser table inside the worker; no dynamic plugin installation. Harness and chooser source files are in the Etude environment fingerprint so editing a chooser changes identity.
- **Incumbent parity.** `flat_mirror` is extracted from MTG-720's `flat_choice` (keep its 1% root gate, skip choice, shared world prefix, signed values, mirror update), not reimplemented. Before reading any score, compare actions and Command counts against the existing incumbent on the same decisions and seeds. `mirror_tree` wraps `manabot/sim/search/mirror_tree.py`. Within a checkpoint, inputs, preparation, value semantics, sampling, precision and backend are identical across arms; a test checks identical raw priors and signed values on saved rows.
- **Clock.** Per decision: starts before root preparation, ends at the chosen legal action, includes skips, world generation and synchronous leaf inference; replay is outside it. Calibration and scoring use **the same execution configuration** (workers, placement) per checkpoint. Reports show each arm's absolute mean vs target and, in duels, the candidate/incumbent ratio, even when a target is missed. *Passed over:* calibrate at `workers=1`, score at `workers=4` — contention shifts both arms so the duel ratio hides a missed target.
- **Calibration.** Affine `t_raw`-subtracted rule proposes the next integer on the screen only (step clamped `[0.25, 4.0]`). Stop when within `[0.90, 1.10]`, when the minimum budget is already too slow, or when two successive proposals give the same integer; record the closest measured result. A missed rung stays on the curve at its observed latency, labeled. Budgets freeze before confirmation; never recalibrate on confirmation outcomes. Integer budgets have steps and floors, and `mirror_tree` covers every root sibling per world even past its nominal budget.
- **Deal panels.** The standing TLA control schedules `held_out_deal` indices `0..159` (endpoints, `manabot/eval/tla_control.py:61`) and `160..191` (anchors); `tla_trophies_colab`, `tla_learning_utilization`, `fdn_vs_fdn_tla` also use `32..159`. New panels: **screen `192..207`** (16 deals), **confirm `208..271`** (64 deals), reserve `272..435`. Every deal uses open decklists explicitly (`held_out_pairing` builds `decklists="closed"`, `manabot/eval/tla_trophy_deals.py:104`) and all four crossed legs. The report records prior exposure: confirm is fresh for this study; a later challenger designed with leaderboard outcomes gets a fresh panel from the reserve for promotion, and may reuse the published panel only for comparison with past results.
- **Records.** Decision rows, four terminal play receipts and Command records live under one match. The report starts from the held schedule and attaches its own deliveries in the recorded environment, shows missing reasons, and retries the same deal under the same keys; deliberate remeasurements get distinct keys (`pass_id` in the tournament/seating key, never in deal seeds). Only complete four-leg blocks enter estimates; arms pair by common deal key.
- **Statistics.** Bootstrap (2,000 resamples, seed 738, shared indices across arms) the per-deal candidate score in a direct duel, or the per-deal difference vs a common opponent. 256 games ≈ ±6.1 pp half-width in the independent balanced case; within-deal covariance moves it either way. Inconclusive is a valid verdict; a 48-deal panel is labeled preliminary.
- **Strength anchors.** Raw and native-v4 are the default opponents for each candidate, including raw itself, on the same screen and confirmation panels. The two scores share the intersection of replay-complete deals. Only raw-opponent results set the budget.
- **Placement and cost.** One placement class and one native search thread count per series, fixed from raw baseline through confirmation and recorded in the scheduled environment (review 3). New runs: shared Colab G4 (`colab-g4-s8`) or shared RunPod CUDA (`rp-pro6000-s8`), workers=1, threads=1, max_hours ≤ 16. `mini-heart` is the Etude controller only. Never bespoke templates or local benchmarks. One resident evaluator per worker, shared by both seats. Price from a replay-verified G4 probe (verified legs per elapsed job hour, peak memory, absolute latency), then size each reservation from remaining spend under the cumulative USD 20. Reference: at 372 hero decisions/deal, one 16-deal pass at 2.0 s is 3.31 worker-hours before opponent play and replay. If a 2.0 s rung does not fit, run 48 deals (preliminary) or drop it and say so.

Module split (reversible): reusable contracts, runner, calibration, statistics and schedule builders in `manabot/eval/search_benchmark.py` (no `__all__`, no `manabot.backends.*`/torch/mlx imports); `experiments/search_ladder.py` holds checkpoint pins, panels, the name table and Markdown. Per-match `play(match)` with in-decision batching, not `manabot/eval/vector.py` cross-game pooling.

## Review targets

Concept review 3 (`404dc90f78`, against `52c626c068`) found targets 1–6 of
review 2 met: held-record readback, paired rendering, work diagnostics,
first-64 offer contract, probe-sized stages with exact screen membership,
and API/boundary checks. Keep them passing. The next review passes when:

1. **Timing is bound to its placement.** The scheduled search environment
   carries the placement class (e.g. Colab G4) and the native search thread
   count, so a move changes Etude identity. `calibrate`, named retries and
   the paired reporting loop (`experiments/search_ladder.py:443`, `:526`;
   `manabot/eval/search_benchmark.py:555`) compare these against the supplying
   execution and the held Etude allocation before admitting times. Missing
   inference metadata no longer collapses into one shared value. Check: an
   in-process fixture rejects an L4 raw + G4 candidate mix and a thread-count
   mismatch, accepts two leases of one class, and still reads historical
   four-leg evidence whose placement is unverified, labeled as such.
2. **One worker thread setting reaches every native search.** The worker's
   thread count reaches flat rollouts (`managym/search.py:378`, default 8),
   the mirror tree's vector construction (`manabot/sim/search/mirror_tree.py:240`,
   `min(8, n)`) and a registered chooser that calls rollouts through the
   `DecisionContext`. Batch width and evaluator residency stay independent.
   Check: an in-process multi-branch fixture with threads=1 shows both vector
   constructors receive it. `vector_env.rs:253` spawns scoped OS threads, so
   BLAS/Rayon variables are not enough.
3. **The external chooser example calibrates as written.**
   `docs/evaluation.md:807` declares raw-vs-raw beside the candidate.
   Stage labels key held members by tournament name, not pass ID
   (`experiments/search_ladder.py:239` drops one of two arms sharing a pass).
   Check: the CLI `calibrate` entry point on a stored 16-key fixture succeeds
   with both arms and names the missing raw screen with the candidate alone.
   The raw intercept still comes from raw-vs-raw on the same positions.
4. **Skips are an explicit field.** `SearchChoice` records a skip flag; the
   SQL rate (`search_benchmark.py:765`) and smoke (`search_ladder.py:673`)
   read it. Built-in rows recorded without it keep their original suffix
   convention. Check: renaming a delegated chooser's reason leaves the skip
   rate unchanged.
5. **A deadline failure names its clock.** On failure, record decision
   revision, seated arm, elapsed choice and leg time and which limit bound
   (120 s choice vs 3,600 s game, `search_benchmark.py:432`, `:215`). Check:
   an injected clock exercises both limits. Named retries retain the original
   error and Command verification.
6. **One flat incumbent implementation.** `experiments/search_filtering.py:151`
   and `search_benchmark.py:136` share the flat decision computation (gate,
   world allocation, mirror update, sampling); each caller supplies its own
   root/interior rule, layout, limits and evaluator. The full-offer historical
   adapter and the first-64 ladder adapter, their evidence and revisions stay
   distinct; the historical runner is not migrated. Check: seeded action and
   Command parity, including a floor skip, still matches.
7. **The report reads the measurements it has, with no verdict thresholds.**
   `experiments/reports/search_program.md` drops the pre-stated "≥5 pp" and
   "≥55%" predictions: it commits question, method, confounds and the USD 20
   cap, and decides after the data against the incumbent. The leaderboard row
   for w64 flat-32 matches the freeze note (L4, frozen by mean, mean 0.1048 s /
   p95 0.2268 s tail miss, `evals-dd2becd563ac`, confirmation pending).
   Proposals, quotes and observations are visibly distinct. L4 results become
   their own labeled series; G4 is a new ladder series.
8. `public_api.py check` zero diff; `tests/test_package_boundaries.py` and the
   focused search tests pass.

## Concept review 3 (404dc90f78), by substance

- **Placement is part of the ruler (Fix here, T1–T2).** New runs go to rented
  CUDA GPUs, one worker, one native thread. The L4 screens cannot calibrate G4. Start a
  fresh G4 series per width: raw baseline, small replay probe, then an exact
  16-deal screen under one frozen scorer. L4 budgets are starting guesses only.
  *Passed over:* joining L4 raw with G4 candidates; it saves one raw screen but
  changes the ruler. Recorded for `ship-review`.
- **External example (Fix here, T3), skip flag (T4), deadline clock (T5),
  shared flat (T6), report row and verdict wording (T7).**
- **Sync before freezing the G4 scorer.** origin/main (`7ecaa35f17` at review)
  added combat-damage source and turn-state data to preparation and native
  observation layout; search functions are unchanged. Sync, then probe both
  pinned checkpoints on the synced scorer. L4 evidence stays bound to
  `bd32393fa3`.
- **Challenger and priority.** MTG-720 (merged) found full tree beat flat
  directly 28/48 (58.3%) on a preliminary 12-deal w64 panel while common-raw
  favored flat by 4.2 pp (tree−flat 95% CI −12.5 to +4.2 pp). Full mirror tree
  is the challenger; flat stays the reference in every comparison. If USD 20
  cannot cover every rung, prioritize the 0.50 s tree-vs-flat duel and both
  standard anchors on the same fresh deals at each width, then the other
  rungs repriced from the G4 screen. Label a missing rung with its quote.
- **Deal 41104 (w384l8 flat-20, L4).** The failure alone does not support
  raising the timeout or blaming compilation. Probe position 204 at w384 flat-20
  on G4 before quoting a full panel; success validates G4 only.
- **Cite runs as** named held tournament + paired complete-deal count +
  observed time + interval; failed runs and missed targets stay in the report.
- **Offer contract — chosen for review (from review 2).** Each pin's saved
  first-64 prefix on live and simulated decisions. *Passed over:* widening all
  paths to every offer (a different deployment). `ship-review` surfaces this.

## Passes

1–8. Sync and offline harness (`c2c37963d7`); hosted reader (`8a3a624ea2`,
   `695fbf56b1`); initial Colab screens failed under Dynamo, repaired
   (`2d3a0973f2`, `7777f9dcf6`); held readback, offer parity, CUDA probes
   (`8f40c2038e`, `c26589bc77`, `bd32393fa3`); first full L4 screens
   (`7fc73ec36a`: `evals-dd2becd563ac`, `evals-e13eba5198d3`, 384/384 legs);
   second L4 screens admitted on the frozen scorer (`b931cfd73b`:
   `evals-6ec07af45d4b`, `evals-9d3be3b31347`); w64 flat-128 0.2125 s and
   tree-512 0.2796 s read (`4b3f2c3a62`, `5a335aafc7`). Concept review 3
   `404dc90f78`.
9. Placement-bound timing, external raw screen, explicit skips, deadline
   evidence and shared flat computation (`e15714ab5d`); physically scoped
   Etude retries that preserve an original failure even when the member name
   repeats (`1307fd441a`).
10. G4 probe declarations (`b621492f4c`) and default raw/native-v4 anchors with shared-deal CLI reports (`51878d6ec7`).
11. G4 probes queued on frozen scorer `f701db935c66` (receipt `0fb6691810`):
    w64 `evals-fbb46d19b6af`, w384l8 `evals-a407fb4a0444`, USD 7.37 of USD 20
    committed. No allocations or G4 replays yet. `mini-heart` accepts SSH
    requests but its scheduler daemon exits with pending `run_identity` and
    `experiment_declarations` database migrations. Last loop December 5 21:25 UTC.
12. **Read G4 probes and price screens.** Resume once the controller loop
    advances. Use the grouped IDs and stages in `questions.md`, not a
    resubmission. Require four legs per matchup, including w384l8 flat-20
    on seed 41104, then quote exact 16-deal G4 screens on the held scorer
    using verified legs per job hour and peak memory.
13. **Calibrate and confirm.** Iterate screen proposals; freeze budgets. Recheck
    MTG-739 exposure on 240–271 and choose the confirm panel (or reserve indices)
    before reading any confirmation score. Run the priority list above within
    the remaining USD 20.
14. **Report, publish, ledger.** `summarize` into
    `experiments/reports/search_program.md` with conclusions (inconclusive is
    valid), publish `experiments/data/search_ladder/`, append
    `experiments/ledger.tsv`, run the demo checks.

## Verification receipts

- Pass 1 (`cfc32e3eef` base): verify_plan passed (385.9 s); offline CLI replayed
  16/16 legs over raw, flat, tree and the fixture chooser. Seeded parity with the
  pinned `2e0f7d828a` `flat_choice` on w64 CPU fp32, deals 192–193: all 16 actions,
  depths, branches and Commands matched (13 searches, 3 floor skips); priors and
  signed values within rtol 2e-6 / atol 2e-7.
- Pass 4: reader recovered the original `bucket_needs` Dynamo failure in all 96
  blocks of `evals-5e5d7c7ea8e3` / `evals-367e8a369d4a` without archive
  substitution; custom worker run kept four verified legs after a chooser source
  edit; over-cap fixture retained the same two of six offers at root and
  simulated plies for both algorithms; both pin digests and first-64 settings
  verified.
- L4 screens: w64 flat-32 mean 0.1048 s, median 0.0104 s, p95 0.2268 s (~56%
  skips), frozen by mean with tail miss; flat-128 0.2125 s; tree-512 0.2796 s.
  w384l8 raw 0.0222 s, flat-32 0.1472 s, tree-128 0.1444 s; flat-20 member failed
  "search decision exceeded its deadline" at seed 41104, leg 0. Third L4 stage
  (flat-316/512, tree-941) quoted at 4.5 h / USD 2.25, not submitted and not
  applicable to G4. Etude last reported ~USD 2.57 committed of USD 20 with the
  w384l8 reservation active (commitment, not settled spend).
- Pass 9 (base `42703e2c1a`): Ruff and public API (10.2 s) passed. Focused
  search and mirror tests passed 27 / 1 deselected (32.7 s), the two deadline
  tests and package-boundary file passed 53 (112.2 s), and the final scoped
  reader/calibration regression selection passed 10 (7.7 s). On the held
  w384l8 flat-122 member, the SQL plan kept environment, run and match filters
  and read 16 complete deals. No local Etude worker, benchmark or rebuild.
  Native rebuild, worker-spawning discovery and `verify_plan.py run --base
  42703e2c1a` go to CI. G4 still needs replay-verified admission of both pins.
- L4 w384l8 second group `evals-9d3be3b31347` ended failed at 21:35 UTC with
  63/64 complete deals, 252 verified legs. Flat-20 had 15/16 (seed 41104,
  leg 0 deadline); flat-122, flat-128 and tree-500 had 16/16 each and mean
  times 0.2348, 0.2421 and 0.3488 s. Read the terminal worker receipt and held
  blocks from the bucket after the launcher SSH timeout. This is L4 evidence,
  not G4 calibration. Refresh the launcher commitment before any new rental.
- Dual anchors (base `9c03486c9d`): 8 focused tests (15.8 s), then 3 final CLI
  and package-boundary tests (13.2 s), Ruff and public API (6.2 s) passed. The
  replay fixture completed both anchor seatings. The stored CLI fixture used
  15/16 shared deals and ignored missing heuristic evidence during calibration.
  Both G4 stage files passed offline discovery (2.3 s, no matches played).
  The full pass verifier selects a native rebuild and worker discovery, deferred
  to CI under the low-load constraint.
- G4 handoff (base `f701db935c66`): both Etude quotes resolved six matches,
  both submissions returned queued, and named status confirmed the same
  scorer and no allocation. `git diff --check` passed. `verify_plan.py plan`
  selected a native rebuild and representative integration tests for the
  report-only diff. Execution deferred to CI under the low-load constraint.

## Exclusions

No published API changes; no new search algorithms (MTG-739/740/641 own theirs); no training; no bespoke Etude templates. `experiments/search_filtering.py` keeps its runner and full-offer adapter; only the flat decision computation is shared (T6).

## Docs

Written in place ahead of implementation:
- `docs/evaluation.md` (`#search-evaluation` and `## Ownership`): chooser call site (`DecisionContext` -> `SearchChoice`, `SearchArm`, `BUILT_IN_CHOOSERS`, `search_environment(extra_sources=...)`, `play_search_match`, `search_eval_jobs`), ladder CLI (`smoke` and `summarize`) with illustrative output, calibration/panel/pairing rules.
- `experiments/README.md` (`search_ladder` table row and `### Search compute-scaling ladder`): commands and deployment/panel overview linking to `docs/evaluation.md#search-evaluation` and `experiments/reports/search_program.md`.

Details settled while writing the docs:
- `DecisionContext` exposes `layout` (`managym.ObservationLayout`), `actor` (`int`), and `check_deadline()` alongside `evaluator`, `prior`, `offers`, `seed`, `deadline`, and lazy `draw_worlds(n)`, because `Evaluator` does not expose `.layout` and both `rollout_values` and `mirror_tree` require `layout`, `actor`, and `check`.
- `SearchArm` carries an explicit optional integer `budget` alongside `algorithm` and `params` so calibration can adjust budgets generically across algorithms.
- Thin search experiment files re-import their own `play` inside `eval_jobs` (matching `experiments/tla_trophies.py`) so Etude's `runpy` discovery receives an importable canonical callback rather than `<run_path>`.

## Deferred findings

- **Migrate MTG-720's whole historical runner onto the harness** (Drop): MTG-720 has merged; T6 shares the flat decision computation instead, and the full-offer historical study keeps its own adapter, evidence and revision. Full migration adds scope without changing any Done-when result.
- **Causal width study** (File Task when wanted): matched recipes, updates and precision across widths, multiple seeds. The two curves here are deployments.
- **Closed-deck belief inputs** (Drop here; MTG-641 owns): the first slice proves the worker contract with the open-deck physical sampler both families use.
