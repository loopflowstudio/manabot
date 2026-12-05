# MTG-738: Reusable search meta-benchmark and w64/w384 compute-scaling ladder

Brief: "Build the shared meta-search evaluation harness and incumbent ladder so every search-algorithm idea competes systematically on the same matched-wall-time ruler, and establish the initial width-64 and width-384 champion compute-scaling curves."

## Outcome

A researcher evaluating a search idea (`MTG-720`, `MTG-739`, `MTG-740`, `MTG-641`, later ones) writes a small chooser, names it in the shared internal harness `manabot/eval/search_benchmark.py`, and runs it through one open-deck TLA protocol: a 16-deal screen that calibrates its integer budget to a target decision latency, then a frozen confirmation panel scored with paired whole-deal bootstrap 95% CIs. `experiments/reports/search_program.md` is the living leaderboard and roadmap, seeded with the `raw → ~0.1 s → ~0.5 s → ~2.0 s/decision` ladder for two deployments:

- w64 `tla_trophies_floor/tau-x2@40902` u1000, fp32, on shared Colab L4 CUDA.
  `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (sha256 `e99899b9…0bd`, 5,671,666 B).
- w384l8 `tla_fdn_champion/w384l8@65501` u800, bf16, on shared Colab L4 with MTG-693's compact CUDA default.
  `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (sha256 `07581df3…29b`, 106,746,778 B).

These are **two deployment curves**, not a width effect: checkpoint, seed, update and precision differ. A width ablation is a separate study.

**Done when:**
- A non-built-in chooser, registered in a few dozen lines, runs through Etude discovery in a fresh worker, plays four replay-verified crossed legs, calibrates against a target latency and appears in the standard leaderboard tables with paired whole-deal 95% CIs, without a custom Etude runner.
- `experiments/search_ladder.py` discovers through `etude.controller.declarations.read_experiment`, runs offline `smoke` / `summarize`, and stays off the published API (`uv run python scripts/public_api.py check` zero diff).
- `experiments/reports/search_program.md` holds (a) questions, method, confounds and the **USD 20** cap committed before any scored run (no pre-registered verdicts; decide after the data against the incumbent); (b) leaderboard and roadmap linking MTG-720/739/740/641; (c) both deployment curves and a matched-time `flat_mirror` vs `mirror_tree` duel with Etude run IDs, hardware/layout, calibration audits and launcher spend under USD 20; (d) conclusions, including inconclusive ones.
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
- **Strength anchor.** `raw` vs the versioned `trophy_heuristic` on the same confirm deals for both checkpoints (cheap: no search). Without it, claims are limited to relative search strength.
- **Placement and cost.** Etude 0.5.1 runs workers as processes inside one job; `mirror_tree` can use eight native threads per batch. One resident evaluator per worker, shared by both seats. Price from measurement, not the training packing bench: a short probe on the chosen shared template (`rp-l40s-s6` or `rp-pro6000-s8`; never bespoke templates) measures verified games per elapsed job hour across workers, peak worker memory and absolute latency, then sizes each reservation from remaining launcher spend under the cumulative USD 20. Reference: at 372 hero decisions/deal, one 16-deal pass at 2.0 s is 3.31 worker-hours before opponent play and replay. If the 2.0 s w384 rung does not fit, run 48 deals (preliminary) or drop it and say so.

Module split (reversible): reusable contracts, runner, calibration, statistics and schedule builders in `manabot/eval/search_benchmark.py` (no `__all__`, no `manabot.backends.*`/torch/mlx imports); `experiments/search_ladder.py` holds checkpoint pins, panels, the name table and Markdown. Per-match `play(match)` with in-decision batching, not `manabot/eval/vector.py` cross-game pooling.

## Review targets

Targets 1–4 and 6 of the first review are met (concept review at `36c73904b9`); keep them passing. The next review passes when:

1. **Held-record readback.** `summarize` and `calibrate` address an experiment and a held Etude tournament run (not `jobs_for(stage)` regenerated from the current checkout), assemble its recorded matches and environment, and join scores, timings and failures; the stage file supplies only labels, targets and not-yet-manifested work. Check: read the two failed Colab launches `evals-5e5d7c7ea8e3` / `evals-367e8a369d4a` from the current checkout and recover the original Dynamo exception for each of the 96 blocks (not "no delivery"); read the custom-chooser fixture's completed run after changing local scorer identity and recover its four verified legs. `read-screens.py`'s archive/digest substitution then retires. The experiment name is a parameter, so the documented `top2_flat` example reads its own run.
2. **Paired comparisons in the rendered report.** Comparisons between arms (budget rungs, flat vs tree, raw vs heuristic) call the existing two-arm estimator on shared complete deal keys and print signed difference, whole-deal 95% CI and paired-count / scheduled-count; a small observed panel is labeled preliminary even when 64 were scheduled. Check: the three-deal fixture (low completes 1,2 scoring 0,½; high completes 2,3 scoring ½,1) reports a paired difference of 0 over 1/3 deals, never 25% vs 75%.
3. **Work diagnostics beside latency.** Summary rows carry depth, leaf ply, root branches, Commands and skip rate next to mean/median/p95 latency on the same complete blocks, plus verified legs per elapsed job hour and the supplying match's actual precision/layout/device.
4. **One offer contract on every path.** Root encoding, `flat_mirror` rollouts and `mirror_tree`'s fixed layout all use the checkpoint's retained native prefix (`max_actions=64`, `first-legal`), matching `manabot/eval/search_seat.py:106`; Commands keep native offer IDs; the chooser's offers and prior align to retained support and truncations are counted. Check: a reduced native fixture with more offers than the cap gives the same retained support at root and an interior ply for both algorithms, with no `ObservationCapacity`.
5. **Probe-sized stages.** A stage may submit a prefix of screen deals under its own `pass_id`; `calibrate` requires exact 16-deal screen membership (not merely "no `None` score"). Panel indices come from the stage/experiment (reserve `272..435` usable) and flow into the scorer and reader. Search legs take seats, setup, mana settings and score orientation from `manabot/eval/pairing.py:188` instead of re-deriving them.
6. `public_api.py check` zero diff; `tests/test_package_boundaries.py` and the focused search tests pass.

## Concept review 2 (36c73904b9), by substance

- Fix here, next pass: held-record reader (T1); renderer pairing (T2); diagnostics (T3); offer contract (T4); one-deal probe stage, exact screen membership, explicit panel indices, `pairing_legs` reuse (T5).
- **Offer contract — chosen for review.** Measure each pin's saved first-64 prefix on live and simulated decisions (the deployed policy contract). *Passed over:* widening all three paths to every offer — a different deployment needing its own baseline and label. `ship-review` should surface this; the earlier full-support parity receipt covers only ordinary offer counts.
- **Cite runs as** named held tournament + paired complete-deal count + observed time + interval; failed runs and missed targets stay in the report.
- **Spend gate.** No full screen until one replay-verified compact-CUDA L4 deal per width exercises raw, flat and tree and yields throughput to size the rest. The Dynamo repair (`7777f9dcf6`) is only CPU-verified. Last read: ~USD 0.05 committed after cleanup; not enough to price confirmation.
- main (`8bfe753c6d` at review) has newer rules/catalog sources; search and evaluator APIs match the base. Syncing changes engine identity; the held-record reader (T1) is what makes that safe.

## Passes

1. **Sync and harness, offline.** `c2c37963d7`.
2. **Hosted delivery reader and placement check.** `8a3a624ea2`, `695fbf56b1` (mini-r2 unavailable).
3. **Initial Colab screens.** `2d3a0973f2` submitted w64 `evals-5e5d7c7ea8e3`, w384l8 `evals-367e8a369d4a`; all 96 blocks failed at leg 0 under Torch Dynamo (no observations). Repair `7777f9dcf6` (CPU Dynamo test). Readback workaround `61892c1735` + `read-screens.py`.
4. **Held readback, offer parity and CUDA replay.** `8f40c2038e`, `c26589bc77`, `bd32393fa3`: all 96 old failures recovered, 24/24 probe legs verified, and the first full screens sized and quoted.
5. **First full calibration screens.** `7fc73ec36a`: `evals-dd2becd563ac` and `evals-e13eba5198d3` delivered 384/384 verified legs, w64 flat-32 froze by mean at 0.10 s with a p95 miss, and [screen evidence](../../experiments/reports/search_program.md#first-full-calibration-screens) repriced both high rungs and informed the next proposals.
6. **Admit the second screens on the original scorer.** `b931cfd73b`: Etude accepted w64 `evals-6ec07af45d4b` (32 blocks) and w384l8 `evals-9d3be3b31347` (64 blocks) from frozen source `bd32393fa3`, after both declared environments matched the first screens exactly.
7. **Read w64 flat and prepare its next screen.** `4b3f2c3a62`: flat-128 replayed 16/16 at 0.2125 s mean, the [w64 third stage](search-ladder/w64-calibration-3.json) quotes flat-316 and flat-512 without submitting, and w384l8 got its L4 placement.
8. **Read the w64 tree and diagnose the calibration stop.** The existing w64 launch completed all 32 blocks. Tree-512 averaged 0.2796 s and proposed 941. The widened third stage has a USD 2.25 L4 quote only. The running w384l8 launch recorded a flat-20 deadline failure on seed 41104, leg 0, so waiting for the other deliveries cannot make that member calibration-ready.
9. **Realign placement before calibrating and confirming.** New runs are restricted to shared G4 or mini-r2. The design fixes hardware from screen to confirm, so neither can extend L4 timings. Let the existing w384l8 launch deliver, retain those measurements, and review a fresh G4 screen with one worker and one thread. Probe the failure path on the chosen placement before a full panel. Recompute reservation sizes from that placement rather than reusing the L4 projections (13.20 h and 11.91 h for the two high rungs). Recheck MTG-739's active confirmation on 240–271 before quoting the frozen comparisons, the 0.50 s duel, and the two raw-vs-heuristic anchors under USD 20.
10. **Report, publish, ledger.** `summarize` into `experiments/reports/search_program.md` with conclusions, publish `experiments/data/search_ladder/`, append `ledger.tsv`, run the demo checks.

## Pass 1 verification

- `uv run --no-sync python scripts/verify_plan.py run --base cfc32e3eefa88a46d0d2959c40760f2461425664` passed in 385.924 s, including the dev extension build and 298 Python checks in 136.11 s.
- The focused harness, declaration discovery, package boundary and untracked-data checks passed (58 in 146.46 s). `scripts/public_api.py check` matches the snapshot.
- The offline CLI replayed 16/16 legs across `raw`, `flat_mirror`, `mirror_tree` and the registered fixture chooser. An empty stats store reported all 48 initial matches as missing. The worker test retained four Command blobs and excluded a deal with a failed leg from its bootstrap. DuckDB plans filtered scheduled match keys before replay and timing aggregation.
- On the verified w64 checkpoint, CPU fp32 compared the pinned `2e0f7d828a` `flat_choice` with the extracted chooser on the first eight raw-policy decisions of each of deals 192 and 193. At budget 4 and depth 2, all 16 seeded raw actions, incumbent actions, depths, branch counts and simulated Commands matched (13 searches and 3 floor skips). Raw priors and signed values agreed to relative tolerance `2e-6`, absolute tolerance `2e-7`. The fixture uses the declared deck setup and the seed `deal.seed + decision_index`. The MLX model config admitted, and all 80 scheduled deals resolved from the verified pool corpus.
- MTG-739 declared calibration on screen deals 200–203 and a conditional confirmation subset of 240–271. Its report showed zero completed confirmation blocks when checked.

## Pass 2 verification and placement

- `8a3a624ea2` lets `summarize` and `calibrate` read Etude bucket URIs. On the live R2 prefix, `summarize` reported all 48 w64 screen blocks missing and `calibrate` identified the missing raw baseline. Etude 0.5.3 accepted the USD 20 study cap with USD 0.00 committed, and declined the owned `mini-r2` placement. No MTG-738 run was submitted. MTG-739 had only its queued calibration and an empty R2 delivery prefix.
- Starting revision `bc1b43474d`. `uv run --no-sync python scripts/verify_plan.py run --base bc1b43474d4047f4e50089ee9a511e6682e040bf` passed in 514.752 s, including the 0.3.2 dev extension build and 240 Python checks in 119.90 s. The public API snapshot and both targeted Ruff checks passed.

## Colab screen verification

- Starting revision `695fbf56b1`. `uv run --no-sync python scripts/verify_plan.py run --base 695fbf56b1498811a83f8e47ec5235ec946500bd` passed in 143.362 s, including 242 tests in 133.50 s. Package boundaries and untracked experiment data passed (53 tests in 119.34 s). The public API snapshot and targeted Ruff checks passed.
- Before submission, both pinned checkpoint digests verified locally. On the first real screen deal, each checkpoint loaded in CPU fp32, admitted the open-deck game, and returned a valid signed value and legal flat and tree actions. This checks checkpoint and engine admission, not CUDA timing or bf16 parity.
- The w64 and w384l8 stages each declare 48 deal blocks over the same 16 screen deals. The grouped launcher limits are 6 h / USD 3.00 and 9 h / USD 4.50. These are reservations, not charges. All budgets, checkpoint bytes and match keys are pinned by `2d3a0973f2` and the two stage files.
- The initial reader required the scoring revision. The held-run reader now
  uses Etude's recorded schedule and environment without that constraint.

## Frozen screen readback

- Both runs acquired shared L4 `colab-l4-4x-s2-f4c5c0f5621c` at 16:44 UTC and
  entered CUDA evaluation after setup. Etude's USD 7.50 commitment stays below
  the USD 20 cap. A commitment is not a settled cost.
- The launcher's stored tournament identity matches the 2d3a0973f2 source
  bundle and the catalog digest recorded at launch. Using the local extension's
  current digest instead makes all 96 deals look missing even after delivery.
  See [questions](questions.md) for the archived read command.
- `uv run --no-sync python scripts/verify_plan.py run --base 6afa9680c4fae7a79f4154b63bb58808a317433f`
  passed in 33.826 s, including 241 tests in 24.08 s. The public API snapshot and
  targeted Ruff checks passed. The readback command reproduced both stored
  environments and all six tournament schedules.
- **Counterexample to pass 4.** All 96 initial Colab deal blocks failed on the
  first leg. Torch 2.15 Dynamo wrapped the host NumPy `bucket_needs` telemetry
  to guard its presence, then rejected the dispatch keys in inference mode.
  The resulting deliveries have no latency or strength observations, so no
  budget can be calibrated or frozen. Etude removed the shared lease and
  reports approximately USD 0.05 committed against USD 20 after cleanup.
  Replan around a bounded, replay-verified CUDA probe of both widths on the
  repaired source before spending on full screens. Retain the failed run IDs
  and their original scoring revision. Do not add the failed screens to estimates.
- `7777f9dcf6` makes the bucketed layout a scalar on prepared v11 rows, keeping
  the NumPy counts for host collection telemetry. The new CPU Dynamo test
  reproduced the Colab assertion before the change and matched eager logits
  and values afterward. `scripts/verify_plan.py run --base 61892c1735` passed
  in 247.426 s, with 267 tests in 220.27 s. The seven focused transfer,
  concatenation and evaluator compile checks passed in 32.88 s. Package
  boundaries passed (51 in 153.84 s), and the public API snapshot is unchanged.
  `uv run --no-sync python -m experiments.search_ladder smoke --deals 1`
  replay-verified all 16 fixture legs. It supplies no CUDA calibration data.

## Exclusions

No published API changes; no new search algorithms (MTG-739/740/641 own theirs); no training; no bespoke Etude templates. `experiments/search_filtering.py` stays MTG-720's; migrating its runner onto the shared harness after incumbent parity is MTG-720's call (see questions).

## Docs

Written in place ahead of implementation:
- `docs/evaluation.md` (`#search-evaluation` and `## Ownership`): chooser call site (`DecisionContext` -> `SearchChoice`, `SearchArm`, `BUILT_IN_CHOOSERS`, `search_environment(extra_sources=...)`, `play_search_match`, `search_eval_jobs`), ladder CLI (`smoke` and `summarize`) with illustrative output, calibration/panel/pairing rules.
- `experiments/README.md` (`search_ladder` table row and `### Search compute-scaling ladder`): commands and deployment/panel overview linking to `docs/evaluation.md#search-evaluation` and `experiments/reports/search_program.md`.

Details settled while writing the docs:
- `DecisionContext` exposes `layout` (`managym.ObservationLayout`), `actor` (`int`), and `check_deadline()` alongside `evaluator`, `prior`, `offers`, `seed`, `deadline`, and lazy `draw_worlds(n)`, because `Evaluator` does not expose `.layout` and both `rollout_values` and `mirror_tree` require `layout`, `actor`, and `check`.
- `SearchArm` carries an explicit optional integer `budget` alongside `algorithm` and `params` so calibration can adjust budgets generically across algorithms.
- Thin search experiment files re-import their own `play` inside `eval_jobs` (matching `experiments/tla_trophies.py`) so Etude's `runpy` discovery receives an importable canonical callback rather than `<run_path>`.

## Deferred findings

- **Migrate MTG-720's runner onto the harness** (File Task / steer MTG-720 after parity lands): avoids two incumbents long term; frozen evidence stays at its revision. Not needed for this Task's Done-when.
- **Closed-deck belief inputs** (Drop here; MTG-641 owns): the first slice proves the worker contract with the open-deck physical sampler both families use.


## Pass 4 local verification

- Base `d4ee4370fea148eba2e8afd4bc902a0cf46c9457`. The diff verifier passed
  in 228.635 s against that base, with 401 directed Rust checks, a dev
  extension build, and 254 Python checks in 35.36 s.
- The focused integration, experiment discovery, package boundaries,
  untracked-data, native over-cap and CPU Dynamo checks passed (130 checks,
  184.62 s). The API snapshot is unchanged. The CLI smoke replayed all
  16 fixture legs. The over-cap fixture confirms the same two retained offers
  from a six-offer root through simulated plies in both search algorithms.
- At the synced revision, the reader found the original `bucket_needs`
  Dynamo failure in all 48 blocks of `evals-5e5d7c7ea8e3` and all 48 of
  `evals-367e8a369d4a`. No archive, substituted catalog digest, or generated
  job schedule was used. The held custom worker run retains all four verified
  legs after changing the local chooser source identity.
- Both checkpoint SHA-256 digests match the pins, and both saved settings
  specify 64 actions with first-legal overflow.
- The delivered w384l8 probe was rejected by `calibrate` because it did not
  contain the exact screen indices 192–207.

## Full screen quote verification

- Each Etude quote resolved three new 16-deal tournaments in one L4 group.
  `uv run --no-sync python scripts/verify_plan.py run --base 77fb122dfaf9839521a796047c312969d7ae93f6`
  passed in 66.574 s, including the dev extension build and 235 Python checks
  in 56.36 s. No calibration budget was measured or frozen.

## First full calibration verification

- Base `bd32393fa3bc13ae992c67da147f7a143d2ba17f`. The diff verifier
  passed in 97.113 s, including the dev extension and 235 Python checks in
  81.18 s. The public API snapshot matched.
- Read both complete held schedules from R2, ran all eight target
  calibrations, and verified the two new stages kept their
  held environment identities, one worker and 16 deals per comparison.
  Etude confirmed the first rental was deleted, with about USD 0.32
  committed against USD 20. No confirmation or strength result exists yet.

## Second screen admission verification

- Base `3a8907b20d`. The sync changed one scoring-source citation, so the
  current checkout's scoring byte digest differs from the held screens.
  An Etude source checkout of `bd32393fa3` reproduced both held environments
  exactly, including the one-worker CUDA execution settings. The two stage
  files were quoted and submitted from that source without changing the
  Task checkout. `scripts/verify_plan.py run --base 3a8907b20d` passed in
  211.391 s, with a dev extension build and 240 Python checks in 28.02 s.
  The public API snapshot matched in the isolated uv environment.

## w64 flat readback verification

- Base `07dccc5f8c`. The diff verifier passed in 27.788 s, including a
  dev extension build and 240 Python checks in 20.94 s. The public API
  snapshot matched.
- The held member rejected partial calibration, then accepted its exact
  16-deal delivery for both targets. Discovery from `bd32393fa3` gave the
  new flat stages the same environment as the initial w64 screen and 16
  scheduled deals each. Etude quoted 32 new blocks with a USD 1.50 cap.
  No third screen or confirmation was submitted.

## Second-screen completion and placement handoff

- Base `214b8debe3`. `summarize` reopened all 32 w64 deals and `calibrate`
  accepted the exact 16-deal tree member. The three next proposals each
  resolve 16 deals with one worker and the original w64 environment from
  `bd32393fa3`. Etude quoted 4.5 h / USD 2.25 without a submission. Etude
  no longer lists the w64 lease and reports about USD 2.57 committed against
  USD 20 with the active w384l8 reservation. This is not settled spend.
- The w384l8 flat-20 held member failed seed 41104, leg 0 with `search
  decision exceeded its deadline`. The existing group is still running.
  The partial member was rejected by `calibrate`. No fresh run was submitted
  for either width, and no confirmation result exists.
- Four focused calibration tests passed in 11.24 s. The public API snapshot
  matched. The diff verifier preview selected a native rebuild and general
  integration tests for the report change, so defer that gate to CI. No
  local evaluator worker, benchmark or native build ran in this pass.
