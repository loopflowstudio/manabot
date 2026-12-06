# MTG-738: Reusable search meta-benchmark and w64/w384 compute-scaling ladder

Brief: "Build the shared meta-search evaluation harness and incumbent ladder so every search-algorithm idea competes systematically on the same matched-wall-time ruler, and establish the initial width-64 and width-384 champion compute-scaling curves."

## Outcome

A researcher evaluating a search idea (`MTG-720`, `MTG-739`, `MTG-740`, `MTG-641`, later ones) writes a small chooser, names it in the shared internal harness `manabot/eval/search_benchmark.py`, and runs it through one open-deck TLA protocol: a 16-deal screen that calibrates its integer budget to a target decision latency, then a frozen confirmation panel scored with paired whole-deal bootstrap 95% CIs. `experiments/reports/search_program.md` is the living leaderboard and roadmap, seeded with the `raw → ~0.1 s → ~0.5 s → ~2.0 s/decision` ladder for two deployments:

- w64 `tla_trophies_floor/tau-x2@40902` u1000, fp32, on eager RunPod L40S CUDA (compiled Colab L4/G4 evidence retained).
  `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (sha256 `e99899b9…0bd`, 5,671,666 B).
- w384l8 `tla_fdn_champion/w384l8@65501` u800, bf16, on eager RunPod L40S with MTG-693's compact CUDA default.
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
- **Placement and cost.** New runs use `rp-l40s-s6` only, with one evaluator,
  one native search thread, eager Torch and one OpenMP/MKL thread per slot.
  Pack 4–6 shards, each at least 2 h / USD 2.50, and keep compile mode and
  placement fixed from baseline through confirmation. Use launcher commitments
  under the cumulative USD 20. Colab L4/G4 measurements only seed initial
  estimates. At 372 hero decisions/deal, one 16-deal pass at 2.0 s is 3.31
  worker-hours before opponent play and replay. If a rung does not fit,
  quote 48 deals (preliminary) or drop the rung with its estimate and reason.

Module split (reversible): reusable contracts, runner, calibration, statistics and schedule builders in `manabot/eval/search_benchmark.py` (no `__all__`, no `manabot.backends.*`/torch/mlx imports); `experiments/search_ladder.py` holds checkpoint pins, panels, the name table and Markdown. Per-match `play(match)` with in-decision batching, not `manabot/eval/vector.py` cross-game pooling.

## Review targets

Concept review 4 (`.lf/scratch/concept-review.html`, dc5ef9e744 vs cce1034ba4)
found review 3's eight targets met (placement-bound timing, one thread setting,
external example, skip flag, deadline clock, shared flat in
`manabot/sim/search/flat_mirror.py`, report wording, API/boundaries). Keep them
passing. The next review passes when:

1. **One schedule builder packs every chooser.** `search_eval_jobs` owns the
   one-matchup-per-slot marking; `jobs_for` (`experiments/search_ladder.py:182`)
   no longer forks it. Check: `test_l40s_screen_declares_six_eager_cuda_shards`
   moved beside an external-chooser fixture, and both produce distinct worker
   environments per matchup.
2. **The raw intercept comes from the same match.** `calibrate`
   (`experiments/search_ladder.py:742–790`) reads the raw opponent seat's times
   (`DealResult.times[1]`) from the candidate-vs-raw screen; raw-vs-raw is used
   only when a held stage has it and in-match times are absent. Check: a stored
   fixture with no raw-vs-raw calibrates; the "needs a raw vs raw screen" error
   is gone for new stages. *Chosen for review:* reverses review 3's
   raw-vs-raw intercept. The first L40S screen still seats raw-vs-raw to
   validate: if raw-opponent seat means across flat and tree shards agree
   within 10% with raw-vs-raw, later stages drop it. Passed over: keeping
   raw-vs-raw as the definition (clean on an idle machine, wrong on a shared
   six-slot GPU).
3. **Duels are matched by in-match time ratio.** Report leads a duel with the
   candidate/incumbent time ratio (matched within 0.90–1.10) and both arms'
   observed seconds; the absolute target stays as the rung label with its
   compliance column. *Chosen for review* (shared L40S cannot hold absolute
   seconds still; the alternative, a dedicated machine per screen, breaks the
   wave packing rule).
4. **Frozen incumbents are data.** Frozen budgets live in
   `experiments/search_ladder.py` keyed by deployment and target (algorithm,
   integer, freezing screen), replacing module-level `FLAT`/`TREE` guesses;
   the docs duel example seats that value; `Stage.deployment` reads its keys
   from `DEPLOYMENTS`.
5. **One scorer revision, after sync.** Sync onto origin/main (35 commits,
   edits `manabot/eval/tla_trophy_deals.py` inside `scoring_sources()`)
   before queueing; the held L40S screen and its confirmation name that
   post-sync commit (replaces "hold scorer `dc5ef9e74448`").
6. **The report reads as science.** `search_program.md` leads with question,
   method, L40S leaderboard, flat-vs-tree duel, cost and limits; L4/G4 history
   and failed launches (incl. `b210e6d58b6f`) fold into one collapsed
   appendix; spend cited once; confounds state eager CUDA (MTG-759, not the
   compiled MTG-693 default — *chosen for review*: accept eager L40S as the
   first curves' deployment), co-tenancy (shards launched together), and
   width/seed/update/precision moving together.
7. `public_api.py check` zero diff; package-boundary and focused search tests pass.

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
11. G4 probes queued on `f701db935c66` during the controller outage (`0fb6691810`).
12. G4 readback (48/48 legs) and L40S eager shards, including multi-launch anchor reporting (`dc5ef9e744`).
13. **(a–d done in `f9dcf52098`; w384l8 screen queued on rp-l40s-s6, see questions.md; w64 only raw shard queued, cap-bound; read back next.)** **Sync, fold findings 1–4, queue one L40S screen.** Sync onto
    origin/main; land targets 1, 2, 4 with their fixtures; requeue
    `.lf/scratch/search-ladder/w384l8-l40s-screen-1.json` (and w64) on
    `rp-l40s-s6` after a fresh quote. Launch `b210e6d58b6f` failed in source
    preparation (reservation expired 12:34→12:40 UTC; nothing billed, nothing
    held); ~USD 1.42 of 20 committed. Read all shards together, check the
    intercept agreement (target 2), freeze closest-measured budgets as data,
    then quote confirmation (check MTG-739 exposure on 240–271 first).
    Priority: 0.50 s tree-vs-flat duel with both anchors on one panel, then
    other rungs. Teaches: first strength number and whether raw-vs-raw can go.
14. **Report, publish, ledger.** Target 3 and 6 in
    `experiments/reports/search_program.md` with a best-guess default
    recommendation; publish `experiments/data/search_ladder/`, append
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

- Eager L40S slice (base `0fb6691810`): 58 focused and package-boundary
  tests passed in 31.73 s. Four-leg replay against both anchors passed its
  focused test in 71.20 s. Ruff, public API and Git whitespace passed.
  `verify_plan.py plan --base 0fb6691810` selected a native rebuild and
  integration checks; both deferred to CI. Used an existing native binary
  from the same engine sources for the bounded checks.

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

- **Etude per-job slot option** (File Task, Etude): replaces the shard
  environment variable once Etude can declare "one slot per job".
- **`experiments/AGENTS.md` asks for numeric predictions/refuting results**
  (File Task): contradicts the no-pre-registered-verdicts direction for every
  experiment; this branch does not touch that guide.
- **Matches without `search_execution` play at 8 threads** (Drop): only
  reachable replaying pre-pass-9 keys; if touched, make the field required.
- **`SearchChoice` lives in `flat_mirror.py`** (Drop): cosmetic.
- **Stage cap sees only its own reservations** (Drop): Etude's cumulative
  limit guards it.

- **Migrate MTG-720's whole historical runner onto the harness** (Drop): MTG-720 has merged; T6 shares the flat decision computation instead, and the full-offer historical study keeps its own adapter, evidence and revision. Full migration adds scope without changing any Done-when result.
- **Causal width study** (File Task when wanted): matched recipes, updates and precision across widths, multiple seeds. The two curves here are deployments.
- **Closed-deck belief inputs** (Drop here; MTG-641 owns): the first slice proves the worker contract with the open-deck physical sampler both families use.
