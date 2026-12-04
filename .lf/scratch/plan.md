# MTG-738: Reusable search meta-benchmark and w64/w384 compute-scaling ladder

Brief: "Build the shared meta-search evaluation harness and incumbent ladder so every search-algorithm idea competes systematically on the same matched-wall-time ruler, and establish the initial width-64 and width-384 champion compute-scaling curves."

## User-visible outcome

ML researchers evaluating any search algorithm (`MTG-720` filtering/mirror-tree, `MTG-739` hidden-world weighting/library randomization, `MTG-740` hybrid/belief-pooled mirror trees, `MTG-641` closed-deck belief, or future ideas) plug a small typed `SearchAlgorithm` into one shared internal harness (`manabot/eval/search_benchmark.py`) and run it through the same two-rung open-deck TLA protocol:

1. **Fast screen & matched-time calibration** (16 held-out open-deck TLA deals, 64 crossed replay-verified games) ranks candidate algorithms and automatically calibrates each arm's integer search budget to within **±10%** of a target wall-clock budget (or the incumbent's mean decision seconds) using `t_raw`-subtracted affine adjustment, reporting mean/median/p95 wall seconds per non-forced decision (including skips), skip rate, effective depth, root branches, simulated Commands, blind-spot selection rate, and verified games/hour.
2. **High-power confirmation** (48–64 fresh held-out deals, 192–256 crossed replay-verified games) evaluates finalists against both `raw` and the current incumbent at matched wall time with whole-deal 95% bootstrap CIs (half-width ~±6 pp at 64 deals, resolving a real +5–6 pp gain).

`experiments/reports/search_program.md` becomes the living Search Program leaderboard and research roadmap, seeded with the initial matched-time compute-scaling ladder (`raw` → `~0.1 s` → `~0.5 s` → `~2.0 s/decision`) on both:
- Hosted width-64 TLA policy (`tla_trophies_floor/tau-x2@40902`, u1000, fp32, on owned `mini-r2` at `$0.00`).
- Width-384 TLA champion (`tla_fdn_champion/w384l8@65501`, u800, bf16, on RunPod CUDA using MTG-693's compact CUDA default).

Incumbent `flat_mirror` is compared across budgets and head-to-head against `mirror_tree` (or `MTG-720`'s confirmed winning arm if landed before Pass 2/3) at matched wall time.

**Done when:**
- A developer can register a custom `SearchAlgorithm` plugin (outside `flat_mirror` and `mirror_tree`) in a few dozen lines, run it through the shared 4-leg crossed open-deck TLA replay-verified runner, calibrate its budget against a target wall time or incumbent, and produce standardized leaderboard tables and paired whole-deal bootstrap 95% CIs without writing a custom Etude runner.
- `experiments/search_ladder.py` discovers cleanly through Etude (`etude.controller.declarations.read_experiment`), runs offline smoke/calibration/summary commands, and stays completely off the published `managym` / `manabot` API (`uv run python scripts/public_api.py check` passes with zero diff to `tests/public_api.json`).
- `experiments/reports/search_program.md` contains: (a) the pre-play questions, numeric predictions, refuting criteria, and **USD 20** cost cap committed before any scored Etude run; (b) the living Search Program leaderboard and active-tracks roadmap linking `MTG-720`, `MTG-739`, `MTG-740`, and `MTG-641`; (c) replay-verified compute-scaling curves (`raw → ~0.1 s → ~0.5 s → ~2.0 s/decision`) and matched-time algorithm comparison on both `w64` (`tau-x2@40902`, fp32) and `w384l8` (`w384l8@65501`, bf16), with exact Etude run IDs, hardware/layout metadata, calibration compliance audits, and launcher-reported spend strictly under **USD 20**; and (d) verdicts against every pre-registered prediction.
- `experiments/ledger.tsv` records the verified compute-scaling finding and all raw data artifacts under `experiments/data/search_ladder/` are published via `manabot.data publish` (`tests/infra/test_experiment_data_untracked.py` passes).

## Demo and acceptance check

```bash
# Offline unit, contract, boundary, and Etude discovery suite
uv run --extra dev --extra artifacts pytest \
  tests/eval/test_search_benchmark.py \
  tests/eval/test_experiment_files.py \
  tests/test_package_boundaries.py \
  tests/infra/test_experiment_data_untracked.py -q

# Public API stays untouched
uv run python scripts/public_api.py check

# End-to-end local smoke + calibration + markdown summary rendering
uv run --extra artifacts python -m experiments.search_ladder smoke --deals 1
uv run --extra artifacts python -m experiments.search_ladder summarize --input <exported-stats-dir>
```

Expected:
- All pytest checks pass in < 15 s (no network, no GPU required, no full-size workload on the laptop).
- `public_api.py check` exits 0 with zero diff.
- `smoke` runs `raw`, `flat_mirror`, and `mirror_tree` on a replay-verified open-deck TLA deal (4 crossed legs or bounded smoke decisions), verifies live-engine non-mutation and Command replay on every leg, and prints per-arm latency, skip rate, depth, and calibration diagnostics.
- `summarize` renders the leaderboard markdown tables with whole-deal 95% bootstrap CIs and explicit `[0.90, 1.10]` mean-time / `<= 1.25` p95 compliance flags.

## Source of truth

1. **Held-out open-deck TLA deals (`manabot/eval/tla_trophy_deals.py`, `manabot/recipes/tla_trophy_pools.py`):**
   - Verified corpus `experiments/data/mtg409/pools-v2/corpus.json` (`sha256: fcf307a5...`) contains **873 held-out pools** → **436 disjoint pool pairs**.
   - Existing search experiments occupy indices `0..11` (`MTG-677` `search_sweep.py`) and `12..27` (`MTG-720` `search_filtering.py`).
   - Canonical Search Program rungs start cleanly after index 27:
     - **Fast screen & calibration (`screen`):** indices **`32..47`** (**16 deals**, 64 crossed games, pools `64..95`, seeds `40932..40947`).
     - **High-power confirmation (`confirm`):** indices **`48..111`** (**64 deals**, 256 crossed games, pools `96..223`, seeds `40948..41011`). Optional `count=48` (`48..95`, 192 games) is supported only if remaining rental cap constrains the `2.0 s` w384l8 rung.
     - **Reserved holdout:** indices `112..435` (324 untouched pairs for future waves).
   - Every deal uses `held_out_deal(i, precision)` with `decklists="open"`, `skip_trivial=True`, and all 4 crossed deck/seat legs (`matchup_mode="cross"`). A deal enters analysis only when all 4 legs complete and pass `managym.replay.walk(read_record(...))` matching `env.winner_index()`.
2. **Pinned checkpoints (from `experiments/search_sweep.py` on MTG-677/MTG-693):**
   - **w64 (`tau-x2@40902`, u1000, fp32):** `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (`sha256: e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`, `5,671,666` bytes).
   - **w384l8 champion (`w384l8@65501`, u800, bf16):** `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (`sha256: 07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`, `106,746,778` bytes).
3. **Unified inference & search primitives (dependency check):**
   - `manabot/sim/search/mirror_tree.py` (PR #750) is already merged on `main` (`4c92fda1b`).
   - `manabot/policy/inference.py` (`Evaluator`, `PolicyEvaluator`, `InferenceLayout.fastest` compact CUDA default) and batched `managym/search.py` (`rollout_values`, `physical_search_worlds`, `restrict_prior`, `worlds_for_rollouts`, `Root`) live on open PR #736 (`MTG-693`, head `55f928c8b`, mergeable, building on PR #723 `MTG-677`).
   - Current checkout `HEAD` (`794543dc8`) has `main`'s tree (`4c92fda1b`). Before Pass 1 implementation (at the Graph's `sync` step), sync `main` once PR #736 lands — or stack via `lf sync MTG-693` if PR #736 is still open — so Pass 1 builds directly on `manabot/policy/inference.py` and batched `managym/search.py` with zero shims or duplicated code.
4. **Etude result tables & stats:**
   - Every completed deal emits `Result(tables={"plays": ..., "decisions": ...}, blobs=records, execution={...})`, where `execution` records `device`, `hardware`, `precision`, `backend`, `layout`, and `workers`.
   - Paired whole-deal bootstrap 95% CIs reuse `manabot.eval.results.bootstrap_mean_interval` with `2,000` resamples (deterministic seed `738`), sharing resample indices across arms on the same deals.

## Key de-risking findings

1. **Calibration drift in MTG-720 (`experiments/reports/search_filtering.md`):** On `mini-r2`, calibrating budgets on 4 deals against a re-measured incumbent denominator failed to hold `[0.90, 1.10]` on remeasurement (unchanged budgets shifted from ratios `0.974 / 1.019 / 1.036` to `1.151 / 0.820 / 1.269`). Two causes: small 4-deal variance (~400–600 decisions) and fixed per-decision root-forward overhead `t_raw` distorting naive proportional scaling `B * (T / M)`.
   - *Design response:* Calibrate on the full **16-deal screen** (4× sample size, ~2,000–3,000 decisions/arm) using **`t_raw`-subtracted affine scaling** (`B_next = max(1, round(B * max(T - t_raw, 0.1*T) / max(M - t_raw, 1e-3)))`) on Pass 1 and a clamped 2-point affine slope fit on Pass 2, with step factors clamped to `[0.25, 4.0]`. Always audit **in-duel** mean-time ratios in direct matchups where both seats share the same worker and host load.
2. **Compute & cost math under USD 20:** A TLA game averages ~93 non-forced decisions per seat (~372 hero decisions per 4-leg deal). At `2.0 s/decision` single-worker, 64 deals take ~13.2 hours solo (`~$9.10` on L4 for a single rung!).
   - *Design response:* Run all w64 calibration and confirmation on owned **`mini-r2`** (`$0.00`). For w384l8 bf16 on RunPod, use shared multi-slot templates (`rp-l40s-s6` at `$1.09/hr`, 27 vCPU, 44 GiB VRAM, or `rp-pro6000-s8` at `$2.69/hr`, per Wave memory — never bespoke per-Task templates):
     - **Calibration:** `workers=1` on the 16-deal screen (`0.1 s` ~10 min, `0.5 s` ~50 min; `2.0 s` predicted from `0.5 s` affine slope + verified on 8–16 deals ~1.5 hr) → ~2.5 hr total (`~$2.75` on L40S).
     - **Confirmation:** freeze integer budgets from calibration and run with **`workers=4`** (4 concurrent `play(match)` processes packing the GPU, ~3.5× aggregate speedup, ~10 GiB VRAM << 44 GiB L40S): `0.1 s` (64 deals, ~12 min, `$0.22`) + `0.5 s` (64 deals, ~57 min, `$1.04`) + `2.0 s` (48–64 deals, ~2.8–3.8 hr, `$3.05–$4.15`) + 1 head-to-head duel at `0.5 s` (64 deals, ~1.9 hr, `$2.07`) + startup/retry buffer (`~$2.50`) ≈ **`$12–$14` total**, comfortably under the **USD 20** cap while obeying the Wave GPU packing rule.
   - Decision RNG is seeded deterministically by `(deal.seed, actor, decision_count)`, so `workers=4` plays identical games to `workers=1`. Both single-worker reference latency (from calibration) and packed confirmation latency/games-per-hour (plus contention-canceled in-duel ratios) are recorded explicitly.
3. **Etude `seating_conflict` across calibration passes:** Learned from MTG-720 (`search_filtering.md:43`) — Etude combines seatings by name within a tournament. Our `search_eval_jobs` gives each `(checkpoint, phase, pass_id)` its own tournament name AND adds `pass_id: int` (excluded when 0) to `SearchDeal(Deal)` so repeated calibration passes never collide.
4. **Package boundaries & public API:** `manabot/eval/search_benchmark.py` accepts an `Evaluator` (from `manabot/policy/inference.py`) and never imports `manabot.backends.*`, `torch`, or `mlx`; `experiments/search_ladder.py` is the composition root calling `load_evaluator` / `select_device`. Neither module is in `PUBLIC_MODULES` and `search_benchmark.py` defines no `__all__`, keeping `scripts/public_api.py check` and `tests/test_package_boundaries.py` green.

## Choices taken headless (for review)

- **Reusable library in `manabot/eval/search_benchmark.py` + thin experiment in `experiments/search_ladder.py`.** *Passed over:* putting the harness inside `experiments/search_ladder.py` — rejected because `experiments/AGENTS.md` puts reusable instruments in `manabot/` and `MTG-739`, `MTG-740`, and `MTG-641` should import one library module without cross-experiment imports. Reversible.
- **Per-match `play(match)` with `EvalJob(workers=W)` + in-decision `VectorEnv` batching, not `manabot/eval/vector.py` cross-game root pooling.** *Passed over:* extending `manabot/eval/vector.py` / `search_seat.py` to pool arbitrary tree algorithms across games — rejected because every search algorithm (`flat_mirror`, `mirror_tree`, hybrid/belief-pooled trees) already batches hundreds of branches per decision, while `vector.py` is coupled to `LocalSearchConfig` and distorts per-decision latency telemetry. Multi-worker `EvalJob(workers=4)` achieves GPU packing across deals cleanly for any plugin. Reversible.
- **Canonical deal ranges `32..47` (16-deal screen) and `48..111` (64-deal confirmation).** *Passed over:* reusing deals `0..27` from `MTG-677`/`MTG-720` (selection leakage) or using 4-deal screens (too noisy for ±10% calibration). Reversible before scored confirmation runs launch.
- **`t_raw`-subtracted affine budget calibration + single-worker calibration / 4-worker confirmation split.** *Passed over:* naive ratio scaling `B * (T / M)` (systematically overshoots at `0.1 s` where fixed root-forward overhead `t_raw` is 5–20% of total time) and solo single-worker GPU confirmation (violates Wave GPU packing rule and risks exceeding USD 20). Reversible.
- **Built-in `flat_mirror` + `mirror_tree` plugins, comparing `mirror_tree` (or `MTG-720`'s confirmed winner if landed by Pass 2/3) against incumbent `flat_mirror` at matched time.** *Passed over:* waiting on `MTG-720` (`PR #745`, currently confirming) before building the harness — `mirror_tree` (PR #750) is already on `main`, proving multi-family plugin support immediately while leaving a one-line slot to include `MTG-720`'s confirmed winner if it settles in time.

## Affected surfaces and consumers

- **New:**
  - `manabot/eval/search_benchmark.py` — internal library module (no `__all__`, no `manabot.backends.*` imports): `SearchArmSpec`, `DecisionContext`, `SearchChoice`, `SearchAlgorithm` protocol, `default_algorithms()` (`raw`, `flat_mirror`, `mirror_tree`), `SearchDeal`, `play_search_deal`, `calibrate_budget`, `summarize_arms`, `summarize_matchup`, `render_leaderboard_markdown`, `search_eval_jobs`, `search_report`.
  - `experiments/search_ladder.py` — Etude experiment (`eval_jobs`, `report`, `play`) and CLI (`smoke`, `calibrate`, `summarize`) for the w64 and w384l8 compute-scaling ladder.
  - `experiments/reports/search_program.md` — pre-registered compute-scaling study, living Search Program leaderboard, and active search tracks roadmap (`MTG-720`, `MTG-739`, `MTG-740`, `MTG-641`).
  - `tests/eval/test_search_benchmark.py` — unit, contract, calibration, bootstrap CI, live-engine integrity, custom plugin, and offline smoke tests (distinct basename across `tests/`).
- **Modified:**
  - `tests/eval/test_experiment_files.py` — add `experiments.search_ladder` to Etude declaration discovery checks.
  - `experiments/data.manifest.json` — publish archived summary/eval evidence from `experiments/data/search_ladder/` via `manabot.data publish`.
  - `experiments/ledger.tsv` — append the verified compute-scaling ladder finding in Pass 4.
- **Unchanged (must keep working):**
  - All 15 modules in `scripts/public_api.py` (`PUBLIC_MODULES`), `tests/public_api.json`, and `managym/__init__.pyi`.
  - `manabot/sim/search/mirror_tree.py`, `manabot/eval/vector.py`, `manabot/eval/tla_trophy_deals.py`, `manabot/policy/inference.py`.
  - Existing experiments (`experiments/search_sweep.py`, `experiments/search_filtering.py`) and frozen reports (`experiments/reports/search-mirror.md`).

## Absent and error states

- **Live-engine mutation by a plugin:** `play_search_deal` hashes `env.semantic_viewer_state_hash(actor)` before and after `algorithm.choose(...)`; any mismatch raises a `ValueError` immediately and invalidates the deal.
- **Replay failure or truncation:** Any leg that truncates, exceeds `max_commands`, fails `managym.replay.walk`, or mismatches `env.winner_index()` raises an error; partial deals (< 4 valid legs) are excluded from win-rate and bootstrap summaries and reported explicitly under `missing_deals` with reasons.
- **Non-positive root prior or non-signed value head:** Fail fast before play if a checkpoint lacks signed outcome / categorical WDL values or produces non-positive legal priors.
- **Calibration non-convergence or missing `raw` baseline:** If `measured_mean_s / target_s` stays outside `[0.90, 1.10]` after calibration passes, `calibration_report` and `summarize_matchup` flag `matched_time=False` explicitly (never silently claim matched wall time). If `raw` is absent when calibrating, `t_raw` defaults to `0.0` with an explicit note.
- **Unknown algorithm name or invalid params:** Strict Pydantic validation fails before Etude scheduling or play begins.
- **Missing corpus or checkpoint bytes locally:** Fail fast with the exact `manabot.data fetch` or R2 path needed.

## Operational boundary

- **Offline tests (`tests/eval/test_search_benchmark.py`):** < 15 s, no network, no GPU, < 512 MiB RSS.
- **Laptop safety:** Never run full w384l8 confirmation or multi-deal GPU ladders on the development Mac; local `smoke` runs 1 deal / tiny budget (< 1.5 GiB RSS).
- **Etude spend cap:** Strict cumulative **USD 20** ceiling across all calibration, confirmation, retries, and startup/cleanup overhead (w64 on owned `mini-r2` = `$0.00`; w384l8 on RunPod `rp-l40s-s6` / `rp-pro6000-s8` projected `$12–$14`).
- **Per-decision hard guard:** Cooperative deadline `decision_seconds` (120 s default) inside `DecisionContext.check`; cooperative per-game cap via `max_commands`.
- **Python compatibility:** Python 3.12+ syntax (`list[T]`, `T | None`, `type ...`), fully typed, all Python commands invoked through `uv run`.

## Security and privacy

Reads public 17Lands TLA pool data, pinned internal R2 checkpoints (authenticated via existing Etude/R2 credentials — never logged or committed), and local repository files. Writes no secrets and adds no network endpoints or untrusted input parsers; no `lf security-review` required.

## Exclusions

- No changes to published `manabot` or `managym` public APIs (`PUBLIC_MODULES`, `managym/__init__.pyi`).
- No new search algorithms beyond wrapping existing `raw`, `flat_mirror` (incumbent + MTG-720 filter options), and `mirror_tree` (PR #750): hidden-world weighting/dedup (`MTG-739`), hybrid/belief-pooled mirror trees (`MTG-740`), and closed-deck belief (`MTG-641`) remain in their own Tasks and will consume this harness.
- No training runs or checkpoint modifications.
- No rewriting or deleting `experiments/search_sweep.py` or `experiments/search_filtering.py`.
- No bespoke per-Task Etude on-demand templates.

## What goes

No existing files or symbols are removed in this Task (`search_sweep.py` and `search_filtering.py` remain frozen/owned by their Tasks; `manabot/eval/search_seat.py` remains used by `manabot/eval/vector.py`). Legacy `.lf/scratch/plan.md` content from MTG-597 is replaced by this Task's plan (MTG-597 already landed on `main`).

## Passes

1. **Pass 1 — Sync MTG-693, build reusable harness & prove plugin/calibration contracts offline.**
   - *Sync prerequisite:* Sync `main` (if PR #736 landed) or `lf sync MTG-693` so `manabot/policy/inference.py` and batched `managym/search.py` sit beside `manabot/sim/search/mirror_tree.py`.
   - *Build:* `manabot/eval/search_benchmark.py`, `experiments/search_ladder.py`, `tests/eval/test_search_benchmark.py`, and `tests/eval/test_experiment_files.py` registration.
   - *Proves:* Plugin extensibility (custom algorithm test), live-engine non-mutation guard, replay-verified 4-leg execution, `t_raw`-subtracted calibration convergence & clamping, whole-deal paired bootstrap 95% CIs, Etude declaration discovery with non-colliding calibration keys, zero public-API diff, and clean package boundaries.
   - *Could prove the plan wrong:* If `Evaluator` in `manabot/policy/inference.py` lacks something `mirror_tree` or `flat_mirror` needs, or if `mirror_tree.py` has a signature/layout incompatibility with MTG-693, Pass 1 surfaces it immediately before spending a cent on rentals.

2. **Pass 2 — Pre-register `experiments/reports/search_program.md` & run w64 ladder on `mini-r2` (`$0.00`).**
   - Commit the opening pre-play questions, numeric predictions, refuting criteria, cost cap (**USD 20**), and roadmap table in `experiments/reports/search_program.md` before any scored Etude launch.
   - Run `w64` (`tau-x2@40902`, fp32, MLX) on owned `mini-r2`: 16-deal screen (`32..47`) → automated calibration to `~0.1 s`, `~0.5 s`, `~2.0 s/decision` → 64-deal confirmation (`48..111`) for `flat_mirror` across all 3 budgets vs `raw` + head-to-head matched-time comparison (`mirror_tree` — or `MTG-720`'s confirmed winner if landed — vs `flat_mirror` at `~0.5 s`).
   - *Proves:* Real end-to-end calibration holds `[0.90, 1.10]` on 16 deals on actual hardware, 64-deal bootstrap CI half-width hits ~±6 pp, and establishes the complete w64 scaling curve at `$0.00`.

3. **Pass 3 — Run w384l8 champion ladder on RunPod CUDA (`bf16`, compact CUDA default, under USD 20).**
   - Queue onto shared `rp-l40s-s6` (or `rp-pro6000-s8`, respecting Wave GPU packing memory):
     - `workers=1` calibration on screen deals (`32..47`; 8–16 deals for `2.0 s`) to lock integer budgets within ±10% of `0.1 s`, `0.5 s`, `2.0 s/decision`.
     - `workers=4` packed confirmation on fresh deals (`48..111`: 64 deals for `0.1 s`, `0.5 s`, and head-to-head duel at `0.5 s`; 48–64 deals for `2.0 s` bounded by the USD 20 cap).
   - Verify all rentals terminate cleanly and record launcher-reported cost once.
   - *Proves:* How search gain scales with both compute and base-model strength (w64 vs w384l8) under MTG-693's compact CUDA default within budget.

4. **Pass 4 — Finalize living leaderboard, publish artifacts & update ledger.**
   - Populate `experiments/reports/search_program.md` via `experiments/search_ladder.py summarize` with full diagnostics, matched-time compliance audits, w64 vs w384l8 scaling analysis, and explicit verdicts on every pre-registered prediction.
   - Publish raw eval summaries under `experiments/data/search_ladder/` via `manabot.data publish`, update `experiments/ledger.tsv`, and pass all verification checks (`pytest`, `public_api.py check`, `test_package_boundaries.py`, `test_experiment_data_untracked.py`).
