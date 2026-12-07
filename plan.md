# Plan: Seed `beta = 0.02` Search Compute-Scaling Curves and Update `FROZEN`

## Outcome & demo

Produce calibrated, replay-verified `beta = 0.02` flat-mirror compute-scaling curves (`raw → ~0.1 s → ~0.5 s → ~2.0 s/decision`) on shared RunPod L40S CUDA (`rp-l40s-s6`, `workers=1`, `threads=1`) across all three standing deployments — `w64` (`tla_trophies_floor/tau-x2@40902` u1000, fp32), `w384l8` (`tla_fdn_champion/w384l8@65501` u800, bf16), and the strongest joint FDN+TLA `v11 w384l8` policy `w384l8-g4` (named for its source experiment, because `w384l8` already comes from `tla_fdn_champion` and the report calls it "the champion deployment") (`g4_champion_credit/champion-u4000@65501` u1600, bf16) — anchored against both `raw` and `native-v4` on open-deck TLA deals, then promote the measured `beta = 0.02` budgets into `FROZEN` (`experiments/search_ladder.py`), update `experiments/reports/search_program.md` and `docs/evaluation.md`, and record the curve row in `experiments/ledger.tsv`.

**First-slice headless acceptance check (Pass 1):**
```bash
uv run --no-sync python -m pytest tests/eval/test_search_benchmark.py -q
uv run --no-sync python -m experiments.search_ladder smoke --deals 1
```
Followed by a live 6-shard, 2-deal (`192`, `193`) compiled-vs-eager probe on `rp-l40s-s6` covering `w64`, `w384l8`, and `w384l8-g4`, verified via:
```bash
doppler run -p manabot -c prd -- doppler run -p etude -c prd -- env -u ETUDE_SERVER_URL -u ETUDE_SERVER_KEY \
  uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' python -m experiments.search_ladder summarize \
  --input r2://manabot/jobs/search_ladder --run <probe-run-1> --run <probe-run-2> ...
```
Acceptance: all 6 shards deliver `2/2` complete 4-leg deals (48/48 replay-verified legs, zero offer cutoffs, verified `rp-l40s-s6` placement and `compiled` execution fingerprint), confirming `w384l8-g4` admission on worker CUDA and deciding compiled vs. eager CUDA for Passes 2–4.

## Verified probe facts (kickoff)

- **`w384l8-g4` checkpoint verified in R2:** `champion-u4000@65501` ran with `checkpoint_every: 100` and stopped at `u1,692`, so its latest saved policy is `r2://manabot/jobs/g4_champion_credit/champion-u4000@65501/out/policies/00001600-raw.safetensors` (`sha256=71c317f6796c133c38cc3b9107aa528200661f24fd9af5060ba53478ae9cdbba`, `size_bytes=121280178`, `at={"updates": 1600}`). Matches `g4_champion_credit` evals (which score `-raw.safetensors`), has identical v11 architecture identity (`6cbf5c0078dd...`, `hidden_dim=384`, `attention_layers=8`, `num_attention_heads=6`, `value_kind="scalar"`, `belief_count_buckets=0`, `bf16` supported, `action_overflow="first-legal"`, `max_actions=64`), passes `require_search_space`, and passes `validate_setup_binding` on current `managym` alongside `w64` and `w384l8`.
- **Current harness & compiled CUDA status:** `manabot/eval/search_benchmark.py` (`search_eval_jobs`) currently hardcodes `execution["compiled"] = False` and `MANABOT_TORCH_COMPILE="0"` for CUDA, while `timing_issue()` already validates `inference["compiled"] == scheduled["compiled"]`. `play_search_leg()` warms only `B=1` (`predict_root`) outside the clock; under `torch.compile`, the first searched move (`B>=2`) would compile inside `CHOICE_SECONDS = 120` unless warmed outside the clock. MTG-759 (`ee6c3ce44a`) fixed bucket-axis duck-sizing recompiles on CPU Dynamo only; Inductor CUDA codegen and `recompile_limit = 8` on full TLA games remain unmeasured.
- **Remaining study budget:** `etude limits` reports `search_ladder ~$3.03 of $20.00 committed` (**~$16.97** remaining).
- **Decision volume & runtime math:** MTG-738 L40S `w384l8` `flat-96` (`0.3527 s/dec`) ran at `94–115 legs/job h` (~89 candidate decisions/leg). Therefore a `2.0 s/dec` shard takes **~3.2 h** on 16 screen deals (64 legs) and **~6.3 h** on 32 confirmation deals (128 legs) — requiring `max_hours_per_job >= 5.0` (screen) and `>= 8.5` (confirm) on `2.0 s` stages, and strict same-tier packing on `rp-l40s-s6` so slow `2.0 s` shards never run solo after fast shards finish.
- **Local baseline green:** `tests/eval/test_search_benchmark.py` (29/29 passed) and `experiments.search_ladder smoke --deals 1` (4/4 verified legs per arm) pass cleanly on HEAD.

## Source of truth & affected surfaces

- **Shared internal harness:** `manabot/eval/search_benchmark.py` (off `PUBLIC_MODULES`; no backend/Torch imports at module load).
  - Add `compiled: bool = False` to `SearchDeployment` so `search_eval_jobs` emits `execution["compiled"] = deployment.compiled` and `MANABOT_TORCH_COMPILE="1" if deployment.compiled else "0"` on CUDA without changing `SearchExecution` or `SearchDeal` keys.
  - In `play_search_leg()`, when `evaluator.execution.compiled` is `True`, run one 2-row forward (`encode_observation_batch([obs, obs], space.layout, overflow)`) right after the `B=1` `predict_root` warmup, outside the decision clock, so cold `B>=2` Inductor compilation never distorts decision timing or trips `CHOICE_SECONDS`.
  - Make a rung mean a **mean-latency band**: drop the `p95 <= 1.25 x target` clause from `Timing.meets` (keep p95 as a reported column). `calibrate_budget` already stops on mean alone, and flat mirror cannot satisfy the p95 clause at any budget — forced-decision skips make its latency bimodal (`flat-96`: mean `0.3527 s`, median `0.0394 s`, p95 `0.8689 s`, p95/mean `2.46`), so every calibrated flat rung would still print `missed`. This is a scoring-source edit; land it in the Pass 1 commit, before any held run.
- **Ladder declaration & frozen table:** `experiments/search_ladder.py`.
  - Add `CHAMPION_DEPLOYMENT` (`name="w384l8-g4"`) to `DEPLOYMENTS`.
  - Add `compiled: bool = False` to `Stage` (threaded to `replace(DEPLOYMENTS[stage.deployment], ..., compiled=stage.compiled)`). If Pass 1 proves compiled CUDA clean and `>= 15%` faster than eager, flip `compiled=True` as the default on `L40S` deployments and `Stage` before Pass 2; otherwise keep `compiled=False` (eager parity).
  - Every search arm in every stage file carries `params={"beta": 0.02}` explicitly, so the screened arm's `Player.config` is identical to what `frozen_arm(...)` later produces (an arm relying on the chooser default serializes `params={}` and is a different player).
  - Keep `Stage` single-deployment (multi-deployment leases pack cleanly via sequential 1–2 shard `etude queue` calls onto shared `rp-l40s-s6`).
  - Replace the two historical `beta = 1.0` `FROZEN` entries with measured `beta = 0.02` `FrozenBudget` entries (explicit `params={"beta": 0.02}`, `observed_seconds`, and real Etude screen launch IDs) covering:
    - `("w64", 0.1/0.5/2.0, "flat_mirror")` and `("w64", 0.5, "mirror_tree")`
    - `("w384l8", 0.1/0.5/2.0, "flat_mirror")` and `("w384l8", 0.5, "mirror_tree")`
    - `("w384l8-g4", 0.1/0.5/2.0, "flat_mirror")`
- **Tests:** `tests/eval/test_search_benchmark.py` — cover `compiled=True` env/execution serialization, `B>=2` compile warmup, `w384l8-g4` deployment registration, and the updated `beta = 0.02` `FROZEN` entries (keeping `frozen_arm("w384l8", 0.5, "flat_mirror")` and `frozen_arm("w384l8", 0.5, "mirror_tree")` valid).
- **Reports & docs:**
  - `experiments/reports/search_program.md` — promote `beta = 0.02` curves across all three deployments and the compiled-vs-eager verdict into the main reader-first report; archive the historical `beta = 1.0` L40S screen in `<details>`.
  - `experiments/ledger.tsv` — append verified `beta = 0.02` compute-scaling curve row.
  - `docs/evaluation.md` — update the Search evaluation deployment-curve summary, compiled/eager execution note, and panel exposure (`208..239` used; `RESERVE = 380..435` unexposed unless spent).
- **Absent/error states:** Incomplete 4-leg deals, missing replays, unverified allocations, or mismatched `compiled`/`placement`/`threads` fingerprints stay excluded from estimates and are listed verbatim by `summarize`; missing deals retry only via `etude queue --retry-failed` from the exact scoring commit and are joined with `--retry-run`.

## Boundaries & security

- **Budget & cost cap:** Cumulative `search_ladder` cap is **USD 20.00** (`$3.03` spent, **`$16.97` remaining**; below the repo `$25` ceiling). Target **`~$14–$17` incremental spend** (at or over the cap untrimmed; the heavy-tier trim below is the expected path, not a contingency) across Passes 1–3, leaving `$2–3.50` headroom for retries/overhead:
  - Pass 1 probe (6 shards, 2 deals): `~$0.50`
  - Pass 2 screen calibration (`192..207`, 16 deals, ~4 packed leases): `~$5.50–$7.00` (the `2.0 s` screen lease alone is `~3.2 h x $1.09 = ~$3.50`)
  - Pass 3 confirmation (`208..239`, 32 fresh unexposed deals, packed strictly by runtime tier): `~$8.00–$10.50` (heavy lease `~6.3 h = ~$6.90`, mid `~$1.90`, fast `~$1.20` at MTG-738 leg rates; the 32-deal heavy tier therefore probably does **not** fit — recompute from Pass 2's measured legs/hour before queueing; if post-Pass-2 remaining cap is `< $8.00`, trim the `2.0 s` confirmation panel cleanly to `208..231` [24 deals, `~$5.15`] so total spend stays strictly under `$20.00` without dropping any deployment or rung).
- **Etude operational limits:**
  - Wrap RunPod `etude queue`/`launch` with `doppler run -p manabot -c prd -- doppler run -p etude -c prd -- env -u ETUDE_SERVER_URL -u ETUDE_SERVER_KEY ...`. The saved SSH launcher on `mini-heart.local` requires an explicit `--source r2://manabot/jobs/search_ladder` for study state even though its delivery storage is `r2://manabot/jobs`.
  - Queue at most **1–2 shards per `etude queue` call** (Etude 0.5.3 5-min source-prep lease), packing 5–6 same-runtime shards onto each `rp-l40s-s6` lease (`$1.09/hr`).
  - Keep `max_hours_per_job >= 2.0` (`2.0` for probes and `raw`/`0.1s`/`0.5s` screens, `3.0` for `0.5s` confirms, `5.0` for `2.0s` screens, `8.5` for `2.0s` confirms).
  - Wait for each lease to settle before queueing the next so unspent `max_usd` reservations release; verify worker deadlines after admission so solo-rate cap math never truncates a shared run (quote/submit via `etude launch` if `etude queue` assigns a solo-rate deadline too short for the tier).
  - Run `summarize` / `calibrate` with `uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3'`.
  - Never run `etude.eval.worker` or GPU-sized workloads locally or on `mini-heart`.
- **Panel hygiene:** Calibrate strictly on `SCREEN` (`192..207`). Confirm strictly on fresh unexposed `208..239` (32 deals inside `CONFIRM`, avoiding MTG-739's `240..271` and MTG-794's `280..291`, `300..331`, `340..379`). Keep `RESERVE = 380..435` unexposed unless a conditional matched-time duel or promotion check specifically warrants a disjoint slice.
- **Security:** No auth, secrets, public API, or untrusted input changes (`lf security-review` not required). Keep Doppler credentials out of logs, stage files, and committed artifacts.

## What goes

- **Deleted:** The two historical `beta = 1.0` `w384l8` entries in `FROZEN` (`experiments/search_ladder.py`); replaced in-place by measured `beta = 0.02` rungs.
- **Exclusions:**
  - No new experiment file (`experiments/<name>.py`), protocol doc, or bespoke Etude GPU template.
  - No edits to `manabot/sim/search/flat_mirror.py`'s `beta = 1.0` library default (kept for MTG-720 parity) or `PUBLIC_MODULES`.
  - No redundant `raw vs raw` shards (in-match raw opponent seat is already validated within 0.3%).
  - No `mirror_tree` arms on `w384l8-g4` or at `0.1 s`/`2.0 s`, and no direct `flat_mirror` vs `mirror_tree` duel unless `mirror_tree@0.5s` (`beta = 0.02`) finishes within ~2 pp of or ahead of `flat_mirror@0.5s` on `w64` or `w384l8` screen.
  - Temporary stage JSON files stay untracked under `.lf/scratch/e76818/` (never committed).

## Passes

### Pass 1 — Harness prep & compiled-vs-eager L40S probe (de-risking pass)
1. **Local slice built and verified in `79dff18635`.** The harness declares all three deployments and warms both inference batch paths for compiled play before decision timing. Calibration and rung reporting share the mean band. CPU smoke verified 4/4 legs per arm. Six validated two-deal stage inputs are in `.lf/scratch/e76818/beta002-probe-*.json`.
2. Queue a 6-shard, 2-deal (`192`, `193`) packed probe on `rp-l40s-s6` (`flat_mirror`, `beta = 0.02`, vs `raw`, `max_hours=2.0`, `max_usd=1.00`): eager vs. compiled for each of `w64` (`budget=64`), `w384l8` (`budget=96`), and `w384l8-g4` (`budget=96`).
   - **Blocked before admission (2026-12-06).** With the explicit study source, Etude read the recorded state and rejected `etude launch --quote` because `RUNPOD_API_KEY` is absent from the saved SSH launcher's environment. Local Doppler has the key; the server does not forward it and headless Doppler on `mini-heart.local` cannot open its keyring. `etude server` also reported a stale scheduler loop and other work waiting. Restore command-scoped Doppler access and normal scheduler operation on that controller before re-quoting the `w384l8-g4` compiled stage, then submit the six saved stages. No probe runs were queued, no rental started, and no `FROZEN` entry changed.
3. Inspect via `summarize`: confirm 12/12 replay-verified deals and compare compiled vs. eager on the **warm second deal (`193`)** only — candidate-seat mean seconds/decision from `DealResult.times`. Deal `192` absorbs in-clock Inductor compiles (only one `B>=2` shape is warmed outside the clock) and their CPU bursts slow the eager co-tenants, so its mean measures compile stalls, not throughput; report its largest decision time per compiled shard separately as the stall a full screen would amortize. A `torch._dynamo` recompile-limit warning in a compiled worker log fails that deployment: past the limit Torch runs the frame eagerly while the fingerprint still says `compiled`.
   - **Gate:** If compiled CUDA passes cleanly on all 3 deployments and beats eager warm-deal mean decision latency by `>= 15%` on both `w384l8` deployments, commit `compiled=True` as the `L40S` default in `experiments/search_ladder.py` (updating tests) and run Passes 2–3 compiled. Otherwise keep `compiled=False` (eager parity) and record the compiled-probe numbers/failure mode in `search_program.md`.

### Pass 2 — Screen calibration (`192..207`, 16 deals) across all three deployments
Using Pass 1's chosen execution mode (`compiled` or `eager`) and Pass 1's observed ms/budget to set initial budget guesses:
Pack screens by latency tier, exactly as Pass 3 packs confirmation, so each frozen budget is calibrated under the co-tenant GPU load it will be confirmed under (a `0.5 s` shard calibrated beside raw shards and confirmed beside five other `0.5 s` shards would shift its observed seconds).
1. **Batch 2A (fast, 6 packed shards):** `raw vs native-v4` for all three deployments (3) + `flat@0.1s` vs `raw` for all three (3).
2. **Batch 2B (fast/tree, 5 packed shards):** `flat@0.1s` vs `native-v4` for all three (3) + `mirror_tree@0.5s` vs `raw` on `w64` and `w384l8` (2).
3. **Batch 2C (mid, 6 packed shards):** `flat@0.5s` vs both anchors for all three deployments.
4. Run `experiments.search_ladder calibrate` on every `vs raw` screen shard to get affine-calibrated integer budgets for `0.1 s`, `0.5 s`, and `2.0 s` (`flat_mirror`, plus `0.5 s` `mirror_tree` on `w64`/`w384l8`).
5. **Batch 2D (`2.0 s` screen, 6 packed shards on `rp-l40s-s6`, `max_hours=5.0`):** calibrated `flat@2.0s` vs anchors across all three deployments (2 shards each). If any `0.1 s` or `0.5 s` rung missed `[0.90, 1.10]` with a non-null `next_budget`, run one fast packed recalibration lease (`vs raw` + `vs native-v4`) so frozen budgets hit target cleanly (or converge via `calibrate`'s stopping rule).

### Pass 3 — Fresh unexposed confirmation panel (`208..239`, 32 deals)
Freeze calibrated budgets before submitting; never recalibrate from confirmation outcomes. Pack strictly by latency tier on `rp-l40s-s6`:
1. **Confirm Fast tier (`raw` + `flat@0.1s`, 9 shards across 2 packed leases, `max_hours=2.0`):** `raw vs native-v4` + `flat@0.1s` vs anchors for `w64`, `w384l8`, and `w384l8-g4`.
2. **Confirm Mid tier (`flat@0.5s`, 6 packed shards on 1 lease, `max_hours=3.0`):** `flat@0.5s` vs anchors for `w64`, `w384l8`, and `w384l8-g4`.
3. **Confirm Heavy tier (`flat@2.0s`, 6 packed shards on 1 lease, `max_hours=8.5`):** `flat@2.0s` vs anchors for `w64`, `w384l8`, and `w384l8-g4` on `208..239` (32 deals; trim to `208..231` [24 deals] only if remaining `search_ladder` cap after Steps 1–2 is `< $8.00`).
4. **Conditional direct duel (only if warranted):** If Pass 2 `mirror_tree@0.5s` (`beta = 0.02`) finishes within ~2 pp of or ahead of `flat_mirror@0.5s` vs `raw` on `w64` or `w384l8` and budget permits, run a matched-time `mirror_tree@0.5s` vs `flat_mirror@0.5s` confirmation duel on `208..239`.

### Pass 4 — Freeze budgets, report, ledger, docs, and verification
1. Replace `FROZEN` in `experiments/search_ladder.py` with the measured `beta = 0.02` screen rungs (carrying `screen`, `observed_seconds`, and `params={"beta": 0.02}`). Update `tests/eval/test_search_benchmark.py`.
2. Rewrite `experiments/reports/search_program.md` with the reader-first `beta = 0.02` scaling tables (`w64`, `w384l8`, `w384l8-g4`), compiled-vs-eager finding, calibration audit, gameplay/work diagnostics across compute budgets, exact Etude provenance, single `etude limits` spend line, and `<details>` archive of the historical `beta = 1.0` screen.
3. Append the verified curve row to `experiments/ledger.tsv` and update `docs/evaluation.md`.
4. Run targeted verification:
   - `uv run --no-sync python -m pytest tests/eval/test_search_benchmark.py tests/eval/test_experiment_files.py tests/test_package_boundaries.py -q`
   - `uv run --no-sync python -m experiments.search_ladder smoke --deals 1`
   - `uv run --no-sync ruff check manabot/eval/search_benchmark.py experiments/search_ladder.py tests/eval/test_search_benchmark.py`

## Reading the curves (fixed before scoring)

- **Primary estimate:** the fresh confirmation deals (`208..239`). 32 deals per deployment is under the 50-deal bar, so every confirmation number is labeled preliminary (`summarize` already does this below 64 deals).
- **Secondary pooled estimate:** where a rung's final screen shard ran at the frozen budget, also report screen + confirmation pooled (48 deals). This is sound for flat-mirror rungs because budgets are chosen from latency alone, never from scores; it does not apply to the `mirror_tree` entries, whose screen decides the duel.
- **Curve shape:** read each step (`0.1 − raw`, `0.5 − 0.1`, `2.0 − 0.5`) as a paired whole-deal difference on shared deals against the same anchor, not by comparing marginal intervals. Plot every rung at its observed mean seconds in that panel; `FROZEN.observed_seconds` is the screen launch's value.
- **Baselines:** `w384l8-g4`'s raw baseline is the `raw vs native-v4` shard on these TLA deals, not its ~70–71% TLA+FDN training-eval figure. The three curves stay deployment curves (checkpoint, update, seed and precision vary together).
- No verdict bar is set in advance; the report ends with a best-guess recommendation on which rung is worth its seconds.

## Review targets

Plan review (ml-review, before code). Each is checkable by the next pass:

1. `Timing.meets` is mean-band only and `docs/evaluation.md` / `search_program.md` describe rungs that way; a test shows a bimodal timing (mean in band, p95 > 1.25x target) reads `yes`.
2. The third deployment is registered as `w384l8-g4`; no tournament, stage file or report text calls it `w384l8-champion`, and the report no longer calls `w384l8` (u800) "the champion deployment".
3. Probe is 2 deals; the compiled-vs-eager decision cites warm-deal (`193`) means and the compiled worker logs' recompile-limit status.
4. All stage-file search arms carry explicit `params={"beta": 0.02}`; a test asserts `frozen_arm(d, t, a)` equals the arm its `screen` launch seated.
5. Screen leases are tier-packed like confirmation leases.
6. Pass 3's heavy-tier deal count is recomputed from measured Pass 2 legs/hour against `etude limits` before queueing; any trim uses the same deals (`208..231`) for all three deployments and both anchors.
7. The report follows "Reading the curves".

## Docs written (pre-implementation)

- `docs/evaluation.md` — updated `## Search evaluation` with the three standing deployments (`w64`, `w384l8`, `w384l8-g4`), a stage JSON example showing `compiled` and explicit `params={"beta": 0.02}`, off-clock `B=1` + `B=2` compiled warmup and `compiled` parity verification, tier-packed shared-GPU calibration, and mean-band-only rung compliance (`Timing.meets`, p95 reported as diagnostic). Panel exposure (`208..239`) and Pass 1 compiled-default outcome stay pending until Passes 1–4 complete.
- `experiments/README.md` — updated `### Search compute-scaling ladder` to match the three deployments, `compiled` and explicit `params` stage options, tier-packed calibration, and mean-band rung compliance.
- Implementation note surfaced while writing docs: `SearchDeployment(compiled=True)` / `Stage(compiled=True)` is CUDA-only (`search_eval_jobs` sets `execution["compiled"]` and `MANABOT_TORCH_COMPILE` only when `device == "cuda"`), so Pass 1 should reject `compiled=True` on non-CUDA deployments rather than silently ignoring it.
