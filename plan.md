# ExIt throughput and six-hour closed-deck trial on RTX PRO 6000

Optimize Search Expert Iteration, then compare pure RL, pure ExIt and hybrid ExIt over six active training hours at two starting points. Publish hourly raw strength and pairwise H2H on 64 held-out TLA deals per pairing. The total Etude cap is USD 25 including USD 0.98 already committed on `search_exit`. No recipe-size local training or neural eval.

## Locked comparison

- Use `flat_mirror`, 16 shared CRN worlds per offer, end-of-turn horizon (48-ply cap), acting beta 0.05, alpha 0.02, prior floor 0.01, `no_mana_payment` gate, automatic rollout mana, search probability 0.50, and student beta 0.10. Do not re-tune the teacher.
- `u400` is the pure TLA mid-ramp anchor `tla_w384l8_promotion/w384l8-qk@40902/out/policies/00000400-raw.safetensors`. `u1600` is the pinned late-stage anchor `g4_champion_credit/champion-u4000@65501/out/policies/00001600-raw.safetensors` used for the earlier timing. See `ANCHORS` in `experiments/search_exit.py` for exact identities.
- Seed 79101 for all arms. Compare on hourly checkpoints within their active-time bins, with no late substitute for a missing hour. Preserve the older L40S probe and its evidence.

## Completed implementation

- `420635c7a8` reused rollout vectors, skipped discarded root encodes and bounded rollout waves. 11 focused tests and the public API check passed.
- `7d74594a92` moved world sampling to Rust, made one search-forward readback, vectorized legal softmax and saved active-time milestones without changing learner identity. 10 focused tests passed, including native sampling and branch-seed parity. Full Rust validation is deferred to CI.
- `5ef5df2613` wired the five-cell probe, hourly cohorts and closed-deck readout. Six focused tests and a three-arm Gray Ogre training fixture passed. L40S was first busy and then out of stock. Two capped L40S submissions returned `server_request_timeout` with no admitted run at the final check.
- `4552fda74c` switched the runnable protocol to one RTX PRO 6000 Blackwell, with an isolated probe and six-arm declared placement of 72 GiB VRAM, 60 GiB RAM and 12 vCPUs. The two focused tests and Ruff passed. PR #913 merged and its merge commit `d91698ec5a` is already the workspace base.

## Pass 2 — Isolated Blackwell throughput probe

The December 8 steer supersedes the L40S rental plan. `rp-pro6000-s8` is quoted by RunPod at USD 2.69/h and has 16 vCPUs, 64 GB host RAM and 80 GiB usable VRAM. Etude confirmed USD 0.98 of USD 25.00 committed at 20:09 UTC. The first Blackwell quote was refused at the one-machine limit while e8ddbb's `tla_scene_program_compile/replay-blackwell@61003` was setting up. Wait briefly for that run to settle, then re-quote only the probe with the committed revision.

At 20:22 UTC the replay succeeded and Etude recorded zero of one machines in use. The pinned `4552fda74c` probe quoted USD 6.05 against its USD 6.10 cap, with RunPod stock available at USD 2.69/h. Offline `etude check` confirmed one probe and six training declarations with total training caps of USD 21.00.

The normal CLI launch then returned `server_request_timeout`. A fresh server read found no admitted run, so a single retry used `ServerClient.launch` with the same pinned request, `require_ceiling=True`, a fresh identical quote, and no optional report declaration. It also returned `server_request_timeout` from `/api/launch`. At 20:27:42 UTC Etude still listed no `throughput-opt` run and USD 0.98 of USD 25.00 committed. The rental remained available with zero of one in use. This isolates the blocker from pricing, capacity and the optional report declaration. The exact server stage remains unknown. Resume with a fresh status/quote once hosted Etude admission can accept the 17,269,825-byte frozen source archive. No need to re-run the passing local tests unless the launch source changes.

```sh
doppler run -p manabot -c prd -- uv run --no-sync etude launch experiments/search_exit.py --rent rp-pro6000-s8 --job throughput-opt --probe --quote
doppler run -p manabot -c prd -- uv run --no-sync etude launch experiments/search_exit.py --rent rp-pro6000-s8 --job throughput-opt --probe
doppler run -p manabot -c prd -- uv run --no-sync etude wait search_exit/throughput-opt@79101
```

The probe has a two-hour job window and USD 6.10 admission cap including expected rental overhead. It exits after one warmup and five timed updates, so settled cost should be much lower. If submission times out, check Etude status before considering any retry. Wait for run delivery and teardown. Pull per-cell wall labels/s, updates/h, peak process-tree RSS and CUDA reserve, GPU utilization, Dynamo recompiles, nonfinite steps, and phase timings. The L40S reference is 6.29 retained labels/wall-s and the comparison combines software and hardware effects. Aim for at least 2x, no timed recompiles or numerical failures, and fit below 10 GiB RSS and 12 GiB reserved VRAM. If below 1.8x or not safe to pack, inspect the bottleneck and replan before long training. Compare the three auto rollout sizes and update cadence before promoting defaults.

Read sealed cells with `doppler run -p manabot -c prd -- env PYTHONPATH=. uv run --no-sync python .lf/scratch/read-exit-probe.py`.

After the December 8 R2 source-staging deploy, the pinned `4552fda74c` launch was admitted at 22:50 UTC after a fresh USD 6.05 quote. The Blackwell probe is `search_exit/throughput-opt@79101` ([Etude run](https://server.etude.gg/runs/f6f576037b2f46dfb691317eae9faea5)). Wait for delivery and rental settlement before quoting the cohort.

## Pass 3 — One rental, six matched arms

Promote the verified stream and row size into defaults in `experiments/search_exit.py` and `manabot/training/loops/search_exit.py` where applicable. Quote `etude launch experiments/search_exit.py --cohort all --rent rp-pro6000-s8 --quote` after probe settlement. Require all six arms on one rental and a total commitment not exceeding USD 25. Expected six-hour training cost is about USD 16.15 before setup and delivery. Do not submit separately or infer safe packing from declarations alone. Monitor delivery, memory, active vs. wall time, learner cadence, label quality and discarded unsearched states.

## Pass 4 — Hourly held-out TLA scoring

Use hosted Etude GPU evaluation, 64 closed-deck deals (256 crossed games per pair), CUDA bf16. Score the two 0h anchors against native-v4, every hourly arm against native-v4, all three H2Hs per hour, and final arms against the anchor. Quote the grouped dollar-bounded rental against the remaining experiment cap. Verify complete crossed deals, no truncation/errors, and the exact checkpoint digests with `python -m experiments.search_exit --source ...`. Leave Value Lens and open-deck search out of this trial.

## Pass 5 — Findings and defaults

Update `experiments/reports/search_exit.md`, its `report()` metadata and `experiments/ledger.tsv` with actual spend and timing, the distinct hourly cohorts, and the implications for packing and teacher choice. State the hardware confound, seed limit and any missing data. Validate defaults and defer broad checks to CI.

Pass 2 status (23:22 UTC Dec 8): probe `throughput-opt@79101` running, 6 updates, ~$1.40, no delivery yet. A `etude wait` is running in the background (output in /private/tmp/claude-501/.../tasks/bpbua3bm6.output). Next: when delivered and rental settled, read cells via `.lf/scratch/read-exit-probe.py` (failed earlier with empty listing: fix the run address lookup) or `etude logs`; then Pass 3.

Pass 2 result (23:26 UTC): probe `throughput-opt@79101` finished `done: succeeded`, 6 updates, ~$1.52, attempt 1 of 1, phase run exit 0 (no errors in `etude logs`; logs show only setup/warnings, no probe cell metrics). `read-exit-probe.py` finds nothing: `RunListing.read(r2://manabot/jobs)` has 1.2M keys and none containing `search_exit`, so cell records are not in that bucket (yet?). Next: find where the cells live (try `etude fetch search_exit/throughput-opt@79101 <name>`, `etude reports`, or the server run page https://server.etude.gg/runs/f6f576037b2f46dfb691317eae9faea5), then read metrics and decide Pass 3 packing.

Pass 2 finding (23:31 UTC Dec 8): the Blackwell probe's records were never delivered. `etude fetch` says "latest attempt has not delivered its files yet", and the search_exit/ listing in r2://manabot/jobs is empty. The machine log shows four `Etude Server: operation deadline reached; remote outcome unconfirmed` entries between 22:54 and 23:22, then worker exit 0 and machine deletion at 23:25. The run phase succeeded, but the cells were lost with the machine, so no labels/s, RSS or VRAM figure exists. Committed: ~$2.53 of $25.00. A relaunch of `throughput-opt` quotes as "finished" (same job name and seed). Next: relaunch under a fresh job name (e.g. `throughput-opt2`, needs a PROBE job-name edit in experiments/search_exit.py) or `etude continue`, capped near $6, and watch that delivery completes before the machine is deleted. Then read cells and decide Pass 3 packing.

Pass 4 correction (23:35 UTC Dec 8): the original probe `throughput-opt@79101` DID deliver; the reader just needs both Doppler configs (`doppler run -p manabot -c prd -- doppler run -p loopflow -c prd -- env PYTHONPATH=. uv run --no-sync python .lf/scratch/read-exit-probe.py`; canonical R2 is loopflow/prd). The relaunch `throughput-opt2` was cancelled at $0.00; the rename commit is harmless but can be reverted to `throughput-opt` (probe job name in experiments/search_exit.py, tests, README).
Blackwell cells (retained labels/wall-s; L40S ref 6.29): u1 warmup 5.1; u2 9.6 (1.53x); u3 10.4 (1.65x, 1 recompile); u4 10.7 (1.71x, 1024 fwd rows); u5 14.1 (2.24x, 128 games, 1024 rows, RSS 5.5 GB, VRAM 9.55 GB); u6 14.0 (2.23x, 256 games, 2048 rows, RSS 6.9 GB, VRAM 12.41 GB = 11.56 GiB). No nonfinite steps, no timed recompiles in u5/u6. GPU mean util only ~15%: bound by CPU/engine step + forward waits. 2x target met at 128 and 256 games; 128 games is as fast as 256 with 2 GB less VRAM -> promote the 128-game shape; 256 only just fits 12 GiB. Next: Pass 3 promote 128-game default, quote --cohort all.

Pass 4 result: promoted `search_streams` default 64 -> 128 (commit "Default ExIt collection to 128 search streams"); reverted the opt2 rename. `etude launch --cohort all --rent rp-pro6000-s8 --quote` failed with `quote_unavailable: max_usd 3.50 does not cover the requested rental at $2.69/hour` (and trying `max_usd=17.00` / `22.40` also failed).

Pass 4 root cause (found in built concept review): Etude **does** support shared-rental cost accounting (`group_shares` / `shared_limits` in `etude/launch/scheduler/costs.py`). The quote failed because `rp-pro6000-s8` has 64 GB host RAM with Etude's 10% headroom (`_RAM_HEADROOM = 0.10` → **`57.6 GiB` usable RAM**). `TRAINING_RESOURCES = Resources(vram_gb=12, ram_gb=10, vcpus=2)` asked for `60 GiB > 57.6 GiB`, so only **5** arms fit, pushing the per-arm share to `(7.5 + 0.25) × $2.69 / 5 = $4.17 > $3.50`. Trying `max_usd=17.00` caused `advance.py:plan_spend` to admit only 1 job under the `$25` ceiling, quoting a solo rental (`$20.85 > $17.00`). With `ram_gb=9` (`6 × 9 = 54.0 <= 57.6 GiB`; probe measured 5.12 GiB RSS peak at 128 streams), Etude's `quote_new_rental` places all **6** arms on one Blackwell at **`$3.4746/arm`** (`$20.85` total).

## Review targets

- **Fix Blackwell 6-arm packing and test against Etude usable capacity (`experiments/search_exit.py`, `tests/eval/test_search_exit_eval.py`):** Change `TRAINING_RESOURCES` from `ram_gb=10` to `ram_gb=9` (`Resources(vram_gb=12, ram_gb=9, vcpus=2)` or `tla_trophy.DEFAULT_TRAINING_RESOURCES` at `10/9/2`), set `TRAINING_MAX_USD = Decimal("3.60")` (`6 × $3.60 = $21.60`; `$2.53 + $21.60 = $24.13 <= $25.00`, covering `rp-pro6000-s8`'s full `$2.75/h` ceiling), replace the raw `<= 64` RAM assertion in `test_training_cohorts_bind_distinct_anchors_and_fit_one_blackwell` with an assertion against Etude's `effective_capacity` / `quote_new_rental`, and confirm `etude launch experiments/search_exit.py --cohort all --rent rp-pro6000-s8 --quote` places all 6 arms on one Blackwell under `$25`.
- **Promote `search_streams=128` at the loop layer and reconcile `batch_roots` (`manabot/training/loops/search_exit.py`, `experiments/search_exit.py`, `docs/training-loop.md`):** Update `SearchExit.search_streams` default from `64` to `128` (and matching doc example) so the single-source-of-truth default matches the verified Blackwell probe winner, and align or explicitly document `batch_roots` relative to the ~3,925-label 128-stream cohort floor.
- **Verify Pass 4 eval funding and throughput before launch (`experiments/search_exit.py`):** Re-size `RAW_SHARD_USD` (currently `$0.25`, below Blackwell's `$0.6725` startup reserve for a single tournament and giving only 63 min compute for 20,480 eager single-worker games across 14 grouped tournaments) and verify via `--quote` after training settles (`~$4.97` remaining under `$25`) that the grouped evaluation fits in one funded rental (evaluating `workers=2` or L40S if stocked).

## Deferred findings

- Add `_sample_closed_deck_worlds` to `VectorEnv` in `managym/__init__.pyi` for typing-stub parity with `_active_observation_rows` and `_load_slots_unencoded`.
- Separate outcome (post-trial if ExIt beats pure RL): attack the solo 14.7% GPU-utilization bottleneck revealed by `throughput-opt@79101` (`prepare` = 21.3% of wall time at 128 streams and > `cuda_model` at 256 streams, tail-drain across generations, and encoding newly terminated rollout branches).

- Pass 4 status (~00:20 UTC): all six `search_exit` arms (seed 79101) reached `running` on rp-pro6000-s8-a2e2e07ee4f1, 1 of 1 attempts, no delivery confirmed yet (1.1 min). RSS/Jetsam still unchecked.
- Pass 4 incident & fix (00:38–01:03 UTC Dec 9):
  - `u400-exit-pure@79101` and `u400-exit-hybrid@79101` failed at u1 with `_managym.PyAgentError: permanent cannot be tapped for waterbend` inside `rollout_values` under `_rollout_mana_payment="auto"` on a resolution `Payment` with `help: {waterbend: 2}`. Root cause: `automatic_payment_action` (`managym/src/flow/mana.rs:5038`) only ordered mana abilities before waterbend taps when `suspended_decision.is_none()` (announced costs), omitting committed resolution `Decision::Payment(progress)` with `progress.waterbends()`. Fixed in `managym/src/flow/mana.rs` and added regression test `automatic_resolution_waterbend_activates_mana_before_tapping_creatures` in `managym/src/flow/decision.rs` (reproduced exact error before fix; passes with `payment_tests` + `manual_payment` after fix).
  - `rp-pro6000-s8-a2e2e07ee4f1` only got `3917s` (`1.09h`, deadline `01:21:43 UTC`) because `c8d1919bd1` left `max_hours=7.5` instead of `max_hours=None` (dollar-only pooled pattern verified on `tla_scene_stabilized`). Cancelled the remaining four `79101` arms at `00:41 UTC` (pod deleted; committed spend `~$3.66` of `$25.00`).
  - Switched `experiments/search_exit.py` to `SEED = 79102` (keeping `PROBE_SEED = 79101`), `max_hours = None`, `TRAINING_MAX_USD = Decimal("3.15")`, and `RAW_SHARD_USD = Decimal("0.30")`. Committed & pushed `39cbecf222`. Live `--quote` on `rp-pro6000-s8` confirmed all 6 arms pack onto 1 Blackwell at `$18.90` total (`~$22.56 <= $25.00`) for `7.03 hours`.
  - Launched all 6 `79102` runs at `01:08 UTC Dec 9`; all 6 are running together on **`rp-pro6000-s8-b9f04cba5f4d`** (`shared by 6 runs`) with live `phase setup: started; deadline=2026-12-09T08:00:46+00:00` (~6.84h wall clock for 6.00h active training; committed `~$22.56 <= $25.00`):
    - `u400-pure-rl@79102`: https://server.etude.gg/runs/7f1674f856bb477994872ca3d47d3804
    - `u400-exit-pure@79102`: https://server.etude.gg/runs/5a69c54444e34e3d98dbcd6a0246cc4d
    - `u400-exit-hybrid@79102`: https://server.etude.gg/runs/922c337151cc467488dd1c88cc7bdb6e
    - `u1600-pure-rl@79102`: https://server.etude.gg/runs/f753bb3bd7e74902b453c0770ccfcb19
    - `u1600-exit-pure@79102`: https://server.etude.gg/runs/34de28f78a2c4536bcdb8cff50570bf7
    - `u1600-exit-hybrid@79102`: https://server.etude.gg/runs/88ad0d89e7054e42b7306f1f34ebee61

Pass 5 finding (06:15 UTC Dec 9): all four `79102` ExIt arms failed in `rollout_values` (`step_into_buffers`, auto rollout mana) with `PyAgentError: empty non-terminal action space: Waterbend` at updates 3/17/18/25. Only the two pure-RL arms still run (u400 at update ~752, u1600 ~633). Failing state: a committed `Pay` for an Aura's waterbend activation (`mana_cost` generic 5, `help: {waterbend: 5}`, `source: Permanent 23`, ability Move Attached→Library) where auto payment reaches no legal Waterbend action. Likely the mana.rs auto-payment path (after 39cbecf222) either commits to an unaffordable waterbend activation or lacks a tap-creature/mana option. Next: reproduce in managym/src/flow/decision.rs tests (aura with waterbend activation, 5 owed, few untapped creatures/lands), fix so the activation is not offered unless payable or the payment can complete, rerun focused cargo tests, then relaunch the four ExIt arms (check `etude limits` for remaining budget; ~$22.56 was committed for six arms; pure-RL arms continue).
