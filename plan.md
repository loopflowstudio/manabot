# MTG-785: Screen Transformer Scene width-depth and program-depth allocation vs v11 on Colab G4

## Outcome & demo

Add minimal, backward-compatible `program_depth` and `mlp_mult` knobs to the private Torch Scene policy, run a 7-arm exploratory allocation sweep (6 modernized-Transformer `card_frames=False` Scene arms vs standing `v11 tla-v3 w384l8`) on the live shared Colab G4 Blackwell (`--rent colab-g4-s8`, USD 20 cap), score held-out TLA (`held_out_deal(0..63)`) and FDN zero-shot on top arms, and publish a reasoned best-guess architecture recommendation for a 4,000-update Transformer Scene frontier run in `experiments/reports/tla_scene_allocation.md` and `experiments/ledger.tsv`.

**Headless acceptance check (Pass 1 — ready to queue before 1:00 PM PST on 2026-12-05):**
```sh
uv run --extra dev --extra artifacts --extra evaluation python -m pytest -q \
  tests/model/test_scene_checkpoint.py \
  tests/model/test_scene_programs.py \
  tests/model/test_scene_multiplicity.py \
  tests/training/test_scene_self_play.py \
  tests/eval/test_tla_scene_allocation.py \
  tests/test_public_api_contract.py \
  tests/test_package_boundaries.py
uv run python scripts/public_api.py check
uv run --extra artifacts --extra evaluation etude check experiments/tla_scene_allocation.py
```
Plus a 1-update local CPU smoke of `scene-w384l8-p6-m4` via `uv run etude train` into a temporary `ETUDE_TRACK_DIR` confirming checkpoint export and reopening. Resume the same reduced fixture to update two with the saved learner and collector. Verify the paid job configs (including their cadence at update five), then follow the budget and placement check below.

## Source of truth & affected surfaces

The stacked MTG-737 study establishes the rotary Transformer with `card_frames=False` as the Scene default. Its [2×2 report](../../experiments/reports/tla_scene_encoder_2x2.md) records the TLA and FDN evidence for that choice, including the unscored TLA deal 40939. This sweep takes that encoder as given and tests how to allocate capacity against v11.

### 1. Backward-compatible Scene architecture knobs (private Torch Scene only)
- `manabot/scene/config.py`: add `program_depth: int = 2` and `mlp_mult: int | None = None` to `SceneConfig`.
  - Validate `program_depth >= 1`, `program_depth == 2` when `encoder != "transformer"` (prevents silent no-ops on GRU), and `mlp_mult is None or mlp_mult >= 1`.
- `manabot/backends/torch/scene_policy.py`:
  - `SceneBlock.__init__(self, width: int, heads: int, *, mlp_mult: int | None = None)`: compute `mlp_width = (heads if mlp_mult is None else mlp_mult) * width`. `mlp_mult=None` preserves exact `heads * width` shapes and initialization RNG order.
  - `ScenePolicy.__init__(..., program_depth: int = 2, mlp_mult: int | None = None, ...)`: store both in `self.config`, instantiate `program_depth` `ProgramBlock` layers when `encoder == "transformer"`, and pass `mlp_mult=mlp_mult` to each `SceneBlock`. Defaults (`program_depth=2, mlp_mult=None`) are byte-identical to existing `ScenePolicy`.
- `manabot/backends/torch/runtime.py`: forward `program_depth=config.program_depth` and `mlp_mult=config.mlp_mult` in `create_scene_policy`.
- `manabot/scene/checkpoint.py`:
  - `scene_architecture(model)` already unpacks `**asdict(model)`, so new checkpoints explicitly serialize `program_depth` and `mlp_mult` in both `hypers["agent_hypers"]` and `architecture`.
  - `read_scene_checkpoint(path, record)`: backfill `("program_depth", 2)` and `("mlp_mult", None)` only when absent from **both** `architecture` and `model_hypers` (`# compatibility: remove in 0.4.0 (scene-program-depth-mlp-mult)`), and explicitly reject one-sided presence, even when the supplied value equals the dataclass default. Validate agreement before filling missing fields. Exercise both directions on both keys, disagreement, old GRU and rotary Transformer reopening, and old stock Transformer refusal.
  - Preserve the training-input digest of the old default computation. In the payload hashed by `training_input`, omit the new dimensions at their historical effective values and bind every changed dimension. Keep new portable checkpoint receipts explicit. Prove a pre-change continuation admits at the old shape, rejects changed depth/FFN, and a custom-shape run saves and resumes. The full Etude continuation owns optimizer, RNG, collector, and update clock. Keep that state if later extending to u4000. A raw policy milestone supports scoring only on the existing Scene path.
  - `restore_scene_policy` (`manabot/backends/torch/checkpoint.py`) already passes `**asdict(checkpoint.model)` and needs no edit.
- `manabot/README.md` and `docs/engine.md`: document `program_depth`, `mlp_mult`, checkpoint backfill/validation, and `training_input` continuation behavior (written ahead of implementation).
- **Public API & boundaries**: `manabot/scene/*` and `manabot/backends/torch/scene_policy.py` are internal (outside `PUBLIC_MODULES` in `scripts/public_api.py`). No published API changes and no `managym/` Rust changes.

### 2. Exploratory 7-arm sweep (`experiments/tla_scene_allocation.py`)
- **Shared settings across all 7 arms** (derive from the standing `tla_trophy.settings` once, including its learning object and deck source). Build validated Scene settings with the actual arm dimensions and `checkpoint_learner=False`. Copying an already-resolved v11 setting carries its `True` value into Scene, which fails validation at self-play entry. Set `combat_probe_every=0` in all seven job configs. The inherited default of 5 reads v11 layout columns on u5 and the one-update smoke cannot catch it. Compare the resolved settings before queueing.
  - Population: `tla_trophy.playable("train")` (7,859 closed-decklist TLA trophy pools), `inputs=(tla_trophy.corpus_input(),)`.
  - Schedule & learning: `DampedPolicyLearning(gradient="damped_policy", iteration_schedule=IterationSchedule(steps=4000, reference_steps=10_000), tau_scale=0.1, advantage_quantile=0.75, min_advantage=0.01, minibatch_rows=256, epochs=1, logit_z_loss=1e-4, ema=0.999)` — matches `tla-v3` LARGE so winners continue straight to u4000+.
  - Rollout & checkpoints: `streams=256`, `transitions=64` (`1` on CPU smoke), `updates=400`, `checkpoint_every=50` in the candidate cohort, `checkpoint_weights="raw"`, `seed=40902`, `workers=1`, `threads=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `batch_closure="complete-games"`, `precision="bf16"` on CUDA (`"float32"` on CPU).
  - Row limits: `rows=256` for Scene (`collection_rows=256, bootstrap_rows=256, learner_rows=256`); `rows=512` for v11 (`bootstrap_rows=512, learner_rows=512, collection_rows=None`, delegating directly to `manabot.recipes.tla_trophy.settings`).
  - Error guards: `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True, unreadable_threshold=0.01 if scene else 0)`.
  - Budget & rental: one stored USD 20 ceiling for training **and** scoring. Candidate jobs have up to four attempts under a cumulative per-job cap, with a grouped `max_hours` of at most three hours. The 4,000-step learning schedule is unchanged.
- **7 arms** (all Scene arms use `encoder="transformer"`, `card_frames=False`, and `validate_training_model` head-width alignment):
  1. `scene-w160l8-p2`: width=160, heads=5 (d=32), depth=8, program_depth=2, mlp_mult=None (FFN 800)
  2. `scene-w160l8-p6`: width=160, heads=5 (d=32), depth=8, program_depth=6, mlp_mult=None (FFN 800)
  3. `scene-w160l12-p4`: width=160, heads=5 (d=32), depth=12, program_depth=4, mlp_mult=None (FFN 800)
  4. `scene-w256l8-p4`: width=256, heads=4 (d=64), depth=8, program_depth=4, mlp_mult=4 (FFN 1024)
  5. `scene-w384l8-p2-m4`: width=384, heads=6 (d=64), depth=8, program_depth=2, mlp_mult=4 (FFN 1536)
  6. `scene-w384l8-p6-m4`: width=384, heads=6 (d=64), depth=8, program_depth=6, mlp_mult=4 (FFN 1536)
  7. `v11-w384l8-control`: standing `v11 tla-v3` (`stabilized_w384l8`: width=384, heads=6, depth=8, FFN 1536, epochs=1)
- **Fast in-setup CUDA BF16 parity check** (no separate pre-smoke GPU rental):
  - Appended to each job's `setup` via `uv run --no-sync python -c 'from experiments.tla_scene_allocation import verify_cuda_parity; verify_cuda_parity("<arm>")'` (no `--with pytest` download needed).
  - For each Scene arm: verifies CUDA BF16 availability, `not torch.backends.cudnn.allow_tf32`, `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` with that arm's exact `SceneConfig` (exercising both d=32->40 and d=64->72 padded `multiplicity_keys` and multi-length jagged `ProgramBlock` stacks), cold/partial/warm collection-vs-learner parity (full + regrouped subset) before and after one fused Adam step (CUDA BF16 `atol=2e-3` except the regrouped critic, which uses `1e-2` and logs both groupings against float32), finite non-zero gradients on first and last `ProgramBlock` and `SceneBlock` layers, and checkpoint round-trip.
  - For `v11-w384l8-control`: exercise a small batch through the actual standing collector and learner under CUDA BF16 at fixed weights, compare legal log probabilities and values under the same full and regrouped rule, and log capability for every arm. For Scene, reuse the existing collection/learner parity fixture or its shared assertion with arm dimensions. Keep one parity implementation for both the fixture and setup. Enter runtime BF16 scope before asserting the cuDNN TF32 setting. Preserve multiplicity, legal-slot order, and zero-initialized message gradient tests.
- **Evaluation & report (`eval_jobs`, `report`)**:
  - `TLA_DEALS = tuple(held_out_deal(i, precision="bf16") for i in range(64))` (verified disjoint from training pools); `FDN_DEALS` = 64 frozen FDN deals in `bf16`. Set the pairing timeout to 300 seconds in both arenas, use two replay workers and select CUDA in the batch callback. Pass 300 seconds into the actual pairing (the shared converter sets 120), omit inherited CPU overrides, and fingerprint timeout, precision, writer/scorer inputs and corpus in the evaluation environment. A timeout is still possible. TLA positions use the unfiltered split; FDN uses the frozen filtered sequence. Check both through the batch callback. Certify the TLA panel against this roster before scoring.
  - Choose one stage per quote with `experiments/tla_scene_allocation_scoring.json` (absence selects the primary stage). Etude 0.5.3 otherwise groups compatible jobs and sums their reservations before checking the cap. Stages in priority order:
    1. `equal-time`: use positive-update raw receipts from the requested cohort. Select one checkpoint per arm at or below the minimum last active training time and print actual times, updates and undershoot. If an arm has no eligible trained save, mark the affected comparison unavailable. Preserve partial milestones from a capped run. Play all 7 arms vs `native-v4`, all 6 Scene arms vs `v11-w384l8-control`, and all 15 Scene-vs-Scene pairs (64 deals each).
    2. `equal-update`: highest positive raw milestone in the intersection of all seven sets (u400 if all complete); plays the same 28 pairings (64 deals each; Etude deduplicates matches shared with `equal-time`).
    3. `trajectory-native`: common milestones (`u100, u200, u300, u400`) vs `native-v4` on `held_out_deal(0..31)` (32 deals) to inspect scaling slopes toward u4000.
    4. `fdn-top`: 64 frozen FDN deals on the 2–3 Scene finalists and v11 at their TLA equal-time raw checkpoint hashes, vs `native-v4` and pairwise H2H. Record the selection and rationale after TLA without changing the source identity of the already-played TLA environment (e.g. pin selection in a separate schedule input).
  - `report()`: core overview health panels first (`*ML` — losses, numerical stability counters, gradient norms, relative parameter change, behavior log-ratio, clip fraction), followed by grouped Scene per-module parameter and gradient norm panels (`transformer`, `program_norm`, `blocks`, `words`, `score`, `value`), plus `PERF`.

## Boundaries & security

- **Development host memory**: keep local work to focused tests and a 2-stream, 16-row, 1-transition CPU smoke (measured peak RSS 8.23 GiB at u1 and 3.99 GiB on the u2 resume). No multi-worker local eval sweeps after the MacBook load incident. Full 256-stream training runs on rented Colab G4 Blackwell, which is also the first choice for scoring. If heavy CPU scoring is needed after training, use mini or one worker.
- **Remote GPU memory & lease**: Colab G4 Blackwell (`colab-g4-s8-1fbbb017ce74`, 95 GiB VRAM, lease until `2026-12-06 13:43 UTC`). Projected total VRAM across all 6 Scene arms (~3–11 GiB each) + `v11-w384l8-control` (~7.3 GiB) + 1 existing G4 slot (~7.3 GiB) is ~44–57 GiB / 95 GiB (planning estimate). To fit a full 15h window on the named lease, startup and training must begin in time. Queue submission does not start the training clock.
- **Rental procedure**: use Etude 0.5.3 with the project dependencies (e.g. `uv run --extra artifacts --extra evaluation --with etude-sdk==0.5.3 etude`). Confirm `limits` still shows the stored USD 20 ceiling for `tla_scene_allocation`. Use `launch experiments/tla_scene_allocation.py --rent rp-pro6000-s8 --source r2://manabot/jobs/tla_scene_allocation --quote --training-hours <hours>`. The selected Etude server requires the explicit experiment-scoped source. Use the same source and hours when submitting. Confirm the same host and actual deadlines for all seven runs.
- **Candidate budget and placement.** Use a grouped `launch` on `rp-pro6000-s8` with the approved per-arm gate, never the solo-priced asynchronous `queue`. Quote up to three hours for all seven arms. Slotted caps include a 15-minute startup allowance at USD 2.75/hour and round up to cents. The three-hour cohort caps training at USD 8.96, leaving USD 4 for scoring only if the prior commitment is at most USD 7.04. Keep a fresh quote, verify actual placement and deadlines, and preserve all positive raw milestones even if an arm stops before u400.
- The shared template can serve two G4s. Verify the machine ID and actual co-tenancy before treating results as same-host timing. Queue placement is a scheduler decision. Preserve the original exact-machine constraint and surface any split with the affected timings; do not move other runs. Compare warm windows at matched occupancy where available and distinguish wall time from collection + learning seconds.
- **Security**: internal model/experiment code only; no auth, secrets, outbound services, or untrusted input changes (`lf security-review` not required).

## What goes

- Nothing deleted.
- Exclusions: no `managym/` Rust changes, no published API changes, no bespoke Etude on-demand template, no separate pre-smoke GPU rental before queueing onto `colab-g4-s8`, no rigid frozen switch bars.

## Status

The model and experiment declaration slices are built, and the local smoke resumed to u2. Etude admitted the original seven jobs from `d753675b26cf` at 11.8 h each (USD 11.83 quoted, USD 15.96 initially committed). The w160l8 pair ran on `1fbbb017ce74` and the other five on `5424c0e0f69b`. The CUDA gate stopped w160l8-p6, w256l8-p4 and w384l8-p6-m4 in setup. Each exceeded the critic tolerance at the same retained row only after regrouping. The other four passed setup but were lost in the launcher outage. The original cohort has no comparable strength results. See the [launch and parity evidence](../../experiments/reports/tla_scene_allocation.md#cuda-bf16-setup-results).

The CPU critic reduction is repaired and the scoring roster is explicit.
The Blackwell probe could not be quoted because the Etude launcher was
unreachable. The four paid-policy headers and three Scene learner-state
headers establish that the paid and repaired revisions use different card
worlds and training-input catalogs. A four-arm partial screen at the paid
engine was selected before the outage ended the
original cohort. The 21:29 UTC storage read still showed only u0 raw milestones.
At 22:39 UTC only the control had a positive raw milestone (u100). The scorer
has been checked locally on the paid source and native engine, but launcher SSH
timed out and no remote scoring ran. See the
[availability and runtime receipts](../../experiments/reports/tla_scene_allocation.md#paid-scorer-verification-and-checkpoint-availability).

Only the seven fresh run addresses are pinned for scoring. Etude admitted
all seven at 06:18 UTC from `efec347c4326` and placed them on
`rp-pro6000-s8-963915a63b69`, rented through 10:28 UTC. Six gates passed and
six learners reached u1–u3. The w384l8-p2-m4 arm failed its regrouped critic
gate before Adam. The queue priced the first attempt at the solo rate, despite the grouped
quote. The 06:57 deadline ended individual attempts, not the cohort. At 07:00
UTC all six passing runs were on attempt two, v11 had a 07:25:39 worker
deadline, R2 had no positive replacement raw milestone and Etude still held
about USD 13.95 of USD 20. The three-hour u400 quote was refused while these
jobs were active. Read closure, raw milestones and cost before revisiting the
u400 quote. Assumptions 22 and 23 remain unapproved. See the
[replacement receipts](../../experiments/reports/tla_scene_allocation.md#runpod-blackwell-placement).

## Review targets

Built review at `3da93c6ca9`. The [review page](concept-review.html) records the evidence. The gate rule is built and passes on CPU. The grouped u400 declaration is in place and should stay unlaunched. The targets below replace both earlier targets.

Live read at 07:04–07:06 UTC on December 6: the six `-critic-fix@40902` learners are running on `rp-pro6000-s8-963915a63b69`, attempt 2 of 4, at u61, u53, u50, u50, u36 (w384l8-p6-m4) and u73 (v11). Update counts continued across the attempt boundary, so attempts resume. Each run shows about USD 0.31, the grouped share. Pace is roughly 30–70 s/update. Estimate: attempt four ends near 08:25 UTC with every arm past u100. `limits` shows about USD 13.95 of USD 20 committed.

1. **Score the cohort that trained.** `experiments/tla_scene_allocation_scoring.json` pins seven `-u400` addresses that were never launched.
   - Read closure with `etude status` (it answers again). Keep every positive raw milestone. This cohort saves every 100 updates.
   - Confirm the Blackwell is released when the last attempt ends. Idling to the 10:28 UTC rental deadline costs about USD 5.4. Terminate it only if no other Task holds a slot.
   - Pin the six `-critic-fix@40902` addresses that have a trained milestone, without w384l8-p2-m4. Score `equal-time` first under the USD 4 reserve, then `equal-update` and `trajectory-native` if money remains.
   - Launch scoring from `efec347c4326` plus a one-file roster pin, not from `HEAD`. `HEAD` merged main and its card world differs from the one these checkpoints bind.
   - Report a six-arm partial screen. State that the w384 program-depth contrast (p2 vs p6) is unavailable, and give per-arm source, host, active time, undershoot and the settled bill.
   Reading six arms instead of seven needs a person's agreement (assumption 26). The scoring spend is inside the approved ceiling.
2. **Do not launch the seven-arm `-u400` rerun under USD 20.** It needs USD 8.96 plus USD 4 for scoring against about USD 10.5 left in the best case. At the observed pace three hours buys u150–u360, not u400. Six of its arms duplicate live learners. Keep the declaration only as a fallback if the live cohort delivers no trained milestone.
3. **Done — a diagnostic cannot stop an arm.** `3441b5b637` reports an unavailable float32 reference and continues into the required BF16 comparisons. The CPU regression forces the reference forward to raise and verifies regrouped checks after Adam. The paid cohort does not use this change.

## Deferred findings

- `ValueProjection` in `manabot/backends/torch/scene_policy.py` changes a production forward to move a float32 summation-order difference from 1.43e-6 under a 1e-6 absolute limit. The six live learners were launched with it, so leave it until this cohort is read. Then restore `nn.Linear` and set the CPU limit at `1e-5`. The weight and bias keys are the same either way.
- MTG-744 owns the same critic discrepancy for the GRU at w160l8 and is idle at sync with no PR. Its L4 receipts show single BF16 steps (0.00390625). Close it with the rounding explanation or fold it into target 1. The diff here does not touch the GRU path.
- Etude's asynchronous `queue` bills grouped shares but sets each attempt's deadline at the solo price, so a cohort re-runs setup every 37 minutes. Attempts resume. Fix in Etude with a small PR.
- The seventh arm, w384l8-p2-m4, is unbought. Decide after the six-arm equal-time table. If bought, train that one arm from the paid source plus the gate commit in a shared slot and compare at equal updates.
- The `-u400` suffix and `SCREEN_UPDATES = 400` name an endpoint the three-hour window does not reach. Delete the declaration after the live six are scored, or rename it if a rerun is approved with a ceiling near USD 25.
- The swapped-row gate test is synthetic (0.06 gap). The fixture's 0.048 minimum gap is measured, not asserted. Read the float32 print on the next real gate.
- Independent training seeds require a separately budgeted replication. This screen estimates variation across held-out deals conditional on seed 40902. Defer replication until the observed strength and cost identify a comparison worth repeating.

## Passes

1. **Done — model knobs, checkpoint admission and CPU parity** (`94a77e0a40`): default tensors and the w160l8 input hash unchanged; legacy admission and custom u1→u2 resume pass.
2. **Done — declarations, CLI smoke and G4 submission** (`bef3067087`, `275ba4399d`): seven jobs admitted from `d753675b26cf` at 11.8 h each, split across `1fbbb017ce74` (w160l8 pair) and `5424c0e0f69b` (other five).
3. **Done — CUDA gate read** (`f97a86a0af`, reviewed in `0ac456f0c6`): w160l8-p6, w256l8-p4 and w384l8-p6-m4 failed the critic tolerance at retained row 8 after regrouping, before Adam; four arms train. The pass set out to isolate the error on Blackwell and did not: it changed only the report and scratch notes, with no fixed-weight repro and no new test receipt.
4. **Done — CPU critic and cohort selection** (`162c1b95c7`, `3238f5e6f3`): reproduced the scalar GEMM mismatch, passed the original CPU gate, made partial scoring and retry pins explicit, and selected the four paid learners. Blackwell parity is deferred (SSH timeout before a quote). `uv run --no-sync python scripts/verify_plan.py run --base 3b5d5550cb9a441e9504983be1cf4ab4587c4e74` passed 255 tests in 248.161 s, including the setup gates. The independent CPU parity and multiplicity selection passed 18 tests in 97.65 s, and the scoring and package boundary selection passed 55 tests in 52.15 s. The public API check, probe declaration check and Ruff passed.
5. **Done — paid scorer declaration and local runtime check** (`743269d643`): pinned the four runs to the paid source, verified the source, card and heuristic digests and both 64-deal schedules on an isolated native rebuild, and confirmed the launch declares no new learners. `uv run --no-sync python scripts/verify_plan.py run --base 7eba7e01bdd739f1e5691118fa1a76798ed9cd55` passed 243 tests in 29.918 s, including CPU setup parity. Package boundaries passed 51 tests in 27.94 s. The public API and Ruff checks passed. The paid Blackwell and actual scoring-worker receipts remain unverified.

6. **Done — replacement declaration** (`5f12b0574e`, checks in `c6df51f063`): the original Scene runs delivered no positive raw milestones. Pin seven fresh `-critic-fix` addresses with four attempts per arm. All 8 allocation and 51 package-boundary tests passed in bounded invocations, as did the public API, Etude declaration and Ruff checks. The full verifier receipt remains deferred to CI.

7. **Done — RunPod preflight** (`efec347c43`): Etude priced seven co-located 3.9 h slots at USD 11.16 including startup and rejected the USD 0.50 solo probe. No rental, CUDA parity or strength result. The standalone gate was superseded by the seven per-job setup gates.

8. **Done — replacement queue and placement** (`373226fe99`): seven arms on one RunPod Blackwell at USD 11.16 quoted. The exact-checkout paid declaration test passed in 97.04 s, and the public API check, Ruff and `git diff --check` passed. The diff verifier was interrupted during a redundant native rebuild, deferring the full integration receipt to CI.
9. **Done — replan** (`a809a0ed7a`, `f8ac73e11d`): all previously failed shapes passed on another source and the roundoff trace did not implicate the scalar GEMM or printing cache. The asynchronous queue priced deadlines at the solo rate.
10. **Done — shared parity rule and u400 declaration** (`3da93c6ca9`, base `90a91ffab8`): eight allocation tests passed (setup and scoring selections in 44.00 s and 26.93 s, changed paid-grid rerun in 37.43 s), four directed CPU training parity checks passed in 9.19 s, and the public API, Etude declaration, Ruff and diff checks passed. Package boundaries passed 56 of 57 in 47.45 s; the checkout's stale native binary lacks Academy's `_observation_for_player_with_events` (already required at the starting commit). The full verifier/native rebuild remains deferred to CI. At 07:00 UTC the six passing `-critic-fix` jobs were unexpectedly on attempt two, with no positive raw milestone and about USD 13.95 still committed. The grouped three-hour quote failed. No rental or cap change. Read final milestones, lease deletion and settlement, then re-quote under USD 20 with USD 4 for scoring. The new GPU gate and any paid launch wait for assumption 22's approval.
11. **Done — non-fatal reference diagnostic** (`3441b5b637`, base `38e521d774`): three directed CPU parity checks passed in 6.47 s and three directed package-boundary checks in 5.00 s. Public API, Ruff and diff checks passed. The verifier preview requires an unrelated native rebuild and five integration files, deferred to CI. At 07:12–07:13 UTC Etude still listed six `-critic-fix` learners in attempt 2/4 at u71/u61/u58/u58/u43/u90, with a stale-loop warning. R2 had only u0 for those addresses, the Blackwell lease was still active, and USD 13.95 was committed, not settled. On closure, check milestones, settlement and lease release. With assumption 26 approved, pin the trained roster and score `equal-time` from `efec347c4326` plus that one-file pin under the USD 4 reserve. No pin change, score or u400 launch.
