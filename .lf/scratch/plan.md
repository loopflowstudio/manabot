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
  - Rollout & checkpoints: `streams=256`, `transitions=64` (`1` on CPU smoke), `updates=800`, `checkpoint_every=100`, `checkpoint_weights="raw"`, `seed=40902`, `workers=1`, `threads=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `batch_closure="complete-games"`, `precision="bf16"` on CUDA (`"float32"` on CPU).
  - Row limits: `rows=256` for Scene (`collection_rows=256, bootstrap_rows=256, learner_rows=256`); `rows=512` for v11 (`bootstrap_rows=512, learner_rows=512, collection_rows=None`, delegating directly to `manabot.recipes.tla_trophy.settings`).
  - Error guards: `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True, unreadable_threshold=0.01 if scene else 0)`.
  - Budget & rental: one stored USD 20 ceiling for training **and** scoring; per-job caps and lease-derived `max_hours` (≤ 15) under *Cost and placement* below; one attempt.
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
  - For each Scene arm: verifies CUDA BF16 availability, `not torch.backends.cudnn.allow_tf32`, `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` with that arm's exact `SceneConfig` (exercising both d=32->40 and d=64->72 padded `multiplicity_keys` and multi-length jagged `ProgramBlock` stacks), cold/partial/warm collection-vs-learner parity (full + regrouped subset) before and after one fused Adam step (`atol=2e-3`), finite non-zero gradients on first and last `ProgramBlock` and `SceneBlock` layers, and checkpoint round-trip.
  - For `v11-w384l8-control`: exercise a small batch through the actual standing collector and learner under CUDA BF16 at fixed weights, compare legal log probabilities and values, and log capability for every arm. For Scene, reuse the existing collection/learner parity fixture or its shared assertion with arm dimensions. Keep one parity implementation for both the fixture and setup. Enter runtime BF16 scope before asserting the cuDNN TF32 setting. Preserve multiplicity, legal-slot order, and zero-initialized message gradient tests.
- **Evaluation & report (`eval_jobs`, `report`)**:
  - `TLA_DEALS = tuple(held_out_deal(i, precision="bf16") for i in range(64))` (verified disjoint from training pools); `FDN_DEALS` = 64 frozen FDN deals in `bf16`. Set the pairing timeout to 300 seconds in both arenas, use two replay workers and select CUDA in the batch callback. Pass 300 seconds into the actual pairing (the shared converter sets 120), omit inherited CPU overrides, and fingerprint timeout, precision, writer/scorer inputs and corpus in the evaluation environment. A timeout is still possible. TLA positions use the unfiltered split; FDN uses the frozen filtered sequence. Check both through the batch callback. Certify the TLA panel against this roster before scoring.
  - Choose one stage per quote with `experiments/tla_scene_allocation_scoring.json` (absence selects the primary stage). Etude 0.5.3 otherwise groups compatible jobs and sums their reservations before checking the cap. Stages in priority order:
    1. `equal-time`: use positive-update raw receipts from the requested cohort. Select one checkpoint per arm at or below the minimum last active training time and print actual times, updates and undershoot. If an arm has no eligible trained save, mark the affected comparison unavailable. Preserve partial milestones from a capped run. Play all 7 arms vs `native-v4`, all 6 Scene arms vs `v11-w384l8-control`, and all 15 Scene-vs-Scene pairs (64 deals each).
    2. `equal-update`: highest positive raw milestone in the intersection of all seven sets (u800 if all complete); plays the same 28 pairings (64 deals each; Etude deduplicates matches shared with `equal-time`).
    3. `trajectory-native`: intermediate milestones (`u200, u400, u600, u800`) vs `native-v4` on `held_out_deal(0..31)` (32 deals) to inspect scaling slopes toward u4000.
    4. `fdn-top`: 64 frozen FDN deals on the 2–3 Scene finalists and v11 at their TLA equal-time raw checkpoint hashes, vs `native-v4` and pairwise H2H. Record the selection and rationale after TLA without changing the source identity of the already-played TLA environment (e.g. pin selection in a separate schedule input).
  - `report()`: core overview health panels first (`*ML` — losses, numerical stability counters, gradient norms, relative parameter change, behavior log-ratio, clip fraction), followed by grouped Scene per-module parameter and gradient norm panels (`transformer`, `program_norm`, `blocks`, `words`, `score`, `value`), plus `PERF`.

## Boundaries & security

- **Development host memory**: keep local work to focused tests and a 2-stream, 16-row, 1-transition CPU smoke (measured peak RSS 8.23 GiB at u1 and 3.99 GiB on the u2 resume). No multi-worker local eval sweeps after the MacBook load incident. Full 256-stream training runs on rented Colab G4 Blackwell, which is also the first choice for scoring. If heavy CPU scoring is needed after training, use mini or one worker.
- **Remote GPU memory & lease**: Colab G4 Blackwell (`colab-g4-s8-1fbbb017ce74`, 95 GiB VRAM, lease until `2026-12-06 13:43 UTC`). Projected total VRAM across all 6 Scene arms (~3–11 GiB each) + `v11-w384l8-control` (~7.3 GiB) + 1 existing G4 slot (~7.3 GiB) is ~44–57 GiB / 95 GiB (planning estimate). To fit a full 15h window on the named lease, startup and training must begin in time. Queue submission does not start the training clock.
- **Rental procedure**: use the installed Etude 0.5.3 launcher with the project dependencies (e.g. `uv run --extra artifacts --extra evaluation --with etude-sdk==0.5.3 etude` for these commands). First run `limit set tla_scene_allocation --max-usd 20`, then `launch experiments/tla_scene_allocation.py --rent colab-g4-s8 --source r2://manabot/jobs/tla_scene_allocation --quote --training-hours <hours>`. The selected Etude server requires the explicit, experiment-scoped source. Use the same source and hours with `queue` only when the named machine can take the whole cohort. The stored limit uses the experiment label across training, evaluation, and later launches. Inspect `limits` for current commitments.
- **Cost and placement (decided, reversible)**: split the USD 20 ceiling as **training ≤ USD 16 (7 × USD 2.28 per job) + scoring ≥ USD 4**. The earlier 7 × USD 2.85 left USD 0.05 for the 7,168-game primary panel, so the readout could never run. Derive `max_hours` per job at queue time from the named lease: `max_hours = min(15, hours_until_lease_end − 0.5 h startup − scoring reserve)`, where the scoring reserve is the primary equal-time panel (1,792 four-leg deals) at measured or quoted scoring throughput — if no throughput measurement exists, reserve 3.5 h (≈ 512 deals/h). A queue at 13:00 PST (21:00 UTC) with 16.7 h of lease gives ≈ 12.7 h training. Arms that stop before u800 are handled by equal-time selection; `updates=800` stays the ceiling. Record the quote, both caps and the resulting hours in the report's design section. If the quote prices a slot above USD 2.28 for those hours, shorten `max_hours` rather than raise the ceiling. Stages after `equal-time` may need a second rental; price that before launching it.
- The shared template can serve two G4s. Verify the machine ID and actual co-tenancy before treating results as same-host timing. Queue placement is a scheduler decision. Preserve the original exact-machine constraint and surface any split with the affected timings; do not move other runs. Compare warm windows at matched occupancy where available and distinguish wall time from collection + learning seconds.
- **Security**: internal model/experiment code only; no auth, secrets, outbound services, or untrusted input changes (`lf security-review` not required).

## What goes

- Nothing deleted.
- Exclusions: no `managym/` Rust changes, no published API changes, no bespoke Etude on-demand template, no separate pre-smoke GPU rental before queueing onto `colab-g4-s8`, no rigid frozen switch bars.

## Status

The model and experiment declaration slices are built, and the local smoke resumed to u2. After the named G4 filled and an initial submission expired during source preparation, Etude admitted all seven jobs at 11.8 h each from `d753675b26cf` (USD 11.83 quoted, USD 15.96 initially committed). Placement split the w160l8 pair onto `1fbbb017ce74` and the other five onto `5424c0e0f69b`. The CUDA gate then stopped w160l8-p6, w256l8-p4 and w384l8-p6-m4 in setup. Each exceeded the critic tolerance at the same retained row only after regrouping. Four arms passed and are training; the first storage read found only u0, and there are no strength results. The seven-arm endpoint and both planned within-width depth contrasts require replanning. See the [launch and parity evidence](../../experiments/reports/tla_scene_allocation.md#cuda-bf16-setup-results).

## Review targets (Pass 1)

Each target must be observable before the paid queue:
1. `ScenePolicy()` at defaults has the same `state_dict` keys, shapes and seeded initial values as before the change (test compares against a pre-change seeded construction).
2. `training_input` digest for the default w160l8 architecture is unchanged (`5d1a621f43f6…` prefix in this checkout); a non-default `program_depth` or `mlp_mult` changes it.
3. `read_scene_checkpoint` reopens a legacy GRU and a legacy rotary Transformer checkpoint with neither key present, rejects one-sided presence of each key (even at the default value) and rejects disagreement; the old stock-Transformer refusal still fires first.
4. A reduced custom-shape Scene run (`program_depth=6, mlp_mult=4`) saves at u1 and resumes to u2 with saved learner and collector; a pre-change-shape continuation admits; a changed depth/FFN continuation is rejected.
5. `experiments.tla_scene_allocation` returns seven job configs with `combat_probe_every == 0`, Scene `checkpoint_learner is False`, the `tla-v3` learning object, and per-job `max_usd`/`max_hours` from the budget split; a test asserts these resolved values.
6. `verify_cuda_parity` runs on CPU for one d=32 and one d=64 arm through the same assertion as `tests/model/test_scene_multiplicity.py`, and on the v11 control's collector/learner pair.
7. TLA and FDN batch callbacks resolve CUDA, BF16, 300 s per leg and two replay workers in the pairing the worker actually calls (test reads the resolved pairing, not the deal config), and the FDN finalist selection lives outside the hashed TLA scoring source.
8. `etude check` passes, `scripts/public_api.py check` passes, and `limits` shows the USD 20 stored limit before `queue`.

## Deferred findings

None. Every concept-review finding is scheduled in Pass 1 or Pass 2.

## Passes

1. **Done — model knobs, checkpoint admission and CPU parity** (`94a77e0a40`, starting at `3496df257f`). Exact seeded equality for all 224 default tensors against the pre-change model and the unchanged w160l8 input hash `5d1a621f43f60f63f7928e7b1490f4b267271887a1dfa538c1c0f5f6202f9081`. Legacy-save admission, custom u1→u2 resume and d=32/d=64 train-mode collection parity passed on CPU. Targeted checks 126 passed in 64.76 s, then 9 passed in 4.16 s with the expanded parity cases. Public API unchanged. `uv run --no-sync python scripts/verify_plan.py run --base 3496df257f` verified 286 tests (12 skipped) in 150.232 s.
2. **Done — experiment declarations, CLI smoke and G4 submission** (`bef3067087`, starting at `ec8b1d1700`). The forecast used USD 15.96 for training, with 13 hours per arm at the dry quote and USD 4.04 left for scoring. The exact G4 was full, so no launch or queue followed. The reduced w384l8-p6-m4 CPU CLI run exported and reopened u1 and u2, with saved learner, sampling and continuation state. It replayed 4 terminal games (607 decisions) and 4 empty interrupted prefixes. Use isolated `ETUDE_HOME` and `ETUDE_TRACK_DIR` for this local command so it never opens the live launcher database. See the experiment report for smoke timings and hashes. The diff verifier passed 401 Rust and 331 Python checks (12 Python skips) in 963.881 s from `ec8b1d1700`. Etude declaration, public API, and package boundaries passed.
3. **CUDA gate read — three arms failed before training** (starting at `67db66e127`). Reduced CPU checks did not predict the five-row CUDA BF16 critic error. Preserve the original gate and receipts. Before considering a replacement cohort, isolate the error at fixed weights on the same Blackwell fixture: compare selected full-batch outputs to the regrouped forward, repeat both forwards, then hold printing vectors fixed and capture the first divergent program, board, or readout activation. Check the repaired path against all seven original gates and re-quote within the study cap before any replacement training. Keep the surviving runs and their costs separate from any replacement. A four-arm readout would be exploratory and must name the missing contrasts.
   - This pass changed only the report and scratch notes. `git diff --check` passed. The verifier preview took under one second and selected integration tests plus a native extension rebuild for the report path. The verifier run was stopped when the rebuild began, so no new test receipt is claimed. Leave that integration gate to CI.
   - After resolving cohort scope, monitor the applicable runs through completion or their admitted window. Record active hours, warm s/update, ms/row, peak VRAM/RSS, numerical health, and unreadable rates. Keep matched-host contrasts separate when occupancy differs.
   - Launch `eval_jobs` on CUDA BF16 (`equal-time`, `equal-update`, `trajectory-native`), inspect TLA rankings, pin the finalists and control in the FDN schedule, and run `fdn-top`.
   - Read each match by arena, checkpoint content and deal identity using the four-valid-leg endpoint reader. Require four distinct terminal replay-verified legs. Report missing, failed and invalid deals separately and reuse exact matches across panels. Incomplete comparisons retain their coverage and do not contribute a full-panel estimate.
4. **Synthesize recommendation, finalize report and ledger**
   - Compute whole-deal bootstrap 95% intervals for all TLA and FDN comparisons; write complete analysis and a reasoned best-guess architecture recommendation for the 4,000-update Transformer Scene frontier run in `experiments/reports/tla_scene_allocation.md`.
   - Score paired contrasts against native on the same deal indices and bootstrap whole deals. Intervals are conditional on seed 40902. The two p2/p6 pairs isolate program depth within their respective widths. The other configurations compare complete allocations and do not isolate a trunk-depth, width or FFN effect. Record selection on TLA and transfer on FDN. Keep the u4000 choice a recommendation for approval.
   - Update `experiments/ledger.tsv` with the exploratory allocation finding and verify all targeted tests and `etude check` pass.
