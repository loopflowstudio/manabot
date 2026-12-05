# MTG-785: Screen Transformer Scene width-depth and program-depth allocation vs v11 on Colab G4

## Outcome & demo

Add minimal, backward-compatible `program_depth` and `mlp_mult` knobs to the private Torch Scene policy, run a 7-arm exploratory allocation sweep (6 modernized-Transformer `card_frames=False` Scene arms vs standing `v11 tla-v3 w384l8`) on the live shared Colab G4 Blackwell (`--rent colab-g4-s8`, USD 20 cap), score held-out TLA (`held_out_deal(0..63)`) and FDN zero-shot on top arms, and publish a reasoned best-guess architecture recommendation for a 4,000-update Transformer Scene frontier run in `experiments/reports/tla_scene_allocation.md` and `experiments/ledger.tsv`.

**Headless acceptance check (Pass 1 — ready to queue before 1:00 PM PST on 2026-12-05):**
```sh
uv run --extra dev --extra artifacts --extra evaluation python -m pytest -q \
  tests/model/test_scene_checkpoint.py \
  tests/model/test_scene_programs.py \
  tests/training/test_scene_self_play.py \
  tests/eval/test_tla_scene_allocation.py \
  tests/test_public_api_contract.py \
  tests/test_package_boundaries.py
uv run python scripts/public_api.py check
uv run --extra artifacts --extra evaluation etude check experiments/tla_scene_allocation.py
```
Plus a 1-update local CPU smoke of `scene-w384l8-p6-m4` via `uv run etude train` into a temporary `ETUDE_TRACK_DIR` confirming checkpoint export and reopening, followed by queueing all 7 jobs onto `--rent colab-g4-s8 --max-usd 20` and confirming all 7 runs appear in `etude status`.

## Source of truth & affected surfaces

### 1. Backward-compatible Scene architecture knobs (private Torch Scene only)
- `manabot/scene/config.py`: add `program_depth: int = 2` and `mlp_mult: int | None = None` to `SceneConfig`.
  - Validate `program_depth >= 1`, `program_depth == 2` when `encoder != "transformer"` (prevents silent no-ops on GRU), and `mlp_mult is None or mlp_mult >= 1`.
- `manabot/backends/torch/scene_policy.py`:
  - `SceneBlock.__init__(self, width: int, heads: int, *, mlp_mult: int | None = None)`: compute `mlp_width = (heads if mlp_mult is None else mlp_mult) * width`. `mlp_mult=None` preserves exact `heads * width` shapes and initialization RNG order.
  - `ScenePolicy.__init__(..., program_depth: int = 2, mlp_mult: int | None = None, ...)`: store both in `self.config`, instantiate `program_depth` `ProgramBlock` layers when `encoder == "transformer"`, and pass `mlp_mult=mlp_mult` to each `SceneBlock`. Defaults (`program_depth=2, mlp_mult=None`) are byte-identical to existing `ScenePolicy`.
- `manabot/backends/torch/runtime.py`: forward `program_depth=config.program_depth` and `mlp_mult=config.mlp_mult` in `create_scene_policy`.
- `manabot/scene/checkpoint.py`:
  - `scene_architecture(model)` already unpacks `**asdict(model)`, so new checkpoints explicitly serialize `program_depth` and `mlp_mult` in both `hypers["agent_hypers"]` and `architecture`.
  - `read_scene_checkpoint(path, record)`: backfill `("program_depth", 2)` and `("mlp_mult", None)` only when absent from **both** `architecture` and `model_hypers` (`# compatibility: remove in 0.4.0 (scene-program-depth-mlp-mult)`), so existing pre-MTG-785 GRU and Transformer checkpoints reopen cleanly while corrupted/mismatched receipts still raise `ValueError`.
  - `restore_scene_policy` (`manabot/backends/torch/checkpoint.py`) already passes `**asdict(checkpoint.model)` and needs no edit.
- `manabot/README.md`: document `program_depth` and `mlp_mult` in the Scene example.
- **Public API & boundaries**: `manabot/scene/*` and `manabot/backends/torch/scene_policy.py` are internal (outside `PUBLIC_MODULES` in `scripts/public_api.py`). No published API changes and no `managym/` Rust changes.

### 2. Exploratory 7-arm sweep (`experiments/tla_scene_allocation.py`)
- **Shared settings across all 7 arms**:
  - Population: `tla_trophy.playable("train")` (7,859 closed-decklist TLA trophy pools), `inputs=(tla_trophy.corpus_input(),)`.
  - Schedule & learning: `DampedPolicyLearning(gradient="damped_policy", iteration_schedule=IterationSchedule(steps=4000, reference_steps=10_000), tau_scale=0.1, advantage_quantile=0.75, min_advantage=0.01, minibatch_rows=256, epochs=1, logit_z_loss=1e-4, ema=0.999)` — matches `tla-v3` LARGE so winners continue straight to u4000+.
  - Rollout & checkpoints: `streams=256`, `transitions=64` (`1` on CPU smoke), `updates=800`, `checkpoint_every=100`, `checkpoint_weights="raw"`, `seed=40902`, `workers=1`, `threads=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `batch_closure="complete-games"`, `precision="bf16"` on CUDA (`"float32"` on CPU).
  - Row limits: `rows=256` for Scene (`collection_rows=256, bootstrap_rows=256, learner_rows=256`); `rows=512` for v11 (`bootstrap_rows=512, learner_rows=512, collection_rows=None`, delegating directly to `manabot.recipes.tla_trophy.settings`).
  - Error guards: `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True, unreadable_threshold=0.01 if scene else 0)`.
  - Budget & rental: `max_hours=15`, `max_usd=Decimal("2.85")` per job (`7 × $2.85 = $19.95 <= $20.00`), `max_attempts=1`, queued onto existing shared `--rent colab-g4-s8`.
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
  - For `v11-w384l8-control`: verifies CUDA BF16 availability and logs device capability.
- **Evaluation & report (`eval_jobs`, `report`)**:
  - `TLA_DEALS = tuple(held_out_deal(i, precision="bf16") for i in range(64))` (verified disjoint from training pools); `FDN_DEALS` = 64 frozen FDN deals in `bf16`. Both use `game_seconds=300`, `replay_workers=2`, `MANABOT_EVAL_DEVICE=cuda` (all 7 arms have `width >= 160` and aligned heads; avoids slow CPU legs and 120s timeouts on `w384l8`).
  - Stages declared in priority order:
    1. `equal-time`: latest checkpoint `<= min(endpoint training_seconds)` across all 7 ended arms; plays all 7 arms vs `native-v4`, all 6 Scene arms vs `v11-w384l8-control`, and all 15 Scene-vs-Scene pairs (64 deals each).
    2. `equal-update`: highest common reached checkpoint milestone (`min(last_update)` across all 7 ended arms, e.g. `u800` if all complete); plays the same 28 pairings (64 deals each; Etude deduplicates matches shared with `equal-time`).
    3. `trajectory-native`: intermediate milestones (`u200, u400, u600, u800`) vs `native-v4` on `held_out_deal(0..31)` (32 deals) to inspect scaling slopes toward u4000.
    4. `fdn-top`: 64 frozen FDN deals on `FDN_TOP_ARMS` (populated with the top 2–3 Scene arms + `v11-w384l8-control` after TLA scoring) vs `native-v4` and pairwise H2H.
  - `report()`: core overview health panels first (`*ML` — losses, numerical stability counters, gradient norms, relative parameter change, behavior log-ratio, clip fraction), followed by grouped Scene per-module parameter and gradient norm panels (`transformer`, `program_norm`, `blocks`, `words`, `score`, `value`), plus `PERF`.

## Boundaries & security

- **Development host memory**: local checks run only unit tests and a 2-stream, 16-row, 1-transition CPU smoke (expected peak RSS < 1.5 GiB). Full 256-stream runs execute solely on rented Colab G4 Blackwell.
- **Remote GPU memory & lease**: Colab G4 Blackwell (`colab-g4-s8-1fbbb017ce74`, 95 GiB VRAM, lease until `2026-12-06 13:43 UTC`). Projected total VRAM across all 6 Scene arms (~3–11 GiB each) + `v11-w384l8-control` (~7.3 GiB) + 1 existing G4 slot (~7.3 GiB) is ~44–57 GiB / 95 GiB. `max_hours=15` queued before 1:00 PM PST finishes ~1.5 hours before lease expiry.
- **Cost cap**: USD 20 experiment cap (`--max-usd 20`), `7 × $2.85 = $19.95` across training jobs. Observed `colab-g4-s8` rate is ~$0.11–$0.19/hr/slot (~$1.65–$2.85/slot for 15h).
- **Security**: internal model/experiment code only; no auth, secrets, outbound services, or untrusted input changes (`lf security-review` not required).

## What goes

- Nothing deleted.
- Exclusions: no `managym/` Rust changes, no published API changes, no bespoke Etude on-demand template, no separate pre-smoke GPU rental before queueing onto `colab-g4-s8`, no rigid frozen switch bars.

## Passes

1. **Model knobs, experiment module, local verification, and queue on `colab-g4-s8` (before 1:00 PM PST)**
   - Implement `program_depth` and `mlp_mult` in `manabot/scene/config.py`, `manabot/backends/torch/scene_policy.py`, `manabot/backends/torch/runtime.py`, and `manabot/scene/checkpoint.py`.
   - Implement `experiments/tla_scene_allocation.py` and the opening design/arm-table section of `experiments/reports/tla_scene_allocation.md`.
   - Add targeted tests in `tests/model/test_scene_checkpoint.py`, `tests/model/test_scene_programs.py`, `tests/training/test_scene_self_play.py`, and `tests/eval/test_tla_scene_allocation.py` (including CPU execution of `verify_scene_parity` across custom `program_depth`/`mlp_mult`).
   - Run the acceptance check suite + 1-update local CPU smoke, commit, push, and queue all 7 jobs onto `--rent colab-g4-s8 --max-usd 20`. Confirm in-setup CUDA BF16 parity passes and all 7 arms start cleanly on `colab-g4-s8-1fbbb017ce74`.
2. **Monitor training and score held-out TLA + FDN zero-shot**
   - Monitor the 7 runs through completion or 15h window end; record active hours, warm s/update, ms/row, peak VRAM/RSS, numerical health, and unreadable rates.
   - Launch `eval_jobs` on CUDA BF16 (`equal-time`, `equal-update`, `trajectory-native`), inspect TLA rankings, set `FDN_TOP_ARMS` to the top 2–3 Scene arms + `v11-w384l8-control`, and run `fdn-top`.
   - Verify complete 4-leg deals and zero replay mismatches across primary pairings.
3. **Synthesize recommendation, finalize report and ledger**
   - Compute whole-deal bootstrap 95% intervals for all TLA and FDN comparisons; write complete analysis and a reasoned best-guess architecture recommendation for the 4,000-update Transformer Scene frontier run in `experiments/reports/tla_scene_allocation.md`.
   - Update `experiments/ledger.tsv` with the exploratory allocation finding and verify all targeted tests and `etude check` pass.
