# Default `SelfPlay.checkpoint_learner` to `True`

## Outcome

Every self-play training run writes `out/policies/NNNNNNNN-learner.safetensors` (canonical float32 raw weights, EMA weights when enabled, and Adam moments/per-parameter steps) beside each milestone's raw/EMA policy files by default, without per-recipe opt-in. Any past milestone remains permanently forkable with warm Adam via `SelfPlay.pretrained` even after Etude rotates `out/state/save-NNNNNNNN/`. Runs that will never be forked can still opt out with `SelfPlay(..., checkpoint_learner=False)`.

### Done when

- Constructing `SelfPlay(...)` without specifying `checkpoint_learner` sets `checkpoint_learner=True` and serializes `"checkpoint_learner": true` in `attempts/0.json` and `config.json`.
- Running unmodified `manabot/recipes/local.py` (or any recipe using `SelfPlay` defaults) writes `00000000-learner.safetensors` and every milestone's `NNNNNNNN-learner.safetensors` alongside the raw/EMA policy files, without adding learner files to `run.checkpoints` or Academy's policy catalog.
- Passing `checkpoint_learner=False` writes no `*-learner.safetensors` files while preserving the exact same `learner_digest` as `checkpoint_learner=True`.
- Resuming an older save whose recorded `attempts/0.json` omits `checkpoint_learner` (predating MTG-684) or recorded `"checkpoint_learner": false` succeeds under default `SelfPlay`, keeps the same `learner_digest`, and writes `NNNNNNNN-learner.safetensors` on subsequent milestones.
- `uv run python scripts/public_api.py check` and the training test suites pass cleanly on both Torch and MLX (where installed).

## Demo and acceptance check

Train the unmodified local recipe for 4 updates and confirm the update-2 learner milestone survives after the rolling save advances to update 4, and that a warm fork can start from it:

```bash
ETUDE_HOME=/tmp/mtg694-demo uv run etude train manabot/recipes/local.py --config '{"updates":4}'
```

Expected result:
- `/tmp/mtg694-demo/track/local/out/policies/` contains `00000000-learner.safetensors`, `00000002-learner.safetensors`, and `00000004-learner.safetensors` beside the `-raw` and `-ema` siblings, while `out/state/save-00000002` has rotated away.
- `/tmp/mtg694-demo/track/local/out/runs/local/_training/config.json` records `"checkpoint_learner": true`.

Headless verification suite:

```bash
uv run python scripts/public_api.py check
uv run pytest tests/training/test_warm_fork.py tests/training/test_training_run_record.py tests/training/test_self_play_loop.py tests/training/test_numerical_health.py
```

Expected result: `public API matches tests/public_api.json` and all tests pass (including `test_mlx_optimizer_refusal_preserves_last_exports` when MLX is installed).

## Source of truth

`SelfPlay.checkpoint_learner: bool = True` in `manabot/training/loops/self_play.py` (line 231).

- `write_milestone` (`manabot/training/loops/self_play.py:765-774`) exports `out/policies/NNNNNNNN-learner.safetensors` via `export_learner_milestone` (`manabot/training/state/learner_checkpoint.py:81-108`) whenever `settings.checkpoint_learner` is `True`. Both `self_play` (update 0, `checkpoint_every` grid, final update) and `fresh_iteration` (update 1) route through `write_milestone`.
- `export_learner_milestone` is idempotent (`if path.exists(): return`), writes atomically (`atomic_output`), and touches no RNG, so toggling `checkpoint_learner` never changes training trajectories.
- `learner_digest` (`manabot/training/state/policy_sources.py:118`) already excludes `"checkpoint_learner"`.
- `resolved_settings` (`manabot/training/state/run_record.py:238-247`) serializes `checkpoint_learner` explicitly without `exclude_if`, matching the explicit-serialization policy in `AGENTS.md`.

## Findings and affected surfaces

- **Public API contract (`scripts/public_api.py`, `tests/public_api.json`)**: `manabot.training.loops.self_play` is not in `PUBLIC_MODULES` (`scripts/public_api.py:31-47`), and field defaults are not snapshotted (`required` only, line 190). No snapshot update is needed.
- **Backend continuation contract (`manabot/training/state/backend.py`)**: `write_milestone` calls `require_continuation(backend)` when `checkpoint_learner=True`. Both `TorchBackend` (`manabot/backends/torch/checkpoint.py:329`) and `MLXBackend` (`manabot/backends/mlx/checkpoint.py:292`) implement `Continuation` on `backend.state`, and no test supplies a fake `SelfPlayBackend` lacking `Continuation`.
- **Etude `run.checkpoints`, evaluation, and release smoke**: `publish()` (`manabot/training/loops/self_play.py:784-809`) registers only the raw/EMA policy path with `run.checkpoint()`. `manabot/verify/learning_regression.py:466` globs `*-raw.safetensors`, and `scripts/release/smoke.py:107` loads `00000002-raw.safetensors`. None are affected.
- **Academy and checkpoint catalog (`manabot/model/catalog.py`)**: `_scan()` globs `*.safetensors` and runs `inspect_checkpoint()` → `backend.metadata()`, which calls `require_policy_kind()` (`manabot/policy/checkpoint.py:524-529`) and rejects `kind == "learner"`. `_inspect_cached` caches `NotAPolicyCheckpoint` so learner files are skipped cleanly (already covered by `tests/training/test_warm_fork.py:306-307`).
- **Numerical incident evidence (`manabot/training/state/incidents.py:84-86`)**: `last_valid_exports` records `sorted((out / "policies").glob("*.safetensors"))`, which now includes `00000000-learner.safetensors`. `tests/training/test_numerical_health.py:838-841` (`test_mlx_optimizer_refusal_preserves_last_exports`) asserts the exact update-0 filename set and must be updated to include `"00000000-learner.safetensors"`.
- **Recovery progress check (`manabot/training/state/run_record.py:144-151`)**: `require_recovery` already recognizes `([0-9]+)-(?:raw|ema|learner)\.safetensors`, so surviving positive learner milestones already guard against restarting over missing `current.json`.
- **Recipes and `smoke_config()` (`manabot/recipes/tla_trophy.py`)**: `tla_trophy.Config` does not declare `checkpoint_learner`, and `tla_trophy.settings()` uses `SelfPlay`'s default. Keeping `smoke_config()` untouched means CPU smokes exercise the real milestone learner-export path automatically (verified: no unit test executes a full `tla_trophy` CPU smoke run; only config/job construction is unit-tested).
- **Documentation** (updated in `docs/training.md` and `.lf/qa/training.md`):
  - `docs/training.md` (lines 71, 863–876, 1191–1194, 1563): all four references updated to on-by-default (`checkpoint_learner=False` to opt out), noting `w384l8` disk cost, rolling-save separation, and `learner_digest`/resume invariance.
  - `.lf/qa/training.md` (lines 552–556): warm-fork QA check updated to run unmodified `manabot/recipes/local.py`.

### Decisions made for review

- **Rolling-save refusal names the file, not the flag** (concept review finding 1, reverses kickoff's "keep"): the suffix at `manabot/training/state/policy_sources.py:324-328` becomes "fork from the run's out/policies/NNNNNNNN-learner.safetensors"; the assertion at `tests/training/test_warm_fork.py:354` follows. With the default on, the parent already wrote the right file, so pointing at a setting sends people to rerun it.
- **Keep `checkpoint_learner` as a disk opt-out** (review question 1, recommended a): one `if`, outside `learner_digest`, and ~5 GB on a never-forked LARGE arm is a real reason to turn it off. Alternative passed over: delete the flag.
- **Keep `tla_trophy.smoke_config()` and unit-test helpers on the default**: smokes and Gray Ogre tests exercise the real default path; only the explicit opt-out test sets `False`.

## Absent, error, and legacy states

- **Resuming a pre-`checkpoint_learner` or `checkpoint_learner=False` run**: `AdmittedSettings` (`manabot/training/state/run_record.py:66-72`) only validates `model`, `observation`, `learning`, and legacy `match`; `resume_training` (`manabot/training/loops/self_play.py:1186-1200`) and `continuation_header` (`manabot/training/state/continuation.py:142-165`) do not enforce `checkpoint_learner`. Resuming with default `SelfPlay` succeeds, preserves `learner_digest`, leaves `config.json` untouched, records `"checkpoint_learner": true` in the new attempt, and writes `NNNNNNNN-learner.safetensors` at subsequent milestones (and backfills the resumed update if it lies on the `checkpoint_every` grid).
- **Opting out (`checkpoint_learner=False`)**: Writes no `*-learner.safetensors` at update 0, milestones, or final update; `learner_digest` is unchanged.
- **Failed learner write**: `export_learner_milestone` writes atomically and raises on I/O failure, failing the update rather than leaving a partial file or silent gap.

## Operational boundary

Learner milestones store canonical float32 `raw`, optional `ema`, `adam/exp_avg`, and `adam/exp_avg_sq` with no lookup buffers (and no Adam moments at update 0):
- Local recipe (`w64l2`): ~2.4 MB per positive milestone (smaller than one sibling policy file).
- Standing TLA trophy recipe (`w384l8`, ~15–16M params): ~125 MB at update 0 and ~250 MB per positive milestone — ~2.1 GB across 9 `MEDIUM` milestones (`updates=400, checkpoint_every=50`) and ~5.1 GB across 21 `LARGE` milestones (`updates=2000, checkpoint_every=100`).

No auth, credentials, network, or untrusted-input boundaries change; `lf security-review` is not needed.

## Exclusions and what goes

- **Exclusions**: Do not change `SelfPlay.pretrained` admission, `learner_checkpoint.py` tensor layout, `learner_digest` exclusions, or `tla_trophy.Config` fields. Do not touch frozen experiment files.
- **What goes**: Remove the redundant `"checkpoint_learner": True` override in `tests/training/test_warm_fork.py:41` (`fork_settings`) so the warm-fork suite exercises the default directly.

## Passes

1. Kickoff (d1a1e4803): default flipped to `True` with comment; three of four `docs/training.md` mentions and `.lf/qa/training.md` updated.
2. Write docs (3cbe24b42): completed the directory layout and warm-fork guidance, including storage, rolling saves and resume.
3. Implement (53c0c8f8f): pointed the rolling-save refusal to the milestone file and verified default recording, opt-out, resume and numerical incident exports.

## Verification

- `uv run --no-sync python scripts/verify_plan.py run --base d4fd8dd8bef3f23027474e445420e72fd3b2967e` passed 309 tests in 49.229 s. The run included Torch and MLX, the warm-fork suite, training records and numerical health.
- `test_self_play_loop.py` and `test_tla_trophy_recipe.py` passed 42 tests in 34.56 s.
- `uv run --no-sync python scripts/public_api.py check` matched the snapshot in 0.85 s.
- The unmodified local recipe wrote raw, EMA and learner milestones at updates 0, 2 and 4 and recorded the default in the config and first attempt. The update-2 rolling save rotated away. A one-update Etude fork from the retained update-2 learner started with identical tensors and advanced Adam from step 149 to 203. Parent and fork took 30.69 s together.

The PR description should note that Etude uploads about 2.1 GB of learner
milestones per MEDIUM run and 5.1 GB per LARGE run.

## Review targets

The concept review (scratch/concept-review.html) reviewed the kickoff commit; 53c0c8f8f settled all three `Fix here` findings, checked in code:

- Met: the rolling-save refusal names `out/policies/NNNNNNNN-learner.safetensors`, not the flag (`policy_sources.py:324-327`).
- Met: `docs/training.md:71` reads "plus learner files unless checkpoint_learner=False".
- Met: one resume test starts from a `checkpoint_learner=False` parent and asserts the digest holds and later milestones write learner files (`tests/training/test_warm_fork.py:184-212`).

No open targets; decision pass 1 advanced.

## Deferred findings

- **Drop — milestone stores weights twice** (review finding 4): a moments-only learner file would cut ~125 MB per w384l8 milestone but make a fork need three files/inputs and change the unreleased canonical layout. One self-contained fork file is worth it.
- **Drop — learner files in `policies/`** (note A): catalog already caches the `kind == "learner"` rejection; "everything from update N" in one folder matches how people think.
- **Drop — skip update-0 learner** (note C): uniform "every milestone" rule is simpler than saving 125–250 MB.
