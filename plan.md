# Publish Scene Default Policy & Cut Final 0.3.4 Release

## Outcome & demo

1. Publish the selected 19.0M SwiGLU Scene champion (`tla_scene_big_screen/swiglu-w256l12-p6@40903/out/policies/00001500-ema.safetensors`) to `https://policies.manabot.gg/` under steady-state id `w256l12-p6.2026-12-10@u1500-ema` and promote it to `default_policy`, keeping `tla-trophies-tau-x2-1000` listed for `0.3.x` compatibility.
2. Verify cold-cache download, SHA-256 verification, and gameplay for `managym play` (hosted Scene default), `managym play --opponent manabot --search '{"rollouts":64,"depth":12}'` (hosted Scene default with search), and `managym play --opponent search-64` (checkpoint-free native search) across both MLX (`MANABOT_EVAL_DEVICE=mlx`) and Torch (`MANABOT_EVAL_DEVICE=cpu`).
3. Bump paired `managym` / `manabot` versions to `0.3.4`, write `release/v0.3.4/NOTES.md` (mirrored to `RELEASE_NOTES.md`), land the release PR on `main`, and cut the `v0.3.4` tag/release through `.github/workflows/release.yml` before `0.4.0` breaking removals open.

**Headless acceptance demo:**
With a fresh `MANABOT_CACHE_DIR` and `ACADEMY_HOSTED_POLICIES=1`, run:
- `MANABOT_EVAL_DEVICE=mlx uv run --extra mlx --extra academy managym opponents --json` and confirm `default_opponent == "manabot"` resolves to `w256l12-p6.2026-12-10@u1500-ema` (`sha256: 2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8`) with `supports_search: true` and `tla-trophies-tau-x2-1000` still listed.
- Drive an Academy WebSocket play session via `managym play --no-open --port 0` (hosted Scene default), `managym play --no-open --port 0 --opponent manabot --search '{"rollouts":64,"depth":12}'` (Scene search), and `managym play --no-open --port 0 --opponent search-64` (native search) on both `MANABOT_EVAL_DEVICE=mlx` and `MANABOT_EVAL_DEVICE=cpu`, confirming the cached file `$MANABOT_CACHE_DIR/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors` is downloaded, SHA-verified, and plays decisions cleanly with zero errors.
- Validate release metadata and built artifacts with `uv run --no-project python scripts/release/check.py`, `scripts/release/validate.py dist`, `twine check --strict dist/*`, `pytest --confcutdir=tests/infra tests/infra/test_release.py -q`, and `uv run python scripts/public_api.py check`, then verify `v0.3.4` publishes both `managym==0.3.4` and `manabot==0.3.4` to PyPI plus the matching GitHub Release.

## Source of truth & affected surfaces

### Verified probe facts
- **Source artifact (Doppler `loopflow/prd`, `R2_ACCOUNT_ID=0c2116589ccf3a86ed97e12f122b37e4`):**
  - Key: `s3://manabot/jobs/tla_scene_big_screen/swiglu-w256l12-p6@40903/out/policies/00001500-ema.safetensors`
  - Exact `sha256`: `2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8` (matches `out.json`)
  - Exact `size_bytes`: `76535328` (~73.0 MiB), `19,099,906` parameters across 284 float32 tensors
  - Exact UTC training start date: `2026-12-10` (`run.json` `LastModified: 2026-12-10T04:22:55+00:00`, `attempts/0.json` `LastModified: 2026-12-10T04:23:16+00:00`)
  - Note: `etude fetch` reports latest attempt files undelivered due to an unrelated `game-attempts/0001.jsonl` HTTP 400; pull directly from `loopflow/prd` R2 via `aws s3 cp` and verify SHA-256 + byte size locally before uploading.
  - Checkpoint header metadata: `policy_input="scene"`, `SceneConfig(width=256, heads=4, depth=12, encoder="transformer", card_frames=False, program_depth=6, mlp_mult=4, backbone="rmsnorm_swiglu")`, `program_encoder="rope_qk_norm"`, `bc.weights="ema"`, `bc.update=1500`, `bc.counts.games=393086`, `bc.value_semantic="signed_outcome"`, `world_binding.world_digest` only (no deck-setup lock), `inputs.decks.decklists="closed"`, `training_setup.skip_trivial=true`.
  - Admission compatibility: Scene node columns (`Player` 9, `ObjectNode` 20 without card frames, `StackEntry` 3, `Turn` 5) and `scene_architecture()` match both `main` (`7ed1c397ee`) and `v0.3.3` (`nodes.rs` only added `EventWord::Destroy` since `v0.3.3`, which `SceneCheckpoint.bind_rows()` rebinds cleanly). Both Torch (`manabot/backends/torch/scene_policy.py`) and MLX (`manabot/backends/mlx/scene_policy.py`) already implement `rmsnorm_swiglu`, `program_depth=6`, and `mlp_mult=4`.
- **Live hosted origin (Doppler `manabot/prd`, `R2_ACCOUNT_ID=4287a6a1ac71c3552a6a5a8819abd4a0`):**
  - Bucket: `s3://manabot-policies/` (confirmed against live `https://policies.manabot.gg/index.json` `Last-Modified: Sun, 06 Dec 2026 22:53:46 GMT`, `ETag: "62d1c952ac9ac3d6fbdbabdc34ab87dc"`, `cf-cache-status: DYNAMIC`). Do **not** upload to the stale `loopflow/prd` `manabot-policies` bucket (`2026-11-25`).

### Canonical `policies.manabot.gg` objects
1. **Immutable checkpoint blob** (upload *first*):
   `s3://manabot-policies/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors`
   (`Content-Type: application/octet-stream`, `Cache-Control: public, max-age=31536000, immutable`).
2. **Hosted catalog index** (upload *second*, after verifying the blob over HTTPS):
   `s3://manabot-policies/index.json` (`Content-Type: application/json`, `Cache-Control: public, max-age=300`):
   - `schema_version`: `1`
   - `updated_at`: publish UTC timestamp
   - `default_policy`: `"w256l12-p6.2026-12-10@u1500-ema"`
   - `default_deck_pool`: `"tla-trophies-v2"` (unchanged)
   - `policies`:
     1. New default entry:
        - `id`: `"w256l12-p6.2026-12-10@u1500-ema"`
        - `name`: `"Manabot · w256l12-p6.2026-12-10@u1500-ema"`
        - `description`: `"19.0M SwiGLU Scene policy trained on 17Lands TLA trophy decks (tla_scene_big_screen / swiglu-w256l12-p6@40903, update 1500 EMA; 75.31% ± 1.60% vs native-v4 on 160 held-out TLA deals, 51.6% H2H vs 41.4M w384l12-p6)."`
        - `provider`: `"manabot"`
        - `url`: `"https://policies.manabot.gg/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors"`
        - `sha256`: `"2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8"`
        - `size_bytes`: `76535328`
        - `experiment`: `"tla_scene_big_screen"`
        - `run`: `"swiglu-w256l12-p6@40903"`
        - `updates`: `1500`
        - `policy_input`: `"scene"`
        - `trained_settings`: `{"decklists:closed": 393086, "skip_trivial:true": 393086}`
     2. Existing v11 entry `tla-trophies-tau-x2-1000` kept intact (its `sha256` blob remains in place; its alias becomes `"tla-trophies-tau-x2-1000"` in `HostedPolicy` once no longer `default_policy`).
   - `deck_pools`: existing `tla-trophies-v2` entry preserved untouched.

### Consumers & code/release surfaces
- **Hosted policy discovery & caching:** `manabot/sim/policy_provider.py` (`HostedPolicy`, `_fetch_hosted_index`, `_ensure_hosted_artifact`), `managym/academy/opponent.py` (`default_opponent_id`), `managym/academy/cli.py` (`managym play`, `managym opponents`), `managym/academy/launch.py`. Absent/offline index falls back to `heuristic` -> `random`; SHA-256 or byte-size mismatch raises `ValueError` before caching.
- **Clarification on search invocations:** `managym play --opponent search-64` runs the checkpoint-free native `FlatSearchPolicy(sims=64)` (`managym/academy/villain.py`), whereas searching the hosted Scene default uses `managym play --opponent manabot --search '{"rollouts":64,"depth":12}'` (or `{"worlds":N,"depth":D}`). Pass 2 verifies both.
- **Version & release metadata files (0.3.3 → 0.3.4):**
  - `pyproject.toml`: `version = "0.3.4"`, `"managym==0.3.4"`, `academy = ["managym[academy]==0.3.4"]`
  - `managym/pyproject.toml`: `version = "0.3.4"`
  - `managym/Cargo.toml`: `[workspace.package] version = "0.3.4"` (workspace members inherit via `version.workspace = true`)
  - `uv.lock` (refreshed via `uv lock`) and `managym/Cargo.lock` (refreshed via `cargo metadata --manifest-path managym/Cargo.toml --format-version 1`)
  - `README.md`: update package version badge text `0.3.3` → `0.3.4`
  - `release/v0.3.4/NOTES.md` and `RELEASE_NOTES.md`: release notes covering all user-visible `managym` and `manabot` changes since `v0.3.3` (including Scene default recipe & v11 deprecation, Scene search parity, native `DecisionView` for heuristic/Academy, 9-set Limited trophy pool registry, Tarkir: Dragonstorm / Star Trek / EOE / ECL / SOS / DFT coverage, MTG Arena log replay, and the new hosted Scene default policy `w256l12-p6.2026-12-10@u1500-ema`).
- **Compatibility deadlines:** `git grep` confirms all `# compatibility:` / `// compatibility:` markers target `0.4.0` (none expire at `0.3.4`).

## Boundaries & security

- **Upload atomicity & immutability:** Upload the content-addressed `.safetensors` blob first, verify `GET https://policies.manabot.gg/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors` returns exact `size_bytes` and `sha256`, and only then upload `index.json`. Never overwrite or delete `sha256/e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd.safetensors` or the `pools/tla-trophies-v2/` object.
- **Credentials:** Read `loopflow/prd` R2 credentials solely to fetch the source artifact and `manabot/prd` R2 credentials solely to write `manabot-policies`; never write credentials or tokens to files, logs, or PR bodies. PyPI upload uses OIDC trusted publishing in `.github/workflows/release.yml` (no PyPI token). No new auth surface or untrusted-input parser is added, so `lf security-review` is not required.
- **Host safety:** Local verification runs sequentially on one 19.0M checkpoint (~73 MiB weights, well under host RAM limits). Keep `CARGO_BUILD_JOBS=2` for any native build and stop any Academy server launched during verification before exiting.
- **PyPI publication rule:** Never move a used `v0.3.4` tag or re-upload altered bytes; if a release job fails after partial publication, inspect and retry the original workflow artifacts via `scripts/release/complete.py`.

## What goes

- Nothing deleted in code or R2 (`tla-trophies-tau-x2-1000` and all `0.4.0`-tagged v11 compatibility shims stay intact for `0.3.4`).
- **Explicit exclusions:**
  - Do not remove any `# compatibility: remove in 0.4.0` code or v11 paths (reserved for the `0.4.0` cut).
  - Do not modify the stale `loopflow/prd` `manabot-policies` bucket.
  - Do not alter `experiments/` recipes or frozen evaluation records.

## Passes

### Pass 1: Publish Scene default checkpoint to `policies.manabot.gg` (R2 + `index.json`)
- Download `jobs/tla_scene_big_screen/swiglu-w256l12-p6@40903/out/policies/00001500-ema.safetensors` from `loopflow/prd` R2 to a temporary directory and verify `size_bytes == 76535328` and `sha256 == 2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8`.
- Upload the verified file to `manabot/prd` `s3://manabot-policies/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors` with immutable cache headers, then verify `curl -sSf https://policies.manabot.gg/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors | shasum -a 256` matches bit-for-bit.
- Fetch current `index.json`, construct the updated `index.json` promoting `w256l12-p6.2026-12-10@u1500-ema` to `default_policy` while keeping `tla-trophies-tau-x2-1000` and `tla-trophies-v2`, validate JSON structure, upload to `manabot/prd` `s3://manabot-policies/index.json`, and verify `curl -sSf https://policies.manabot.gg/index.json` returns the new document.

### Pass 2: End-to-end verification on MLX and Torch (cold cache, raw play, Scene search, `search-64`)
- Sync the checkout environment with MLX + Academy + dev extras and build the native `managym` extension (`uv run python scripts/build_managym_extension.py`).
- Using a fresh temporary `MANABOT_CACHE_DIR` and `ACADEMY_HOSTED_POLICIES=1`, verify:
  1. `managym opponents --json` on both `MANABOT_EVAL_DEVICE=mlx` and `MANABOT_EVAL_DEVICE=cpu` reports `default_opponent == "manabot"`, `w256l12-p6.2026-12-10@u1500-ema` (`supports_search: true`, `available: true`), and `tla-trophies-tau-x2-1000` (`available: true`).
  2. Cold-cache `managym play --no-open --port 0` downloads and SHA-verifies the hosted Scene default into `$MANABOT_CACHE_DIR/sha256/2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8.safetensors` and plays turns cleanly over `/ws/play` on both `MANABOT_EVAL_DEVICE=mlx` and `MANABOT_EVAL_DEVICE=cpu`.
  3. `managym play --no-open --port 0 --opponent manabot --search '{"rollouts":64,"depth":12}'` (hosted Scene default with 64-rollout search) and `managym play --no-open --port 0 --opponent search-64` (native 64-sim search) each launch and settle decisions cleanly on both `MANABOT_EVAL_DEVICE=mlx` and `MANABOT_EVAL_DEVICE=cpu`.
  4. `managym play --no-open --port 0 --opponent tla-trophies-tau-x2-1000` still resolves and plays for `0.3.x` compatibility.
- If live verification uncovers any `HostedPolicy` / `SceneSession` / Academy bug on MLX or Torch, fix it with targeted unit tests before cutting `0.3.4`.

### Pass 3: Prepare `0.3.4` release PR, verify staging/wheels, and cut `v0.3.4`
- Bump version `0.3.3` → `0.3.4` in `pyproject.toml`, `managym/pyproject.toml`, `managym/Cargo.toml`, and `README.md`; refresh `uv.lock` (`uv lock`) and `managym/Cargo.lock` (`cargo metadata --manifest-path managym/Cargo.toml --format-version 1`).
- Draft `release/v0.3.4/NOTES.md` from `git log --first-parent v0.3.3..HEAD` (matching `release/v0.3.3/NOTES.md` voice/format) and mirror into `RELEASE_NOTES.md`.
- Run local release verification from `docs/development.md#build-and-verify`:
  - `uv run --no-project python scripts/release/check.py`
  - `uv run python scripts/public_api.py check`
  - `npm --prefix academy/ui ci && ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build`
  - `uv run --no-project python scripts/release/prepare.py .runs/release/staging --site academy/ui/build`
  - `uv build --no-sources .runs/release/staging/managym --out-dir dist` and `uv build --no-sources .runs/release/staging --out-dir dist`
  - `uv run --no-project python scripts/release/validate.py dist`
  - `uv run --no-project --with twine twine check --strict dist/*`
  - `uv run --no-project --with pytest pytest --confcutdir=tests/infra tests/infra/test_release.py -q`
  - Clean-install wheel smoke outside the checkout (`scripts/release/engine_smoke.py`, `scripts/release/academy_smoke.py`, `scripts/release/smoke.py`).
- Commit and publish the `0.3.4` release PR, confirm CI + `release.yml` PR build pass, merge to `main`, then tag `v0.3.4` on the merged `main` commit and monitor `.github/workflows/release.yml` through PyPI (`managym==0.3.4`, `manabot==0.3.4`) and GitHub Release creation (noting if the `pypi` GitHub environment pauses for manual deployment approval).
