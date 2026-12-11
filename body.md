Before this, the hosted policy and the release metadata disagreed: the README, release notes, and docs described the 0.3.3 release, and the hosted default setup was scattered across docs. Now the 0.3.4 version, release notes, and install guidance all say the same thing, and the hosted Scene policy is documented in one place.

<!-- loopflow:task-pr-context:start -->
> [!NOTE]
> **Task:** Publish Scene default policy to policies.manabot.gg and cut final 0.3.4 release · fe4916
> **PR lifecycle:** The pull request is published for review; no Task settlement is requested.
<!-- loopflow:task-pr-context:end -->

## What changes

- **Version bump to 0.3.4.** `managym` and `manabot` move to `0.3.4` in `pyproject.toml`, `Cargo.toml`, `Cargo.lock`, and `uv.lock`. `manabot==0.3.4` pins the matching `managym==0.3.4`.
- **Release notes.** `RELEASE_NOTES.md` is now the v0.3.4 draft, and `release/v0.3.4/NOTES.md` is added as the staged copy. The notes cover the hosted default policy `w256l12-p6.2026-12-10@u1500-ema` (19.0M SwiGLU Scene, 75.31% ± 1.60% vs. `native-v4` on 160 held-out TLA deals), search support, and the v11 deprecation path.
- **Hosted policy guidance.** `docs/academy.md` now says `managym play` uses the hosted TLA policy with closed decklists by default, and that `--decklists open` is needed to search it on `manabot>=0.3.4`. It also documents the catalog cache (five minutes), the SHA-256 verified 73 MiB download, `MANABOT_CACHE_DIR`, `ACADEMY_POLICIES_URL`, and the Heuristic fallback when no compatible policy is available.
- **Backend precision defaults.** `manabot/README.md` and the Academy doc now describe one rule set: float32 on CPU and CUDA for the Scene default, bf16 on MLX at width 160 and above, float32 below that, and v11 CUDA bf16 at width 160 and above when head width is a multiple of eight. `MANABOT_EVAL_DEVICE` still selects the device.
- **Top-level README** now names `0.3.4` as the release.

## Risks and limits

- **Compatibility on older installs.** On `0.3.0`–`0.3.2`, the first default launch downloads the 73 MiB checkpoint and then exits with a compatibility error. Later launches fall back to Heuristic. Users on those versions need to upgrade or pass `--opponent tla-trophies-tau-x2-1000`.
- **Search needs 0.3.4.** Searching the hosted policy requires `manabot>=0.3.4` and `--decklists open`.
- **Metadata only in this PR.** The Scene default code is already on main. This PR changes the version numbers, release notes, and docs to match it.

## Post-merge checks

- Install `managym==0.3.4` and `manabot==0.3.4` from a clean environment and run `managym play --opponent manabot` to confirm the hosted default downloads, verifies, and loads on both MLX and Torch.
- Confirm the published `policies.manabot.gg/index.json` lists `w256l12-p6.2026-12-10@u1500-ema` as `default_policy`.
- Watch for reports of the compatibility error on `0.3.0`–`0.3.2`, and check that the Heuristic fallback message is clear.
- Confirm `manabot` 0.3.4 on PyPI lists the matching `managym==0.3.4` dependency.
