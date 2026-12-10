## Subsystem guides

- Before working under `academy/`, read `academy/AGENTS.md`.
- Before working under `experiments/`, read `experiments/AGENTS.md`.
- Before working under `manabot/`, read `manabot/AGENTS.md`.
- Before working under `manabot/eval/`, read `manabot/eval/AGENTS.md`.
- Before working under `manabot/training/`, read `manabot/training/AGENTS.md`.
- Before working under `managym/`, read `managym/AGENTS.md`.
- Before working under `managym/cards/`, read `managym/cards/AGENTS.md`.

Also read `academy/AGENTS.md` before working under `managym/academy/`. Read every guide covering your path (including parent dirs); package READMEs explain how subsystems work, while `AGENTS.md` states current constraints without decision history. Before grepping large `docs/` or `experiments/reports/`, run `uv run --no-sync python scripts/repo_index.py search "<topic>"` (or `list`) for `use_when` triggers and canonical files.

## Defaults and enforcement

- **Promote verified findings into the default, not just a report.** Whenever an experiment, benchmark, or investigation establishes a better default (hardware/GPU, hyperparameters, precision, recipe, or workflow), update the single-source-of-truth code default, recipe, or template that future work copies.
- **Enforcement hierarchy:** prefer (1) code defaults/types/templates, then (2) executable CI tests/lints, and add prose to `AGENTS.md` only when neither can carry the invariant.
- Never add "Co-Authored by:" tags in commits.

## Naming and API boundaries

- **Manabot** (`manabot-community/manabot`, `manabot.gg` on `fantasia-website`, `lab.manabot.gg`, Doppler `manabot/prd`, Cloudflare DNS, Namecheap) is the project brand; **Academy** is the local-only browser UI ("Sepia Etude"); **Etude** (`loopflowstudio/etude`, private `etude-studio`) owns the `etude` import and `ETUDE_URL`/`ETUDE_TOKEN_FILE`.
- Match names to their subsystem (`ACADEMY_PLAY_*` vs `MANABOT_*`). Never rename frozen evidence (experiment IDs, contracts, receipts, wandb history), serialized keys, checkpoint fields, `x-etude-*` wire headers, or `etude.*` browser storage/schema IDs.
- Name things at their producer for the steady state (no `native_` transition qualifiers), keep wrapped interface nouns on wrappers, qualify generic roles by domain unit, do not reuse `recipe`/`manifest`/`replay` for unrelated concepts, and avoid duplicate module filenames across packages.
- When renaming a published API, rename core code and callers to the new vocabulary and keep old names only on thin `DeprecationWarning` wrappers tagged `# compatibility: remove in X.Y.Z (graph name)` (`//` in Rust).
- Keep exploratory capabilities off `PUBLIC_MODULES` (internal modules/classes, no new methods or params on published types) until settled. Keep `main` patch-clean during `0.Y.x` (`--allow-break` is break-glass only; hold `0.(Y+1).0` removals for minor cut — see `docs/development.md#patch-clean-main`). Stage release sdists via `scripts/release/prepare.py`.

- Dependencies flow from Manabot and Academy to Managym. Academy never imports Manabot or Torch. Discover optional bots through `managym.bots` entry points and verify historical replays through `managym.academy.bots`. Manabot never imports Academy.

## Commands

- Run all Python commands through `uv` (`uv run <cmd>` or `.venv/bin/<cmd>`; installed Academy uses `uv run --no-project managym academy`).
- Development uses CPython 3.13 (`uv venv --python 3.13`) with 3.12 consumer support; do not claim free-threaded or 3.14+ support, preserve frozen experiment pins, and never replace another checkout's `.venv`.
- For native extension rebuilds, see [Rust commands and bindings](managym/AGENTS.md#rust-commands-and-bindings).
- Etude source identity hashes `git ls-files`; mark new files with `git add -N <path>` and stage deletions before local eval fixtures or admission can fail with `identity_path_without_files`.
- `lf pr publish` stages all tracked edits — temporarily preserve unrelated edits outside the checkout before publishing (`docs/workflows.md`). Validate `.lf/` edits with `uv run python scripts/check_loopflow_workflows.py`.
- In Loopflow Graph steps, run builds and tests in the foreground (split long checks), wait for results before answering, and commit your own edits. Keep scratch notes local and untracked.
- Package style guides live in `manabot/README.md` and `managym/README.md`; avoid transient change-narration comments.

## Testing and host safety

- **NEVER intentionally induce load** (CPU burners, busy loops, stress tools) on local, CI, or remote hosts — use controlled fixtures (`TESTING.md`).
- **Do the RAM math before any neural run so we don't OOM.** Run recipe-size neural training and training-throughput benchmarks on rented GPUs via hosted Etude Server (`https://server.etude.gg`, `ETUDE_SERVER_URL`/`ETUDE_SERVER_KEY`), and keep heavy neural evals off smaller hosts (`mini-heart`, `mini-r2`: no `etude.eval.worker` there). High-RAM development Macs (e.g., 128 GB M4 Max) may run local neural evals (`etude eval`) once the memory math is done: `ETUDE_EVAL_WORKERS=1`, one process at a time, no concurrent heavy builds/evals, no retry loops, and verify peak RSS (counting MLX/MPS unified memory) leaves ≥1/8 host RAM free. **Never rent GPUs for card coverage or pure-CPU Rust/heuristic/Forge runs** (`bench_steps`, `bench_search`, `bench_states`, heuristic sweeps, CPU Forge checks; ~200–300 MiB RSS): run locally sequentially (`CARGO_BUILD_JOBS=2`, bounded threads, `/usr/bin/time -l` retired instructions) plus CI `Engine Budget`. After any kill/hang/reset, check `/Library/Logs/DiagnosticReports/JetsamEvent-*.ips` and move off-host.
- Run targeted tests via `uv run python -m pytest` from repo root so the checkout shadows any installed `managym` wheel. Check `docs/development.md#validation-by-change-area` for required validations.
