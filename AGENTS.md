## Subsystem guides

- Before working under `academy/`, read `academy/AGENTS.md`.
- Before working under `experiments/`, read `experiments/AGENTS.md`.
- Before working under `manabot/`, read `manabot/AGENTS.md`.
- Before working under `manabot/eval/`, read `manabot/eval/AGENTS.md`.
- Before working under `manabot/training/`, read `manabot/training/AGENTS.md`.
- Before working under `managym/`, read `managym/AGENTS.md`.
- Before working under `managym/academy/`, read `managym/academy/AGENTS.md`.
- Before working under `managym/cards/`, read `managym/cards/AGENTS.md`.

Read every listed guide that covers your work, including parent directories.
Package READMEs explain how the subsystem works. Agent guides record its constraints.

Never add "Co-Authored by:" tags in commits

## Naming

- **Manabot** — the whole project and public brand at `manabot.gg`.
  The repository is `loopflowstudio/manabot` (renamed at Jack Heart's request
  on 2026-10-15).
- **Academy** — the browser UI for inspecting bots and replays: the `managym.academy`
  package, its Svelte frontend in `academy/ui`, and their service namespaces. It is distributed with managym and uses optional training bot capabilities. The project website uses Manabot.
- **manabot** — the bot, and the Python training library/CLI. Indefinite
  noun: you train *a* manabot.
- **managym** — the rules environment the agent lives in.
- **Etude** — the separate launching and experiment system. Its public client
  is `loopflowstudio/etude`; the private research service is
  `loopflowstudio/etude-studio` (repository split verified 2026-10-15).
  The import name `etude` and the service integration variables
  `ETUDE_URL` / `ETUDE_TOKEN_FILE` belong to that system, never to the app.
  Always ASCII (never "Étude").

Jack Heart selected Manabot and `manabot.gg` on 2026-10-14, replacing the
provisional Fantasia project name.

Boundary rule: browser UI is Academy; training and evaluation is manabot; the
rules engine is managym; experiment launching and recording is Etude. So
the play server, experience protocol, curated packs, and their env/error
namespaces (`ACADEMY_PLAY_*`) take Academy names, while training
infrastructure (wandb project, presets, ops jobs, `MANABOT_*` config vars)
keeps manabot names. Frozen evidence — experiment IDs, contracts,
receipts, wandb history — is never renamed, and neither are the compatibility
surfaces that predate the Academy name: the `x-etude-*` wire headers,
`etude.*` browser storage keys and schema identifiers. The hosted website is
`fantasia-website` (`manabot.gg`), with deployment secrets in Doppler
`manabot/prd` (Jack Heart, 2026-10-14); `etude.gg` and its legacy aliases
redirect to `manabot.gg`, preserving paths and queries. Academy runs locally
and has no hosted play service. Namecheap is the registrar and
Cloudflare manages DNS. "Sepia Etude" remains the name of the visual language.

Name a thing for what it is where it is produced (`catalog_tokens`,
`record_vocabulary` in `managym`; consumer-specific names in `manabot`), for
the steady state where it is the only path (no transition qualifiers like
`native_` contrasting with a deprecated path), keeping the wrapped interface's
noun on wrappers (`RecordedVectorEnv`) and qualifying generic roles with their
domain unit (`decision_weights`, `SnapshotScorer`). Do not reuse established
terms (`recipe` for training recipes, `manifest` for content packs, `replay`
for seed-and-action replays) for unrelated concepts, even internally, and avoid
duplicating module filenames across packages. When renaming or replacing a
published API, rename surviving core modules and functions into the new
vocabulary, convert callers, and keep the old names only on thin compatibility
wrappers emitting a `DeprecationWarning` targeting the next minor release.
Tag each removal site, including temporary readers for older checkpoints and
training saves, with the release-tested `# compatibility: remove in X.Y.Z (graph name)`
marker (`//` in Rust).
Serialized keys, checkpoint fields and frozen evidence keep their spelling.

Published library API and patch-clean `main`: `manabot`'s published surface is
the fifteen modules in `PUBLIC_MODULES` (`scripts/public_api.py`, mirrored in
`manabot/README.md#library-api`), each defining `__all__` while package
`__init__.py` files stay empty; no unpublished `manabot` module defines
`__all__`. `managym`'s top-level surface is
`managym/__init__.pyi`. `Prepared`, `Collector`, `Prefix`, and `MemoryArchive`
are opaque handles (class identity promised, internal fields free to evolve);
everything else in `manabot` is internal. Keep exploratory capabilities off
the published surface (internal modules and classes, not new methods or
parameters on published ones) until their design settles, so iterating on them
needs no minor release. `tests/public_api.json` snapshots the
published surface and `tests/test_public_api_contract.py` plus
`tests/infra/test_external_consumer.py` enforce it. During a `0.Y.x` cycle,
`main` stays patch-compatible so `0.Y.(Z+1)` can be cut from `main` at any time:
run `uv run python scripts/public_api.py check`, use plain
`uv run python scripts/public_api.py record` for non-breaking additions only
(`--allow-break --reason "<why>"` is break-glass only), and hold PRs that remove
`0.(Y+1).0`-deprecated compatibility graphs to merge together immediately before
cutting `0.(Y+1).0` ([patch-clean main](docs/development.md#patch-clean-main)).
For additive output keys on a published `TypedDict`, use `NotRequired` on the
patch line so existing code can still construct values with the previous keys.

Code dependencies flow `managym.academy` → `managym` and `manabot` → `managym`.
Academy never imports manabot or Torch; optional bot capabilities are discovered
through the `managym.bots` provider entry points; optional historical replay/advice
capabilities use `managym.academy.bots`.
PyPI distributes the engine as `managym` and training as `manabot`, released
together at the same version. Release builds use `scripts/release/prepare.py`
to stage self-contained source archives; direct engine sdists from the workspace
do not preserve shared asset paths. `manabot` requires that exact `managym` version;
`manabot.managym` is a compatibility alias to the same engine. manabot never imports
Academy, eagerly or lazily (`tests/test_package_boundaries.py` enforces it).
The engine wheel retains `managym/src/**/*.rs` and `managym/Cargo.lock` for
source-byte identities. Keep wheel exclusions narrow: `**/cards/**` and
`**/state/**` also match engine modules under `src/`.

## Style

- Etude evaluation source identity reads `git ls-files`. Mark a new source file
  with `git add -N <path>` before running an evaluation fixture that fingerprints
  it; untracked files fail admission with `identity_path_without_files`.
- Package style guides live in `manabot/README.md` and `managym/README.md`.
  Avoid transient comments that denote changes.
- Loopflow discovers repository graphs in `.lf/graphs/`, not legacy `.lf/flows/`.
  Compose builtin graphs; use narrowly named forks for domain review placement.
  Validate changes with `uv run python scripts/check_loopflow_workflows.py`.
  See [work boundaries](docs/workflows.md).
  `lf pr publish` stages tracked edits, including edits left after a path-scoped
  commit. Temporarily preserve unrelated edits outside the checkout and restore
  them after publication.
- In a Loopflow Graph step, run builds and tests in the foreground. Split long
  checks into smaller foreground calls and wait for their results before the
  final answer. Commit your own edits, scratch notes included, before finishing.

## Commands

- **Use uv everywhere for Python installation and execution guidance.** Never
  suggest bare `pip install`, including in docs, quickstarts, CLI errors or
  troubleshooting. Use `uv venv`, `uv pip install` and `uv run`; installed
  Academy examples use `uv run --no-project managym academy`. Preserve exact
  historical quotes and frozen evidence.
- **All Python commands run through uv.** This repo's environment is
  uv-managed; bare `python`, `uvicorn`, `pytest`, `maturin` etc. will miss the
  venv or pick the wrong interpreter. Always `uv run <cmd>` (or
  `.venv/bin/<cmd>` when a script must reference the interpreter directly).
  Never emit an un-uv'ed Python command in docs, scripts, or instructions.
- Development uses ordinary CPython 3.13; consumers also support 3.12. Fresh
  development venvs: `uv venv --python 3.13`. Keep source syntax compatible with
  3.12 and validate both interpreters in isolated consumer environments. Do not
  claim free-threaded or newer interpreter support. Preserve frozen experiment
  interpreter pins and never replace another active checkout's environment.
  Public Torch requirements split identical Linux/non-Linux minimums: uv 0.9.22
  otherwise applies group-specific CPU/CUDA indexes across platform branches.
  Keep those markers aligned with the runtime groups; validate a locked sync,
  since lock resolution alone can select an unusable platform wheel.
- Inspect a bot in the browser: `./scripts/play` (installs locked local dependencies,
  starts backend + frontend, and stops both on Ctrl-C).
- For native extension rebuilds, see [Rust commands and bindings](managym/AGENTS.md#rust-commands-and-bindings).

## Forced decisions

Every game runner, benchmark and Academy session uses native trivial-decision
skipping (`skip_trivial`, on by default); a decision with one legal action is
never shown to a person or sent to a model or policy (Jack Heart, 2026-10-28).
Turning it off is for explicit debugging only. Outside tests, the only code
that does is the constructed-position fixtures listed in
`tests/env/test_skip_forced_decisions.py`; they play no game for a person,
model or policy.

## Testing

**NEVER intentionally induce load for testing**, including debugging,
benchmarks or demos, on local, CI or remote hosts. No CPU burners (`yes`),
busy loops, stress tools or artificial resource pressure. Use controlled
fixtures and injected measurements; see [TESTING.md](TESTING.md).

**Keep full-size workloads off the development host.** The laptop runs many
Tasks, builds and a person's applications at once, and one process that
exhausts memory resets all of them. On 2026-12-01 a single local MLX
self-play update (256 streams, w384l8 student with a w160l8 teacher) reached
102.8 GiB on the 128 GiB M4 Max and reset the machine; Loopflow then restarted
every interrupted run, including the one that caused it.

- Run training updates, throughput benchmarks and learner probes at recipe
  size (hundreds of streams, wide models) on a rented GPU. Locally run the
  small fixtures in `tests/` and reduced shapes that preserve the comparison.
- Before a local run larger than a test fixture, measure its peak RSS at a
  small size (a few streams, one update) and scale only if the projected peak,
  added to what the host is already using, leaves one eighth of its RAM free.
  MLX and MPS allocations count: unified memory is host memory.
- Start one such process at a time and never in a retry loop. After a kill,
  hang or reset, read `/Library/Logs/DiagnosticReports/JetsamEvent-*.ips`
  before starting anything again, and move the workload off the host rather
  than repeat it.
- A plan that names the laptop as a measurement host states the expected peak
  memory beside it.

**No test runs for five minutes.** Keep learning tests bounded under CI's
parallel workers. Use bucketed shapes for small boards when they preserve the
comparison, and restore any Torch thread limit changed by the test.
Run targeted tests of the change and its existing consumers. Run
`uv run python -m pytest` from the repository root when a managym wheel is
installed so tests import the checkout's Python modules. Etude source identity
checks need the tracked engine paths from that checkout.
When policy input width or scale changes, include model tests that call
projections directly. Dense reference tests should apply the model's saved
readings before projection and keep the control that proves the behavior.

Read [validation by change area](docs/development.md#validation-by-change-area) for the
checks required by the affected package and workflow.

Use distinct Python test filenames across test directories: the configured
pytest import mode shares their module namespace, so duplicate basenames fail
collection even when the tests pass individually.
