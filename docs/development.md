# Development

How to develop in this repository: commands, required checks, CI, releases,
the clean-machine play proof, and where retained evidence lives. Repo-wide
conventions and links to subsystem guides live in [AGENTS.md](../AGENTS.md).
Test-resource rules are in [TESTING.md](../TESTING.md).

- [Environment and commands](#environment-and-commands)
- [Validation by change area](#validation-by-change-area)
- [CI](#ci)
- [Releases](#releases)
- [Clean-machine play proof](#clean-machine-play-proof)
- [Retained evidence and archived corpora](#retained-evidence-and-archived-corpora)

## Environment and commands

From the repository root:

```bash
uv sync --locked --python 3.13 --extra dev --extra artifacts
uv run manabot --help
```

This prepares the development environment and displays the CLI commands. The
root project owns that environment and the `manabot` distribution; the uv
workspace installs its matching `managym` member from this source tree.
Development uses ordinary CPython 3.13; consumer compatibility includes 3.12.
Keep shared Python source compatible with 3.12. Free-threaded builds and newer
interpreters are outside the supported contract.

Every Python command runs through uv (`uv run ...`). `uv sync` builds the local
engine extension. After changing Rust, rebuild the wheel from `managym/` and
replace the `.so` atomically. [Extension rebuild instructions](../managym/AGENTS.md#rust-commands-and-bindings)

- `./scripts/play` installs the locked play runtime and starts backend and
  frontend; it is the only clean-machine-certified play command.
  `uv run scripts/play.py` works in an already prepared environment but cannot
  diagnose a missing `uv`. Development flags: `--port`, `--frontend-port`,
  `--no-frontend`, `--demo learn`.
- `uv run etude train manabot/recipes/local.py` runs a training smoke.

Use the locked Etude client (`etude-sdk>=0.7.0,<0.8`, locked to `0.7.0` in
`uv.lock` and `play-runtime`) alongside `torch>=2.15.0`.

Install the locked client and verify declarations offline:

```bash
uv sync --locked --python 3.13 --extra dev --extra artifacts
uv run etude check experiments/tla_trial_template.py
```

When changing the dependency, update `pyproject.toml`, run `uv lock`, and commit
both metadata and lock before preparing an experiment. Keep consumer install
commands in `.github/workflows/release.yml` on the same release. Hosted launches
coordinate through Etude Server (`https://server.etude.gg`, configured with
`ETUDE_SERVER_URL`/`ETUDE_SERVER_KEY`); check standing runs with
`uv run etude status`.
See [experiments](experiments.md#what-an-experiment-is).
Training setup uses `uv sync --locked`; it never resolves a fresh branch head.
Retained experiments keep their original source and lock, including the v7
representation study's historical Git source pin. Never downgrade the current
launcher to reproduce a historical experiment; use its isolated frozen source.

### Rust worktrees and build cache

When working across multiple Git worktrees on one machine, manabot uses
Loopflow's shared build cache. Install or refresh the hook from any manabot
checkout using a Loopflow revision that includes nested Cargo target discovery.
Older revisions look for `target/` at the repository root. Manabot's Cargo
workspace and target are under `managym/`.
[LOO-1142](https://linear.app/loopflow/issue/LOO-1142/discover-nested-cargo-targets-when-seeding-fresh-worktrees)

```bash
uv run --no-project --with tomlkit python /path/to/loopflow/scripts/build_cache.py install
```

`install` configures the pinned `sccache` wrapper in `~/.cargo/config.toml`,
records this repository's worktrees in `~/.cache/loopflow/sccache.json`, and
installs the shared Git `post-checkout` hook. Create a worktree and check its
cache status from inside the new checkout:

```bash
git worktree add --detach ../manabot.try-seed HEAD
cd ../manabot.try-seed
uv run --no-project python "$(git rev-parse --git-path hooks/loopflow-build-cache.py)" status
```

```text
wrapper  ~/.local/share/loopflow/sccache/<rev>/bin/sccache (pinned)
daemon   pid 7397, ~/.local/share/loopflow/sccache/<rev>/bin/sccache, up 18:09; configured idle timeout sccache default (600s) (next start)
roots    87 of 87 loaded; this checkout loaded
seed     managym/target from ../manabot at cbcfcdc923
Rust     55 hits, 107 misses
cache    10.0 GiB of 10.0 GiB
```

The hook registers the checkout root for `sccache`. If registration stopped
the shared daemon, the next build starts its successor with the root loaded.
Separately, the hook finds `managym/Cargo.lock` and attempts to copy-on-write
clone an idle sibling's `managym/target/debug/{.fingerprint,build,deps}`.
Each checkout builds its own executables and owns its incremental state.

The `seed` line reports the clone receipt in `managym/target/.loopflow-seed`.
Cargo decides which units it can reuse. Checkout gives every source file a new
modification time, so the first build in a fresh checkout recompiles every
workspace crate even after a one-card edit; the seed supplies the third-party
units. Later edits in that checkout rebuild only what depends on them. Run a
directed test with verbose output and look for `Fresh` units:

```bash
cd managym
CARGO_BUILD_JOBS=2 cargo test --locked -v -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

On a fresh checkout, an absent seed receipt or a seed reported for root
`target/` means Cargo starts with a cold `managym/target`. A registered
checkout can still get `sccache` hits on that build. Cloning requires APFS
(macOS) or a reflink-capable Linux filesystem and an idle, built sibling.
For an existing worktree created before the hook was installed, or after
clearing `managym/target`, run the hook directly from the checkout root:

```bash
HOOK="$(git rev-parse --git-path hooks/loopflow-build-cache.py)"
uv run --no-project python "$HOOK" seed           # no-op if managym/target already exists
uv run --no-project python "$HOOK" register       # refreshes ~/.cache/loopflow/sccache.json
uv run --no-project python "$HOOK" status --json  # machine-readable status and seed target
```

[Paired worktree measurements](benchmarks/worktree-seeding.md)

## Validation by change area

### Verify a diff locally

From the repository root, preview or run the focused checks for the current
diff. Install `cargo-nextest`, then prepare the checkout once. The verifier
builds the dev extension when needed, so this sync skips the release build.

```bash
uv sync --locked --python 3.13 --extra dev --extra artifacts --extra play --no-install-package managym
uv run --no-sync python scripts/verify_plan.py plan
uv run --no-sync python scripts/verify_plan.py run
```

The default base is the merge base of `HEAD` and `origin/main`. To verify one
implementation pass, use `uv run --no-sync python scripts/verify_plan.py run
--base <pass-start-commit>`, with the commit from before the pass began. Use
`--base HEAD` while the whole pass is uncommitted. Both forms include staged,
unstaged and non-ignored untracked files.

The preview lists runnable commands, required test names and the CI jobs selected
for each changed path (`gate_jobs`). Use it to see the exact scope of a mixed
diff. The common Rust routes appear below.

| Change | Focused checks |
| --- | --- |
| Card source or behavior test | Its module in the owning Cargo test binary |
| Card test root, set registration or bucket manifest | The owning binary |
| Printing records (`printings/*.tsv`) | Printing and catalog tests and Oracle rulings guard |
| Collation data (`collation/*.json`) | Catalog tests |
| Rules, game state, shared card or token code, test support | All card targets, plus representative Rust or Python checks where CI selects them |
| Observation rows, encoding, history, effects or vocabulary | Native observation and card observability tests, named-layout and capacity checks. Effect projection and vocabulary also select Python effect-token and admission tests. |
| Vector or snapshot handling | Vector slot-load or replay-divergence tests and the corresponding Python checks |
| A Cargo-tested example | The example with its required features. Curated inputs select `bench_search` and `bench_layers`. Engine `benchmark_*.rs` modules select every tested example requiring `benchmark`. |
| Clone allocation test or its shared engine inputs | The named allocation test, alongside ordinary checks for shared inputs |
| Shared Cargo or nextest configuration | All card targets, the allocation test and all Cargo-tested examples |

Paths without a focused route follow the CI selector. Rust Tests adds
representative rules, conformance and vector checks. Python Unit Tests or
Integration adds four representative Python files. If the diff selects only
CI jobs, the runner prints them and leaves the receipt absent.

**Rust checks** run serially from `managym/` with two Cargo build jobs and two
nextest test threads. Card targets share one invocation. The verifier and CI
use the checked-in `ci` timeouts and pass `--ignore-default-filter` so every
explicit selection runs. Each invocation gets a fresh nextest store and reads
the JUnit path from `[profile.ci.junit]`. Every selected card module needs a
pass in its owning binary. Observability also requires the exact exhaustive
effect test. See [card test roots](../managym/cards/tests/cards/README.md#test-roots).

CI checks ordinary examples and card tests in the same suite report. A second
run covers the allocation test and feature-gated examples. Each selected
example must report a pass. The footprint example and allocation binary must
pass their named tests. Cargo metadata identifies tested examples and their
features for both CI and local checks.

**Python checks** follow Rust checks. The context, CI selection, release and
verifier tests can run without building the engine. When other Python tests
are selected, Maturin builds a dev wheel from `managym/` with the root uv
project so Cargo sees the workspace configuration and embedded data. The runner
atomically installs the extension before starting pytest from the repository root.

**The receipt** at `.cache/verify-plan.json` records the resolved base and head,
Git-visible checkout digest, plan, executed commands, result and elapsed time.
Each selected Python file gets `passed`, `skipped` or `no-tests`. One passing
test makes a file count as passed. Failed or interrupted checks, an empty plan
or a Git-visible edit during the run leave no passing receipt.

For debugging, run a command from the preview in its listed directory. After
the fix, rerun the original `run --base` scope. Each retry executes the checks
and reuses warm build artifacts because the Git digest covers only source.
[Warm verifier timings](benchmarks/engine-rebuild.md#warm-card-verification-with-junit-proof)

### Targeted checks

Polish and validate only the current branch scope. **NEVER intentionally induce
load for testing**; follow [TESTING.md](../TESTING.md) for resources and
subprocesses, including benchmarks, debugging and demos.

**Rust managym workspace** (`managym/Cargo.toml`,
`managym/src/**`, `managym/state/**`, `managym/cards/**`, `managym/tests/**`):

```bash
cd managym
export CARGO_BUILD_JOBS=2
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo nextest run --test-threads 2   # or cargo test -- --test-threads 2
```

For a card edit in `managym/cards/data/<set>.json`, run these from `managym/`.

```bash
export CARGO_BUILD_JOBS=2
cargo check -p managym-cards
MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog
cargo test -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

Pass every affected `--test <root>` in one invocation. Add directed rules,
conformance or scenario tests when `state/` or `src/` changes. CI runs the
full debug suite. The `dev` and `test` profiles use `incremental = false` so
ordinary builds reuse `sccache` entries across worktrees.
[Card test workflow and test roots](../managym/cards/tests/cards/README.md) ·
[Card rebuild measurements](benchmarks/card-rebuild.md) ·
[Test-profile and Python binding rebuild measurements](benchmarks/engine-rebuild.md)

The dev profile builds at opt-level 1, keeping debug assertions and overflow
checks while running the suite about 3x faster; release-only passes are not
enough. `cargo nextest run` runs every binary's tests in parallel, where
`cargo test` runs binaries one after another; `--profile ci` adds CI's 5-minute
per-test limit (`managym/.config/nextest.toml`). Select a binary while iterating
(`cargo nextest run --test-threads 2 -E 'binary(rules_tests)'`). On a shared
host, finish one checkout's builds and tests, including Maturin wheel builds,
before starting the other checkout's checks. `--all-features` builds the PyO3
bindings. If the default `python3` is newer than PyO3 supports, set
`PYO3_PYTHON=../.venv/bin/python`. A failure of
`cargo test --all-features` for missing Python dev/link symbols is environment
setup, not engine correctness. Record unavailable tooling in the gate summary.

**Engine cost on large boards.** Random play and the Engine Budget decks
rarely build big boards, so a change to mana payment, legal-action, target or
combat enumeration, layers, triggers or observation encoding also runs the
[stress states](#stress-states) it could make expensive, before and after, on
one machine.

**Authored rules, worlds and setups.** Run the complete debug Rust suite,
including semantic-kernel conformance, and focused browser interactions. Also:

- `uv run --extra dev pytest tests/semantic/test_elemental_world.py -q`
  for Elemental roster or training-admission changes; its PPO smoke reloads the
  final checkpoint the recipe's loop writes.
- `uv run pytest tests/academy/test_choice_navigation.py -q`: browser coverage
  replays only two of its retained positions. Bind refreshed positions to a new
  world file and retain prior evidence.
- A world or manifest change also needs `tests/academy/test_learn_setup.py`
  (its Learn fixture pins manifest and state digests) and
  `uv run --extra dev pytest tests/model/ -q` (checkpoint loading, the
  [pinned pilots](#pinned-pilots) and refusals by column, key and input
  version). [manabot/AGENTS.md](../manabot/AGENTS.md) lists the arena-admission and monitoring suite for world
  or observation-shape changes.
- Trigger-order browser cases need the test-only ASGI root in
  `academy/ui/playwright.release.config.ts`. After building the frontend, run
  `npm --prefix academy/ui run test:e2e -- --config playwright.release.config.ts trigger-order.spec.ts`
  with isolated `ACADEMY_RELEASE_API_PORT` and `ACADEMY_RELEASE_FRONTEND_PORT`.

**Training resume and game errors.**
`uv run --extra dev --extra artifacts pytest tests/training/test_self_play_loop.py tests/training/test_training_run_record.py tests/training/test_recipe_etude.py tests/training/test_game_errors.py tests/training/test_training_game_journals.py -q`.
Run `uv run --extra dev pytest tests/training/test_torch_continuation.py -q`
for portable state, sampling-domain changes, retired MLX save refusal, and historical Torch saves.
On Apple Silicon, run the Metal subprocess cases serially. Resume restores
learner state and native streams at the saved update boundary.
Changes to observation encoding or action selection also require
`uv run --extra dev pytest tests/env/test_observation.py tests/training/test_action_cutoff.py tests/verify/test_native_buffer_capacities.py -q`.
Collector or batch-closure changes also require
`uv run --extra dev --extra artifacts --extra reports pytest tests/training/test_batch_closure.py tests/training/test_collection.py tests/model/test_layer_input.py tests/semantic/test_elemental_world.py -q`.
Fixtures asserting exact transition counts must explicitly select
`batch_closure="exact-quota"` (and `learning_seats="one"` when asserting the
rectangular `[transitions, streams]` shape; two-seat exact quota packs
`streams × transitions` rows into `[rows, 1]` with explicit trajectory spans);
whole-game closure treats the transition quota as a minimum.
The native encoder is the only one, so an observation change is written once
in `managym/src/agent/` with a directed test that asserts its named columns or
rows on a constructed position, and its `observability.rs` entry. Python
names a column it reads by its native name (`column("facts", "value")` in
`manabot/env/observation.py`), and `ObservationSpace` takes every shape from
its native `layout`, so moving or widening a column needs no
Python edit; renaming one fails the import. Run
`uv run --extra dev pytest tests/env/test_named_observation_layout.py -q`
after changing the layout. Action overflow is checked at the
public encoder boundary, before the retained action list reaches row encoding.
For changes to effects, runtime projections or token registrations, run the
debug emission, exhaustive witness and Python admission checks in the
[effect vocabulary guide](../managym/cards/tests/cards/README.md#effect-vocabulary-checks).
Changes to retained execution or its record vocabulary
also require
`uv run --extra dev pytest tests/model/test_record_coverage.py -q` after rebuilding
the native extension. This bounded sweep checks that emitted execution tokens
have catalog rows, including decisions reached through changed game paths.

**Local-update search.** Run `tests/sim/test_local_update.py`,
`tests/sim/test_local_update_sampling.py` and
`tests/sim/test_search_command_evidence.py` together. The model integration group
includes all three: collection alone cannot check receipt replay, terminal
frontiers, deadlines or atomic Command rejection. When games are restricted to
a remote host, defer the game-based cases to that job explicitly.
`tests/sim/test_local_update.py` checks the defaults, compact rollout evidence
and native frontier encoding against full evidence: the same roots and seeds
must choose identical Commands and write identical tensors. It also checks that
v3 receipts and registrations omitting `rollout_evidence` still read as full
evidence. A change to `managym.encode_observation_batch` also runs
`tests/env/test_observation.py` and the debug native suite.
Inspect collector fixtures before selecting laptop-safe model tests:
`open_collector` defaults to `batch_closure="complete-games"`, so even
`collect(collector, model, 1)` can play a complete game.

**Tracking and offline reports.** Tracking or report discovery:
`uv run pytest tests/training/test_time_cohort.py tests/training/test_recipe_etude.py -q`;
the recipe proof checks local tracking, stop/resume, immutable checkpoints and
belief output provenance.

**Python package and CLI moves.** Training command retirement:
`uv run --extra dev pytest tests/training/test_train_command.py -q` (the
migration message must be available without training SDK imports).
Adding, renaming or removing an Etude experiment also
requires updating its exact discovery inventory and running
`uv run --extra dev --extra artifacts --extra evaluation pytest tests/eval/test_experiment_files.py -q`.
When integrating a frozen pilot with a changed world or tensor schema, run its
focused tests too. Synthetic scheduling/analysis fixtures must pin both identity
and schema; test real runtime rejection separately, and keep those fixtures off
replay, encoding and training paths. Never rewrite frozen protocols to fit the
current runtime.
Store synthetic checkpoints for checkpoint-time scheduling tests with an injected
wall clock, and cover both relative run speeds; filesystem timing must not decide
the expected matchup set.
When moving modules, tests or entry points, collect the
exact paths in `.github/workflows/manabot-integration.yml` and run
`uv run --extra dev pytest tests/infra/test_ci_selection.py tests/infra/test_release.py -q`.
Moves between Academy and checkout-only conformance tools also require
`uv run --extra dev pytest --collect-only tests/academy/test_authored_match_authority.py tests/academy/test_authored_match_parity.py tests/academy/test_learn_evidence.py -q`
to catch stale module-level imports before running the affected behavior checks.
Academy package, bot or fixture moves also require
`uv run --extra dev pytest tests/model/test_world.py tests/model/test_policy_input_rejection.py -q`
and `npm --prefix academy/ui run test:e2e -- --config playwright.release.config.ts --list`.
These cover checkpoint admission consumers outside Academy's test directory and
browser fixture imports, which Svelte checks and Vitest do not collect. Run the
affected browser specs against the built frontend after collection succeeds.
Package initializer changes also require
`uv run --extra dev --extra artifacts --extra evaluation pytest tests/test_package_boundaries.py -q`.
Training CLI changes need the installed-wheel smoke from
[Build and verify](#build-and-verify); a source-tree smoke cannot verify the
installed entry point.

Check changed Python modules and type stubs with
`uv run --extra dev ruff check --fix <paths>` and
`uv run --extra dev ruff format <paths>`. Include moved `.pyi` files: the
compatibility stub is part of the public package surface.

**Published library API.** After changing any of the fifteen published `manabot`
modules ([Library API](../manabot/README.md#library-api)) or
`managym/__init__.pyi`, verify the public contract and external consumer path:

```bash
uv run python scripts/public_api.py check
uv run --extra dev pytest tests/test_public_api_contract.py tests/infra/test_external_consumer.py -q
```

For non-breaking additions on the current `0.Y.x` line, update
`tests/public_api.json` with `uv run python scripts/public_api.py record`. See
[Patch-clean main](#patch-clean-main) for breaking changes and minor rollovers.

**Policy backends.** Update, policy-input, or backend changes need
`uv run --extra dev --extra evaluation python -m pytest tests/model/test_torch_backend_protocol.py tests/model/test_torch_container_load.py tests/model/test_prepare_rows.py tests/model/test_mlx_backend.py tests/eval/test_etude_agents.py tests/test_package_boundaries.py -q`.
MLX cases skip where `mlx` is unavailable; run them on Apple Silicon with
`--extra mlx` to verify MLX Metal forward parity (`float32` and `bfloat16`),
`ModelConfig` field classification, and unsupported-checkpoint fallback to MPS.

**Loopflow workflows.** With `lf` installed, run
`uv run python scripts/check_loopflow_workflows.py` for graph/skill changes.
It uses real compilation/discovery and checks iteration, delivery and experiment
review boundaries without launching agents, games or training. The
[work boundaries](workflows.md) document defaults and migration limits.

**Context guides, research and experiment ledger.** Put each rule in the
deepest guide covering its code. List each scoped guide in the root routing
table and give every guide a sibling `CLAUDE.md -> AGENTS.md` symlink. Keep
root within 18,000 bytes and each scoped guide within 23,000 bytes. Split a
guide by directory as it approaches its limit.

For guide, symlink, ledger and research edits, the diff verifier selects the
test below. It checks guide sizes, routes, symlinks, linked headings, ledger
fields and report paths. Release archives exclude the guides, symlinks and ledger.

```bash
uv run --no-sync python -m pytest tests/infra/test_context_docs.py -q
```

**New Python test modules.** Basenames must be unique across unpackaged test
directories. Collect new modules with the existing tests of their CI invocation
(`uv run pytest --collect-only`); isolated file runs miss name collisions.

**Play layout.** Run `combat-presentation.spec.ts` for board/sidebar geometry
and narration controls, and `npm --prefix academy/ui run test:e2e:release`.
Settle narration through `finishBoardNarration` before captures; reduced motion
does not stop semantic beat timers.

**Game history.** Exercise `game-history.spec.ts` against an isolated
built SPA/ASGI instance
([Academy isolated browser validation](../managym/academy/README.md#isolated-browser-validation)),
including empty results, visible request errors and retry, replay and resume.
Replay-projection changes add the relevant history and replay cases; match
terminal traces by the live game's id (replays omit the deal seed). Treat
unexpected failures in conformance receipts as gate blockers: investigate
drifted traces before re-recording the three active receipts in place with
`./scripts/record-conformance` ([conformance fixtures](../conformance/README.md)),
and never regenerate frozen historical receipts or relax historical checkpoint
validation to pass.

**Academy drift gates.** `tests/academy/test_academy_drift_gates.py` runs in
Protocol v1 Conformance, Academy UI and Academy Integration to keep the server,
browser and `protocol/` surfaces aligned without a manual list of retired paths:

```bash
uv run --no-sync python -m pytest tests/academy/test_academy_drift_gates.py -v
```

```text
tests/academy/test_academy_drift_gates.py::test_http_routes_match_ui_callers PASSED
tests/academy/test_academy_drift_gates.py::test_ws_play_request_types_have_ui_senders PASSED
tests/academy/test_academy_drift_gates.py::test_protocol_schemas_and_fixtures_are_consumed PASSED
```

The gate matches route paths in `managym/academy/server.py` with `/api/` and
`/ws/` paths in non-test `academy/ui/src/` in both directions. Every
`/ws/play` discriminator in the `PlayRequest` union must have a sender in
`academy/ui/src/`, and each sender must have a server request type. Every
`protocol/*.schema.json` must have a production consumer, and every
`protocol/fixtures/*.json` must have Rust, Python, and TypeScript conformance
consumers. Compatibility removal deadlines
(`# compatibility: remove in X.Y.Z (...)`) stay enforced by
`tests/infra/test_release.py::test_compatibility_removal_deadlines`, and
`tests/infra/test_module_hygiene.py` requires such a marker above every
`DeprecationWarning`, `@deprecated` and `sys.modules` alias. The same test
fails when only tests reach a module under `manabot/` or `managym/academy/`:
delete it, move it to `tests/fixtures/`, or give a reason in its `TEST_ONLY`
table.

**Website** (`website/**`): from `website/`, run
`uv run --extra test pytest tests/ -q`. Keep coverage for
parseable blog-only sitemap XML, the root redirect, and the plain-text
`/healthz` Fly probe.

**Clean-machine startup.** Run `tests/academy/test_play_launcher.py` and
`tests/academy/test_clean_machine_verifier.py`, then `./scripts/verify-clean-machine`
under its [empty-artifact precondition](#reference-profile), preserving and
restoring local build artifacts and using unused ports. Keep the 90,000 ms
playable budget, offline reload and session-identity assertions. A local macOS
pass does not certify the Ubuntu CI profile. Startup ordering is a contract:
proof-runner startup overlaps installation once npm is ready; frontend startup
and its first request overlap a cold native build; failure or timeout of either
service reaps the other and the browser runner. Exercise orchestration with
native preparation initially unavailable, since pack validation imports the
engine and a warm launch cannot expose serialized startup.

### Card-batch handoff checks

Run these checks on the final card slice. Together they cover registered cards
against the Scryfall fixture, printings and set tables, admitted-card test
coverage, card-attached Oracle rulings, release-note mechanic rulings, Cranial
Insertion judge Q&A closure, Comprehensive Rules citations, native state edits,
decision and field labels in LLM text, and policy input readings.
Add new checks here when they enumerate a whole vocabulary.

Rebuild and atomically install the native extension for the current catalog
([extension rebuild instructions](../managym/AGENTS.md#rust-commands-and-bindings)).
When cards, meld results, or printed tokens were added, refresh printing
records (`managym/cards/src/printings/<set>.tsv`) and the line-per-printing Scryfall snapshot
(`managym/tests/fixtures/scryfall_cards/<set>.jsonl`) before running the catalog,
Scryfall, and rulings checks:

```bash
uv run python scripts/cards/refresh_printings.py
uv run python scripts/refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz
```

(`refresh_printings.py` downloads `.cache/scryfall/default-cards.jsonl.gz` when
absent; pass a path explicitly to override, or omit `--bulk` on
`refresh_card_fixture.py` to fetch live via batched Scryfall
`/cards/collection`.) Printing records, the Scryfall snapshot and rulings
ledgers use per-set files. The printing refresh appends newly admitted cards.
Local `lf sync` union-merges additions within a set. GitHub can require
that sync when two PRs insert into the same gap. Readers accept any line order
and reject duplicate keys. Adding unrelated cards leaves Academy fixtures,
conformance receipts, tactics admissions, and `.lf/wave/coverage/review.jsonl`
untouched.

Run the Rust commands in `managym/` so Cargo picks up the workspace configuration.

```bash
(cd managym && cargo test --test conformance_tests)
(cd managym && cargo test -p managym-cards --lib printings::)
(cd managym && cargo test -p managym-cards --test catalog)
(cd managym && cargo test --test rules_tests oracle_rulings)
(cd managym && cargo test --test rules_tests mechanic_rulings -- --nocapture)
(cd managym && cargo test --test rules_tests cr_citations)
(cd managym && cargo test -p managym-engine --lib state_edit)
```

For an `admitted_untested` failure, see the [card coverage guide](../managym/cards/tests/cards/README.md#coverage).

**Mechanic closure.** A mechanic (and so a set) is closed only when every
ruling in its Wizards release-notes section is `tested` or `out-of-scope` in
`managym/tests/fixtures/mechanic_rulings/<set>.jsonl` (known rules bugs stay `tested`
with `#[ignore = "<bug task ID>: …"]` and do not block playable cards). For a newly
closing set, add its `(set, url, count)` row to `SETS` in
`managym/tests/rules/mechanic_rulings_ledger.rs`. A PR that closes a mechanic
or set pastes the guard's per-`(set, mechanic)` count table
(`total / tested / ignored / needs / out-of-scope`) and lists any divergences
fixed or filed. [Release-note mechanic rulings ledger](../managym/README.md#release-note-mechanic-rulings-ledger)

**Limited closure.** Complete these steps on the closing PR.

1. Generate `managym/cards/src/collation/<set>.json` with
   `scripts/cards/refresh_collation.py` and register it in `SOURCES` in
   `managym/cards/src/collation.rs`. A set MTGJSON gives no Arena booster
   follows the [paper-booster fallback](../managym/cards/tests/cards/README.md#booster-collation).
2. Remove the host's `SHEETS` entries and split sheet TSVs. Run
   `uv run python scripts/cards/coverage.py refresh --bulk <default-cards.jsonl.gz>`
   to generate its booster worklist and
   `uv run python scripts/cards/refresh_printings.py <default-cards.jsonl.gz>`
   to remove the host from uncollated booster membership in the printing records.
3. Freeze and publish the set's 17Lands PremierDraft trophy-deck and pool corpus
   with `doppler run -p manabot -c prd -- uv run --extra artifacts python scripts/cards/refresh_trophy_corpus.py --set <set>`
   (pass `--no-publish` for an offline check, or `--cards-only` to regenerate
   the distinct pool card list for an already-frozen corpus). Commit both
   `experiments/data.manifest.json` and
   `tests/fixtures/trophy_pool_cards/<set>.json`, and record the trophy,
   eligible, and playable/total pool counts in the PR.
   [Trophy corpora](../managym/cards/tests/cards/README.md#trophy-corpora)
4. Run `uv run python scripts/cards/coverage.py report --set <set> --close <set>`.
   An exit code of 0 clears the collation gate and the offline trophy-corpus
   gate (manifest presence, `pools_sha256` match, and 100% playability of every
   card in `tests/fixtures/trophy_pool_cards/<set>.json`). Add the set to
   `CLOSED_LIMITED_SETS` in `scripts/cards/coverage.py` and
   `CLOSED_COLLATIONS` in `managym/cards/tests/cards/scryfall.rs`.
   `tests/infra/test_card_coverage_audit.py` enforces this gate offline in CI
   for every closed set.
5. Compare the set against 17Lands unopened packs with
   `uv run python -m scripts.cards.validate_collation --table --set <set>`
   and paste the table in the PR. `tests/training/test_pack_collation.py`
   checks the comparison against the accepted tolerances.
   [Booster collation](../managym/cards/tests/cards/README.md#booster-collation)

Then run the Python checks from the repository root:

```bash
uv run --extra dev pytest tests/infra/test_check_scryfall.py tests/infra/test_card_coverage_audit.py -q
uv run --no-project python scripts/rulings_census.py --set <set>
uv run --no-project python scripts/judge_qa_census.py check
uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q
uv run --extra dev pytest tests/model/test_input_scales.py -q
```

For a cross-set change, omit `--set` to audit the whole catalog. Report the
snapshot, status counts, ignored witnesses, and divergences fixed or filed in
the PR. When a set closes, pin its verified ruling count in `CLOSED_SETS`.
Update the pin when new cards or upstream rulings change the count.
[Oracle rulings ledger](../managym/README.md#oracle-rulings-ledger)

Resolve missing or stale judge Q&A rows reported by `judge_qa_census.py check`
in the card PR.
[Judge rules Q&A ledger](../managym/README.md#judge-rules-qa-ledger)

When Python edit surfaces also changed, run:

```bash
uv run --extra dev pytest tests/env/test_game_state_edits.py -q
```

Each check must pass. `card-implement` records results and the tested commit
in `scratch/plan.md`. A result is stale if files outside `scratch/` differ
from that commit. Run missing or stale checks at each handoff. `card-review`
reports failures on its review page. A `card-implement` fix pass and the final
`compress` step update the plan's record.

## CI

`.github/workflows/ci.yml` runs on pull requests, pushes to main and manual
dispatch, and always reports the required aggregate **Tests Result**. A newer
PR revision cancels its obsolete run; main and manual runs do not cancel.

| Job | Runs |
|---|---|
| Rust Tests | Debug nextest in `managym/`, including `semantic_conformance_tests`. The ordinary suite and feature-gated targets bypass the `ci` profile's default filter and keep its timeouts. |
| Python Unit Tests | `tests/infra/`, clean-machine verifier, website |
| Integration | `manabot-integration.yml` (one runner per matrix group; Perf report proof and training smoke in `evaluation`) |
| Academy Integration | `academy-integration.yml` (two matrix groups: world bindings, Elemental admission, replay contracts, drift gates, play, recovery, game records and card art) |
| Protocol v1 Conformance | Rust, Python and TypeScript experience protocol; Academy drift gates; launcher contracts |
| Semantic Kernel Conformance | bounded valid-action fuzzing over `semantic-kernel-w17-v6`, plus ability coverage fuzzing over Journey into Nyx (`jou`, including reprints) and a deterministic regression canary (`--cards`) that replays the cards the full sweep flagged. The log prints each resolution rate, and both coverage gates fail on execution failures or step timeouts. |
| Academy UI | `npm test`, `npm run check`, `npm run test:e2e:release`, Academy drift gates |
| Clean-machine Play | `./scripts/verify-clean-machine` |
| Engine Budget | `engine-budget.yml` (release `bench_search` and `bench_steps`, candidate against the reference commit of `managym/perf/baseline.json` on one runner) |

The card test ownership check reads the full suite's JUnit report. Rust Tests
uploads that report as `rust-test-junit` and the feature-gated report as
`rust-benchmark-junit`. Each report is uploaded when nextest writes it,
including when a test fails.

Semantic-kernel conformance is recorded as manifest seeds plus a per-case
`trace_sha256` in `evidence.json` ([conformance](../conformance/README.md)). A
drifted case is written to `target/semantic-conformance/<corpus>/`, which Rust
Tests uploads on failure; fuzz failures keep exact receipts under
`target/semantic-conformance/failures/`, and
[ability coverage fuzzing](../managym/README.md#ability-coverage-fuzzing) writes
its `jou` report to `target/semantic-conformance/ability-coverage.json` (failure
receipts under `target/semantic-conformance/coverage-failures/`) and its
regression canary report to `target/semantic-conformance/ability-coverage-canary.json`
(receipts under `target/semantic-conformance/canary-failures/`). The conformance
job uploads all of them as `semantic-conformance-ability-coverage`, including the
reports on a successful run. Rust Tests runs whenever the conformance job does.

**Job time.** Pull-request jobs have an 8-minute budget on the ordinary
Ubuntu runner, measured from job start to job end, so installation and
the extension build count against it. Read a job's time from the run:

```console
$ gh run view <run-id> --json jobs \
    --jq '.jobs[] | select(.conclusion == "success") | "\(((.completedAt | fromdate) - (.startedAt | fromdate)) / 60 | floor) min  \(.name)"' | sort -rn | head -4
15 min  Engine Budget / Engine Budget
6 min  Rust Tests
6 min  Integration / Integration (ubuntu-latest, training)
6 min  Integration / Integration (ubuntu-latest, experiment)
```

Integration and Academy Integration install every extra they use in one
`uv sync` that leaves `managym` out, build the extension once with
`maturin develop`, and run with `UV_NO_SYNC=1` so no later `uv run` compiles the
engine a second time. Each Integration group runs one pytest worker per logical core
(`pytest -n logical`; [TESTING.md](../TESTING.md) says what that asks of a test)
and prints its 20 slowest tests (`--durations=20`) at the end of its test step.

Integration and Python unit install the locked CPU Torch with
`--no-default-groups --group play-runtime` because hosted Ubuntu runners have no GPU.

When a job passes 8 minutes, in order of preference:

1. Make its slowest tests cheaper (a smaller fixture, fewer updates or games,
   a shared setup) while keeping what they assert.
2. Cut the shared installation and build time.
3. Move test files to a faster group, or add a group to the matrix, balanced by
   the measured times; `tests/infra/test_ci_selection.py` checks that every
   path a group names exists, that every non-nightly `tests/**/test_*.py` file
   is run in full by a PR job, and that `.github/ci/select-tests.sh` selects an
   owning job when that file changes.

Never skip, deselect or delete a test to fit, and never raise the five-minute
single-test limit ([TESTING.md](../TESTING.md)). Groups select directories,
files and individual tests. Before publishing, check that every new or changed
test file is covered by a directory or explicit file selection; add missing
files to the group with the most room.
Engine Budget is the exception: it builds and measures the change and its
reference on one runner and keeps that shape, whatever it takes. The macOS
nightly reuses the same groups. Their step and job timeouts allow for slower
macOS runners.

**Selection.** Detect Changes pipes the NUL-delimited diff (`--no-renames`, so
both sides of a rename) into `.github/ci/select-tests.sh`. Manual dispatch, an
unknown base, an empty diff or an unknown path selects everything; a dispatch
with `measure` selects only Engine Budget. Tests Result
fails if detection failed, a selected job did not succeed, or an unselected job
neither skipped nor succeeded.

| Change | Selected jobs |
|---|---|
| Native engine, `content/`, `conformance/`, shared Python/Cargo dependencies, CI selector or `ci.yml` | All |
| `managym/cards/src/printings/` | Rust, Integration |
| `managym/tests/fixtures/scryfall_cards/<set>.jsonl` | Rust, Python unit, semantic conformance |
| `managym/tests/fixtures/scryfall_exceptions.json`, `managym/tests/fixtures/judge_qa_index.json` | Python unit |
| `managym/tests/fixtures/judge_qa.jsonl` | Rust, Python unit |
| `managym/tests/fixtures/oracle_rulings/`, `managym/tests/fixtures/mechanic_rulings/` | Rust |
| `managym/cards/tests/fixtures/rust_literals.*` | Rust, Python unit |
| `managym/tests/`, `managym/cards/tests/` | Rust, semantic conformance |
| `managym/.config/nextest.toml` | Rust |
| `managym/examples/bench_footprint.rs`, `managym/examples/bench_states.rs`, `managym/examples/bench_states/` | Rust |
| Other `managym/examples/bench_*.rs`, `managym/examples/curated/` | Rust, engine budget |
| `protocol/` | Rust, protocol, UI, semantic conformance |
| Curated packs and UI fixtures | All but Python unit |
| UI dependency, build config, scripts, static assets, card art | UI, clean-machine |
| Other Academy UI | UI |
| Academy server, presentation, demo, pack or villain modules, `managym/academy/fixtures/` | Academy integration, protocol, UI |
| Other `managym/academy/`, `tests/academy/` | Academy integration, protocol |
| `tests/model/test_world.py`, `tests/semantic/test_elemental_world.py`, `tests/semantic/test_decklist_import.py`, `tests/semantic/fixtures/elemental/` | Academy integration |
| `scripts/play`, `scripts/play.py`, `tests/academy/test_play_launcher.py`, `scripts/verify-clean-machine` | Python unit, protocol, clean-machine |
| `tests/academy/test_clean_machine_verifier.py` | Python unit, clean-machine |
| `manabot/env/`, world and flat-search/structured-action modules | Integration, Academy integration, protocol, UI |
| `manabot/README.md` (published API table), other `manabot/`, other training/eval/sim/belief/semantic/model/verify/config tests, `tests/academy/test_qwen_policy.py`, `tests/test_public_api_contract.py`, `tests/public_api.json`, other `scripts/`, other `experiments/`, `ops/`, benchmark docs, `docs/experiment-metrics.md` | Integration |
| `manabot/infra/`, `tests/infra/test_external_consumer.py`, `tests/fixtures/trophy_pool_cards/`, `experiments/data.manifest.json` | Python unit, integration |
| `scripts/verify_plan.py`, `scripts/card_tests.py`, `scripts/build_managym_extension.py` | Rust, Python unit |
| `scripts/bench_card_rebuild.py`, `scripts/external_census.py`, `scripts/judge_qa_census.py`, `scripts/nightly_report.py`, `scripts/rulings_census.py`, `scripts/refresh_card_fixture.py`, `scripts/stress_states.py`, `managym/perf/stress_states.json`, `stress-states-nightly.yml`, `ability-coverage-nightly.yml`, `macos-nightly.yml`, `baseline.yml` | Python unit |
| `manabot-integration.yml` | Python unit, integration |
| `academy-integration.yml` | Python unit, Academy integration |
| `engine-budget.yml`, `managym/examples/curated/`, other `managym/perf/` | Engine budget (`engine-budget.yml` also Python workflow regressions; `scripts/engine_budget.py` also Python unit) |
| `AGENTS.md`, `CLAUDE.md`, `*/AGENTS.md`, `*/CLAUDE.md`, `experiments/ledger.tsv`, `manabot/RESEARCH.md` | Python unit |
| `website/`, `tests/infra/`, rules audit | Python unit |
| Other docs and Markdown, `.lf/`, `paper/`, `scratch/`, other workflows | Detection and aggregate only |

Runtime inputs such as experiment Markdown and benchmark data are not prose-only.
`tests/infra/test_ci_selection.py` covers these boundaries, the aggregate, and the
invariant that every non-nightly `tests/**/test_*.py` file is run in full by a PR
job that `.github/ci/select-tests.sh` selects when that file changes; update both
when adding a package or consumer.

**Other workflows.** `macos-nightly.yml` reruns both integration suites on
`macos-latest` nightly. `ability-coverage-nightly.yml` runs the full-catalog
debug `semantic_conformance coverage --sets all` sweep nightly (and on manual
dispatch) on `ubuntu-latest`, uploading its JSON report, `summary.md`, and any
failure receipts as `ability-coverage-nightly`. `stress-states-nightly.yml` runs
the registered [stress states](#stress-states) nightly and on manual dispatch.
`baseline.yml` trains the CPU test variant nightly on seeds 197, 281 and 419
and combines them with `manabot.verify.learning_regression`. All four publish
commit-range summaries and [nightly failure alerts](#nightly-reports-and-failure-alerts).
`card-evaluation.yml` (manual) verifies 1024 native games with `manabot.eval.cards verify` (see
[evaluation](evaluation.md)). `release.yml` is described next.

### Nightly reports and failure alerts

The Actions job summary lists up to 50 commits since the last successful
scheduled run on `main`, with a link to the full comparison. On a failed run,
the **Failing jobs** section in the summary and alert issue links each failing
job or matrix cell and names its failed steps. If no step identifies the
failure, the row shows the job conclusion. One macOS run reported this failure.

- [`Integration / Integration (macos-latest, sim)`](https://github.com/manabot-community/manabot/actions/runs/47799086021/job/146560216562): `Simulation, belief and semantic tests`

Stress States and Ability Coverage also upload `summary.md`. macOS Integration
and Baseline Learning list each upstream job result above the producer report,
when one is available. For baseline, that report comes from the
`baseline-result` artifact.

A scheduled failure opens one `nightly-failure` issue per workflow. It links
the run, includes reproduction commands when available, and mentions linked
non-bot commit authors. If no author is available, the reporter uses the
repository variable `NIGHTLY_ALERT_OWNERS` (comma- or whitespace-separated
GitHub logins, with optional `@`), then `GITHUB_TRIGGERING_ACTOR`.

A later failure refreshes the issue and mentions authors of new commits since
the previous failure. A green run comments and closes it. For workflows with
several jobs, any failure alerts, even if another job was cancelled. All jobs
must succeed to close the issue. Other result combinations, manual dispatches,
and reruns of older scheduled runs only publish the summary.

To preview an alert, run this from the checkout with an authenticated `gh`.
It reads GitHub history, prints the proposed issue action, and writes the
summary locally. Set `GITHUB_RUN_ID` to the failed run you want to inspect.

```bash
GITHUB_REPOSITORY=manabot-community/manabot GITHUB_SHA=$(git rev-parse origin/main) \
GITHUB_EVENT_NAME=schedule GITHUB_RUN_ID=47799086021 GITHUB_SERVER_URL=https://github.com \
GITHUB_TRIGGERING_ACTOR=$(gh api user --jq .login) \
uv run --no-project --python 3.13 python scripts/nightly_report.py \
  --workflow macos-nightly.yml --title "macOS Integration" \
  --job "Integration=failure" --job "Academy Integration=success" \
  --summary-md /tmp/macos-nightly-summary.md --dry-run
```

To adopt the reporter, copy the publish step from
[Stress States](../.github/workflows/stress-states-nightly.yml) for one job
(`NIGHTLY_JOB_STATUS: ${{ job.status }}`). For several jobs, copy the final
`report` job from [macOS Integration](../.github/workflows/macos-nightly.yml).
List its dependencies in `needs` and pass each result through `env` to a
`--job "Name=$RESULT"` argument. Grant `issues: write` only to the reporting
job in a multi-job workflow.

Set `--workflow`, `--title`, and `--summary-md` for the new workflow. Disable
checkout credential persistence and pass `GH_TOKEN` only to the publish step.
Keep run-step timeouts within the job limit so a hung step can report failure.
GitHub API errors appear as warnings in the log and summary.

## Pinned pilots

One small trained `v11` player is committed under
`tests/fixtures/pinned_pilot/v11/`, with one recorded game: its seed and decks,
the action taken at every decision and the player's action probabilities there.
The pilot received one SGD update on an opening decision and was saved on main
at `44f76fe987`. `tests/model/test_pinned_pilot.py` (Integration) loads it
through `load_checkpoint`, replays the recorded actions on the current tree and
compares. Earlier v9/v10 checkpoints (such as frontier Small u1952) are verified
from `v0.2.6`. A change that would alter what a stored player computes fails,
and the failure names the layer:

```text
FAILED test_pinned_pilot.py::test_recorded_game
  the loader refused pilot.safetensors: unexplained record_name key 5779523629;
  classify it in managym/src/cards/token_renames.rs
```

```text
FAILED test_pinned_pilot.py::test_recorded_game
  the game replays; policy changed at decision 14
  (maximum probability difference 0.031, chosen-action rank 1 -> 2).
```

```text
FAILED test_pinned_pilot.py::test_recorded_game
  decision 22: the legal actions changed.
```

The replay checks the acting seat, the ordered offers and their focus before
using a recorded index. It also checks the winner and the player-column
prefix the model reads, including columns that were zero throughout this game.
The save/load regression in `tests/model/test_checkpoint_binding.py` also
checks that appended card, stack, action, history and decklist columns preserve the
saved pilot’s logits and value after it is loaded and exported again. The
vocabulary regression (`test_checkpoint_token_vocabulary_binds`) loads every
`tests/fixtures/checkpoint-vocabulary-*.json` file, binds its
`record_token_keys` against the running catalog, and checks that its
`record_name_keys` remain live or classified in
[`managym/src/cards/token_renames.rs`](../managym/src/cards/token_renames.rs).
Whenever a current experiment reads a checkpoint — a champion, warm-fork
anchor, or evaluation baseline — add its key tables under
`tests/fixtures/checkpoint-vocabulary-*.json` alongside the
[TLA champion u800 fixture](../tests/fixtures/checkpoint-vocabulary-tla-fdn-champion-u800.json),
recording `checkpoint`, `writer_revision`, `decision_memory`,
`record_token_keys`, and `record_name_keys`, then verify it binds:

```bash
uv run python -m pytest tests/model/test_checkpoint_binding.py -k vocabulary -q
```

Probabilities agree within 1e-5 and the chosen action keeps its rank; bit
equality across Linux and macOS is not claimed.

There are two ways to pass. If the change forgot something, add it: the
[rename table](observation-and-model.md#the-rename-table) entry, or append the
new column instead of inserting it. A change to how the model reads a column
belongs in the rule for fresh models
([how the network reads a column](observation-and-model.md#how-the-network-reads-a-column));
the pilots record no readings, so they replay unchanged. If the change means to alter what stored
players compute (a rules fix reaching the recorded game, a corrected encoder
column), declare it:

```bash
uv run python scripts/pinned_pilot.py record --reason "<what changed and why>"
```

This rewrites the recordings on the current tree with the reason and commit in
their headers, as `managym/perf/baseline.json` carries its reference's reason.
The pilots' weights never change. The recordings' git history is the list of
declared breaks for [cross-revision comparisons](evaluation.md#comparing-measurements-across-revisions).
For a pilot the loader refuses, fix the named incompatibility before recording.

## Engine performance budget

`Engine Budget` builds two release benchmarks on a GitHub-hosted runner of
their own and compares a change with the reference commit named in
`managym/perf/baseline.json`:

- `managym/examples/bench_search.rs`: Search-64 replies (16 worlds x 4
  rollouts) on the curated UR Lessons versus GW Allies matchup, seeds 1-3,
  40 decisions each. Budget lines: worst reply, summed total, and the search
  digest of each seed. The search digest covers every action score in legal
  order, with each decision framed by its action count, simulation count and
  chosen index. Scores use exact IEEE-754 bits in little-endian order; the
  integer digest is the first 64 bits of BLAKE3. A changed losing score fails
  even when the winner and simulation count stay the same.
- `managym/examples/bench_steps.rs`: headless steps per second, 512 seeded
  games of the same matchup with both seats uniformly random over the legal
  actions and native trivial-decision skipping. One untimed warmup game of the
  same workload runs before the timer starts and before `--features benchmark`
  counters reset, so process-wide caches built on first use stay outside the
  timed window, counts, digests, and `--tail-samples`. Budget lines: steps per
  second, step count and the digest over every decision. Process startup and
  catalog initialization are not budgeted here; whole-process counters such as
  `/usr/bin/time -l` retired instructions still include startup and the warmup
  game.

```bash
CARGO_BUILD_JOBS=2 cargo run --release --locked --example bench_steps \
  --manifest-path managym/Cargo.toml
```

```json
{"games":512,"capped":0,"steps":119452,"elapsed_s":4.225055,"steps_per_s":28272.3,"digest":143573614047661880}
```

The line above illustrates the JSON summary format, not a cross-machine timing
target.

GitHub-hosted `ubuntu-24.04` runners land on different CPU generations, and
the same engine measured 6.8k steps/s on an AMD EPYC 7763 and 10.3k on an
Intel Xeon 6973P-C (2026-11-02), so wall time is never compared across runs.
The job builds both commits with the change's benchmarks before timing, then
runs candidate/reference/reference/candidate on that machine. It compares the
median duration of the two samples per engine (including each seed's worst
reply; step throughput is the inverse median time per step) and fails the PR
when the candidate is more than 10% slower than the reference on
any timing or either run's digests differ from the committed ones (two runs
of one engine on separate EPYC 7763 machines agreed within 2.5%). So a
speedup that changes search results fails until the reference moves, and so
does a baseline file whose digests no longer describe its reference commit.
The figures in the file are the reference's own recording, for orientation
only.

**Moving the reference.** Every run is a recording of its candidate: the
`engine-budget` artifact holds the candidate's output and a `measurement.json`
naming the candidate commit, date, run and runner CPU. Raw samples and
`sampling.json` retain both orders, CPU time, context switches, and host load /
Linux CPU-pressure counters. These can show scheduling noise; without historical
telemetry they cannot establish the cause of an earlier failure. There are no
adaptive retries. A failed reference build still records the candidate before
failing the check. A PR adopts its own run as the reference, saying why in
the commit, for one of three reasons: a digest moved (a rules change reaching
these decks, or a change to the benchmarks or the curated lists); a measured
cost is accepted; or a speedup is kept, so later slowdowns are budgeted
against the faster engine rather than allowed back up to the old reference.
The PR body cites the delta from the run it adopts; the recording commit's
own run then compares the same engine with that reference and passes. When
digests match but timing fails, inspect the retained samples and scheduling
evidence before attributing the failure to runner noise. An unexplained failure
remains a failure; do not retry until green or widen the tolerance.

```bash
gh run download <run-id> --name engine-budget --dir .cache/engine-budget
uv run scripts/engine_budget.py record --reason "<why the reference moves>"
```

The reference commit must stay reachable from origin: on a pull request the
job checks out and records the PR head, never GitHub's ephemeral merge
commit, and a PR head stays fetchable after a squash merge. The benchmarks
use only the stable `Env` surface (`new`, `reset`, `step`, `action_count`,
`is_game_over`, `winner_index`, `flat_mc_scores`); a change to that surface
that the reference commit no longer compiles with still records the
candidate despite the failed reference build and moves the reference in the
same PR like any other move. For a commit that has no PR, the `measure`
dispatch input on `ci.yml` selects only Engine Budget, benchmarks that commit
with the dispatched ref's benchmarks and uploads the same artifact without
comparing (`gh workflow run ci.yml --ref <branch> -f measure=<commit>`).

After syncing a sibling Task, compare the candidate commit in
`measurement.json` with `git rev-parse HEAD`. If they differ, publish the
integrated head to the PR and wait for its Engine Budget comparison before
acting on a regression or moving the reference.

**Current reference for deferred mana spending.** Commit `8337d4279d`
keeps produced mana in the pool until the cost is paid and retains priority
for the player who acted. The paired run against the priority-only reference
changes all three Search-64 digests and records 115,326 steps instead of
115,786 across 512 games. Worst reply is 2.038 → 2.040 s, total search time
80.722 → 85.107 s, and throughput 27,715 → 26,434 steps/s. All three pass
at the same 10% tolerance. The changed trajectories mean these timings do
not isolate the cost of the matcher.
[PR #824 CI run 47643278904](https://github.com/loopflowstudio/manabot/actions/runs/47643278904)

**Previous reference: MTG-382 manual source choices.** Commit `d35d1a421d` is
adopted from [PR #554 CI run 44134904565](https://github.com/loopflowstudio/manabot/actions/runs/44134904565)
(2026-11-17 UTC, AMD EPYC 9V45). Default manual mana-source choices change
all three search digests and the step digest, with 127,974 decisions instead
of 102,209 across 512 games; neither candidate sample caps a game. The previous
reference reproduces every committed digest. Both candidate search samples
(93.186 s, 95.423 s wall time) exceed both reference samples (82.702 s,
83.408 s), with user CPU time tracking wall time. This is accepted engine cost,
not an attribution to runner noise. Changed gameplay prevents interpreting
these timings as an isolated algorithm comparison. All correctness checks on
the measured head pass; the **10% tolerance** is unchanged.

| Metric | Previous reference `1ad670d8f` | Adopted candidate |
|---|---:|---:|
| Worst search reply | 2.295 s | 2.893 s (+26.1%) |
| Total search | 83.022 s | 94.262 s (+13.5%) |
| Step throughput | 24,706.7/s | 26,401.5/s |

**Previous reference: MTG-297 mana spending.** Commit `d53220d36` was adopted
from [dedicated run 43417765062](https://github.com/loopflowstudio/manabot/actions/runs/43417765062)
(2026-11-13 UTC, AMD EPYC 7763). Native unit/class spending adds decisions to
these decks: all three search digests and the step digest change, with 102,209
steps instead of 101,650 across 512 games. The previous reference reproduces
all committed digests. Every timing threshold passes; both samples agree
closely and user CPU tracks wall time. Changed gameplay means these are
budget measurements of different workloads, not an isolated algorithmic
speedup. The 10% tolerance is unchanged.

| Metric | Previous reference `7ef6ce588` | Adopted candidate |
|---|---:|---:|
| Worst search reply | 4.928 s | 3.611 s |
| Total search | 169.080 s | 125.545 s |
| Step throughput | 11,760.9/s | 13,728.0/s |

**Previous reference: MTG-286 TLE rules.** Commit `7ef6ce588` was adopted from
[PR #469 CI run 43221435403](https://github.com/loopflowstudio/manabot/actions/runs/43221435403)
(2026-11-12 UTC, AMD EPYC 7763) as an accepted cost. MTG-286's TLE rules
additions (mana payment, casting, proposed events and triggers) leave every
search digest, the step digest and the 101,650-step count unchanged, but slow
headless steps by 9.2%. Both candidate step samples (8.79 s, 8.64 s) were slower
than both reference samples (7.98 s, 7.84 s), with user CPU time matching wall
time, so the gap is engine cost rather than scheduling. Search stayed within
budget.

| Metric | Previous reference `ea316ff14` | Adopted candidate |
|---|---:|---:|
| Worst search reply | 4.913 s | 4.944 s |
| Total search | 167.486 s | 169.186 s |
| Step throughput | 12,880.0/s | 11,693.6/s |

**Previous reference: MTG-239 rules.** Commit `ea316ff14` was adopted from
[PR #415 CI run 41711692234](https://github.com/loopflowstudio/manabot/actions/runs/41711692234)
(2026-11-03 UTC, AMD EPYC 7763). MTG-239 gives Accumulate Wisdom explicit
bottom-order decisions and makes Rallier evaluate Suki's power in the library.
All three cards are in the unchanged benchmark decks; these rules changes
affect both played decisions and search rollouts. All three search digests and
the step digest changed, with 101,650 steps instead of 99,923 across 512 games
(none capped). The previous reference reproduced its committed digests.

| Metric | Previous reference `1616b210f` | Adopted candidate |
|---|---:|---:|
| Worst search reply | 5.280 s | 4.986 s |
| Total search | 177.796 s | 171.233 s |
| Step throughput | 12,874.6/s | 12,891.2/s |

These are the two measurements from that one runner. Timing checks passed;
changed gameplay prevents treating the delta as equivalent-workload speedup
evidence. The rules change moves the reference while preserving the **10%
tolerance**. The [MTG-238 investigation record](../.lf/wave/engine-performance/research/engine-speed-2026-11.md)
retains the preceding engine improvements and their evidence.

**Previous reference: derived-state caching.** Commit `4b5e9c0e4` was adopted from
[CI run 41555845634](https://github.com/loopflowstudio/manabot/actions/runs/41555845634)
(2026-11-03 UTC, Intel Xeon 6973P-C), retaining merged main `51fbacbbf`'s
derived-state revisions, indexed effect/trigger records and cache-carrying
clones. Its native source matches that main commit. On the same runner:

| Metric | Previous reference `88dc8c1ad` | Adopted candidate | Improvement |
|---|---:|---:|---:|
| Worst search reply | 10.226 s | 7.132 s | 30.26% less time |
| Total search | 290.711 s | 208.251 s | 28.36% less time |
| Step throughput | 8,833.0/s | 13,943.8/s | 36.65% less time per step |

All full-score/step digests and counts match. Delegated demo judgment applied
the retained-speedup rule so future regressions are budgeted against this
faster engine. Adoption preserves the **10% tolerance**; it is not shipping
approval. These figures compare engines on one runner, not against the older
reference's recorded absolute timings below.

**Previous reference and accepted cost.** Commit `88dc8c1ad` was adopted from
[CI run 41552162812](https://github.com/loopflowstudio/manabot/actions/runs/41552162812)
(2026-11-03 UTC, AMD EPYC 7763): 6,104.0 steps/s, 14.857 s worst search
reply and 433.796 s total. It establishes the initial budget at merged main
`a8abf01b1`, including decklist disclosure (`230b2f563`) and T5 token copies
and effective battlefield characteristics (`a8abf01b1`). On that same runner,
the older `e5615edcc` reference measured 6,774.5 steps/s: the candidate used
**10.98% more time per step** (9.90% fewer steps/s), correctly failing the
10% budget. Search timings and all full-score/step digests and counts passed.
Delegated demo judgment accepted this measured cost of the already-merged
engine; the source comparison does not isolate its cause. The measured head
`88dc8c1ad` has no native source diff from that main commit. Adoption preserves
the **10% tolerance** and the failed run as evidence; it is not shipping approval.

Measured once on 2026-11-02 with the original search digest (steps/s; worst Search-64
reply; total over 3 seeds x 40 decisions), each on its own runner:

| Commit | CPU | steps/s | worst reply | total |
|---|---|---:|---:|---:|
| T4 main `4c8324a59` (original reference) | AMD EPYC 7763 | 6819.5 | 13.807 s | 408.9 s |
| T5 head `836042c07` | Intel Xeon 6973P-C | 10285.9 | 9.976 s | 273.9 s |
| T6 head `2c1ba169f` | AMD EPYC 9V74 | 8883.1 | 10.651 s | 310.9 s |

The three rows are on three CPU models, so they rank the runners, not the
commits. All three reproduced the original digests, but that search digest
covered only simulation counts and winning actions, not every action score.
These historical timings do not prove full-score equality. The committed
baseline is recorded separately with the strengthened digest. Run the benchmarks
locally only as a smoke check:
`cargo run --release --example bench_search --manifest-path managym/Cargo.toml`
(and `bench_steps`). Never add load to make a measurement move
([TESTING.md](../TESTING.md)).

### Stress states

Engine Budget plays two curated decks, where no payment plan passes 12 search
calls, and random play rarely builds a board with many permanents. Cost that
grows with the size or shape of a board is measured separately, on constructed
states, by one harness that runs each state through every engine layer:

```bash
cargo run --release --features benchmark --example bench_states \
  --manifest-path managym/Cargo.toml -- diverse-mana
```

```json
{"state":"diverse-mana","size":8,"checkpoint":"priority","layer":"actions","work":{"plans":31,"calls":212,"states":154},"ms":0.41}
```

The line above illustrates the JSON-lines format, not a measurement. Each row
is one state, size, decision checkpoint and layer. Read down a layer's rows:
work that grows much faster than size is a cell to investigate. Without a name
the harness runs every state. Defaults are 4, 8 and 16 copies. `restricted-filter`
and `distinct-restrictions` default to 2, 3 and 4: nested-filter search already
grows sharply there, and the catalog has only four spending restrictions, so
`distinct-restrictions` accepts no other size and cannot establish a growth
rate in the number of restrictions. `--sizes 8,16` overrides the sizes of
every named state (1–64), `--layers actions,step` selects
layers, and `--list` names the cards and known expensive shapes. Do not
increase a known expensive cell just to make it run longer.

**States.** Each uses defined cards or registered tokens and is deterministic.
`--list` names every state with its cards and known growth; the list lives in
the harness, not here. They come in four families: many copies of one thing
(`duplicate-lands`, `duplicate-creatures`, `duplicate-tokens`), many different
things (`diverse-mana`, `restricted-filter`, `distinct-restrictions`,
`diverse-statics`, `attachments`, `mixed`), one mechanic at size (`control-auras`, `herbalist`,
`paid-filter`, `counted-tap`, `waterbend-x`, `triggers`, `zones`, `choices`,
`names`, `face-down`, `graveyard-routes`, `profile-hand`, `prepared-copies` with its
zero-link control `unprepared-copies`) and one way of paying at size
(`convoke-duplicates`, `convoke-diverse`, `delve-graveyard`,
`improvise-artifacts`, `float-origins`, `crew-saddle`, `bargain-forage`), each
measured again at the decision where its cost is chosen. Event-history states
measure the last priority pass before resolution and the next decision.
`collector-food` and `mixed-life-gain` open trigger ordering, `fumigate-panda`
opens graveyard targeting, `blast-discard` opens the optional discard and
`venom-team` grants the team deathtouch on the second resolution. `lathril-elves` measures each
successive tap with 10, 11 and 12 other Elves by default. Distinct +1/+1
counter counts keep each Elf available as a separate choice. Combat states put
creatures on both sides and measure the pass that resolves damage; payment
states isolate one player. Every state is constructed; none replays a recorded
game ([the reported game](#the-reported-game) says why).

**Layers.** Every checkpoint runs through the same list. Action steps with no
applicable action print no row.
Preparation reaches combat, cast choices, trigger ordering, a deep stack and
naming through rules actions; it is outside the measured region.

| Layer | Measures | Work reported |
|---|---|---|
| `actions` | computing the legal action space at priority, with cached payment answers cleared | payment plans, calls, states; actions offered |
| `step:cast`, `step:activate`, `step:attack`, `step:block`, `step:damage`, `step:resolve`, `step:choice` | one representative action of each kind, to the next decision | the same, plus trigger sources and matches |
| `characteristics` | cold `Game::characteristics` for one permanent then `characteristics_many` for the board | board rebuilds, views, dependency probes |
| `triggers` | matching one controlled entry event against the indexed trigger sources | sources examined, triggers found |
| `observe` | the native observation encoder | visible cards, permanents and legal actions (allocated capacities are explicit) |
| `vector` | a one-slot `VectorEnv` step into buffers | as `step` |
| `clone` | cloning the game with its caches | separately measured allocation traffic in bytes |
| `search` | one `flat_mc_scores` reply (4 worlds × 1 rollout, 4-step horizon per action) | simulations and cap hits |

*Work* counts are deterministic for the same features and build profile
(debug invariant probes perform additional work): compare them
between two commits anywhere. A payment *plan* is one payment request, a *call*
is one search entry, and a *state* is a call that passes the bounds and memo and
expands successors; the other counters are described in `benchmark_layers.rs`
and `benchmark_payments.rs`. They exist only in `benchmark` builds, never in
wheels. *ms* is the median of repeated runs and is comparable only between two
builds on one machine. The closing digest folds every state's legal actions and
first payment witnesses, so an optimization that changes behavior shows as a
changed digest beside its faster numbers. It also folds engine state digests
versioned by `MATCH_STATE_HASH_VERSION`. These serialize stable card keys and bind
only the definitions referenced by the state, so adding unrelated cards leaves
unaffected state digests unchanged; changing a referenced card, a rules type,
or the hash format still moves digests, in which case compare the rows' `work`
(witness digests included) instead.

Use `--allocations` with the same state, size and layer arguments for a separate
allocation diagnostic. It runs each operation once and reports `allocations`
and `allocated_bytes` instead of `ms`; setup and root forks stay outside the
counted region. These are allocation requests and traffic, not live heap size.
Keep counting disabled for timing comparisons.

The LLM text renderer reads the same states (the Rust harness prints their
recipes with `--recipes`) and reports time only:

```bash
uv run --extra play python scripts/bench_states.py diverse-mana
```

It adds `text` time rows. `--recipes` exports the exact native observation and
atomic decision capture beside each recipe, so the renderer sees the same
checkpoint as the Rust layers, including separately serialized continuation
frames. Academy frame construction requires a live Academy session and is not
measured here. `--recipes-file <path>` reuses an export. The script uses the
installed extension, so rebuild after Rust changes.

**Using it.** When a change adds or alters payment, choice, targeting,
enumeration or continuous-effect behavior, run the states whose shape it could
make expensive on the base commit and on the change, and put both tables in
the PR. A cell that grows much faster than its size is fixed there; when the
fix is larger than the change, the state's `--list` line names the growth so
the next reader finds it measured rather than rediscovers it.
Preserve legal actions, first payment witnesses and the `bench_steps` and
`bench_search` digests, and validate in debug: debug builds recompute cached
views and assert they match.

A mechanic that no state reaches gets a state: add a cohort recipe under
`managym/examples/bench_states/` from defined cards, with the shape that
makes it expensive. Keep the descriptions, default sizes, setup, checkpoints,
and directed tests in the cohort file. Append one entry to `cohorts!` in
`managym/examples/bench_states/cohorts.rs` for a new cohort. Local Git merges
keep independent additions through `merge=union`. Keep existing entries in
order so combined workload digests stay comparable. The nightly discovers new
states through `bench_states --list-json`.

A large constructed board is a workload. Follow [TESTING.md](../TESTING.md)
and keep sizes small enough that the whole harness finishes in about a
minute. Stop a state at the size where its cost is already clear.

**Nightly CI.** Before merging a new state, check it with the release runner.
This example selects two states.

```bash
CARGO_BUILD_JOBS=2 cargo build --release --locked --features benchmark \
  --manifest-path managym/Cargo.toml --example bench_states
uv run --no-project --python 3.13 python scripts/stress_states.py \
  --states teamwork-elves,diverse-mana
```

Omit `--states` to run the whole catalog. Manual dispatch accepts the same
`states`, `suites`, `sizes` and `layers` filters, for example
`gh workflow run stress-states-nightly.yml --ref <branch> -f states=<name>`.

The runner finishes the remaining states after a benchmark error, a per-state
timeout (30 s), or a work count above its ceiling, then exits with a failure.
Ceilings live in `managym/perf/stress_states.json`. When a state exceeds
half a default, set its `known_heavy` override to the smallest value of the
form 1, 2 or 5 times a power of ten that is at least twice the measured peak.
An unfiltered run also checks that every override names a registered state.

The job summary shows slowest cells, work peaks by suite and state, and per-state
reproduction commands (`scripts/stress_states.py --states <name>`) under
`## Failures` when a state fails. The `stress-states` artifact retains
`summary.md`, `summary.json`, `rows.jsonl` and any `failures.json` for 30 days.
Locally, pass `--artifact <dir>` to write the same files. See
[nightly failure alerts](#nightly-reports-and-failure-alerts) for CI reporting.
Compare work counts across machines. For PR timing comparisons, run the affected states before and
after on the same machine and put both tables in the PR. macOS also records
retired instructions via `/usr/bin/time -l`. On hosted Linux,
`instructions_retired` is `null`. `bench_payment boards` (its source mixes) and
`bench_layers` remain for attributing one layer in detail once a state has
pointed at it.

#### The reported game

`managym/tests/fixtures/payment_search/manabot_slow_step.py` is the game that
exposed slow payment search on large boards: a seed, two 40-card TLA decks and
426 actions, kept byte for byte as it was reported (SHA-256
`42c6bec5f6a94fbb189ef40a92c7f197489e75756d3e813eaff063bd996596fa`).
`bench_payment replay <script>` plays such a script on a scalar `Env` and
prints the payment work of its heaviest steps.

The recording stores each action as an index into the legal-action list the
engine offered at that step, so it replays only on an engine that offers the
same actions in the same order: the v0.2.3-era engine it was recorded against.
Rules and card changes since then alter those lists, and the current engine
stops partway through:

```text
AgentError("Action index 2 out of bounds: 2")
```

That failure means the engine and the recording disagree about the game, not
that payment search regressed. To replay the game, build the `v0.2.3` tag in
its own worktree and give it the script:

```bash
git worktree add ../manabot-v0.2.3 v0.2.3
cargo run --release --features benchmark --example bench_payment \
  --manifest-path ../manabot-v0.2.3/managym/Cargo.toml -- \
  replay managym/tests/fixtures/payment_search/manabot_slow_step.py
```

```json
{"steps":426,"total":{"plans":2100,"calls":9382,"states":7167,"max_plan_calls":180,"max_sources":21,"plans_over_1k":0},"workload":"replay"}
```

(The output also lists the five heaviest steps, their times and a digest.)
Do not edit the indices to make a later engine accept them: nothing in the
file says which action an index meant. A board shape from that game that
should stay measured is a constructed stress state (`counted-tap`,
`diverse-mana`), which names its cards and survives engine changes.

## Releases

One release contains two PyPI distributions at the same `X.Y.Z` version:
`managym`, the native engine and its Python API, and `manabot`, the Python
training library and clients. `manabot` requires `managym==X.Y.Z`.
`import managym` owns the engine; `manabot.managym` remains a compatibility
alias when `manabot` is installed. One `vX.Y.Z` tag builds and publishes both;
neither package has an independent release cadence. The Python projects and
Rust workspace crates share that version, checked before building. The first
public release, before this split, is
[0.2.0](https://pypi.org/project/manabot/0.2.0/). Package versions do not replace
world, content, observation or checkpoint identities; which checkpoints a
release loads is decided [by name](observation-and-model.md#running-a-checkpoint-on-a-later-revision),
not by its version. Releases are research releases, not
certification of playing strength or rules coverage.

### Install

For an unpublished candidate, install the local wheels using
[Build and verify](#build-and-verify). The PyPI commands below apply after the
paired release is published.

For the rules engine alone, follow [installing managym](engine-python.md).
For training, install `manabot` in a fresh directory outside this checkout:

```bash
mkdir manabot-example
cd manabot-example
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: --torch-backend cpu manabot
uv run --no-project --python .venv/bin/python manabot --help
```

This installs the library and its exact-version engine dependency into `.venv`;
the last command lists CLI commands without starting training. No repository dependency groups
are installed. For CPython 3.12, create the environment with
`--python 3.12`; installation selects the matching engine wheel. Pin both
distributions to the same published version in reproducible projects. See the
[0.2.2 release notes](../release/v0.2.2/NOTES.md) for upgrading from the bundled
0.2.0/0.2.1 wheels, and the [0.2.1 release notes](../release/v0.2.1/NOTES.md)
for API migration guidance.
The historical 0.2.0 release is 3.12-only; install `'manabot==0.2.0'` in a 3.12
environment when reproducing that release.

For Linux NVIDIA training use `--torch-backend cu132`; always select the backend
explicitly. Torch 2.15 publishes no CUDA 12 wheels, so the CUDA 13.2 build needs
an NVIDIA driver from the 580 series or newer and a Turing or newer GPU
(compute capability 7.5+). CI validates CPU, not GPU, execution.

Supported: ordinary CPython 3.12 and 3.13 (no free-threaded ABI) on Linux x86-64 with glibc
2.28+ (CPU or CUDA 13.2 Torch) and Apple Silicon macOS 14+ (CPU or MPS Torch).
MPS is admitted, on explicit request, for float32 self-play training with Torch 2.15 or
newer. Baseline requires CUDA or an explicit `--device mps`; local selects CUDA when
available and CPU otherwise.
Evaluation and search run on CPU for this workflow. GPU-less tests use
`BaselineConfig(device="cpu")` with the same `train` and `evaluate` functions.
No speed or strength claim is implied. Windows,
Intel Mac, Linux ARM and musl are not supplied or tested.

The platform-specific `managym` wheels contain the compiled engine; its sdist
needs Rust and a C linker (`--only-binary :all:` refuses source builds).
`manabot` is a pure-Python wheel and gets the engine through its exact dependency.
The engine's runtime requirements are NumPy and Pydantic. `manabot` retains its
training requirements, including `torch>=2.15.0` and `etude-sdk>=0.7.0,<0.8`
(which bundles DuckDB and S3 support in base).
Keep your project's lockfile for reproducibility. If
resolution fails, check for an incompatible Python version, an older exact
Torch/Etude pin in your project, or a missing wheel on the selected backend.
Do not bypass dependency checks with `--no-deps`.

Choose extras for the features you use:

| Extra | Use |
|---|---|
| `academy` | The same as `managym[academy]`: the server dependencies for `managym academy`, the [browser UI](academy.md#running-academy) that the engine wheel carries |
| `evaluation`, `reports` | Compatibility extras. The base install includes evaluation and report sources. |
| `artifacts` | Artifact-store access |
| `llm` | Local transformer inference |
| `openrouter` | OpenRouter inference |

If a command reports a missing optional dependency, install its named extra in the same environment
and retry. Development groups are not installed as part of a downstream package.

Experiment recipes (`etude train experiments/<experiment>.py`), experiment drivers and data-ledger tools need a
source checkout. Never change a running experiment's pinned source to install a
release.

### Patch-clean main

During a `0.Y.x` release cycle, `main` stays patch-compatible with `0.Y.0` so a
`0.Y.(Z+1)` patch release can be cut directly from `main` at any time:

- **Additions** (a new published module, symbol, method, attribute, optional
  parameter/field, enum member, or marking an existing symbol deprecated) are
  patch-compatible. Update the checked-in contract snapshot with
  `uv run python scripts/public_api.py record`.
- **Renames and replacements** keep the old API working on `0.Y.x` behind a
  `DeprecationWarning` shim targeting `0.(Y+1).0` (decorated with
  `@typing_extensions.deprecated` where applicable) and tag the whole deletable
  compatibility graph with that version. Use a standalone source comment
  of the form `# compatibility: remove in X.Y.Z (graph name)` (`//` in Rust).
  Use the same graph name at each removal site. The release preflight test
  lists every remaining marker whose deadline the project version has reached.
- **Next-minor removals** wait in their own PRs and merge together immediately
  before cutting `0.(Y+1).0`. Do not merge un-shimmed removals of published APIs
  onto `main` while it is still on `0.Y.x`.

`scripts/public_api.py` and `tests/test_public_api_contract.py` enforce this
against [`tests/public_api.json`](../tests/public_api.json) for
`managym/__init__.pyi`, `managym/format.pyi` and `manabot`'s published modules
([Library API](../manabot/README.md#library-api)):

```bash
uv run python scripts/public_api.py check
# Example failure when a published parameter is renamed on 0.2.x:
#   BREAKING manabot.training.rollout.collection.open_collector: parameter num_envs removed
#   BREAKING manabot.training.rollout.collection.open_collector: required parameter envs added
#
#   main is on the 0.2.x patch line (pyproject.toml: 0.2.5).
#   Restore the published API or keep a DeprecationWarning alias targeting 0.3.0.
#   Only for an unavoidable break: uv run python scripts/public_api.py record --allow-break --reason '<why>'
```

Plain `scripts/public_api.py record` accepts only non-breaking additions while
`pyproject.toml` stays on the contract's `line` (for example `0.2`), and refuses
both `BREAKING` changes and `DEPRECATED_REMOVED` drops. Once `pyproject.toml`
advances to the next minor line (for example `0.3.0`), plain `record` accepts
dropping entries that were already `deprecated: true` on `0.2.x`, advances
`line`, and clears prior `breaks`, while still refusing non-deprecated breaks
unless `--allow-break --reason "<why>"` is passed explicitly.

### Build and verify

Before publishing a release PR, update both Python project versions, the Rust
workspace version (`[workspace.package]` in `managym/Cargo.toml`, plus any
workspace member that sets `version` directly) and the exact `managym`
dependency together. Refresh
`uv.lock` with `uv lock` and `managym/Cargo.lock` with
`cargo metadata --manifest-path managym/Cargo.toml --format-version 1`, then run
the release metadata check and `tests/infra/test_release.py` command below.
These checks apply even when the release changes only versions and notes.

From a clean checkout, with a fresh staging path and empty output directory:

```bash
uv run --no-project python scripts/release/check.py
npm --prefix academy/ui ci
ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build
uv run --no-project python scripts/release/prepare.py .runs/release/staging --site academy/ui/build
uv build --no-sources .runs/release/staging/managym --out-dir dist
uv build --no-sources .runs/release/staging --out-dir dist
uv run --no-project python scripts/release/validate.py dist
uv run --no-project --with twine twine check --strict dist/*
uv run --no-project --with pytest pytest --confcutdir=tests/infra tests/infra/test_release.py -q
```

Staging copies tracked files, refuses to overwrite a prior build and excludes
experiment drivers and build products; published artifacts must use it. The
engine staging project places its crate and shared content beneath one root,
so the source archive preserves Rust asset paths without the checkout. Staged
metadata must preserve the source project's public minimum requirements rather
than replacing them with development pins. CI builds each distribution's wheels
from its source archive, so checkout files cannot hide missing content. The
complete release inventory is seven files at one version: four `managym` wheels
(3.12 and 3.13 on each supported platform), one pure-Python `manabot` wheel and
two source archives. Validate both inventories and the exact `manabot`
dependency before either upload.

Clean-install proof, replacing the filename placeholders with built artifacts:

```bash
uv venv --python 3.13 /tmp/manabot-release-venv
uv pip install --python /tmp/manabot-release-venv/bin/python --only-binary :all: \
  "$PWD/dist/managym-<version>-cp313-cp313-<platform>.whl"
```

From outside the checkout, run the [engine example](engine-python.md) with
that environment and confirm Torch, Gymnasium and Etude were not installed.
CI additionally completes a game in the engine-only environment, without a
Rust toolchain. Then, from the build directory, add training with both wheel
paths so resolution uses the candidate engine rather than PyPI:

```bash
uv pip install --python /tmp/manabot-release-venv/bin/python --only-binary :all: \
  --torch-backend cpu "$PWD/dist/managym-<version>-cp313-cp313-<platform>.whl" \
  "$PWD/dist/manabot-<version>-py3-none-any.whl"
cp scripts/release/smoke.py /tmp/manabot-release-smoke.py
cd /tmp
export PATH="/tmp/manabot-release-venv/bin:$PATH"
unset PYTHONPATH
uv run --no-project --python /tmp/manabot-release-venv/bin/python manabot-release-smoke.py
```

The training smoke checks one shared engine behind both import paths, catalog
binding, gradients, a CPU update on the native lethal-target fixture, and the
installed historical Academy extension, policy provider registration and compatible
discovery of the checkpoint just trained. This bounded fixture
does not certify the default training recipe's completion time. Repeat in a separate environment with
3.12 and its wheel. `release.yml` covers both interpreters on Linux and macOS,
then installs and imports the optional extras. Consumer checks run outside the
checkout with default dependency groups disabled, including the minimum
Torch/Etude versions and available newer versions where practical. Record exact
versions tested; successful resolution alone is not a runtime compatibility
check.

### Publish

`release.yml` builds and validates relevant PRs, manual runs and `v*` tags; only
tags publish. Tag builds reject inconsistent versions and commits not on main.
A release is complete only when both packages' full PyPI inventories and the
matching GitHub Release exist. The GitHub entry uses the same `vX.Y.Z` tag and
that version's checked-in `release/vX.Y.Z/NOTES.md`, with links to both packages
at that version on PyPI.
Only the PyPI job gets OIDC `id-token: write`; only the GitHub Release job gets
`contents: write`. No PyPI token is stored, and uploads carry attestations.
Before the first paired release, the PyPI account owner configures two
publishers with these exact fields:

| Field | Engine | Training |
|---|---|---|
| PyPI project | `managym` | `manabot` |
| Repository owner | `manabot-community` | `manabot-community` |
| Repository name | `manabot` | `manabot` |
| Workflow filename | `release.yml` | `release.yml` |
| Environment | `pypi` | `pypi` |

For `managym`, use account **Publishing** to add a pending publisher if the
project does not exist. This does not reserve the name; the first successful
upload creates the project. See [PyPI's pending publisher instructions](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
For the existing `manabot` project, verify its publisher under **Manage →
Publishing**, following [PyPI's existing-project instructions](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).
The GitHub `pypi` environment restricts tags to `v*`; verify its required
reviewers and both publisher identities before tagging. Configuring a publisher
does not authorize a release.

Per release:

1. Align both Python project versions, the Rust crate versions and lockfiles,
   and the exact `manabot` requirement on `managym`. Write one
   `release/vX.Y.Z/NOTES.md` covering both packages and update install examples
   that pin versions. Merge the reviewed release PR and confirm its checks.
2. With explicit publication authorization, tag that main commit `vX.Y.Z`.
   Review the retained seven-file inventory and the engine-only and combined
   consumer checks before approving the `pypi` deployment.
3. Publish `managym` first and confirm its full inventory, then publish
   `manabot` from the same run. Both builds, version checks and validations
   must pass before either upload begins. If either package cannot pass those
   checks, publish neither.
4. Verify both PyPI inventories, attestations and the GitHub Release. Install
   from PyPI in clean environments on both platforms and interpreters: first
   the engine alone, then the training package at the same version.

A PR alone does not authorize a tag or upload. Uploads to two projects are not
one atomic operation: a failure after the engine upload can leave an incomplete
paired release. Do not report success or advance one package to another version
to hide that partial state.

If PyPI succeeds but GitHub completion fails, retry the failed completion job
for the same tag. It creates or verifies the matching entry without uploading
again. An entry with matching tag and notes makes the retry a no-op. Retrying
the PyPI job checks each project's inventory and SHA-256 digests against retained
build artifacts and skips an already complete package only when they match.
If `managym` completed and `manabot` has no files yet, verify the engine's
digests, then resume the missing training upload with the original artifacts.
Partial files within either package, or different bytes, stop for inspection.
Rebuilding can change archive bytes; retry failed jobs with the original artifacts instead of rebuilding
a published version.
Never overwrite PyPI files, delete a release or move a used tag to repair it.

0.2.0 was published on 2026-10-22 from `v0.2.0` at
`29ab4fa0ddcc759ddb2b699ce3d08ccfe51ad757`
([successful workflow run](https://github.com/loopflowstudio/manabot/actions/runs/39790120844)).
Its installed-wheel smoke and optional API/report dependency checks passed on
Linux and macOS with CPython 3.12. The PyPI trusted-publisher identity was
verified against the repository; PyPI holds two wheels and the sdist. The full
record, with SHA-256 digests, is in the
[pinned release notes](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/releases.md#020-publication-record).
That workflow published only to PyPI and did not create a GitHub Release.

## Clean-machine play proof

From a fresh checkout, `./scripts/play` syncs the locked play runtime, builds the
CPython 3.13 extension, runs `npm ci`, starts FastAPI and Vite, validates the
installed curated pack and prints an `ACADEMY_PLAY_READY` JSON record and the
URL. `./scripts/verify-clean-machine` proves this once: it runs the launcher,
runs `academy/ui/e2e/clean-machine.spec.ts` against it, writes
`.cache/clean-machine/proof.json` and tears the process group down.

### Reference profile

The current reference profile is GitHub-hosted `ubuntu-24.04` x86_64 with
uv 0.9.22 and CPython 3.13, Node 22, stable Rust and native build tools, and
Playwright 1.61.1's Chromium. Historical receipts retain CPython 3.12; they do
not certify the updated profile. Each receipt records the observed OS, CPU,
memory and tool versions. Before timing, the checkout must not contain `.venv`,
`.cache`, `academy/ui/node_modules`, generated
Svelte/Vite/build/test output, `managym/target`, a built `_managym*.so`, GUI trace
JSON or a prior proof browser profile; no uv, npm or Cargo cache is restored.

### Time to playable

The clock starts just before `./scripts/play` is spawned and stops when a fresh
Chromium context shows a connected WebSocket, the default Search 64 opponent,
`UR Lessons vs GW Allies`, an enabled authoritative legal action, and pack
treatments for every visible card with no fallback. The budget is 90,000 ms. It
was 60,000 ms until 2026-09-30; the release native build alone had reached about
52 s on GitHub's runner, so the budget became 90 s. The receipt records
`elapsed_to_playable_ms`, `budget_ms` and `within_budget`; CI reports the time
and warns, but does not fail, when over budget, because runner variance decides
it. The proof fails if the launch is not ready within 600 s or any playable or
offline check fails. The launcher emits `ACADEMY_PLAY_PHASE` records and streams
installer and compiler output live, so a timeout leaves diagnosable logs.

### Offline reload

After readiness, Playwright denies every non-loopback HTTP/WebSocket request,
takes a legal action, records the session and a canonical visible-state
signature, reloads, and requires the same session, pack, matchup, state and
pack-only treatments, then a second action. Installation itself may use package
registries. The pack authority is
`managym/academy/packs/tla-ur-lessons-vs-gw-allies/v2/manifest.json`; launcher
and receipt derive `{id, version, manifest_sha256}` from its installed bytes. The
launcher never fetches card data or art.

### Diagnostics and scope

Controlled failures print one `ACADEMY_PLAY_ERROR` JSON record and exit
nonzero, with a stable code: `prerequisite.{uv,node,npm,rust,cargo}`,
`lock.{python,cargo,frontend}`, `python.version`,
`pack.{missing,invalid,notice}` (before any service starts),
`native.{build,import}`, `frontend.install`, `port.in_use`,
`{backend,frontend}.start`, `ready.timeout` or `launcher.internal`.

The certified slice is one local session, one Chromium context, UR Lessons
against GW Allies, Search 64 and the installed pack; the minimal environment
also plays random and passive opponents. Checkpoint opponents need the full
development installation. This is not an installer, deployment artifact or
Windows certification.

## Retained evidence and archived corpora

The repository keeps current code, contracts and offline regression fixtures.
Experiment results and historical corpora live in the content-addressed artifact
store (`manabot/data.py`); git tracks only `experiments/data.manifest.json`, with
each path's digest and size. Generated agent and runtime output (`.lf/logs/`,
`.lf/tmp/`, native `.dSYM`) stays local and ignored.

Fetch exact original bytes (fetch never overwrites a differing local file):

```bash
uv run --extra artifacts python -m manabot.data fetch experiments/data/archive
# Or one corpus:
uv run --extra artifacts python -m manabot.data fetch experiments/data/archive/conformance/semantic-kernel-w12-v1
```

An archived file lives at `experiments/data/archive/<original repository path>`
and keeps its original source identity. Old worlds run from the revision that
recorded them: to reproduce an old experiment, check out its recorded source and
restore the files at their original paths. Fetching does not admit archived
bytes under the current runtime.

Task afbd6a (2026-10-30) archived byte-for-byte, with a verified empty-cache
restore: `authored-match-v1`, `authored-match-w11-v1`,
`authored-match-parity-v1`, `authored-match-parity-w11-v1`,
`public-commitment-parity-v1`, `semantic-kernel-w12-v1` through
`semantic-kernel-w15-v1`, and the w4 Learn cohort `learn-lesson-w4-v3` with its
wrapper (`experiments/data/archive/scripts/verify-learn-lesson`). The w1–w11 card
sources and the Python card compiler are in git history. The earlier archive
holds older semantic-kernel corpora, superseded authored-match receipts, older
Learn cohorts, Jeong replays, Elemental w10 evidence and structural-kata inputs.

Retained in source: the three active w17 receipts (re-recorded in place via
`./scripts/record-conformance`) and the frozen `public-commitment-parity-w17-v1/v2`
receipts in [`conformance/`](../conformance/README.md); `conformance/learn_lesson_evidence.py`
(its `register`/`run`/`verify` modes record new Learn cohorts); `.lf/config.yaml`,
`.lf/wave/` (formerly top-level `wave/`) and referenced `.lf/chapters/` planning
evidence; protocol and model fixtures, the rules
audit index and the Comprehensive Rules PDF. Earlier w17 receipts and
superseded `-vN` copies live in git history.

Frozen receipts and protocols keep the field names and source paths they were
recorded with (for example arena-named fields, now owned by `sim/`, `eval/` and
`experiment/`); recover retired code from git history. The retired-surface
inventory, migration counts and superseded procedures are in the pinned history:
[CI](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/ci.md),
[releases](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/releases.md),
[validation](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/development/validation.md),
[repository archive](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/repository-archive.md),
[clean-machine play](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/clean-machine-play.md).

### Bounded layer/input attribution

Keep the default `bench_steps` (512 curated games) and `bench_search` (seeds
1–3, 40 decisions each) separate from added positions; their `--layers` option
runs the overlapping-anthem fixture on its own. Search receipts retain every
reply sample, legal-action count, simulation/cap count and the full BLAKE3 score
digest beside the budget's historical 64-bit digest. `bench_steps --tail-samples`
and the dependency fixture retain the first 128 timed step durations in
execution order (for `bench_steps`, after the untimed warmup game): sample
maxima, not population percentiles. The default Engine Budget path
is unchanged.

**Dependency fixture.** For a genuine same-layer dependency:

```bash
cargo build --release -j 2 --manifest-path managym/Cargo.toml --features benchmark --example bench_layers
managym/target/release/examples/bench_layers [--allocations | --probe-only | --payment-only --allocations]
```

It asserts Moon/Urborg's dependency, then plays 16 bounded games and eight
Search-64 replies. `--probe-only` runs eight isolated pool writes and eight taps
on cloned warmed boards; `--payment-only` runs eight complete Cadets activations
from a floating pool and eight from two land sources on the dependency board.
Receipts retain complete legal action sets, selected actions, mana/life/tap
resources, stack and semantic digests around each action. Setup, forking and
serialization are outside the measured step. The fixture changes two physical
cards locally, never the public catalog or frozen worlds. The `benchmark` feature
adds inclusive, overlapping board/dependency/clone timers; never sum them or
compare a counting run with an ordinary timing run, and measure allocation
traffic in the separate `--allocations` run. Engines that fail the asserted
dependency are not correctness-equivalent timing comparators.
