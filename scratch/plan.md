# MTG-587: Seed fresh worktrees, split the engine crate around co-change, and decide on a build machine

Status 2026-12-02. Passes 1–24 are built; Pass 25 is next. Local acceptance and the earlier
PR #696 results are recorded below.
Choices are marked **[review]**.

## Done when

1. `git worktree add` of a `manabot` checkout runs the Machine's installed
   `post-checkout` hook, registers the checkout in `~/.cache/loopflow/sccache.json`
   (loaded by the serving daemon) and CoW-clones an idle built sibling's
   `managym/target/debug/{.fingerprint,build,deps}` into **`managym/target`**, with
   the seed record (`.loopflow-seed`) inside that same directory, so `status`
   can only name a seed Cargo reads.
2. Paired-cohort receipts (≥3 alternating cohorts, seeded vs. cold, ordinary
   builds, no synthetic load) committed under `docs/benchmarks/`: checkout-to-
   passing-test wall s, CPU-s, Cargo compiled/fresh units, target bytes, peak
   RSS, sccache hit rate, registration proof. Pass 23 measures this on a state
   and TLA edit with the same directed test in three alternating pairs.
3. `[profile.test] incremental = true` evaluated in paired cohorts led by the
   state+card edit; kept only if it wins without regressing that edit, fresh
   seeded worktrees, disk, or the 480 s Ubuntu `Rust Tests` budget. Receipts committed.
4. Split 1 step 1 (move `src/python/` + `src/policy_input/` into the top
   `managym` crate, engine keeps `feature = "python"`) measured and kept only if
   a `bindings.rs` edit gets faster without regressing state+card.
5. Release provenance (`scripts/release/validate.py`, `tests/infra/test_release.py`,
   `manabot/eval/evaluate.py:102`) and CI selection (`tests/infra/test_ci_selection.py`) stay green.
6. Build-machine recommendation (laptop >2 Tasks vs. `mini` vs. hourly Modal vs.
   monthly dedicated server) in the PR description and one Infrastructure Wave
   memory entry, from measured CPU-s/RSS/disk and current prices. No rentals.
7. (MTG-264, merged) One command turns a diff into a focused verification plan
   (Rust test binaries/filters, Python test files; lockfile, shared-type or
   unmapped paths widen it) and runs it serially with warm builds where
   available. The receipt records that execution **[review]**. Full suites stay
   at the gate. Docs say to rerun Engine Budget on the integrated head before
   acting on a regression after a sibling sync.

## People's words

- Steer `5c248c61`: *"MTG-585 ship review installed Loopflow build_cache.py post-checkout hook (register + seed) in /Users/jack/src/manabot/.git/hooks and registered 87 manabot worktrees in ~/.cache/loopflow/sccache.json. Item 1 is now: measure the installed seeding/registration in paired cohorts (checkout-to-passing-test), adjust or replace it, and commit the receipts; MTG-264 overlaps."*
- Steer `28263f97` (from MTG-586 review, Jack Heart): *"yeah kinda by design, new cards --> new mechanics"*; *"PRs generally grow until they either include a ton of cards (which will surely have SOME new code) or include some major new mechanics"*. *"Measure 587 against that edit shape first: a state edit recompiles everything downstream regardless of crate splits, so weigh worktree seeding, incremental on engine/test profiles, and machine choice against it before splitting the engine."*

## Findings that drive the approach

- **Hook seeds the wrong directory.** The installed hook
  (`/Users/jack/src/manabot/.git/hooks/loopflow-build-cache.py`, verbatim copy of
  `~/src/loopflow/scripts/build_cache.py`) hardcodes `<root>/target` in five
  places; Cargo builds into `managym/target` (workspace at `managym/Cargo.lock`).
  This checkout has a stray `target/` seeded from deleted `qa-main-558` and no
  `managym/target`, yet `status` reports the seed. Of 97 `manabot.*` checkouts,
  22 have a real `managym/target`, 2 carry a stray `target/` (each can seed the next).
- **Shared sccache** is at 10.0/10.0 GiB across 206 roots in two repos.
- **MTG-586 state edit, 38.86 s median** (`docs/benchmarks/card-rebuild-per-set.json`,
  `CARGO_BUILD_JOBS=2`): `managym-engine` 28.04 s and `managym-cards-tla` 18.96 s,
  both non-incremental. `managym/Cargo.toml:35-36`
  `[profile.test.package.managym-cards] incremental = true` now names the
  one-file catalog crate after MTG-586's rename, not the set crates or engine.
- **Co-change** (150 first-parent commits, 62 non-broad Rust): `agent+py` 31%,
  `flow+agent+py` 24%, `state+flow+…` 19%; `python/bindings.rs` in 31/62.
  `flow` ↔ core `agent` has 6 mutual cycles — not split.
- **Python surface is two mechanisms**: ~20 `Py*` wrappers in `src/python/`, and
  `pyclass` directly on ~22 engine types behind `feature = "python"`. `src/python/`
  holds `#[pymethods]` on at least eight engine-owned types (`HandSnapshot`,
  `NameCandidate`, `CardPool`, `Constructed`, `Limited`, `LimitedBuild`,
  `ObservationLimits`, `SlotLoadResult`), and ~15 engine items exist only under the
  feature, all `pub(crate)` (`Env::apply_offer_submission`, `search_state::identity`,
  `SlotReplacement::slot`). Moving `python/` to another crate therefore needs those
  impl blocks moved beside their types and those items made `pub`.
- **Provenance**: `managym/pyproject.toml:35`, `scripts/release/validate.py:70`,
  `manabot/eval/evaluate.py:102` keep `managym/src/**/*.rs` at installed paths, so
  any moved module mounts in place with `#[path]`.
- **Machines**: laptop M4 Max 16c/128 GB, 120 GiB free, load 157–341 during
  recent Tasks. `mini-heart` M1 8c/16 GB, 27 GiB free (97%), rustc 1.96.1, no
  sccache. Modal ondemand 8 vCPU/16 GB at $0.95184/h.

## Design choices for review

1. **[review] The Machine cache stays Loopflow's; fix target discovery there.**
   Loopflow's `build_cache.py` gains `_targets(root)`: one `target/` beside each
   tracked `Cargo.lock` (`git ls-files -z Cargo.lock '*/Cargo.lock'`), used by
   seed sources, seed target and seed record. manabot ships no cache script and
   no cache tests; it reinstalls from Loopflow as MTG-585 did. *Passed over:*
   (c) the plan's full 618-line port into `manabot/scripts/build_cache.py` — a
   second sccache pin and an install that rewrites `~/.cargo/config.toml` for
   every repo, so whichever repo installed last owns the Machine cache;
   (b) a tracked `.cargo/config.toml` pointing at `<root>/target` — moves the
   wheel path named in CLAUDE.md, CI and docs and orphans 22 warm targets.
   Fallback if the Loopflow hand-off is refused: a seed-only manabot script with
   no install/pin, never the full port.
2. **[review] Split 1 in two gated steps.** Step 1 moves `python/` +
   `policy_input/` into the top crate keeping the engine feature (method blocks on
   engine types move into the engine behind the feature; Python-only items become
   `pub`). Step 2 (remove pyo3 from the engine via ~22 new `Py*` wrappers, one
   engine artifact for `cargo test` and `maturin`) is deferred unless step 1's
   receipts show the double engine build still matters. *Passed over:* always
   finishing on wrappers (one mechanism, but ~22 types of churn before measuring).
3. **[review] `managym-agent` (Split 2) is its own stacked Task**, not this PR (see
   Deferred). *Passed over:* doing it here.
4. **[review] Build-machine recommendation lives in the PR description and Wave
   memory**, not `docs/benchmarks/build-machine-decision.md`: prices and the mini's
   disk are true on one day. Receipts (CPU-s, RSS, bytes) are committed. The mini is
   estimated with its prerequisites listed, not timed in its current state.
5. **[review] One benchmark tool.** Extend `scripts/bench_card_rebuild.py` (already
   times the state edit across revisions/profiles) with a seeded-vs-cold arm and the
   flow, agent and python edit shapes. No `bench_worktree_seed.py`/`bench_build_loop.py`.
   Co-change matrix: run Loopflow's `cochange.py` (needs a path argument — part of
   the same Loopflow Task) and commit only its JSON receipt.
6. Every engine `.rs` keeps its installed path (open question 5 below; conservative).

## Passes

### Pass 1 — Done
- `8f90fb22a`: six directed tests passed, median 5.10 s seeded vs. 11.87 s cold and 59 vs. 0 fresh Cargo units. Use the real `managym/target` seed for Pass 2. LOO-1142 owns the upstream fix and co-change path argument. Reinstall and verify the Machine copy once it lands. No cache-cap change from these windows.

### Pass 2 — Done
- `b6fde6ec1`: three pairs per shape, 43 directed passes and 12 dev commands. First state+card 47.49 → 45.74 s, repeat 38.42 → 17.39 s, unedited checkout-to-pass 4.95 → 40.10 s. Use the shipped Cargo profiles for Pass 3. [Report and receipts](../docs/benchmarks/engine-rebuild.md).

### Pass 3 — Done
- `bbb484158`, `308893350`, `64ab260b2`: moved the Python entry point and policy input up while keeping engine-owned deck and format methods in place. Binding-only check and develop medians fell from 9.61 → 1.93 s and 34.90 → 8.54 s. All six state-and-card tests passed with identical Cargo unit counts, and the empty-target comparison built both arms. Example checks, wheel provenance and 164 focused Python tests passed. Strict Clippy and formatting reported existing violations. [Report and receipts](../docs/benchmarks/engine-rebuild.md).

### Pass 4 — Done
- Keep three or more Tasks on the M4 Max and stagger overlapping heavy builds. Prepare `mini-heart` for one overflow build at a time before renting. Compare occasional Modal use at USD 0.95184/h against the USD 198/month OVHcloud Advance-2 (208 h/month, plus setup). Keep the build machine section of the PR description through publication. [Infrastructure Wave memory](../.lf/wave/infra/MEMORY.md#rust-build-capacity-mtg-587-2026-12-01)
- Pass 1 covers MTG-264's warm-Rust-build work on this Machine. The remaining MTG-264 work is diff-scoped verification. LOO-1142 tracks the upstream hook change.

### Pass 5 — Done
- `00e8ade0a`, `b6ce2316c`, `70e0d286d`, `7d7023665`: documented the hook prerequisite and cold fallback, moved the extension entry point into retained source, and consolidated slot loading and benchmark timing. The installed evaluation check exposed a stale read of the retired pilot fingerprint, which the last commit removes.
- Cargo selected `managym/src/extension.rs` from the unpacked sdist. The macOS arm64 CPython 3.13 dev wheel and both sdists passed release validation with the manabot wheel, and the installed evaluation source hash included the extension entry point. Passed 35 vector Rust tests, the Python-feature and Engine Budget example checks, focused Python infra, conformance and evaluation tests, and the capacity and order regressions against the rebuilt extension. The LOO-1142 reinstall and Ubuntu CI budget remain deferred.

### Passes 6–12 — Done
- `278dacc93`, `a95d01e00` (6), `c8af33df6`, `6a62d1a42` (7), `7d47b14c7` (8),
  `333a6d42f` (9), `0421301a3`, `3c6a83580` (10), `adcc70ef1` (11), `14c98f983`
  (12): admission drops scratch rows before publication; `scripts/verify_plan.py`
  builds the dev extension for Python selections, validates exact Rust names and
  card-module inventory, runs every selected check and records base, HEAD,
  checkout digest and per-file pytest outcomes **[review]**; card module names
  come from the catalog's mount path grammar **[review]**; the implement skill
  scopes evidence with `--base`. Last real runs: 47 Python tests with a dev
  wheel in 59.78 wall s (246.34 CPU-s, load 46.22–41.66); a gated LEA test-root
  edit failed at inventory naming `lea` (2.10 wall s); restored, all 72 `h_l`
  tests passed (2.31 wall s). Pass 6–11 timings are in git history.

### Pass 13 — Done
- `f4a3dd7bf`, `5d4f49067`: install slot replacements after all writes succeed,
  require runnable mounts for registration edits, and preview each Rust check's
  commands and requirements. The scoped run from `9f5d27907` passed 36 vector
  and 101 Python tests in 86.09 wall s (362.49 CPU-s, starting load 15.56).
  With real nextest and the catalog guard in a disposable
  fixture, a registration-only edit failed naming the gated LEA mount and left
  no receipt. Restoring the mount let both card tests pass and wrote a receipt.

### Pass 14 — Done
- `0178c2a37`, `8fc7d3d9f`: Cargo active targets, Rust before Maturin/pytest, staged slot outputs. Scoped verifier passed 36 Rust + 108 Python tests (93.99 wall s native rebuild, 23.25 s warm). Disposable-workspace probes in git (`e2f6175bd`).

### Pass 15 — Done
- `7f3852e27`, `e3847e3c5`: Cargo active-target card ownership shared by guard, verifier and benchmark; one card-package nextest list and run; CI guard reads existing JUnit; live slot rollback APIs. Warm executor median 0.658 → 0.378 wall s (3 alternating pairs, same 20 tests, load 62.26). Table in `049d7bb4a`. Review 12 confirms ownership lines up, so choice 1b (reject remaps) is not needed.

### Pass 16 — Done
- `b6ef22220` routes shared card code to every active card target in one batch
  and requires the catalog and observability witnesses. The old verifier passed
  the broken shared-value fixture. The new verifier reported `lea::shared_value`
  and left no receipt. Witness deletion failed in both guard modes and in the
  verifier. A valid Cargo root move passed. The scoped verifier passed 19 catalog
  and 67 Python tests in 22.75 wall s (44.33 CPU-s, one-minute load 16.67 to
  22.28). The focused verifier and benchmark test files passed 85 tests.
- One M4 Max sample after warming all card targets with the standalone guard.
  A temporary comment in `managym/cards/shared/src/lib.rs` left the preview and
  passing receipt with the same 16 targets and two commands. The batch passed
  1,602 tests in 40.37 wall s (75.97 CPU-s, one-minute load 22.88 to 17.91).
  Cargo's inventory build took 9.11 s and nextest execution took 25.52 s. The
  JUnit guard passed against the resulting report. The source edit was restored.

### Pass 17 — Done
- `bbbbd6941` adds the shared card batch to test-support changes, including its
  manifest, alongside the existing rules, conformance, vector and Python checks.
  Set-only changes select their existing focused tests. The real-nextest
  fixture failed at `lea::shared_value` with a broken helper and left no receipt.
  The repaired helper passed and wrote a receipt with the same base.
- The Rust job stages a nextest config that inherits `ci` and gives nextest, the
  guard and the upload one fresh JUnit path. The workflow's nextest and guard
  steps passed against five fixture tests with a relocated Cargo target and a
  renamed repository JUnit file. The focused verifier and CI selection files
  passed 145 tests. Actionlint passed.
- One M4 Max sample with a temporary comment in `managym/tests/support/cards.rs`
  and an existing warm target. The card batch passed 1,602 tests across 16
  targets in 36.77 wall s (54.48 CPU-s, one-minute load 30.75 to 32.93).
  The inventory build took 5.47 s and nextest execution took 25.79 s.
  The timing covers the two card commands, excluding the rest of the plan.
  The source edit was restored.

### Pass 18 — Done
- `c10b56909` runs the entire card batch for rules and state edits and routes
  verifier and benchmark source changes to Python Unit. The real-nextest fixture
  broke `ice::shared_value` with a shared rule edit and a LEA edit, left no
  receipt, and passed with the repaired rule. The verifier and CI selection files
  passed 149 tests.
- The M4 Max seeded state-and-card edit passed the full verifier in 234.18 wall s
  from checkout (944.24 CPU-s, one-minute load 16.23 to 60.64), with 1,602 card,
  275 other Rust, and 214 Python tests passed. The sample used the prepared uv
  environment and the installed nested-target hook. [Timing and test counts](../docs/benchmarks/seeded-verify-plan.json)

### Pass 19 — Done
- `cfaac6cd1` routes shared observation edits to the observability card target,
  proves required passes from a fresh JUnit report per nextest run, and
  provisions nextest in Python Unit. Broken projection fixtures with and
  without a set edit left no receipt. Stale reports, skipped witnesses and
  missing modules also left no receipt. The scoped verifier passed 275 Rust
  and 322 Python tests in 134.601 s. Three warm LEA pairs reduced median Rust
  execution from 0.297 to 0.187 wall s (0.354 to 0.248 CPU-s).
  [Warm execution samples](../docs/benchmarks/engine-rebuild.md#warm-card-verification-with-junit-proof)

### Pass 20 — Done
- `8d3be6d1b` shares the observation module list between routing and the engine
  filter. Continuation and shared effects select observability in the card batch
  and run Python effect-token and admission checks. Local and CI reports require
  the exhaustive effect witness by name. Real nextest fixtures rejected a broken
  continuation with and without a LEA edit. Removed, ignored and filtered witnesses
  failed both report checks despite another observability pass. The checks passed
  after restoring the witness. Pure set, vector and binding routes stayed focused.
- The scoped verifier passed 19 Rust and 114 Python tests in 52.18 wall s
  (72.69 CPU-s, one-minute load 35.74 to 27.54). The Continuation and LEA plan
  executed against the repository's sources and passed 108 card, 27 engine, and
  61 Python tests in 33.26 wall s (56.83 CPU-s, load 25.87 to 26.75).

### Pass 21 — Done
- `c821a3cd1` routes layout bindings to focused Python checks, includes decision
  memory and policy history in native observation verification, and records the
  exact card witness in the passing receipt. The development guide and PR #696
  explain the choice to reuse warm artifacts and rerun checks on identical trees.
- A binding that omitted `program_token_kinds` built a dev wheel and failed during
  pytest collection. Omitting only `program_boolean` failed the named-layout
  assertion. Both failures left no receipt. Restoring the export passed 41 Python
  tests with the same base in 13.77 wall s (37.06 CPU-s, load 23.45 to 18.91).
- Passed 178 verifier and CI-selection tests and 46 native observation tests. The
  scoped pass against `2d939137d` rebuilt the extension and passed 119 Python
  tests in 53.41 wall s (72.89 CPU-s, load 18.91 to 24.88).

### Pass 22 — Done
- `b6bb89b4b` carries `benchmark` in the allocation check's preview, command
  and receipt. The real nextest fixture exited 4 with default features, failed
  with a broken assertion and left no receipt, then passed with the repaired
  assertion on the same base. A disposable checkout with a workspace-local
  Cargo target override was rejected before timing. The matching checkout
  entered the comparison. Both temporary checkouts were removed.
- The verifier, benchmark and CI selection tests passed 199 checks in 43.09 s.
  The preceding PR run (46830541012) omitted passing test names from nextest's
  output, failing two observation fixtures. `5982ba50f` asserts the engine
  test pass from nextest's JUnit. The five focused fixtures passed with
  `NEXTEST_STATUS_LEVEL=fail` in 9.30 wall s (8.61 CPU-s, one-minute load 32.81
  to 28.62). Ruff lint and format checks passed.

### Pass 23 — Done
- `68daf5cd3` runs Cargo metadata, nextest and Maturin from `managym/`, records
  command arguments and working directories, shares the allocation check's
  Cargo feature with CI, and routes native and Python replay edits to their
  snapshot witnesses. The three focused tooling files passed 202 tests in
  51.38 s. Ruff and Actionlint passed.
- The actual allocation regression passed with the shared CI invocation and
  with `--no-default-features`. The footprint example passed using `-p managym`
  (`eff863d26`), which reused the engine build from the allocation check.
- A disposable Maturin binary wheel reproduced the root-directory compile
  failure with workspace-local rustflags and built from `managym/`. The mixed
  PyO3 fixture passed through nextest, Maturin and pytest with both default and
  workspace-local Cargo settings. With the override, a dev build failure left
  the existing extension byte-for-byte intact and removed the receipt. The
  repaired build wrote a receipt.
- The actual snapshot binding temporarily accepted a malformed signed replay.
  Nextest passed the native divergence witness, the Python structure witness
  failed, and the verifier left no receipt. Restoring the check passed one
  native test and all 37 snapshot tests in 11.482 wall s and wrote a receipt.
- `b9dcb5734` measures three alternating pairs on the state and TLA edit. The
  median was 52.11 s seeded versus 59.75 s cold and 239.92 versus 259.65 CPU-s.
  All six directed tests passed. The hook chose two different seed sources
  across the three pairs. [Report and raw samples](../docs/benchmarks/worktree-seeding.md)

### Pass 24 — Done
- `5a9d30ba0` runs the exact allocation regression with `benchmark` through
  the same nextest and fresh JUnit check in local verification and CI. Both
  callers rejected a broken assertion, a removed, ignored or renamed witness,
  a deleted test target, and a report with passes outside the required witness.
  The repaired fixture passed in both callers and the actual regression passed
  with the workflow command.
- A temporary `snapshot.rs` edit accepted an out-of-range forced action. The
  native replay witness passed, `test_game_snapshot.py` caught the missing
  rejection, and the verifier left no receipt. The repaired restore and replay
  sources passed the same base with one native test and 37 Python tests in
  70.817 wall s. Both temporary source edits were restored.
- The card check and Engine Budget example checks passed from `managym/` in
  6.89 s and 8.51 s. The agent guide uses the root uv project for Maturin from
  the workspace. The verifier tests passed all 106 in 45.49 s, CI selection
  passed all 77 in 2.89 s, and Ruff and Actionlint passed.
- `095ce26bf` leads the seeding report with the paired median saving for the
  state and TLA edit (4.24 wall s and 2.32 CPU-s). The next Ubuntu PR job will
  supply the Rust job timing for the allocation change. The prior job took
  601 s against a 480 s budget. The hook reinstall remains with LOO-1142.

### Pass 25 — Next (from the twenty-first concept review, 41b49baeb)
Deliver, in one pass:
1. **Allocation check follows the clone owners** (review Q1 → 1a). In
   `scripts/verify_plan.py`, edits to `managym/src/flow/game.rs` and
   `managym/state/src/game_object.rs` add the existing named allocation
   `RustCheck` (with `benchmark`) on top of their current shared-rules and
   card-batch checks. A state edit outside those owners keeps today's set (no
   benchmark-feature build on every state edit). Extend
   `tests/infra/test_verify_plan.py`: `build_plan` for each owner path includes
   the allocation check; an ordinary state+card edit does not; reuse the
   existing failing/ignored/removed/renamed nextest fixture for a plan selected
   by an implementation-only edit (no receipt on failure, receipt after repair).
2. **Native commands carry the workspace context** (Q2 → 2a). `managym/README.md`
   wheel build and the card-batch Rust checks in `docs/development.md` run from
   `managym/` (or `cd managym &&`); link to the AGENTS/CLAUDE extension-rebuild
   instructions instead of a second root example. Python commands stay at the root.
   Setting only a target directory is not enough (rustflags unresolved).
3. **PR #696 description** (Q3 → 3a): lead with the paired 4.24 s / 2.32 CPU-s
   saving on the state+TLA edit (59.75 → 52.11 s medians), label 234.18 s as one
   seeded full-verifier sample with no cold pair, keep 11.87 → 5.10 s labeled as
   an unedited checkout, keep the build-machine section.
4. Record the Ubuntu `Rust Tests` job duration for the head CI run
   (46837741469 at `41b49baeb`/46838323625 at `3f1ecf3f5`, in progress at
   realign) beside the earlier 601 s.

Teaches: whether the final routing gap closes with no new concept. If the next
review finds only deferred items, advance.

## Docs written ahead of implementation
- `docs/development.md` — `### Rust worktrees and build cache` (worktree creation,
  `status`/`seed`/`register`, Loopflow `install`, `managym/target/.loopflow-seed`,
  cold fallback) and the test profile in `## Validation by change area`, reconciled
  with the Pass 2 measurements.
- `managym/README.md` — `## Architecture` crate boundary and `## Build and test`
  `cargo check -p managym --features python` for `src/python/` + `src/policy_input/`
  in the top `managym` crate (conditional on Pass 3 gate).

## Acceptance check
```bash
uv run --no-sync python ~/src/manabot/.git/hooks/loopflow-build-cache.py status --json
uv run --extra dev pytest tests/infra/test_ci_selection.py tests/infra/test_release.py -q
(cd managym && cargo fmt --all -- --check)
(cd managym && CARGO_BUILD_JOBS=2 cargo clippy --all-targets --all-features -- -D warnings)
(cd managym && CARGO_BUILD_JOBS=2 cargo test --locked -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact)
```

The hook lists this checkout, the daemon loaded it, and the seed record names
`managym/target`. Python release and CI selection passed all 119 tests in
76.85 wall s including the uv build (323.08 CPU-s, one-minute load 7.96 to
40.02). The directed Ancestral Recall test passed in 1.40 wall s
(1.35 CPU-s, load 37.38). Workspace formatting still reports diffs in existing
Rust sources. Strict Clippy exits 101 on four existing `managym-state` lints.
Pass 22 changes no Rust source.

PR #696 head `27f7d276c` passed [CI](https://github.com/loopflowstudio/manabot/actions/runs/46831485159)
and [Release packages](https://github.com/loopflowstudio/manabot/actions/runs/46831485052),
including Ubuntu and macOS install checks on Python 3.12 and 3.13. Ubuntu
[Rust Tests](https://github.com/loopflowstudio/manabot/actions/runs/46831485159/job/143289629050)
passed in 601 s from job start to job end (572 s in the test step), exceeding
the 480 s budget by 121 s.

## Operational boundary
No synthetic load; record 1-min load at command boundaries and report CPU-s
beside wall s. `CARGO_BUILD_JOBS=2`, one Cargo invocation per target, check disk
reserve, remove disposable worktrees at once. Don't change the sccache cap, rent
machines, or modify `mini-heart`.

## Deferred findings
- **Split 2 `managym-agent`** (own stacked Task after Pass 3 is measured): extract
  upper `agent/` (`env`, `vector_env`, `rollout_pool`, `heuristic`,
  `observation_{encoder,layout,json,rows,limits,extents}`, `effect_execution`, ~21k
  lines) above the engine, `record_vocabulary`/`known_decklist` stay. Acceptance: the
  new crate's `lib.rs` is the one list of what it owns and `src/agent/mod.rs` stops
  declaring those modules in the same change (else `crate::` means different crates
  in neighbouring files). Touches CI selection and release checks.
- **Split 1 step 2** (remove `feature = "python"` from the engine via ~22 `Py*`
  wrappers): only if Pass 3 receipts show `cargo test` + `maturin` still double-build the engine.
- **PyO3 feature transition** (review Q3 → 3a, deferred): before any Split 1 step 2,
  measure a paired test-to-`maturin develop` workload that rebuilds the engine's
  Python feature variant. Own Task if wanted.
- **LOO-1142** (reviews 3–18, File Task) owns nested target discovery, a multi-workspace `status` schema and
  target overrides, including seeding a configured alternate `target-dir` (review 18). After it merges, reinstall the hook and check `status --json`
  for `seed.target == "managym/target"` and Cargo reuse on a fresh checkout.
- **Ubuntu `Rust Tests` 480 s budget**: PR #696 missed the budget by 121 s.
  Investigating and reducing that runtime remains deferred.
- **Router coverage beyond Pass 22**: observation-adjacent paths the planner
  still sends to the fallback; CI's full suites catch them. File a Task if a
  review shows the fallback missing a promised check.
- **MTG-264 per-pass wait before/after**: needs comparable implement-pass timings from
  Tasks that run the Pass 7 skill (review 3 finding 3); measure then (own Task if wanted).
- **Further PyO3 / agent extraction** (reviews 2 and 3, finding 5 Drop, choice 3a): only
  after a paired test-to-Maturin transition and a measured agent edit shape; keep wheel
  source paths and frozen identity algorithms stable.
- **sccache cap**: if Pass 1 hit rates show eviction, file the cap change against Loopflow.

## Open questions (headless; recommended answers taken)
Q1 cache owner → Loopflow (choice 1). Q2 Split 1 → two steps (choice 2). Q3 Split 2 →
stacked Task. Q4 recommendation → PR + memory. Q5 keep every engine `.rs` at its
installed path, or only provenance-hashed files (heuristic sources,
`python/bindings.rs`)? Taken: all paths stay; relaxing it would let a split crate own a directory.
Q6 (from write-docs) When Loopflow's `build_cache.py` discovers `target/` beside each
tracked `Cargo.lock`, what should `status` and `status --json` report for `seed`?
Taken (in `docs/development.md`): include `"target": "managym/target"` inside the
existing `"seed"` object (and print `seed     managym/target from <relpath> at <commit>`),
keeping single-workspace JSON callers compatible; revisit if Loopflow prefers a
multi-target `"seeds"` map instead.
