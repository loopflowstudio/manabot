# MTG-587: Seed fresh worktrees, split the engine crate around co-change, and decide on a build machine

Status 2026-12-02. Passes 1–27 are built; Pass 28 is next (review 24). Local acceptance and PR #696 results
are recorded below.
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

### Passes 6–22 — Done
- `278dacc93` … `5982ba50f`: `scripts/verify_plan.py` plans from the diff, builds
  the dev extension for Python selections, resolves card ownership from Cargo's
  active targets, proves passes from a fresh nextest JUnit per run, stages slot
  writes, and records base, HEAD, checkout digest and per-test outcomes
  **[review]**. Each route was checked with a broken fixture that left no
  receipt and a repair that wrote one. Timings and fixtures are in git history
  and `docs/benchmarks/engine-rebuild.md`; the seeded full-verifier sample
  (234.18 wall s, 944.24 CPU-s) is `docs/benchmarks/seeded-verify-plan.json`.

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

### Pass 25 — Done

- `0fbd2a405` adds the exact benchmark-feature allocation check for edits to
  `managym/src/flow/game.rs` and `managym/state/src/game_object.rs`. Both retain
  shared rules, Python and card-batch checks. The ordinary state-and-card edit
  retains its prior selection. Ten focused tests passed in 8.30 s. With the
  clone implementation as the only edited path, local nextest and the CI command
  rejected a broken, removed, ignored and renamed witness. Repair passed and
  wrote a receipt for the same base. Ruff passed.
- The development guide runs card-batch Rust checks from `managym/`, with an
  explicit `managym-engine` package for the state-edit tests. The documented
  filter passed all 23 tests. Both guides link to the atomic extension rebuild
  in AGENTS.md.
- PR #696 leads with the paired state-and-TLA savings (4.24 s wall and 2.32 CPU-s,
  with cold and seeded medians of 59.75 and 52.11 s). It labels 234.18 s as one
  seeded full-verifier sample and 11.87 to 5.10 s as an unedited checkout
  comparison. The build-machine section stays in the description. [PR #696](https://github.com/loopflowstudio/manabot/pull/696)

### Pass 26 — Done

- `1e3050b09` selects the exact allocation check from one set of six paths,
  each covered by a planner test. The ordinary state-and-card plan kept its
  prior selection. In the real nextest fixture, removing the top manifest's
  engine benchmark feature left the ordinary rules check green, failed the
  allocation compile with exit 101, and left no receipt. Restoring the
  feature wrote a passing receipt on the same base. The scoped verifier on
  `c5b800819` passed 112 tests in 75.514 wall s end to end (88.39 CPU-s).
  Ruff lint and format checks passed.
- `c5b800819` runs the card guide's commands from `managym/` and records CI
  selection for `verify_plan.py`, `card_tests.py`, and `bench_card_rebuild.py`.

### Pass 27 — Done

- `0aae68aac` runs the checked-in `ci` profile in the verifier and CI with a
  fresh nextest store per invocation. Shared Cargo and nextest configuration,
  including the workspace lockfile, selects the allocation witness. In the
  real executor fixture, the filter exited 4 and the timeout exited 100
  while the rules and card checks passed. Both left no receipt. Restoring the
  policy wrote a receipt requiring the allocation test on the same base. A
  workspace store override produced a passing JUnit elsewhere and left no
  receipt. A card-only edit ran the LEA test. The CI shell step's reported
  path supplied the JUnit accepted by the card ownership check. Fifty focused
  pytest cases, Ruff and Actionlint passed. The repository allocation witness
  passed in 2.62 wall s (2.52 CPU-s, one-minute load 36.96 at both boundaries).

### Pass 28 — Next (twenty-fourth concept review, `f87885ed5`)

Delivers a full Rust gate whose selection and report path cannot silently
narrow or drift, and a complete Ubuntu `Rust Tests` timing. Teaches whether
the job meets 480 s with the separate allocation/footprint steps.

1. **Explicit full selection (review 1 → 1a).** Add `--ignore-default-filter`
   to the CI full-suite `cargo nextest run --profile ci` (keep the profile for
   timeouts, keep package scope and feature steps). The review reproduced with
   nextest 0.9.138: a profile filter excluding `semantic_conformance_tests`
   left a broken replay out of JUnit and every gate step exited 0; with the
   flag it exited 100, the repair passed in a fresh report, and a 20 ms
   timeout still fired. Add a fixture driving the workflow's shell block:
   filtered failing replay → nonzero; repair → pass present in the fresh
   report, card ownership passes. Keep the local filter/timeout regressions;
   the local verifier keeps the profile's default filter (named checks still
   reject an excluded witness).
2. **One owner for the report path (review 2 → 2a).** The shared nextest
   execution in `scripts/verify_plan.py` (`execute_rust_check`, ~line 510)
   creates the fresh store and resolves the JUnit filename from the `ci`
   profile's `[profile.ci.junit] path` in `managym/.config/nextest.toml`;
   expose it so the workflow publishes that path before nextest (replace the
   inline `store_dir`/`junit=` shell and the hardcoded `ci/junit.xml` in
   both callers). Fail naming the expected location when an override sends
   the report elsewhere. Tests: renamed `junit.path` passes in both callers;
   a failing test still leaves a collectible report; a store override outside
   the fresh store leaves no receipt. Replace workflow string assertions about
   the filename/temp config with evidence that producer, guard and upload use
   one path.
3. **Complete Ubuntu `Rust Tests` timing (review 3 → 3a).** Every run since
   `27f7d276c` was canceled by the next push; the latest, at `4b531c498`
   (run 46843338866), ran nextest 08:40:32–08:46:25 (353 s) and was canceled
   by the scratch-only `f87885ed5` push. After pushing the Pass 28 fix, push
   nothing else until that run's Rust job completes (or dispatch CI on the
   head). Record total job wall time and nextest, allocation, footprint and
   ownership step times. If over 480 s, attribute the cost and move runtime
   work to Deferred as its own Task.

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

Ubuntu `Rust Tests` at `41b49baeb` was canceled after 220 s, and at `3f1ecf3f5`
after 16 s. Their elapsed times end at cancellation. [Run 46837741469](https://github.com/loopflowstudio/manabot/actions/runs/46837741469/job/143310526753) ·
[Run 46838323625](https://github.com/loopflowstudio/manabot/actions/runs/46838323625/job/143312469622)
At `07ddabf6b`, nextest passed in 282 s and the job was canceled at 326 s,
23 s into the allocation step.
[Run 46838424194](https://github.com/loopflowstudio/manabot/actions/runs/46838424194/job/143312778424)
At `8c2f85efe`, the job was canceled after 355 s, 330 s into nextest.
[Run 46839272105](https://github.com/loopflowstudio/manabot/actions/runs/46839272105/job/143315693547)
At `c5b800819`, the job was canceled at 251 s before allocation started.
[Run 46840366854](https://github.com/loopflowstudio/manabot/actions/runs/46840366854/job/143319432767)
At `9893f2c00`, nextest passed in 363 s (08:25:49–08:31:52). The allocation
step was canceled after 13 s, and the job ended at 398 s.
[Run 46841051468](https://github.com/loopflowstudio/manabot/actions/runs/46841051468/job/143321750536)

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
- **LOO-1142** (reviews 3–18 and 24, File Task) owns nested target discovery, a multi-workspace `status` schema and
  target overrides, including seeding a configured alternate `target-dir` (review 18). After it merges, reinstall the hook and check `status --json`
  for `seed.target == "managym/target"` and Cargo reuse on a fresh checkout.
- **Ubuntu `Rust Tests` 480 s budget**: scheduled as Pass 28 item 3; a runtime fix, if needed, is its own Task.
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
