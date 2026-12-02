# MTG-587: Seed fresh worktrees, split the engine crate around co-change, and decide on a build machine

Status 2026-12-01. Passes 1–18 are built; Pass 19 (review 15 at `067b45f0c`) is next.
Release acceptance and PR CI follow it.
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
   RSS, sccache hit rate, registration proof.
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

### Pass 19 — Next (review 15, `067b45f0c`, against origin/main `8a44f87b9`)
One pass, three Fix-here findings; answers 1a and 2a taken **[review]**.
1. **Shared observation inputs reach their card witness.** `is_rules_input`
   excludes all of `agent/`, and the `agent/observation_` prefix route
   (`scripts/verify_plan.py:188-204, 242-249`) misses `agent/observation.rs`,
   `agent/effect_execution.rs` and `agent/record_vocabulary.rs`; each selects zero
   card targets. Give shared observation construction, effect projection and runtime
   vocabulary one route to the `observability` card target (plus the existing
   observation Rust/Python checks), reusing Cargo ownership and witness requirements.
   Tests: shared-only edit and shared + set edit both select `observability`; a
   broken projection fails it and leaves no receipt (the review's disposable
   real-nextest fixture failed `observability::runtime_projection` once the
   target was added). Counterexamples stay focused: set-only, vector-only,
   `bindings.rs`-only. *Passed over:* 1b whole card batch for every `agent/` edit
   (widens slot and binding work that has direct checks).
2. **Required Rust tests proven from the run's own results.** `execute_plan`
   (`scripts/verify_plan.py:411-436`) lists then runs nextest. Give each run with
   required tests or card selections a fresh JUnit path (as CI does) and check
   passing cases with `card_tests.junit_passes`/`require_card_tests`; drop the
   separate list command from the verifier. Keep `card_tests.py`'s standalone
   inventory mode for diagnosis and the benchmark's Cargo timing. A stale report,
   a skipped witness or a missing required module leaves no receipt even when
   nextest exits 0. Measure a warm rerun before/after (current inventory timing
   includes the build, which moves to the run command). *Passed over:* 2b
   separate inventory and execution.
3. **The verifier's real fixture runs in CI.** `.github/ci/select-tests.sh:32-35`
   routes `verify_plan.py`/`bench_card_rebuild.py` to Python Unit, but
   `python-unit` (`.github/workflows/ci.yml:133-153`) has no nextest, so
   `tests/infra/test_verify_plan.py:291` skips. Provision nextest (and the Rust
   toolchain it needs) in the job that runs it and make that job fail rather than
   skip when the fixture cannot run; keep Python Unit within its budget or move the
   fixture to the Rust job. Locally, a `scripts/card_tests.py` edit selects the
   verifier and benchmark infra tests; CI keeps `card_tests.py` → `rust python_unit`.

Teaches: whether the receipt now fails for every shared-witness regression the
review found, and the warm-rerun saving from one nextest invocation.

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
~/src/manabot/.git/hooks/loopflow-build-cache.py status --json   # root listed+loaded, seed under managym/target
uv run --extra dev pytest tests/infra/test_ci_selection.py tests/infra/test_release.py -q
(cd managym && cargo fmt --all -- --check && cargo clippy --all-targets --all-features -- -D warnings)
(cd managym && CARGO_BUILD_JOBS=2 cargo test --locked -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact)
```

## Operational boundary
No synthetic load; record 1-min load at command boundaries and report CPU-s
beside wall s. `CARGO_BUILD_JOBS=2`, one Cargo invocation per target, check disk
reserve, remove disposable worktrees at once. Don't change the sccache cap, rent
machines, or modify `mini-heart`.

## Deferred findings
- **Release check** after Pass 19: acceptance commands above, then CI on PR #696.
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
- **LOO-1142** (reviews 3–15, File Task; unstarted at review 15) owns nested target discovery, a multi-workspace `status` schema and
  target overrides. After it merges, reinstall the hook and check `status --json`
  for `seed.target == "managym/target"` and Cargo reuse on a fresh checkout.
- **Ubuntu `Rust Tests` 480 s budget**: CI on PR #696 (preflight pending at
  `be60551d2`, 2026-12-01).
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
