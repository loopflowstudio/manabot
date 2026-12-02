# MTG-587: Seed fresh worktrees, split the engine crate around co-change, and decide on a build machine

Status 2026-12-01: Passes 1–11 are built. Pass 12 fixes the eighth concept review
(`3502ad20a`); release acceptance and PR CI follow.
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

### Pass 6 — Done
- `278dacc93`, `a95d01e00`: admission owns and drops scratch rows before publication, both bindings import `PyPlayerConfig` from its owner, and `scripts/verify_plan.py` plans and reuses focused checks. The dev wheel rebuilt in 39.30 wall s (170.13 CPU-s), and capacity rejection and retry passed with one and two workers. The pass scoped to these changes ran 2 Rust and 101 Python tests in 9.013 s and reused the receipt in 0.272 s. The receipt tests cover extension replacement, source and environment edits, failed and interrupted checks, and input drift during a check. The developer guide calls for rerunning Engine Budget on the integrated head after a sibling sync.

### Pass 7 — Done
- `c8af33df6`, `6a62d1a42`: the runner builds and atomically publishes the dev
  extension before receipt lookup, validates each exact name against nextest,
  and supplies per-pass evidence in the implement skill. Passed 21 runner tests,
  workflow validation and both real slot tests. Substituting a missing slot
  test failed at inventory with its name.
- A disposable macOS arm64 CPython 3.13 checkout with a prebuilt extension
  failed on `compile_error!` before pytest, preserved the extension, and left
  no receipt (36.20 wall s, 150.20 CPU-s). The comment-only repair rebuilt the
  binding and passed 60 tests in 11.541 s (34.89 CPU-s). A warm repeat reused
  the receipt in 1.027 s (1.00 CPU-s, Cargo 0.03 s). One-minute load was
  90.88–129.96. Pass 6's 9.013 s / 0.272 s used the prebuilt extension and a
  different test selection. The disposable checkout was removed.

### Pass 8 — Done
- `7d47b14c7`: every Python selection builds the dev extension before receipt lookup; widened vector filter keeps both required names. 26 verifier tests passed; real build 46.657 s, warm reuse 1.075 s (single observations, different selections).

### Pass 9 — Done
- `333a6d42f`: card changes run their mounted test modules, vector checks require both slot regressions, and Python plans rerun for external import roots. The real verifier rebuilt the dev extension and passed 39 tests in 14.123 s. Nextest passed all 11 LEA tests in one `h_l` run and all 35 vector tests after inventory. The catalog guard rejected a temporary unmounted test and passed after removal. The Python fixture detected a companion-only edit despite the unchanged receipt key.

### Pass 10 — Done
- `0421301a3`, `3c6a83580`: registration edits require the exact catalog guard, Git-ignored companion roots disable Python reuse, and the implement skill checks from the pass's starting commit.
- The verifier passed 46 Python tests in 7.973 s (8.02 wall s, 7.29 CPU-s, one-minute load 20.01). Changing the ignored companion's value from 1 to 200 reran pytest and failed as expected. Removing only the LEA mount failed with `tests/cards/lea.rs must be mounted by tests/h_l.rs` and left no receipt (1.73 wall s, 1.34 CPU-s). Restoring the mount passed the catalog guard and 72 `h_l` tests (2.18 wall s, 2.44 CPU-s, one-minute load 14.74–15.50).
- Workflow validation passed. The full Pass 10 preview selected three Rust checks and five Python files because the skill edit widens the plan. The whole-branch preview selected five Rust checks and eleven Python files. The implementation-only run and workflow validator supplied the focused evidence.

### Pass 11 — Done
- `adcc70ef1` runs every selected check, records its execution and requires a
  runnable test per affected card module. The scoped Python verifier built a
  dev wheel and passed 45 tests in 13.119 s (13.16 wall s, 35.15 CPU-s,
  one-minute load 37.53–37.51). Workflow validation passed.
- Gating LEA in the real `h_l` root passed the catalog guard but failed at
  inventory naming `lea` (2.07 wall s, 2.26 CPU-s, no receipt). After restoring
  the mount, two warm runs of the same selection each ran the guard and all 72
  `h_l` tests in 1.105 and 1.112 verifier seconds (1.14/1.15 wall s, 1.41/1.40
  CPU-s, one-minute load 21.43). Pass 7's 1.027 s receipt reuse had a different
  Python selection.
- In a disposable Rust workspace, changing only an ignored `include_str!`
  fixture from `1` to `200` failed the same verifier command and cleared its
  receipt. Restoring it passed. The fixture was removed.

### Pass 12 — Next (eighth concept review, `3502ad20a`)
All three in `scripts/verify_plan.py` and its tests; one pass.
1. **One mount grammar** (finding 1, choice 1a **[review]**; passed over 1b, an
   explicit alias map, because every current mount uses its filename stem).
   Derive required modules from the `#[path = "cards/<stem>.rs"]` line the
   catalog's `mounted_modules` (`managym/cards/tests/cards/definitions.rs:43`)
   accepts, using the stem as the module name; drop the regex that also parses
   the `mod` declaration. Counterexample to reproduce first: in `h_l.rs`, a
   comment between `#[path = "cards/lea.rs"]` and `#[cfg(any())] mod lea;`
   currently exits 0 with only neighbours run. Must fail naming `lea`, then
   pass after restoring the module with the comment kept.
2. **Receipt names the verified work** (finding 2). Add the resolved base
   commit, `HEAD` and the `checkout_changes` digest to `.cache/verify-plan.json`.
   Informational only; every run still executes.
3. **Report incomplete Python selections** (finding 3, choice 2a **[review]**;
   passed over 2b, a pass required per edited file, which changes skip behavior).
   From the JUnit report, record per selected file passed/skipped/no-tests and
   print the gaps beside the pass; keep pytest's exit behavior. Regression: the
   two-file fixture (one pass, one module-level skip) names the skipped file.
Teaches: whether the verifier's evidence now matches what ran; then release check.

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
- **Release check** after Pass 12: acceptance commands above, then CI on PR #696.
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
- **LOO-1142** (review 3 finding 4, File Task; unstarted when checked) owns nested target discovery, a multi-workspace `status` schema and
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
