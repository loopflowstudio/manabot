# MTG-587: Seed fresh worktrees, split the engine crate around co-change, and decide on a build machine

Status 2026-12-02. Passes 1–38 are built; Pass 39 (review 35) remains: state
the Rust gate as distributions against main and list CI jobs for every changed
path in the receipt. The released hook check stays with LOO-1142.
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
   seeded worktrees, disk, or Ubuntu `Rust Tests` time, judged against main's
   recent runs rather than one job against 480 s (review 35, Q1a/Q2a
   **[review]**). Receipts committed.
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

### Passes 23–27 — Done
- `68daf5cd3`, `b9dcb5734`, `5a9d30ba0`, `095ce26bf`, `0fbd2a405`, `1e3050b09`,
  `c5b800819`, `0aae68aac`: verifier runs Cargo/nextest/Maturin from `managym/`
  with the checked-in `ci` profile and a fresh nextest store per invocation;
  exact benchmark-feature allocation witness selected from six paths; snapshot
  edits route to native and Python witnesses. Each route was checked with a
  broken fixture (no receipt) and repair (receipt). Paired state+TLA seeding
  medians 59.75 s cold vs. 52.11 s seeded (saving 4.24 wall s, 2.32 CPU-s).
  [Report](../docs/benchmarks/worktree-seeding.md)

### Passes 28–38 — Done (reviews 25–34)
- `1bdee5612` … `67729d515`, `9d5e14f55`, `39dd828bf`, `5a4566d89`, `5ef0675d1`,
  `3434dae84`: every planned Rust check bypasses nextest's default filter;
  Cargo metadata supplies tested examples and features; one `BenchmarkTarget`
  per selector owns benchmark-only, curated and `benchmark_*.rs` inputs; both
  gate invocations require a JUnit pass per selected example; the CI selector
  (`.github/ci/select-tests.sh --by-path`) drives fallbacks for unmapped paths
  and supplies `gate_jobs` **[review]**. Each change was checked with a broken
  fixture (no receipt) and a repair (receipt). `python,benchmark` stays manual.

### Rust gate timing (review 35)
Single jobs on identical managym/ code and cache key took 380 s (`39dd828bf`)
and 609 s (`cbb8948bb`; Cargo-reported ordinary build 194 vs. 305 s). Read
from the Actions history:

| Where | Rust Tests job s, sorted | Median | > 480 s |
|---|---|---|---|
| main, 9 runs `d81596f73`…`4433cd324` | 406, 427, 440, 444, 449, 455, 544, 613, 615 | 444 | 3/9 |
| branch, 11 runs, passes 22–38 | 380, 419, 436, 461, 461, 467, 574, 599, 601, 609, 630 | 467 | 5/11 |

The 23 s median gap is rough (different code per run), consistent with the
branch's uv setup, one `cargo metadata` and two more feature examples. No more
jobs run for timing; per-step lines catch a real addition.

### Pass 39 — next (review 35, `ad0374026`)
1. Docs: add the table above to `docs/benchmarks/engine-rebuild.md` beside the
   profile decision, with the `gh api …/runs/<run>/jobs` jq one-liner that
   rebuilds it; replace its "480 s budget deferred/pending" lines (≈45, 130).
2. `scripts/verify_plan.py`: call `gate_jobs(root, changed)` once for **every**
   changed path; fallback selection still keys on unmapped paths only
   (Q3a **[review]**; passed over 3b removing the field — loses which job owns
   the untouched part of a mixed diff). Update `docs/development.md`'s sentence
   to "the preview and receipt list the CI jobs for every changed path".
   Tests in `tests/infra/test_verify_plan.py`: a TLA card edit beside
   `academy/ui/src/app.css` lists jobs for both paths; existing fixtures'
   fallback selections unchanged.
Teaches nothing new about routing; the review saw no remaining two-owner case.
Expected to be the last implementation pass.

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
- **Router coverage beyond Pass 22**: observation-adjacent paths the planner
  still sends to the fallback; CI's full suites catch them. File a Task if a
  review shows the fallback missing a promised check.
- **MTG-264 per-pass wait before/after**: needs comparable implement-pass timings from
  Tasks that run the Pass 7 skill (review 3 finding 3); measure then (own Task if wanted).
- **Further PyO3 / agent extraction** (reviews 2 and 3, finding 5 Drop, choice 3a): only
  after a paired test-to-Maturin transition and a measured agent edit shape; keep wheel
  source paths and frozen identity algorithms stable.
- **Academy game-history resume** (review 29, File Task): after resuming from
  History and submitting one decision, navigating to `/` leaves `data-game` empty
  (`academy/ui/e2e/game-history.spec.ts:98`). Fails identically on main at
  `4433cd324`; this diff touches no Academy code. Needs diagnosis of whether the
  remembered game is cleared or fails to reopen, proved at `/` and on reload.
  The aggregate CI check stays red until it is fixed upstream.
- **Main's Rust Tests over 480 s in 3/9 runs** (review 35 finding 3, File
  Task): runner speed moves the job ~200 s. Needs a decision whether the budget
  bounds the median or every run; if every run, ~140 s margin, likely a second
  shard. Not caused by this diff.
- **Uncompiled measurement examples** (review 35 finding 4, File Task):
  `bench_observation`, `bench_execution`, `bench_payment` need `benchmark` and
  are not Cargo-tested, so no job compiles them (true on base). Fix: one
  `cargo check --features benchmark --examples`, cheapest in Engine Budget.
  Until then the selector row sends edits there to jobs that don't read them.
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
