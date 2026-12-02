# Questions & Assumptions (MTG-587)

Reversible choices taken headless; each is marked [review] in `scratch/plan.md`.

1. **Machine cache owner** (concept review Q1): Loopflow's `build_cache.py` learns
   `target/` beside each tracked `Cargo.lock`; manabot reinstalls and ships no cache
   script. Replaces the kickoff's full-port assumption. Fallback: seed-only manabot
   script, never the full port. Loopflow Task LOO-1142 is filed. The tested Machine
   patch is at `~/.cache/loopflow/mtg-587-workspace-target.patch`.
2. **Split 1** (Q2): move `python/` + `policy_input/` into the top crate keeping the
   engine feature; removing pyo3 from the engine (~22 wrappers) deferred to receipts.
3. **Split 2 `managym-agent`** (Q3): own stacked Task.
4. **Machine recommendation** (Q4): PR description + Wave memory, no doc.
5. **Provenance paths** (Q5, open): all engine `.rs` files keep installed paths. Would
   relaxing to provenance-hashed files only (heuristic sources, `python/bindings.rs`)
   be acceptable? It would let a split crate own its directory.
6. **[profile.test] incremental = true** tested before any crate split (MTG-586 steer).
7. **sccache 10 GiB cap and `mini-heart`** left untouched; report only.
8. **Cold control**: register both arms and use the same Machine cache. The cold
   arm uses a temporary register-only hook to isolate target seeding.
9. **Obsolete root seed**: removed this checkout's generated `target/`. The
   other Task's checkout was left alone. The nested-workspace hook ignores
   the obsolete root seed.
10. **Profile comparison**: use the same revision and vary the Cargo test
    profile on the command line. Keep gameplay stable by editing card
    text and adding comments to the Rust rules, agent and binding modules.
    Run each first test in a separate seeded worktree, and use the unedited
    pair for the test-to-dev artifact reuse probe with matching engine features.
    Check the Python-featured crate with Cargo after the plain build hit
    undefined Python symbols at the macOS link step.
11. **Python split probe**: leave deck and format methods in the engine with
    their PyO3 types. Keep vector load admission and publication in one Rust
    call so a prepared load cannot be applied to another vector. Warm the
    Python check and linked extension once per arm, then alternate the three
    binding edits in those checkouts. Use fresh seeded checkouts for each
    state-and-card sample.
12. **Machine comparison**: estimate overlapping builds from the measured
    serial CPU-s and wall time. Start the 8-core mini at one heavy build after
    cleanup and cache setup. Compare the USD list price of a packed 4-core,
    16 GiB Modal Sandbox with a persistent 8-core NVMe Linux host as a budget
    reference. Checkout-to-pass times on the mini and rentals are unmeasured.
13. **Package verification**: use the macOS arm64 CPython 3.13 dev profile
    and a minimal Academy index fixture to exercise sdist-to-wheel packaging
    and installed provenance. Release CI owns the platform matrix.
14. **Second concept review** (`be60551d2`): admission rows drop before
    publication (1a); setup proven by reinstalling released Loopflow (2a, waits on
    LOO-1142); PyO3 boundary revisited only after a test-to-Maturin timing (3a);
    verification receipts reused for identical plan, source and runtime in one
    worktree (4a).
15. **Local verification scope**: default to the merge base with `origin/main`.
    Widen unknown paths to representative rules, conformance and Python checks.
    Use the developer's prepared uv environment and rebuilt extension.
16. **Third concept review** (`080e7d653`): verification builds the extension in the
    plan when native inputs change and Python checks are selected (1a, not a
    source-bound build receipt); exact Rust test names must exist; the shared implement
    skill names `scripts/verify_plan.py` and keeps directed checks (2a); PyO3 boundary
    still waits on a test-to-Maturin timing (3a).
17. **Verifier build tools**: use the locked Maturin from the development
    environment's `play` extra. Build a dev wheel for the running interpreter
    and replace the checkout extension atomically, as AGENTS.md requires.
    Use nextest's JSON list with the run's filter and profile so the test run
    can reuse the listed binaries.
18. **Fourth concept review** (`08ad7f261`): focused Python passes always run the
    Cargo-backed dev build (1a, not a source-bound artifact receipt); required exact
    Rust names are validated inside the wider inventory and run once (2a); nested
    seeding stays with LOO-1142.
19. **Fifth concept review** (`390d7aa3d`): a card module edit runs that module in
    its mounted test root (1a); an outside Python root on `PYTHONPATH` or an editable
    install disables Python receipt reuse (2a, not hashing external sources); slot
    regression names attach to every vector check. All three are Pass 9.
20. **Pass 9 selection**: shared card inputs such as `reprints.tsv` select the
    catalog binary. An external Python root reruns a mixed plan in full because
    the receipt covers the whole plan.
21. **Sixth concept review** (`6b8d57a9f`): registration edits add the exact
    catalog guard (1a, not the whole catalog binary); any import root with source
    outside the Git inventory, ignored in-checkout directories included, disables
    Python reuse (2a, not fingerprinting); the implement skill scopes evidence to
    the current pass with `--base` (3a). All three are Pass 10.
22. **Pass 10 probes**: Git's ignored-path listing covers additional Python roots.
    Generated `__pycache__` descendants of a covered root follow its source. An
    explicit root inside an ignored directory still disables reuse. After restoring
    the LEA mount, a temporary comment kept the same root selected for the repair run.
23. **Seventh concept review** (`8edf6aa8a`): the verifier runs its selected checks
    every time and keeps a receipt as evidence of that run (1a, not reuse with wider
    input scans), which drops MTG-264's "reuse of a passing result" ask; affected
    card modules must have runnable tests in the nextest inventory (2a). Pass 11.
24. **Pass 11 drift and mounts**: compare tracked diffs and non-ignored untracked
    bytes at the run boundaries. An edited test root requires every module it
    mounts to appear in its runnable inventory.
25. **Eighth concept review** (`3502ad20a`): card module obligations come from the
    catalog's path line and filename stem (1a, not an alias map); the receipt
    records base, HEAD and checkout digest as information; a mixed Python run
    records and shows files without a passing test while keeping pytest's skip
    behavior (2a, not a per-file pass requirement). Nested seeding stays with
    LOO-1142. All three are Pass 12.
26. **Pass 12 Python evidence**: use pytest's xUnit 1 file paths to report
    collection skips. A file with at least one passing test reports `passed`.
27. **Ninth concept review** (`e01ba644c`): set-registration edits require every
    module their test root mounts (1a, not parsing changed registration lines);
    `plan` shows each check's required tests and modules (2a); a slot writer error
    leaves every game, setup and seed unchanged (3a, not per-slot partial success).
    All three are Pass 13.
28. **Tenth concept review** (`4cb7b805f`): card manifest, bucket and nextest
    configuration edits require the affected roots' mounted modules, checked against
    Cargo's active target source (1a, not leaving it to CI); mixed passes build the
    extension after Rust passes, right before pytest (2a); a rejected slot load
    preserves games, rows and step outcomes together (3a). All three are Pass 14.
29. **Pass 14 probes**: registered behavior files keep their bucket's obligation
    across target remaps. The real nextest probe ran the exact catalog guard in a
    disposable Cargo workspace. The slot fault injection lives on the debug
    extension used by Integration CI. The mixed receipt scoped the code and its
    tests, with the implement skill prose restored after verification.
30. **Eleventh concept review** (`5c268d9e0`): card ownership uses Cargo's active
    target in guard, verifier and benchmark, requiring the actual file mount plus a
    runnable module test (1a, not rejecting remaps); affected card binaries share one
    nextest list and run with per-target obligations (2a); the unused
    `load_slots_checked_into` adapter goes and regressions use the live APIs (3a).
    All three are Pass 15. If card ownership reopens again, fall back to 1b.
31. **Pass 15 choices**: treat card test roots as unconditional file mounts
    with support imports. CI reads its existing nextest JUnit output so the
    catalog guard can check runnable modules without a second build or test run.
    The benchmark keeps timed Cargo artifact reporting and checks the warmed
    nextest inventory after each timed current-revision test.
32. **Twelfth concept review** (`54d5b5d23`): shared card code and token edits
    run every active card behavior target in the existing batch (1a, not deriving
    narrower reach from Cargo's dependency graph); `CATALOG_MODULES` stay required
    obligations that survive file and target deletion, while valid target moves pass
    (2a, not optional witnesses). Both are Pass 16.
33. **Pass 16 checks**: the shared-value regression uses real nextest when
    installed. The routing and witness regressions run without nextest.
    The timing sample uses a reversible comment edit after warming the targets.
34. **Thirteenth concept review** (`c9bcf6325`): test-support crate edits add the
    existing shared card batch beside the rules checks (1a, not a helper→caller
    map); the Rust CI job allocates one JUnit path shared by nextest, the guard
    and the upload (2a, not resolving it after the run). Both are Pass 17.
    LOO-1142 stays deferred.
35. **Pass 17 checks**: nextest rejected a separate config that inherited
    `ci` from the workspace file. The job appends its profile to a temporary
    copy of that file. The support-only sample times the added card batch.
36. **Fourteenth concept review** (`ef7fec838`): rules and state edits add the
    existing whole card batch (1a, not leaving cross-set behavior to the PR gate);
    verifier and benchmark script edits select Python Unit (2a, not also
    Integration). LOO-1142 stays deferred. Both fixes are Pass 18; agent sources
    keep their own routes.
37. **Pass 18 sample**: use the same `CardType` comment and TLA print-text
    edit shape as the prior benchmark. Use the prepared uv environment for the
    new worktree and include the verifier's dev wheel build and receipt in the
    measurement.

38. **Fifteenth concept review** (`067b45f0c`): shared observation edits run the
   `observability` card target beside selected set checks (1a, not the whole batch);
   local required-test proof reads the run's own JUnit report (2a, not a separate
   inventory); the verifier fixture must run, not skip, where CI selects it. Pass 19.

39. **Pass 19 choices.** Use a fresh report for every Rust check and keep
    directly runnable `ci` commands in the plan preview. Install nextest in
    Python Unit, which already owns the verifier fixture. Missing nextest
    fails the fixture in GitHub Actions and skips it on local machines.

40. **Sixteenth concept review** (`dc8dda81e`): continuation and shared-effect
    producers join the shared observation route with one membership list (1a, not the
    whole card batch); a required observability check proves the exact exhaustive
    effect test passed (2a, not any module pass). LOO-1142 stays deferred. Pass 20.

41. **Seventeenth concept review** (`456277b9e`): the Python layout binding selects
    the focused named-layout and capacity checks after the extension rebuild, and
    decision-memory and policy-history producers join observation membership (1a,
    not the engine and card batch for every binding edit); the receipt saves card
    `required_tests` as a plan field (2a, not keeping the full nextest report);
    MTG-264's identical-tree reuse resolves to warm artifacts plus fresh checks each
    run (3a, not passing-result reuse). All three are Pass 21. Later router gaps go
    to Deferred unless they break promised behavior.

42. **Eighteenth concept review** (`86f41d641`): a named Rust check carries the Cargo
    features it needs, `benchmark` for the allocation regression (1a, not a manual-only
    check); the benchmark resolves Cargo's workspace target from `managym/` and marks
    the seed cohort unavailable when it differs from the seeded target (2a, not a
    benchmark-only target). Both are Pass 22; alternate-target seeding stays with LOO-1142.

43. **Pass 22 target validation.** Preserve Cargo target-directory environment
    overrides for both registered comparison arms. Check the resolved target
    before either arm can write to a target outside its measurement directory.

44. **Nineteenth concept review** (`8a26875f8`): Cargo metadata, nextest and Maturin
    share the `managym/` working directory, carried in preview and receipt (1a, not
    passing Cargo config to Maturin separately); one named allocation check owns the
    `benchmark` feature for verifier and CI (2a, not a parity test); replay edits run
    the native and Python snapshot witnesses (3a, not the fallback); seeded/cold pairs
    use the state+TLA edit with the same directed test (4a, not full-verifier pairs).
    All Pass 23. LOO-1142 stays deferred.

45. **Pass 23 benchmark timing.** Wall time includes applying the identical
    state and TLA edits within each pair. The receipt reports CPU time and peak
    RSS for checkout and Cargo. The earlier unedited series stays linked at its
    original commit. The ordinary hook selected this checkout for the first
    seeded sample and MTG-589 for the next two.

46. **Pass 24 CI layout.** Give the allocation regression and footprint example
    their own steps in the Rust job so the full-suite and allocation timings
    can be read separately. The allocation step calls the verifier's named
    check and uses its temporary JUnit path.

## Review 21 (41b49baeb), headless answers taken
- Q1 allocation check for implementation-only clone edits → 1a: run locally for `flow/game.rs` and `state/src/game_object.rs` edits and at the gate. Alternative 1b (gate only) passed over: the local plan would accept a clone regression it could catch.
- Q2 manual Rust/extension rebuild instructions → 2a: workspace-local Rust checks, link to the shared extension rebuild. 2b passed over: two root examples drift and miss workspace rustflags.
- Q3 PR timing headline → 3a: paired state+card saving leads; unedited checkout stays labeled.

47. **Pass 25 card-batch commands.** Select `managym-engine` explicitly for the
    native `state_edit` filter. It covers `flow::state_edit::tests` and
    `agent::env::state_edit_tests`.

## Concept review 22 (2026-12-02, headless answers taken)
- Q1 allocation check after a feature-manifest edit: 1a, add the named check to the local plan and keep it in CI. Passed over 1b (CI only): manifest breaks then surface only after push.
- Q2 card guide entry point: 2a, workspace-local commands throughout (applied at realign). Passed over 2b: root commands miss workspace-local Cargo config.
- Q3 Rust budget evidence: 3a, a complete job at the reviewed head or the Pass 26 fix. Passed over 3b: 601 s predates the allocation step.

## Twenty-third concept review (d441a6382), taken headless
- Q1 verification profile → 1a: run `ci` directly, vary only the nextest store/JUnit path via `--tool-config-file`. Reversible.
- Q2 shared Rust test-config edit → 2a: add the named allocation check for nextest config and `Cargo.lock` diffs.
- Q3 Rust job budget → 3a: close with a complete job at the reviewed source or its Pass 27 fix.

## Twenty-fourth concept review (f87885ed5), taken headless
- Q1 full Rust gate selection → 1a: `--ignore-default-filter` on the CI full-suite run, profile kept for timeouts. Passed over 1b (compare profile selection against the unfiltered inventory): a second source to reconcile every run. Reversible.
- Q2 JUnit filename owner → 2a: the shared runner reads `[profile.ci.junit] path` from the workspace nextest config. Passed over 2b (define the name in the runner): duplicates what the profile declares.
- Finding 3 (complete Rust job timing) → Pass 28; finding 4 (released hook) stays with LOO-1142.
- Scratch-only pushes have canceled every Rust Tests run since `27f7d276c`; hold pushes until the timing run completes.

## Review 25 (cecbf1d78)
- Q1 allocation report location → 1a, separate `rust-allocation-junit` artifact. Passed over 1b (one artifact, distinct filenames): changes the suite artifact layout the card-ownership step reads.

## Review 26 (4cd7f0cec), taken headless
- Q1 benchmark-feature tests → 1a: one nextest invocation, both named passes required, one `rust-benchmark-junit` report. Passed over 1b (separate invocations/artifacts): two build configs and producers for one feature. Reversible. Pass 30.
- Finding 2 (630 s gate) → Pass 30: hosted default jobs in CI, sync main, compare at the same parent.
- Pass 30 reran only the main Rust Tests job at the synced parent. The original main and PR jobs restored older cache entries, and the new pair can use matching cache-hit conditions if both restore their own exact keys.

## Review 27 (c04e2cc9f), taken headless
- Q1 benchmark target coverage → 1a: whole selected targets in CI and locally, `required_tests` still proves the two named passes. Passed over 1b (exact-test selection locally): extra failing tests in a selected target surface only after push. Reversible. Pass 31.

## Review 28 (f9315f9ae), taken headless
- Q1 where benchmark target's required names live → 1a: one `BenchmarkTarget` per Cargo target holding selector, paths and required-name tuple. Passed over 1b (group per-test records at check time): each record repeats target and routing paths and needs a merge rule for differing paths. Reversible. Pass 32.
- Finding 2 (released hook) stays with LOO-1142.

## Review 29 (4e17c5c53), taken headless
- Q1 which verifier commands bypass the profile default filter → 1a: every planned Rust check, keeping explicit selection. Passed over 1b (benchmark targets only): a profile filter could hide a case in a diff-selected card module. Reversible. Pass 33.
- Q2 benchmark-only file routing → 2a: declared on its `BenchmarkTarget` beside shared inputs. Passed over 2b (separate planner exception): two classifications per new source. Reversible. Pass 33.
- Finding 3 (complete Rust job at code head) → Pass 33; finding 4 (released hook) stays with LOO-1142; finding 5 (Academy resume, fails on main too) → Deferred, File Task.

## Review 30 (47c3306d0), taken headless
- Q1 which benchmark examples run as tests → 1a: Cargo metadata's tested example targets, keeping exact allocation/footprint witnesses. Passed over 1b (fixed list plus states and layers): every future example needs three hand edits. Reversible. Pass 34.
- Pass 34 routes `managym/examples/bench_*.rs` to Rust Tests in the shell selector. This keeps Detect Changes independent of Cargo and routes an edit to a measurement-only benchmark to Rust Tests as well. Cargo controls which examples the two Rust suites run.
- Finding 2 (released hook) stays with LOO-1142; finding 3 (Academy resume, fails on main) stays Deferred, File Task.

## Review 31 (c4fae15fc), taken headless
- Q1 curated-only diff → 1a: curated inputs recorded on `bench_search` and `bench_layers` targets; CI routes the directory to Rust Tests and Engine Budget. Passed over 1b (all tested examples): unrelated local checks. Reversible. Pass 35.
- The verifier treats the curated directory as benchmark-only input on both targets. The allocation target's shared engine inputs still select rules and card checks alongside the allocation witness.
- Q2 ordinary example proof → 2a: per-binary passes in the existing ordinary JUnit. Passed over 2b (extra nextest run): duplicate builds. Reversible. Pass 35.
- Finding 3 (job timing) → Pass 35 measurement; finding 4 (released hook) stays with LOO-1142; finding 5 (Academy resume, fails on main) stays Deferred, File Task.

## Review 32 (0384094d3), taken headless
- Q1 feature-only helper edit → 1a: record `benchmark_payments.rs` on `bench_states` and `benchmark_layers.rs` on `bench_states` + `bench_layers` input records. Passed over 1b (whole benchmark-feature suite per helper edit): slows card edits. Reversible. Pass 36.
- Finding 2 (released hook) stays with LOO-1142; finding 3 (Academy resume, fails on main) stays Deferred, File Task.

## Review 33 (b73505f68), taken headless
- Q1 benchmark-only engine files → 1a: every `managym/src/benchmark_*.rs` is an input of each Cargo-tested target requiring `benchmark`; drop the per-file rows. Passed over 1b (row for `benchmark_search.rs`: arbitrary example) and 1c (table checked against `lib.rs`). Reversible. Pass 37.
- Q2 `python,benchmark` compile check → 2a: none; review compiled it once (14.48 s, passed). Passed over 2b/2c. Reversible.
- Finding 2 (doc sentence on gated blocks in ordinary files) → Pass 37. Finding 3 (released hook) stays with LOO-1142; finding 4 (Academy resume, fails on main) stays Deferred, File Task.

## Review 34 (f91fb5ce9), taken headless
- Q1 who decides local checks for unmapped paths → 1a: the CI selector; Rust/Python fallbacks follow the jobs it names. Passed over 1b (planner skip list for docs/notes/Markdown: second copy) and 1c (keep full fallback, document cost: receipt claims unchecked paths). Reversible. Pass 38.
- Q2 receipt when only other jobs are affected → 2a: no receipt; print paths and gate jobs. Passed over 2b (empty receipt reads as a pass). Reversible. Pass 38.
- Finding 3 (released hook) stays with LOO-1142; finding 4 (Academy resume, fails on main) stays Deferred, File Task.
- Pass 38 records every CI job selected per unmapped path. The fallbacks run representative checks, so the full Rust and Python jobs remain gate work too. The per-path report uses the selector's job IDs.

## Review 35 (ad0374026), taken headless
- Q1 what the Rust Tests budget bounds → 1a: the median of recent runs (main 444 s). Passed over 1b (every run): main misses it today, separate Task. Reversible.
- Q2 how to show no gate slowdown → 2a: tabulate existing main and branch runs once. Passed over 2b (three paired reruns, ~1 h runner time for a difference bounded at tens of seconds) and 2c (single-job rule, flipped seven times). Pass 39.
- Q3 receipt CI jobs → 3a: every changed path. Passed over 3b (drop field) and 3c (rename). Pass 39.
- Finding 3 (main over budget) and 4 (uncompiled bench examples) → Deferred, File Task. Hook → LOO-1142; Academy resume → Deferred.

## Ship-review decision pass 1

The recorded 1a–4a decisions stand. The page puts the remaining Rust job
budget choice with MTG-656. Treat comparable per-pass wait data as a later
measurement once Tasks have used the verifier. The seeded QA runs provide
single-run evidence and did not exercise simultaneous runs in one worktree.

## Compress pass after review 35

The ordinary Rust suite now checks card ownership against the JUnit results it
already read for examples. This moves a missing card witness ahead of the
feature-gated CI step. The standalone catalog command still accepts an existing
JUnit report or checks the runnable inventory.
