# Task 28153b: Full-catalog ability coverage sweep, Krenko timeout, and Standard triage

Follow-up to PR #779 (MTG-605, `6dacc9ef70`), which built `semantic_conformance coverage` but gated only `jou` in CI and left the Krenko CPU timeout (`MTG-765`) and full-catalog triage open.

## Outcome & demo

1. **Zero-failure full-catalog debug sweep** across all non-fixture catalog cards (1,843 front faces, 66 back faces, 2 meld results), with the Krenko, Mob Boss debug CPU timeout fixed (also resolving `MTG-765`).
2. **Per-set resolved-of-rated report** in `.lf/scratch/ability-sweep-report.md` (before and after harness improvements). `coverage --sets <set>` selects every catalog card printed in that set, reprints included (`ContentPack::cards_printed_in`), so each Standard set's rate (`vow`, `fra`, `hob`, `tla`, `fdn`) is the summary line of its own scoped run, and `--sets vow,fra,hob,tla,fdn` is the Standard sweep.
3. **Complete triage** of every `stacked_never_resolved` row in the catalog and every `never_reached` row across `vow`, `fra`, `hob`, `tla`, and `fdn`: harness gaps separated from real rules/card bugs using card tests and constructed `Scenario::new` positions; cheap localized bugs fixed here with directed tests, and non-trivial bugs filed as `coverage` Tasks with committed `#[ignore]` reproducing witnesses.
4. **Targeted `start_for` harness improvements** driven by the largest measured `never_reached` clusters, keeping starts strictly legal (`PlayerConfig::submit_to_world()` + `GameStateEdit`), deterministic, and fast.
5. **CI coverage gate decided and wired**: deterministic PR smoke + regression canary in `.github/workflows/ci.yml` plus a scheduled nightly full-catalog debug sweep in `.github/workflows/ability-coverage-nightly.yml`.

**Headless acceptance check (first end-to-end slice):**

```sh
CARGO_BUILD_JOBS=2 cargo build --locked --manifest-path managym/Cargo.toml --bin semantic_conformance
managym/target/debug/semantic_conformance coverage \
  --cards m13.krenko_mob_boss --seed 24301 --max-commands 128 --case-timeout-ms 30000 \
  --report target/semantic-conformance/krenko.json \
  --failure-dir target/semantic-conformance/krenko-failures
managym/target/debug/semantic_conformance coverage \
  --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000 \
  --report target/semantic-conformance/ability-coverage.json \
  --failure-dir target/semantic-conformance/coverage-failures
```

Both commands exit 0 with `0 failures`, `stopped_at` absent, and `not_run` empty.

## Source of truth & affected surfaces

- **Coverage runner & report**: `managym/src/conformance/coverage.rs` (`start_for`, `inventory`, schema-2 JSON report), `managym/src/conformance/bounded.rs` (CPU-time watchdog, receipts), `managym/src/bin/semantic_conformance.rs`.
- **Attribution sink**: `managym/src/flow/ability_coverage.rs` and `managym/src/flow/decision.rs` (`run_payment_frame` resolution completion on game-ending effects such as `Effect::WinGame` / `Effect::LoseGame`).
- **Krenko debug slowdown sites** (verified by probe on `6dacc9ef70`: step 120 timed out at 5 s CPU, Pass 6 timed out at step 125 token creation and replayed to timeout at step 123 attacker decline):
  - `managym/src/flow/game.rs` (`TrackedState`), `managym/src/flow/tick.rs` (`StepKind::DeclareAttackers` / `StepKind::DeclareBlockers` popping declaration queues), `managym/src/flow/combat_actions.rs` (`declare_attacker` / `declare_blocker` pushing declined lists): mutating declaration queues and declined lists currently goes through `DerefMut`, bumping `Revisions.characteristics` and `Revisions.triggers` on every auto-skipped Goblin decline.
  - `managym/src/flow/interchangeable.rs` (`ReferenceCensus::mark_object`, `interchangeable_with_any_permanent`, `declined_interchangeable_permanent`): `mark_object` linearly scans `watch` for every object in `walk_game`, and `declined_interchangeable_permanent` passes all N declined Goblins into `watch` on every auto-skipped decline (`O(N^3)`).
  - `managym/src/flow/triggers.rs` (`drain_pending_events`, `check_triggers_for_event`, `trigger_index`): a large `CreateTokens` batch calls `trigger_index()` (which debug-asserts `build_trigger_index()` + `layer_board()`) and `layer_board()` (which debug-asserts `compute_board(None)`) twice per entering token without caching across unchanged revisions (`O(N^2)` in debug).
- **Card & rules surfaces**: any defective definitions under `managym/cards/src/` or engine rules under `managym/src/flow/`, with directed tests in `managym/cards/tests/cards/<set>.rs` or `managym/tests/rules/`.
- **CI workflows**: `.github/workflows/ci.yml` (`semantic-conformance` job) and new `.github/workflows/ability-coverage-nightly.yml` (mirroring `macos-nightly.yml`).
- **Invariants & absent/error states**:
  - No change to `Game` inline size ceiling (`size_of::<Game>() <= 5248`), native action order, trivial-decision skipping, `MATCH_STATE_HASH`, frozen `conformance/semantic-kernel-w17-v6/` traces, or release `Engine Budget` (`bench_steps` / `bench_search`) digests.
  - `never_reached` means "not reached in this start state/seed," never proof of unreachability; every Standard `never_reached` disposition must cite either a passing behavior test or a constructed `Scenario::new` check.
  - `coverage` exits non-zero on any execution failure, phantom-row attribution error, or step timeout after persisting partial report and failure receipt.

## Boundaries & security

- **Local resource budget**:
  - Builds use `CARGO_BUILD_JOBS=2`; nextest uses `--test-threads 2`.
  - Serial debug `coverage --sets all` keeps one game live; prior sweeps peaked at **52–84 MiB RSS** (expected peak **<128 MiB** on the 128 GiB host, leaving >99% free). Check host free memory before starting the full sweep; run one sweep at a time, never in a retry loop, and never induce artificial load.
- **CI job budget**:
  - PR `semantic-conformance` coverage step stays **<15 s** on `ubuntu-latest` (`--sets jou` + pinned regression canary `--cards`).
  - Nightly full-catalog debug sweep runs in `.github/workflows/ability-coverage-nightly.yml` with `timeout-minutes: 60` and `concurrency: cancel-in-progress: false` (projected ~18–30 min serial on `ubuntu-latest`; add `--shard` only if Pass 3 local timing exceeds 18 min).
- **Security**: No auth, secrets, outbound network calls, or untrusted input paths change. `lf security-review` is not needed.

## What goes

- Replace `.lf/scratch/plan.md` and `.lf/scratch/questions.md` (previously MTG-605's landed notes from `6dacc9ef70`) with Task 28153b's plan and decisions.
- No production files or public APIs are deleted. Temporary reports remain under gitignored `target/semantic-conformance/`.
- **Exclusions**: Do not add a parallel runner or a second fuzzer; do not gate CI on a resolution-rate percentage threshold (gate on zero failures/timeouts); do not add card-specific cheats to `start_for`; do not touch `manabot/` or published Python APIs.

## Passes

### Pass 1: Fix Krenko debug CPU timeout and collect full-catalog baseline

**Pass 1a (`76651c73e6`, done):** revision-neutral declaration accessors, `BoardScan` across declaration/untap/trigger reads. Krenko 113 s → 51 s, still timing out (board reaches ≈6,000 objects; per-read validation was ≈20,000 full board walks in step 125).

**Pass 1b (`44124f1cda`, `61fdd49cad`, `c805f25dd7`, done):**
- Debug `TrackedState` counts every mutable access (`writes`, `NonZeroU32`, fits the `DerivedCache <= 112` padding); `validate_derived` checks the cached board and trigger index once per write. `BoardScan`, its call sites and tests are gone; `managym/AGENTS.md` updated. `next_declarer`/`decline_declarer` do not count (no derived reader touches the queues; chose exemption over moving the fields, questions.md #6).
- `ReferenceCensus` binary-searches a sorted `(object, slot)` index; `WatchList` replaces `push_unique`; anchor views cached by position.
- `--sets` selects `cards_printed_in` (reprints); `--sets jou` plays 5 cases; `--sets fdn` includes Krenko.
- Krenko seed 24301: 51 s timeout → 3.1 s → **1.9 s wall**, 0 failures, 97 MB RSS. Regression test `m13::krenko_doubles_a_wide_goblin_board_within_the_case_budget` (500 Goblins doubled + one decline, 0.3 s debug).
- Checks: engine lib 761/761; rules + interchangeable + match-state hash + frozen traces 410/410; card roots `tla`,`m` 657/657.

**Pass 1 complete.** Full-catalog debug sweep at `c805f25dd7`: 1,843 cases, 0 failures, 108 s wall (well under the 18 min shard threshold — no `--shard`), 94 MB RSS. Baseline in `.lf/scratch/ability-sweep-report.md`: all 1,422/2,330 (61.0%); Standard union 1,208/1,986 (60.8%), 776 `never_reached`; catalog `stacked_never_resolved` = Firebrand, Felidar Sovereign, Lantern of the Lost. Deferred: release `bench_steps`/`bench_search` digests (census index allocates per run in release; check in Pass 4), `bench_footprint`, `verify_plan.py`.

### Pass 2: Triage (done: `c4fd5e3182`, `5c5d90b9b4`)

Felidar Sovereign attribution fixed with a directed test. Firebrand and Lantern are legitimate fizzles. Standard `never_reached` clustered in `.lf/scratch/ability-sweep-report.md` (`.lf/scratch/sweep/prereq.py`): measured fixture clusters are a friendly creature (≤177 rows + 34 Equip + 9 raid), a second cheap spell in hand (78 cast-trigger rows), and an opponent artifact/enchantment (24). Four untested abilities got passing tests; no engine bug found, so no Task filed. Open: Weaver of Blossoms' nightbound face has no test. A per-row check of the abilities on test-named cards is still open; take it on only if Pass 3 still leaves suspicious rows.

### Pass 3: start_for fixtures (done; see commit "Give the coverage start a friendly creature and opponent artifact and enchantment")

Hill Giant for player 0 and Waterbending Scroll and Honor of the Pure for the opponent. The second-spell fixture was measured (cast triggers 1→5 of 78) and dropped. Full catalog: 0 failures, 88 s, 55 MB, 1,422 → 1,568/2,330; Standard 1,208 → 1,330/1,986. New fizzles Fling and Heartfire Immolator were traced and are legitimate. Report updated in `.lf/scratch/ability-sweep-report.md`, start list in `managym/README.md`. Finding for Pass 4: the canary list can add `sth.fling` (pins the target-then-sacrifice fizzle) only if wanted; Krenko stays 0.9 s.

### Pass 4: CI workflows and validation (done: `2b8de46ed3`, `789b53ff4e`)

PR canary step (Krenko, Felidar Sovereign, Firebrand, Lantern; 4 cases, ~0.5 s debug CPU, 38 MB) added to `semantic-conformance` in `ci.yml`, both reports uploaded as `semantic-conformance-ability-coverage`; `ability-coverage-nightly.yml` runs debug `coverage --sets all` (timeout 60 min, no cancel-in-progress) and uploads `ability-coverage-nightly`. Checks: actionlint OK; `cargo fmt --check` OK; `verify_plan.py run --base 9d088d6114` passed in 347 s; `verify_plan.py benchmark-check` (bench_footprint, bench_layers, bench_states, allocation test) 11/11; release `bench_steps` digest 3012881727928954212 and `bench_search` seed 1–3 digests match `managym/perf/baseline.json` (timings are compared on CI's paired runner only). Weaver of Blossoms' nightbound face now has `vow::weaver_of_blossoms_taps_for_two_mana_at_night`. All passes built; nothing remains for implement.

## Review targets

None open. Built review at `8c556a13ea` (`.lf/scratch/concept-review.page.html`) found all four plan-review targets met:

1. Met. Ran `--sets fdn` (517 cases, 371/551, 0 failures, Krenko present); `--sets zzz` exits 1 before any game; Krenko and all five `jou` rows are equal across `--sets fdn`, `--sets jou` and `--cards`.
2. Met. The trigger index is stored only in `DerivedCache`; board and index share `validate_derived` (one check per counted write). `BoardScan` is gone.
3. Met. `ReferenceCensus::mark_object` is the one lookup; `m13::krenko_doubles_a_wide_goblin_board_within_the_case_budget`; frozen traces and bench digests as recorded in Pass 4 (not rerun in review).
4. Met. Hill Giant, Waterbending Scroll and Honor of the Pure each cite a cluster in `.lf/scratch/ability-sweep-report.md`; the second-spell fixture was measured and dropped.

## Deferred findings

For `ship-review`. None blocks the outcome.

1. **Fix at ship-review (comment and one docs sentence).** The PR canary's comment in `.github/workflows/ci.yml` says all four cards had "timeouts or attribution errors". `coverage` fails only on execution failures and step timeouts, so the step can fail on Krenko alone: a Felidar attribution regression would pass it (the unit test `a_game_ending_instruction_counts_as_a_resolution` pins that), and Firebrand and Lantern were correct fizzles. Reword the comment and the "deterministic regression canary" sentence in `docs/development.md` to say what the gate catches. Do not add a row-status assertion to the CLI.
2. **Note.** `TrackedState::note_write()` is called by hand in 49 places. Checked: only `next_declarer`, `decline_declarer` and private `permanent_untracked` lack it. A missed call delays the stale-cache assertion to the next counted write; it does not hide it. A single private gate over `self.state` would be about 60 mechanical lines in a file other Tasks edit; take it only if a miss ever costs a debugging session.
3. **Separate outcome, small.** Nobody is named to read a failed `ability-coverage-nightly.yml` run, and it is the first run that plays most new cards. Same gap as `macos-nightly.yml` and `baseline.yml`; fix for all three.
4. **Note.** `run_payment_frame` tells the coverage sink a frame resolved whenever its loop exits on game over, including a frame entered after the game ended. No such caller was found (not proven absent); diagnostic counter only.
5. **Note.** Simultaneous untap exemptions (CR 502.3) have no directed test because no catalog card makes one permanent's exemption depend on another's tapped state. Add the test with the first such card.
6. **Separate outcome (coverage Wave, about an afternoon to measure).** 653 Standard `never_reached` rows rest on "a behavior test names the card". More seeds per card, or a policy that prefers the card under test, would turn rows into evidence without hand triage.

## Docs

Updated before implementation:

- `managym/README.md` (`### Ability coverage fuzzing`): added summary output shape, documented reprint-inclusive `--sets` selection (deduplicated per front-face card across comma-separated sets), and moved game-ending resolutions (`Effect::WinGame` / `Effect::LoseGame`, e.g. Felidar Sovereign) from `stacked_never_resolved` to `resolved`. Note: Pass 3 should update the start-state fixture list here if measured clusters add permanents to `start_for`.
- `docs/development.md` (`## CI`): documented the PR regression canary (`ability-coverage-canary.json`, `canary-failures/`) alongside `jou` in `Semantic Kernel Conformance`, and `ability-coverage-nightly.yml` (artifact `ability-coverage-nightly`) under **Other workflows**.
- `managym/AGENTS.md` (`## Objects, zones and layers`): updated the `BoardScan` invariant to cover both the raw layer board and trigger index (Pass 1 must validate any already-cached `trigger_index` when opening a `BoardScan` so stale pre-scan caches cannot bypass debug checks).
