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

**Pass 1a (`76651c73e6`, done):** `TrackedState::next_declarer` / `decline_declarer` keep revisions; `BoardScan` held across attacker/blocker offers, the decline path, untap exemptions (read before any untap, CR 502.3) and each event's trigger-source read; `trigger_index()` skips its debug rebuild inside a scan and `board_scan()` validates any trigger index cached at current revisions. Krenko seed 24301: 113 s → 51 s wall, still timing out at step 125. Targeted nextest (rules attack/block/untap/trigger/token, interchangeable, match-state hash, all 14 frozen traces) and tla untap/stun card tests pass.

**Finding — the per-decline budget is broken.** Replaying the receipt with a battlefield counter: player 0 has 790 permanents at step 112, 1,558 at 113, 3,096 at 121; step 125 resolves Krenko again (≈3,100 token members) and then declines ≈6,200 attackers. Every validated scan is one full `compute_board` (6,000 objects; creature-type `String` vectors in `build_seed`/`finish_object` dominate). Samples at step 125 split evenly between `member_question → board_scan` (one validation per token member, no state write between members) and the decline loop (`declare_attacker_action_space` scan + `declare_attacker` scan per creature). "One walk per decline" is therefore ≈20,000 walks of a 6,000-object board in one step: far over 30 s. The remaining fix must make debug validation O(1) per batch, not per member.

**Pass 1b (next):**
- Validate on write, not on read: a debug-only `validated: (Revisions, quiet_writes)` stamp in `DerivedCache`, where `TrackedState` counts every typed-accessor write that leaves some revision unchanged. A read revalidates only when the stamp differs; `BoardScan` then reduces to this stamp (delete it if nothing else needs it, and rewrite the `managym/AGENTS.md` sentence). Token-batch member questions then validate once.
- Declines still write between reads. Either (a) prove `compute_board`/`build_trigger_index` cannot read declaration bookkeeping by moving `attackers_to_declare` / `blockers_to_declare` / `declined_*` into a field those readers cannot reach, so `next_declarer`/`decline_declarer` do not count as quiet writes; or (b) decline the whole run of queued creatures interchangeable with a declined one in one action under `skip_trivial` (published decisions unchanged). Prefer (a): no behavior change, no skip-mode split.
- Then item 2 below (census `O(N^3)`), since ≈6,200 declines × one game walk is still ≈38 M object visits.
- Re-measure Krenko; only then items 4–5.


1. **Narrow `TrackedState` accessors for combat declaration queues/declined lists** (`managym/src/flow/game.rs`, `tick.rs`, `combat_actions.rs`):
   - Add zero-revision-bump accessors for popping `attackers_to_declare` / `blockers_to_declare` and pushing `declined_attackers` / `declined_blockers` (neither field feeds layers, statics, mana pools, or triggers; debug `assert_eq!(*board, self.compute_board(None))` immediately verifies soundness).
   - Hold `let _scan = self.board_scan()` across `declare_attacker_action_space` and `declare_blocker_action_space`.
2. **Eliminate `O(N^3)` declined-attacker interchangeability scan** (`managym/src/flow/interchangeable.rs`):
   - Start with a `sample` of the attacker-decline step (the MTG-605 baseline left it unprofiled) and fix the frames it shows.
   - Target: one forced decline costs one walk of the game plus `N log N` in declined creatures, never declined × board.
   - `ReferenceCensus` owns one sorted `(ObjectId, slot)` index built in `run`; `mark_object` binary-searches it at every watch size. No size threshold unless release `bench_steps` moves.
   - `push_unique` (line 2082) is a third quadratic site: it scans `watch` per pair. Deduplicate the watch list with the same sort.
   - Do not short-circuit on the first matching anchor: a named anchor is not interchangeable with its twin while a later unnamed one can be, and stopping early changes which offers fold.
3. **Eliminate `O(N^2)` debug validation during batch token entry** (`managym/src/flow/triggers.rs`):
   - Extend the existing scan rule instead of adding a cache: `trigger_index()` skips its debug rebuild-and-compare while a `BoardScan` is held (the same `derived.scans` count `layer_board()` reads), and `drain_pending_events` holds a `BoardScan` around the immutable read phase of each event. No hand-held `(revisions, index)` tuple. Update the `BoardScan` sentence in `managym/AGENTS.md` ("for the raw layer board only").
4. **Select a set by its printings** (`managym/src/conformance/coverage.rs::inventory`): `CoverageScope::Sets` selects the keys in `pack.cards_printed_in(set)` and rejects a code the index does not know; `all` is unchanged. Add a test that `--sets fdn` includes `m13.krenko_mob_boss`, and say "including reprints" in the scope paragraph of `managym/README.md`. The PR step `--sets jou` grows from 4 to 9 games.
5. **Verify Krenko and collect full-catalog baseline**:
   - Confirm `coverage --cards m13.krenko_mob_boss --seed 24301 --max-commands 128 --case-timeout-ms 30000` exits 0 well under 30 s CPU, and add directed debug regression tests for large Goblin-board token entry and attacker decline.
   - Verify `semantic_conformance_tests` (all 14 frozen traces) and `bench_footprint` (`size_of::<Game>() <= 5248`).
   - Run debug `coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`, confirm 0 failures across all 1,843 front faces, and write the baseline per-set resolved-of-rated report (one scoped run per Standard set, plus `--sets vow,fra,hob,tla,fdn`) to `.lf/scratch/ability-sweep-report.md`.

### Pass 2: Triage `stacked_never_resolved` (catalog) and `never_reached` (Standard) and fix/file bugs

1. **Triage every `stacked_never_resolved` row in the full catalog**:
   - Fix game-ending resolution attribution in `managym/src/flow/decision.rs` (`run_payment_frame`): when an instruction ends the game (`Effect::WinGame`, `Effect::LoseGame`) before `FrameCompletion` runs, record `ability_coverage.resolve(&frame)` (without disturbing `card_capture` or frozen replay digests) and add a directed test in `flow/ability_coverage.rs` (verifying `zen.felidar_sovereign`).
   - Inspect every remaining `stacked_never_resolved` row (probed: `rix.fanatical_firebrand`, `vow.lantern_of_the_lost`, plus any newly exposed rows) in a constructed `Scenario::new` position to confirm legitimate fizzle/counter/command-cap vs engine/card defect.
2. **Triage every `never_reached` (and `never_applied`) row in Standard sets (`vow`, `fra`, `hob`, `tla`, `fdn`)**:
   - Work from the `--sets vow,fra,hob,tla,fdn` report, which includes reprints.
   - Cluster rows by mechanical prerequisite so repeated start-state gaps are quantified for Pass 3.
   - Cross-check each ability against existing tests in `managym/cards/tests/cards/{vow,fra,hob,tla,fdn}.rs` (and original set test files for reprints). For every unreached ability not already exercised by a passing test — or whose prerequisites are already met in `start_for` — write and run a constructed `Scenario::new` probe.
   - **Real bugs**: fix localized card/rules bugs directly with directed tests in the owning test file; for non-trivial engine bugs needing new state variants or broader design work, commit an `#[ignore = "Task <ID>: ..."]` reproducing witness test and file a `coverage` Task via `lf task create`.
   - Record every disposition in `.lf/scratch/ability-sweep-report.md`.

### Pass 3: Improve `start_for` harness for top gaps and re-run full catalog

1. Using Pass 2's measured `never_reached` cluster counts, expand `start_for` in `managym/src/conformance/coverage.rs` with minimal, legal, low-overhead fixture permanents/spells (using `PlayerConfig::submit_to_world()` + `GameStateEdit`, no card-specific branches):
   - Each added fixture names the Pass 2 cluster it unlocks and that cluster's row count in the report; a fixture with no measured cluster is not added.
   - Today's start already gives the opponent a Forest, Gray Ogre, Wall of Stone and Giant Growth in hand, and each graveyard a creature, an instant and a sorcery. Likely additions: a ready friendly creature, a simple artifact and a simple enchantment on player 0's battlefield (friendly targets, Auras/Equipment, sacrifice fodder, crew), and an opponent artifact and enchantment for removal.
   - Keep fixture cards vanilla/near-vanilla so per-case runtime stays bounded and Krenko remains fast.
2. Re-run debug `coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`:
   - Confirm 0 failures across the entire catalog and verify no new `stacked_never_resolved` bugs surfaced.
   - Update `.lf/scratch/ability-sweep-report.md` with before/after resolved-of-rated rates (overall, per first-printing set, and per Standard set with reprints) and measured wall/CPU time.

### Pass 4: Wire CI workflows and run full validation

1. **PR gate (`.github/workflows/ci.yml`, `semantic-conformance` job)**:
   - Keep `coverage --sets jou --seed 24301 --max-commands 128` and add a fast deterministic regression canary step running `coverage --cards m13.krenko_mob_boss,zen.felidar_sovereign,rix.fanatical_firebrand,vow.lantern_of_the_lost` (plus any bugs fixed in Pass 2) with `--seed 24301 --max-commands 128`, writing `--report target/semantic-conformance/ability-coverage-canary.json` and `--failure-dir target/semantic-conformance/canary-failures` so the `semantic-conformance-ability-coverage` upload keeps both steps' files.
2. **Nightly full-catalog sweep (`.github/workflows/ability-coverage-nightly.yml`)**:
   - Add a scheduled nightly workflow (`cron` + `workflow_dispatch`, `concurrency: cancel-in-progress: false`, `timeout-minutes: 60`) on `ubuntu-latest` that builds and runs debug `coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`, prints the summary, and uploads the JSON report and any failure receipts as `ability-coverage-nightly` via `actions/upload-artifact@v4`.
3. **Final validation**:
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `actionlint .github/workflows/ci.yml .github/workflows/ability-coverage-nightly.yml`
   - `uv run --no-sync python scripts/verify_plan.py run` (all affected Rust rules/card/conformance tests and Python checks)
   - Release `bench_steps` and `bench_search` check confirming identical committed digests and no performance regression.

## Review targets

Plan review at `b55178c227` (`.lf/scratch/concept-review.page.html`). The first built review checks:

1. `coverage --sets fdn` plays `m13.krenko_mob_boss`; an unknown set code still fails before any game; a card's row is identical under `--sets all`, its set and `--cards`.
2. No cache of the trigger index exists outside `derived`; `trigger_index()` validation follows `BoardScan`.
3. `ReferenceCensus` has one lookup path; a directed debug test declines a board of several hundred identical tokens inside the CPU budget; frozen traces and `bench_steps` digests are unchanged.
4. Every fixture added to `start_for` cites a measured cluster.

## Docs

Updated before implementation:

- `managym/README.md` (`### Ability coverage fuzzing`): added summary output shape, documented reprint-inclusive `--sets` selection (deduplicated per front-face card across comma-separated sets), and moved game-ending resolutions (`Effect::WinGame` / `Effect::LoseGame`, e.g. Felidar Sovereign) from `stacked_never_resolved` to `resolved`. Note: Pass 3 should update the start-state fixture list here if measured clusters add permanents to `start_for`.
- `docs/development.md` (`## CI`): documented the PR regression canary (`ability-coverage-canary.json`, `canary-failures/`) alongside `jou` in `Semantic Kernel Conformance`, and `ability-coverage-nightly.yml` (artifact `ability-coverage-nightly`) under **Other workflows**.
- `managym/AGENTS.md` (`## Objects, zones and layers`): updated the `BoardScan` invariant to cover both the raw layer board and trigger index (Pass 1 must validate any already-cached `trigger_index` when opening a `BoardScan` so stale pre-scan caches cannot bypass debug checks).
