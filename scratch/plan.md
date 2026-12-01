# MTG-586: Split the cards crate and card tests by set, and narrow the authoring loop

Second of three serial build-speed Tasks, building on MTG-585 (`639441834`, engine/cards inversion).

## User-visible outcome

Card authors and rules engineers stop paying for the 43k-line `managym-cards` monolith and the 68k-line `tests/cards.rs` monolith on every edit:

- **Authoring inner loop (`cargo check`):** editing a card in any `managym/cards/src/<set>.rs` and running the one command `cargo check --manifest-path managym/Cargo.toml -p managym-cards` re-checks only the edited set crate (~2–3.5k lines) and the ~250-line aggregator, without linking or touching `managym-engine`. No document names a set crate; set crates are a build partition, not author vocabulary.
- **Directed test loop (`cargo test`):** running the test root that mounts the edited set test file (`cargo test --manifest-path managym/Cargo.toml -p managym-cards --test <target> [<filter>]`) compiles and links only the edited set crate, the ~250-line `managym-cards` aggregator, the 4-line `managym` link crate, and that set's test binary. `managym-engine`, `managym-test-support`, `managym-cards-tokens`, and all untouched set crates stay `Fresh` in the same worktree and hit shared `sccache` in a fresh worktree.
- **Zero set-file moves:** every `managym/cards/src/<set>.rs` and `managym/cards/tests/cards/<set>.rs` stays at its existing path, so open card Tasks (VOW, FRA, token/meld fixes) rebase without rename conflicts, and path-bound tooling (`tle-allocation.jsonl`, `observability.rs`, `coverage.py`, `refresh_printings.py`) keeps working unchanged.
- **Byte-identical game behavior:** name-ordered `CardDefId`s, `ContentPack` content digest, `catalog_tokens()`, `token_catalog()`, `emblem_catalog()`, and printing/booster indexes match base `639441834` byte for byte.
- **Narrowed guidance:** `AGENTS.md` (`CLAUDE.md`), `docs/development.md`, `managym/README.md`, `managym/cards/tests/cards/README.md`, `.lf/skills/`, and `.lf/qa/engine.md` teach `cargo check -p managym-cards` while authoring, the test roots mounting the set test files you changed (in one `cargo test --test a --test b …` build; directed filters only when the edit reached `managym/state/` or `managym/src/`), one Cargo build at a time (`CARGO_BUILD_JOBS=2`), and the full debug workspace suite in CI.

## Demo

After editing a card's text box in `managym/cards/src/lea.rs` (part of the 2,495-line `h_l` bucket) or `managym/cards/src/vow.rs` (standalone `vow` crate) following an unedited build:

```sh
# 1. Fast type check while authoring (same command for every set; rechecks the edited set crate and the aggregator only):
cargo check --manifest-path managym/Cargo.toml -p managym-cards

# 2. Directed card test (only h-l, aggregator, 4-line top crate, and tests/h_l.rs rebuild):
cargo test --manifest-path managym/Cargo.toml -v -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

The test root is the one name left: a set with its own root uses its own name, otherwise its first letter's bucket (`managym/cards/tests/cards/README.md` states this; the roots are the table). Expected output shows `Fresh managym-state`, `Fresh managym-engine`, `Fresh managym-test-support`, `Fresh managym-cards-tokens`, `Fresh managym-cards-tla`, `Fresh managym-cards-fdn`, `Fresh managym-cards-fra`, and all other untouched set crates, compiling only `managym-cards-h-l`, `managym-cards`, `managym`, and `tests/h_l.rs`, with `test lea::ancestral_recall_draws_three ... ok`.

## Acceptance check

Every check below must pass headlessly on the final commit:

1. **Byte-identical catalog & learning identity vs base `639441834`:** build both `639441834` (detached worktree) and HEAD debug/release extensions, then compare serialized `managym.content_pool("world")`, `managym.catalog_tokens()`, `managym.token_definitions()`, and `cards_printed_in` / `cards_in_booster` for `tla`, `fdn`, `vow`, `bro`, `fin` -> zero byte diff.
2. **Registration & mount completeness + card invariants:**
   `CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-cards --test catalog` passes, including the new guard asserting every `managym/cards/src/<set>.rs` is registered in `catalog()` and every existing `managym/cards/tests/cards/<set>.rs` is mounted by a test root (never that every set crate has a test root).
3. **Full debug Rust workspace suite + benchmark examples:**
   `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2` passes; `cargo check --locked --manifest-path managym/Cargo.toml --example bench_search --example bench_steps` and `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` and `cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings` pass.
4. **Release sdist & wheel contract:**
   Stage with `uv run --no-project python scripts/release/prepare.py`, assemble `managym` sdist with `maturin sdist`, unpack into a fresh directory and run `cargo test --locked --manifest-path managym/Cargo.toml -p managym-cards --test catalog`, and run `uv run --extra dev pytest tests/infra/test_release.py tests/infra/test_ci_selection.py tests/infra/test_bench_card_rebuild.py tests/infra/test_tle_allocation.py -q`.
5. **Coverage script parity & Loopflow skill validation:**
   `uv run python managym/cards/tests/cards/coverage.py` output matches base `639441834`; `uv run python scripts/check_loopflow_workflows.py` exits 0.
6. **Paired rebuild benchmark receipt vs MTG-585 (`639441834`):**
   `uv run --no-project python scripts/bench_card_rebuild.py --base 639441834 --candidate HEAD --output docs/benchmarks/card-rebuild-per-set.json` (plus non-incremental comparison and multi-set single-run table) completes with verified sccache hits on `managym-engine`, `managym-test-support`, and untouched set crates, and `docs/benchmarks/card-rebuild.md` reports before/after medians and ranges against MTG-585's baseline for three edit shapes: (a) one card in one set file; (b) a Task-shaped edit across several set files in several buckets, then every affected root in one `cargo test -p managym-cards --test a --test b …`; (c) a rules-type edit in `managym-state`, where the expected gain is zero (also MTG-587's starting point). It also times `cargo check -p managym-cards` beside `cargo check -p managym-cards-<crate>`.

## Source of truth & architecture

### 1. Card crates (`managym/cards/`)

- **Single registration point:** `managym-cards` (`managym/cards/Cargo.toml`, `managym/cards/src/lib.rs` + `printings.rs`, ~250 lines). Exports `catalog()`, `token_catalog()`, `emblem_catalog()`, `cards_printed_in()`, `cards_in_booster()`, and `#[no_mangle] pub fn managym_card_sets() -> CardSets`. Depends on `managym-state`, `managym-cards-tokens`, and the 15 set crates.
- **Shared printed objects:** `managym-cards-shared` (`managym/cards/shared/`, ~100 lines; renamed from the planned `common`, which invites anything). Depends only on `managym-state`. Its opening comment says it holds printed objects and printed shapes that more than one set file uses, and nothing else: `guildgate` (from `rtr.rs`; `rtr`, `gtc`), `temple` (from `ths.rs`; `ths`, `bng`, `jou`), `lightning_bolt_printed()` (Lightning Bolt's `PrintedCharacteristics`, read by both `lea::lightning_bolt` and `sos.rs:870` `emeritus_of_conflict`'s inset, so the fact keeps one owner and no set crate depends on another), and `enters_prepared` (from `lib.rs`; 15 uses in `fra.rs`, 20 in `sos.rs`). **Choice for review:** `enters_prepared` stays a free function here rather than becoming `PrintedCharacteristics::prepared` in `managym-state` (the concept review's recommendation). Passed over for this Task because it would rewrite 35 call sites in `fra.rs`/`sos.rs` while FRA PRs #670/#673 are open on `fra.rs`, and touch the state crate in a move-only Task; see Deferred findings.
- **Tokens & emblems crate:** `managym-cards-tokens` (`managym/cards/tokens/`, 1,093 lines). Depends only on `managym-state`. Mounts `../../src/tokens.rs` and `../../src/emblems.rs` via `#[path]`, exporting `pub fn tokens() -> Vec<TokenDefinition>` and `pub use emblems::emblem_catalog;`. Card edits never recompile `tokens.rs`, and token edits never recompile any set crate.
- **15 set crates (`managym/cards/sets/<name>/`):** Each depends only on `managym-state` (and `managym-cards-shared` only where needed), mounts its set file(s) in place via `#[path = "../../../src/<set>.rs"] mod <set>;`, and exports `pub fn cards() -> Vec<CardDefinition>` (with `managym-cards-fin` also re-exporting `pub use fin::ragnarok;`). Existing `pub(super) fn cards()` in every set file works unchanged.
  - **9 standalone sets** (all large sets > 400 lines or actively closing on the Stage-1 roadmap):
    - `managym-cards-tla` (`tla.rs`: 11,585 lines)
    - `managym-cards-fdn` (`fdn.rs`: 5,088 lines)
    - `managym-cards-fra` (`fra.rs`: 3,317 lines; active MTG-542/543)
    - `managym-cards-sos` (`sos.rs`: 1,235 lines)
    - `managym-cards-tle` (`tle.rs`: 941 lines)
    - `managym-cards-hob` (`hob.rs`: 826 lines)
    - `managym-cards-tdm` (`tdm.rs`: 721 lines)
    - `managym-cards-fin` (`fin.rs`: 434 lines; also exports `ragnarok()`)
    - `managym-cards-vow` (`vow.rs`: 85 lines; active MTG-577/578 + VOW closure waves)
  - **6 alphabetical buckets for the remaining 127 small sets** (each 1,944–3,690 lines):
    - `managym-cards-a-c` (23 sets: `aer`..`csp`, 1,944 lines)
    - `managym-cards-d-g` (21 sets: `dft`, `dgm`..`gtc`, 3,170 lines)
    - `managym-cards-h-l` (15 sets: `hou`..`lrw` including `lea`, 2,495 lines)
    - `managym-cards-m` (20 sets: `m10`..`mrd`, `msh`, 3,382 lines)
    - `managym-cards-n-r` (22 sets: `ncc`..`rtr`, 2,543 lines)
    - `managym-cards-s-z` (26 sets: `s99`..`znr`, 3,690 lines)
  - `#[path]` mounting is the steady state, not a stopgap: an author's address for a card is `managym/cards/src/<set>.rs`, and which partition compiles it can change without moving it. `managym/cards/src/lib.rs`'s opening comment says where each sibling file is compiled and why.
  - Graduating a future Stage-1 set (`msh`, `spm`, `tmt`, `ecl`, `eoe`, `dft`, `trk`) into its own crate later is a manifest/registration edit with zero file moves.

### 2. Shared test support crate (`managym/tests/support/`)

- **`managym-test-support`** (`managym/tests/support/Cargo.toml`, `[lib] path = "mod.rs"`).
- **Critical dependency-graph invariant:** `managym-test-support` depends on **`managym-engine`** (`path = "../../src", default-features = false`), **NEVER on `managym` or `managym-cards`**. Because `managym` (`extension.rs`) is `pub use managym_engine::*;` plus link-time `managym_cards`, all scenario primitives compile against `managym-engine` alone (`use managym_engine as managym;` internally). Editing any card leaves `managym-test-support` (3,100 lines) **100% fresh** locally and an **sccache hit** in fresh worktrees.
- Feature `fixtures = ["managym-engine/fixtures"]` gates `Scenario::snapshot` / `Scenario::restore` and `pub mod cards` (the 24 shared card-test helpers currently in `managym/cards/tests/cards.rs:305–1206`, plus `cast_prepared_insets` from `tests/cards/sos.rs` and `assert_raid` from `tests/cards/fdn.rs`).
- `managym/tests/rules_tests.rs` replaces `mod support;` with `use managym_test_support as support;`.
- Each split card test target in `managym/cards/tests/<target>.rs` does `use managym_test_support as support; #[allow(unused_imports)] use managym_test_support::cards::*;`, keeping every `crate::support::...` and `crate::<helper>(...)` call in `managym/cards/tests/cards/*.rs` unchanged (only `fra.rs` and `gtc.rs` update their 1-line cross-set imports `cast_prepared_insets` / `assert_raid`).

### 3. Split card test targets (`managym/cards/tests/`)

Replace monolithic `managym/cards/tests/cards.rs` (67,657 lines compiled as one binary) with **16 integration test targets** in `managym-cards`, mirroring the crate split plus two cross-catalog suites:

- 8 standalone set targets: `tla`, `fdn`, `fra`, `sos`, `tle`, `hob`, `tdm`, `fin` (`managym/cards/tests/<set>.rs` mounting `#[path = "cards/<set>.rs"] mod <set>;`). No `vow` root yet: `tests/cards/vow.rs` does not exist on main, and the first VOW test file (MTG-577/578) adds the three-line root; the guard names it if forgotten.
- 6 bucket targets: `a_c`, `d_g`, `h_l`, `m`, `n_r`, `s_z` (each mounting its bucket's `cards/<set>.rs` modules, 2,419–5,336 lines per target).
- `catalog` (`managym/cards/tests/catalog.rs`): mounts `cards/definitions.rs` and `cards/scryfall.rs` (549 lines) plus the new registration/mount completeness guard.
- `observability` (`managym/cards/tests/observability.rs`): mounts `cards/observability.rs` (6,963 lines), so running the exhaustive effect witness compiles only `observability.rs`, not 60k lines of set tests.

### 4. Profile & sccache configuration

- Keep `[profile.dev] incremental = false` and `[profile.test] incremental = false` so **every untouched set crate (`tla`, `fdn`, `fra`, buckets), `managym-cards-tokens`, `managym-cards-shared`, `managym-test-support`, `managym-state`, `managym-engine`, and `managym` (4 lines, 0.11s) stay 100% sccache-cacheable across fresh worktrees**.
- Keep `[profile.test.package.managym-cards] incremental = true` (which covers only the 250-line aggregator lib and its split `tests/*.rs` binaries, giving fast repeat test edits in large test files like `tla.rs`/`fdn.rs` while leaving all 15 set crates sccache-cacheable). Drop `[profile.test.package.managym] incremental = true` (4 lines, 0.11s non-incremental vs 0.12s incremental in MTG-585). Verify both `managym-cards` incremental on vs off in Pass 3's benchmark.
- **Worktree sccache registration verified:** `/Users/jack/src/manabot/.git/hooks/post-checkout` invokes `loopflow-build-cache.py register` on checkout, and this worktree (`/Users/jack/src/manabot.mtg-586-split-the-cards`) is already listed in `/Users/jack/.cache/loopflow/sccache.json` alongside 89 other manabot worktrees.

### 5. Workspace version inheritance

Add `[workspace.package]` (`version = "0.3.1"`, `edition = "2021"`, `license = "MIT"`) to `managym/Cargo.toml` and inherit `version.workspace = true` in the new internal card and test-support crates. Update `scripts/release/check.py` to walk `[workspace].members` from `managym/Cargo.toml` and verify every member's effective version equals `pyproject.toml`'s version.

## De-risking findings

Every structural risk was probed before committing to this design:

1. **`maturin sdist` + unpacked locked build with `#[path = "../../../src/<set>.rs"]` and `tests/support` workspace member:** probed in `/tmp` matching `scripts/release/prepare.py`'s staged layout (`pyproject.toml` one level above `managym/Cargo.toml`, `python-source = "."`). `maturin==1.11.5 sdist` exited 0, archived `managym/cards/sets/*/Cargo.toml`, `managym/cards/sets/*/src/lib.rs`, `managym/cards/src/lea.rs`, `managym/tests/support/Cargo.toml`, and `managym/tests/support/mod.rs`, and `cargo test --locked` succeeded from the unpacked tarball.
2. **Cross-worktree `sccache` hits with `#[path]`:** probed with the pinned `sccache` (`/Users/jack/.local/share/loopflow/sccache/ca81ec2a.../bin/sccache`) across two separate temp directories in `basedirs` with `incremental = false`. All 3 crates (`cards_a` via `#[path = "../../../src/lea.rs"]`, `cards`, `demo`) recorded `compile result: cache hit` in the second root (`hits: {'Rust': 3}`). `cargo fmt --all -- --check` exited 0.
3. **Cross-module coupling in `managym/cards/src/` (42,942 lines):** only 6 call sites cross files (`gtc -> rtr::guildgate`, `bng/jou -> ths::temple`, `fra/sos -> enters_prepared`, `sos -> lea::lightning_bolt`, `lib -> fin::ragnarok`, `printings -> catalog`). Moving 3 helpers and Lightning Bolt's printed characteristics into `managym-cards-shared` decouples every set crate completely.
4. **Cross-file coupling in `managym/cards/tests/cards/` (66,451 lines):** only 2 set-to-set imports (`fra -> sos::cast_prepared_insets`, `gtc -> fdn::assert_raid`) plus 24 top-level helpers and `Scenario::snapshot/restore` in `cards.rs`. All move cleanly into `managym-test-support::cards`.
5. **`managym/tests/support/` engine dependency:** uses only `managym_engine` APIs, never `managym-cards`, and `fixture_game_mut` is used only by `Scenario::snapshot/restore` (gated behind `fixtures`).
6. **Ordinary worktree sccache registration:** verified `.git/hooks/post-checkout` registers ordinary worktrees into `/Users/jack/.cache/loopflow/sccache.json` (`manabot.mtg-586-split-the-cards` is present).

## Design choices made for review

- **In-place set files via `#[path]` (chosen) vs moving 270 files into sub-crate directories (passed over):** keeping `managym/cards/src/<set>.rs` and `managym/cards/tests/cards/<set>.rs` in place avoids rename conflicts with 7 active card Tasks, keeps `tle-allocation.jsonl`, `observability.rs:3143`, `coverage.py`, `refresh_printings.py`, and `bench_card_rebuild.py` working without rewrites, and lets sets graduate between buckets and standalone crates with zero file moves. Reversible if pure per-crate directory trees are preferred later.
- **15 set crates (9 standalone + 6 alphabetical buckets) + `tokens` + `shared` (chosen) vs 136 per-set crates or 21 set crates (passed over):** 136 crates would link 136 test binaries in CI Rust Tests and inflate Cargo/sccache overhead; 21 crates would spin out 6 tiny sets (38–221 lines) before their closure Tasks begin. With 15 set crates and 16 test roots (14 set roots now, `vow` added with its first test file, plus catalog/observability), every active/large set is isolated, every bucket is 1.9–3.7k lines, and `lea.rs` stays in `h_l` (2.5k lines) so the benchmark against MTG-585 reflects a real bucket rather than an artificially isolated 577-line crate.
- **One check command, no set crate names in docs (chosen, concept review Q1) vs teaching `cargo check -p managym-cards-<crate>` (passed over):** bucket boundaries are alphabetical because reprints scatter across first-printing files; that is fine for a partition, wrong as vocabulary, and the per-crate name would change when a set graduates. Pass 3 times both forms so the choice is shown.
- **Lightning Bolt's printed characteristics owned by `managym-cards-shared` (chosen, Q2) vs inlining a second copy in `sos.rs` (passed over):** a copy drifts the first time either is corrected.
- **`managym-test-support` depending on `managym-engine` (chosen) vs `#[path]` per test binary or depending on `managym` (passed over):** avoids compiling 3,100 lines of test helpers 16 times or recompiling them on every card edit.
- **`incremental = false` on all set/token/shared/support/top crates, `incremental = true` only on `managym-cards` (chosen) vs `incremental = true` on set crates (passed over):** preserves fresh-worktree sccache hits on untouched sets (`tla` 11.6k lines, `fdn` 5.1k lines, etc.) while keeping repeat edits inside split test binaries fast.

## Affected surfaces and consumers

- **Cargo workspace & crates:** `managym/Cargo.toml`, `managym/Cargo.lock`, `managym/cards/Cargo.toml`, `managym/cards/src/lib.rs`, `managym/cards/shared/`, `managym/cards/tokens/`, `managym/cards/sets/*`, `managym/tests/support/Cargo.toml`, `managym/tests/support/{mod.rs,cards.rs}`, `managym/tests/rules_tests.rs`, `managym/cards/tests/*.rs`, and set/test source files (`rtr.rs`, `gtc.rs`, `ths.rs`, `bng.rs`, `jou.rs`, `sos.rs`, `lea.rs`, plus `tests/cards/{fra,gtc,sos,fdn}.rs`).
- **Packaging & release:** `managym/pyproject.toml` (wheel exclusions for `**/cards/sets/**`, `**/cards/shared/**`, `**/cards/tokens/**`), `scripts/release/check.py` (workspace member version check), `tests/infra/test_release.py`.
- **CI selection & parity:** `.github/ci/select-tests.sh`, `tests/infra/test_ci_selection.py`, `conformance/authored_match_parity.py` (include new card crate manifests and `lib.rs` files in `relevant_source` fingerprint).
- **Benchmarks:** `scripts/bench_card_rebuild.py` (auto-detect old `--test cards` vs split `--test <target>` per revision; dynamic workspace crate set; multi-set helper), `tests/infra/test_bench_card_rebuild.py`, `docs/benchmarks/card-rebuild.md`, `docs/benchmarks/card-rebuild-per-set.json`.
- **Guidance & Loopflow skills:** `AGENTS.md` (`CLAUDE.md` symlink), `docs/development.md`, `managym/README.md`, `managym/cards/tests/cards/README.md`, `.lf/skills/{card-implement,card-batch,card-review,implement,compress}.md`, `.lf/qa/engine.md`.
- **Unchanged consumers (verified):** `managym-engine`, `managym-state`, `managym/extension.rs`, `scripts/check_tle_coverage.py`, `managym/cards/tests/fixtures/tle-allocation.jsonl`, `managym/cards/tests/cards/coverage.py`, `managym/cards/tests/cards/check_scryfall.py`, `scripts/cards/refresh_printings.py`, `conformance/public_commitment_parity.py`, `docs/benchmarks/card-rebuild.json` (frozen MTG-585 receipt).

## Absent and error states

- **Unregistered set file or unmounted test file:** fails the new `catalog` guard test (`every_set_file_is_registered_and_every_card_test_file_is_mounted`) naming the missing file, preventing silently dropped cards or tests.
- **Workspace member version drift:** fails `scripts/release/check.py` naming the mismatched `Cargo.toml`.
- **Wheel leakage / missing sdist files:** `scripts/release/validate.py` and the unpacked-sdist `cargo test --locked` check reject missing workspace members or stray card `.rs` files in wheels.

## Operational boundary

- **CI Rust Tests budget:** must stay well under the 8-minute ordinary Ubuntu PR budget (`docs/development.md`). Measure full workspace `cargo nextest run` build+link time and `target/debug` disk size before and after to verify 16 split test binaries compile faster in parallel without excessive link/disk overhead.
- **Local concurrency:** one Cargo build/test command at a time per worktree (`CARGO_BUILD_JOBS=2`), never inducing artificial load for benchmarks.

## Security and privacy

No auth, credentials, secrets, telemetry, outbound network calls, or untrusted input handling are touched. `lf security-review` is not needed.

## Exclusions

- Target-directory seeding from built sibling worktrees, splitting `managym-engine` around co-change, and fixed build-machine evaluation (owned by MTG-587).
- Reducing definition ID shifts, Academy fixture churn, or shared-rules conflicts across parallel card PRs (owned by MTG-598).
- Splitting `tla.rs` or `fdn.rs` internally into sub-files (TLA and FDN are complete, and `tle-allocation.jsonl` binds `managym/cards/src/tla.rs`).
- Any card rules, printing, digest, or learning-token behavior changes.

## What goes

- `managym/cards/tests/cards.rs` (monolithic 1,206-line test root + 900 lines of inline helpers -> replaced by 16 split test roots + `managym-test-support::cards`).
- `#[path = "../../tests/support/mod.rs"] mod support;` in card tests and `mod support;` path inclusion in `managym/tests/rules_tests.rs`.
- `enters_prepared` in `managym/cards/src/lib.rs`, `guildgate` in `rtr.rs`, `temple` in `ths.rs`, and the inline Lightning Bolt printed body in `lea.rs` (both `lea.rs` and `sos.rs` read `lightning_bolt_printed()`).
- Cross-set test imports `super::sos::cast_prepared_insets` (`fra.rs`) and `crate::fdn::assert_raid` (`gtc.rs`).
- `[profile.test.package.managym] incremental = true` in `managym/Cargo.toml`.
- Hardcoded 4-crate lists in `scripts/release/check.py` and `scripts/bench_card_rebuild.py`.
- **Survives untouched:** `docs/benchmarks/card-rebuild.json` (MTG-585 baseline receipt), all card definitions and test assertions, all fixtures and printing TSVs.

## Open-Task coordination & rebase notes

Active card Tasks observed at kickoff (`2026-12-01`):

- **MTG-577** (`VOW 1`, `card-implement` running) & **MTG-578** (`VOW 2`, `card-implement` running): edit `managym/cards/src/vow.rs`, `tokens.rs`, several `src/*.rs`, `tests/cards/vow.rs`, `tests/cards/observability.rs`, and `tests/cards.rs` (`mod vow;`). Because `vow.rs`, `tokens.rs`, and `tests/cards/vow.rs` stay in place, their rebase drops the `mod vow;` hunk in deleted `tests/cards.rs` and adds the three-line `managym/cards/tests/vow.rs` root; their local test command becomes `cargo test -p managym-cards --test vow`.
- **MTG-542** (PR #673) & **MTG-543** (PR #670) (`FRA Part 1 & 2`, syncing): edit `src/fra.rs`, `emblems.rs`, ~25 `src/*.rs`, and `tests/cards/*.rs`. `src/fra.rs` keeps `use super::enters_prepared;` working unchanged via `sets/fra/src/lib.rs`. Rebase impact is minimal: if either adds a new set file not on main, register it in its bucket crate's `src/lib.rs` and `tests/<bucket>.rs` instead of `cards/src/lib.rs` and `tests/cards.rs` (the new `catalog` guard test flags any omission); `tests/cards/fra.rs` line 1 updates `super::sos::cast_prepared_insets` -> `crate::cast_prepared_insets`.
- **MTG-612** (unnamed token names, `card-implement` running) & **MTG-614** (TriggerModes panic, `qa` running): edit `src/tokens.rs` and `tests/cards/*.rs` — zero path conflicts.
- **MTG-616** (meld results as definition kinds, `sync` running): edits `src/fin.rs` and `src/lib.rs` (`meld_results`). If MTG-616 lands first, our `sync` picks up the removed `meld_results` field; if MTG-586 lands first, MTG-616 removes `managym_cards_fin::ragnarok` from `cards/src/lib.rs` and `sets/fin/src/lib.rs`.
- **Landing window:** land MTG-586 between VOW closure waves (after PR #670/#673 or right before VOW 1/2 open PRs) and post the exact one-line rebase note (`tests/cards.rs` -> `--test vow` / `--test fra`) on the affected open Tasks.

## Passes

Pass 1 done in `2a2665a37`: split 136 in-place set files across 15 crates, separated shared printed objects and tokens, and wired release metadata and source provenance.

### Pass 2: Extract `managym-test-support`, split `tests/cards.rs` into 16 targets, and add completeness guards

- Create `managym/tests/support/Cargo.toml` (`managym-test-support`, depending only on `managym-engine` with `fixtures` feature), move `Scenario::snapshot`/`restore` and the 24 `cards.rs` helpers + `cast_prepared_insets` + `assert_raid` into `managym/tests/support/cards.rs`.
- Switch `managym/tests/rules_tests.rs` to `use managym_test_support as support;`.
- Delete `managym/cards/tests/cards.rs` and add the 16 split test binaries (`tla`, `fdn`, `fra`, `sos`, `tle`, `hob`, `tdm`, `fin`, `a_c`, `d_g`, `h_l`, `m`, `n_r`, `s_z`, `catalog`, `observability`).
- Add `every_set_file_is_registered_and_every_card_test_file_is_mounted` in `managym/cards/tests/cards/definitions.rs` (checks existing test files are mounted; never requires a root per set crate).
- Verify: `cargo check -p managym-cards` (only the edited set crate and aggregator recheck), directed `cargo test -v -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact` showing `Fresh managym-engine`, `Fresh managym-test-support`, and fresh untouched set crates; `cargo nextest run --profile ci --test-threads 2`; `cargo fmt --all -- --check`; `cargo clippy --all-targets --all-features -- -D warnings`; `coverage.py` parity vs `639441834`.

### Pass 3: Paired benchmarks vs MTG-585 and narrowed authoring/gate guidance

- Update `scripts/bench_card_rebuild.py` and `tests/infra/test_bench_card_rebuild.py` to support both `--test cards` (for base `639441834`) and split `--test <target>` (for candidate), dynamically track all workspace crates, verify sccache hits on `managym-engine`, `managym-test-support`, and untouched set crates, and measure both default and non-incremental profiles for the three edit shapes (one card; several set files across buckets then one multi-`--test` run; a `managym-state` rules-type edit), the single-file table (`lea`, `vow`, `sos`, `fra`, `fdn`, `tla`), and `cargo check -p managym-cards` beside `cargo check -p managym-cards-<crate>`.
- Run paired cohorts comparing `639441834` and HEAD, commit `docs/benchmarks/card-rebuild-per-set.json`, and update `docs/benchmarks/card-rebuild.md` with before/after tables and full-suite disk/time impact.
- Re-verify the authoring and gate guidance written in `write-docs` (`AGENTS.md`, `docs/development.md`, `managym/README.md`, `managym/cards/tests/cards/README.md`, `.lf/skills/{card-implement,card-batch,card-review,implement,compress}.md`, `.lf/qa/engine.md`) against the built workspace and measured profile choice (e.g., if `managym-cards` incremental setting changes in the Pass 3 benchmark).
- Verify: `uv run python scripts/check_loopflow_workflows.py`, `uv run --extra dev pytest tests/infra/test_bench_card_rebuild.py tests/infra/test_ci_selection.py tests/infra/test_release.py tests/infra/test_tle_allocation.py -q`, and full acceptance checklist.

## Done when

- Editing a card in `managym/cards/src/<set>.rs` lets an author run `cargo check -p managym-cards` (rechecking only that set crate and the aggregator) without linking, and `cargo test -p managym-cards --test <target> <filter>` without recompiling `managym-engine`, `managym-test-support`, `managym-cards-tokens`, or any untouched set crate (and hitting shared `sccache` for all of them in fresh worktrees).
- All 136 set files, `tokens.rs`, `emblems.rs`, and all 134 card test files compile and pass under the split workspace with byte-identical definition IDs, content digests, learning tokens, and printing/booster indexes vs `639441834`.
- Staged release sdist builds cleanly in a fresh unpacked tree, release/CI/parity tests pass, and `docs/benchmarks/card-rebuild.md` plus its committed JSON receipt quantify the speedup against MTG-585's baseline.
- `AGENTS.md` (`CLAUDE.md`), `docs/development.md`, `managym/README.md`, `managym/cards/tests/cards/README.md`, `.lf/skills/`, and `.lf/qa/engine.md` consistently direct the narrowed authoring loop (`cargo check`, touched set's tests locally, one build at a time, full debug suite in CI), and open card Tasks have clear rebase notes.

## Deferred findings

- **`enters_prepared` as `PrintedCharacteristics::prepared` in `managym-state`** (concept review Q3 recommendation): a rules-shape constructor belongs beside the other constructors. Takes a state-crate edit plus 35 call-site rewrites in `fra.rs`/`sos.rs`; do it after FRA PRs #670/#673 land, then `managym-cards-shared` holds only printed objects.

## Concept review (2026-12-01) — settled

All findings above are folded into the plan: one check command (Q1 a), shared owner for Lightning Bolt (Q2 a), no `vow` stub root, three-shape benchmark, gate wording, `#[path]` as steady state. Q3 taken as (b) for now (deferred). Q4 (another edit shape) open for review; none added.

## Docs written (`write-docs`, 2026-12-01)

Updated in place before implementation (read these when implementing Passes 1–3 so implementation and docs stay aligned):

- `managym/cards/tests/cards/README.md` — single check command (`cargo check -p managym-cards`), directed test example, authoritative 16-root table and rule, multi-set single-invocation gate, new set/test mounting, `managym-test-support`, and `--test observability`.
- `managym/README.md` — split `cards/` architecture, `managym-test-support` dependency invariant, and narrowed card build/test workflow.
- `docs/development.md` — narrowed Rust card-only validation and profile scope, plus `[workspace.package]` version update in release build-and-verify.
- `AGENTS.md` (symlinked as `CLAUDE.md`) — workspace `cargo fmt`, narrowed local card check/test gate, split `managym-cards` / `managym-test-support` layout.
- `.lf/skills/card-implement.md`, `.lf/skills/card-batch.md`, `.lf/skills/card-review.md`, `.lf/skills/implement.md`, `.lf/skills/compress.md` — narrowed authoring check and per-root local test gate.
- `.lf/qa/engine.md` — updated card-edit rebuild loop verification recipe (`cargo check -p managym-cards`, `--test <root>`, fresh `managym-test-support` and untouched crates).

`docs/benchmarks/card-rebuild.md` stays untouched until Pass 3 measures the actual split timings.

## Next

Pass 2: extract `managym-test-support` and replace `managym/cards/tests/cards.rs` with the 16 test roots. Use `--test h_l` for the warm Ancestral Recall rebuild and `--test catalog` for the completeness guard.

Pass 1 evidence: the focused Ancestral Recall test, 113 release and CI-selection tests, 5 authored-match parity tests, and Loopflow workflow validation passed. A temporary edit to Ancestral Recall's text rechecked only `managym-cards-h-l` and `managym-cards` in 0.33 s. The locked benchmark-example check and CPython 3.13 release wheel build passed from the freshly unpacked staged sdist. The wheel kept the native engine sources and lockfile and excluded authoring crates. Native outputs for world rows and digest, learning tokens, tokens, emblems, and printing and booster indexes for TLA, FDN, VOW, BRO, and FIN were byte-identical to `639441834` (SHA-256 `3392b8576566325cb5d4b017c4663c0246dd395e0e82851c0a159da9d40c4ea8`). Workspace rustfmt reported the same pre-existing findings on both revisions. Full debug suites and repository-scale cache timings remain later gates.
