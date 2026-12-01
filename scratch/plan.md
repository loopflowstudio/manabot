# MTG-585: Rebuild a card edit without recompiling the engine

## Outcome

Editing a card in `managym/cards/src/<set>.rs` and running its directed test
(`cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards <filter>`)
no longer recompiles the ~140k-line engine library. In the same worktree the
engine rlib stays `fresh`; in a fresh worktree with a warm, registered `sccache`
it is a cache hit. A card edit still compiles `managym-cards` (42.6k lines) and
the 66.4k-line `tests/cards.rs`; the engine's own 576 unit tests still rebuild
after a card edit because they play real cards through the dev-dependency.
Splitting `tests/cards.rs` is the next Task.

`[profile.test]` incremental settings follow the Pass 3 measurement;
`[profile.dev]` stays `incremental = false` (cacheable). Before/after times are
committed in `docs/benchmarks/card-rebuild.{md,json}`; no unmeasured speedup is
claimed.

Kept unchanged (Task brief): wheel layout (`managym/src/**/*.rs` and
`managym/Cargo.lock` at their paths), `scripts/release/prepare.py`, the Engine
Budget benches (`bench_search.rs`, `bench_steps.rs`, `curated/` — copied
cross-commit by `engine-budget.yml`), the `maturin build` command in
`CLAUDE.md`, CI's debug nextest run.

## Design (concept review 2026-12-01 adopted; headless, marked for review)

The concept review (`scratch/concept-review.page.html`) kept the inversion,
the thin top crate, link-time provision, the pass order and the private
sccache measurement, and replaced the mechanism. Headless run took every
recommendation; `ship-review` should surface each with its alternative.

Target graph:

```
managym-state (managym/state/)  ── defines CardSets
   ↑                 ↑
managym-cards        managym-engine (package at managym/src/, lib.rs unchanged)
 (defines the one     (declares extern managym_card_sets; dev-dep on cards
  #[no_mangle]         for its unit tests)
  managym_card_sets)
   ↑                 ↑
   └──── managym (managym/Cargo.toml, root managym/extension.rs: cdylib + rlib,
                   bin, examples, integration tests)
```

1. **`CardSets` in `managym-state`, one provider in `managym-cards`** [review
   Q1a, Q5a]. `#[derive(Clone, Copy)] pub struct CardSets { cards, tokens,
   emblems, ragnarok, cards_printed_in, cards_in_booster }` (fn pointers)
   beside the definition types. `managym/cards/src/lib.rs` defines
   `#[no_mangle] pub fn managym_card_sets() -> CardSets`. The engine declares
   `extern "Rust" { fn managym_card_sets() -> CardSets; }` once (in
   `managym/src/cards/content_pack.rs`) with a safe wrapper; engine unit tests
   add `#[cfg(test)] use managym_cards as _;`. Top crate adds
   `use managym_cards as _;`. No `build.rs`, no `#[used]` pin, no second
   provider. Passed over: struct in engine + provider in top crate + `cfg(test)`
   copy (two providers, needs Linux pins); six bare externs (six unchecked
   signatures); explicit `install()` (breaks engine-budget's cross-commit bench
   copy). Side effect accepted: symbol appears in the cdylib's dynamic table.
   Linux link evidence is a zig cross-link probe relying on rustc's
   `symbols.o`; **the first ubuntu CI run is the real check**. If it fails at
   link time, the fallback is `managym/build.rs` emitting
   `-Wl,-u,managym_card_sets` for bins/examples/tests, added with that evidence.
2. **Engine package manifest at `managym/src/Cargo.toml`** [review Q2a].
   `[lib] path = "lib.rs"` (inside the package, so `maturin sdist` keeps it);
   `lib.rs` and every `mod` line stay byte-identical. Package name
   `managym-engine`, lib name `managym_engine`, version `0.3.1`. Engine code
   referring to its own crate as `managym::` (if any, incl. doc tests and
   `crate` paths in macros) must become `crate::`/`managym_engine::`. Fallback
   if a real-tree check fails: `managym/engine/` with `#[path]` mounts (the old
   plan, probe-proven). Passed over by default: the `#[path]` mount (a new
   module needs a line in another directory; `src/lib.rs` changes meaning).
3. **Top crate root `managym/extension.rs`** [review Q3, name chosen headless;
   alternative: any other path outside `managym/src/`]. It re-exports
   `managym_engine` and links `managym_cards`. The wheel omits this file.
   The top Cargo manifest declares `lib` inline so Maturin retains the target
   when it assembles the staged source archive.
   `#[pymodule]` stays in `managym/src/python/bindings.rs` untouched (probe:
   an rlib's `PyInit__*` is exported by the top cdylib on macOS and Linux);
   the import after `maturin build` confirms.
4. **`observation_json.rs` `CARGO_MANIFEST_DIR`** read becomes
   `../tests/fixtures/observation_json` (the only one under `managym/src/`).
5. **Naming docs:** the `managym/Cargo.toml` comment and `CLAUDE.md` "Card
   definitions" ("reaches the sets only through `managym_cards::catalog()` and
   `token_catalog()`", also line ~687) name `managym_card_sets` / `CardSets`.

Six engine call sites move to `CardSets`: `cards/content_pack.rs`
(`catalog`, `token_catalog`, `emblem_catalog`, `ragnarok`), `cards/setups.rs`,
`agent/ability_description.rs` (via `default_content_pack()`), `world.rs`,
`python/deck_bindings.rs`, `flow/resolution_tests.rs`.

## Passes

Pass 1 (`6e7e7e897`, `ff859b159`) inverted the graph. A real Ancestral Recall text edit passed its directed test with the engine library fresh.

### Pass 2 — paired-cohort base vs candidate (`scripts/bench_card_rebuild.py`, next)
Compare synced base `bde0e6578` with candidate `ff859b159`. Both contain the
same card and test workload. Before/after timings have yet to be measured.
Fully typed script, private `SCCACHE_DIR` / `SCCACHE_SERVER_UDS` (under
`/tmp`) / `SCCACHE_CONF` listing cohort worktrees in `basedirs` (pattern:
`~/src/loopflow/scripts/benchmarks/crate-rebuild/`); never touches
`~/.cache/loopflow/sccache.json`. Pinned sccache binary from
`~/.cargo/config.toml`. 3 alternating cohorts (base→cand, cand→base,
base→cand), each arm's cache seeded once outside timing. Per cohort, a fresh
worktree: `fresh_worktree_card_edit` (edit 1 to `ancestral_recall` text_box in
`lea.rs`, directed test with `--timings --message-format=json`),
`repeat_card_edit` (edit 2), `card_edit_build` (`cargo build --timings`).
Assert on candidate: engine is an sccache hit in the fresh sample and `fresh`
in repeats. Record wall s, load avg before/after, sccache deltas, `--timings`
unit data, fresh flags, toolchain, SHAs. Fails closed on missing sccache,
nonzero exit, zero tests run, missing/ambiguous edit anchor; cleans up server,
socket, worktrees in `finally`. One build at a time, `CARGO_BUILD_JOBS=2`, no
induced load.

### Pass 3 — incremental arms, decide, receipts and docs
Three arms on the candidate [review Q4a]: (a) off; (b) whole `[profile.test]
incremental = true`; (c) `[profile.test] incremental = false` with
`[profile.test.package.managym-cards]` and `[profile.test.package.managym]`
`incremental = true`. Samples per arm: fresh-worktree edit 1, repeat edits 2
and 3, `target/debug` size, **plus a fresh worktree running the card test with
no card edit** (cost of a cold cards compile under incremental). Decide from
the table after the data — no pre-set two-median rule. Commit
`docs/benchmarks/card-rebuild.{json,md}` (medians, ranges, per-crate timings,
sccache attribution, load, commands, SHAs). Reconcile the upfront docs below
with the chosen `[profile.test]` incremental setting and link the benchmark
report.

## Docs written upfront (`write-docs`)

Read and keep in sync during implementation and Pass 3:
- `managym/cards/tests/cards/README.md` — directed card-edit test command,
  expected `Compiling` output, what stays fresh vs. still rebuilds
- `managym/README.md` — four-crate architecture (`managym-state`,
  `managym-cards`, `managym-engine`, `managym`), `CardSets` / `managym_card_sets`,
  and the directed card-edit loop under Build and test
- `docs/development.md` — Rust workspace layout, directed card-edit workflow,
  `[profile.dev]` cacheability note, and four Rust crate versions under Releases
- `AGENTS.md` (symlinked as `CLAUDE.md`) — `cargo fmt --all` workspace members
  and `Card definitions` (`CardSets`, `managym_card_sets`, card test dev-dep)

## Exclusions

Splitting `tests/cards.rs`; a `manabot` `post-checkout` hook, target seeding
(LOO-922) or registering `manabot` worktrees in `~/.cache/loopflow/sccache.json`;
selective suite routing (LOO-655); moving `managym/src/**/*.rs` on disk.

## Deferred findings

- Pass 1 passed 111 release and CI-selection tests, checked the unpacked source
  distribution with `cargo check --locked --features python`, and played a
  complete 51-decision game and replayed a recorded decision using only the
  installed macOS CPython 3.13 wheel. The wheel retained `Cargo.lock` and all
  155 engine Rust files byte for byte.
- Workspace `cargo fmt --all -- --check` reported existing differences in 12
  unrelated files. The Rust files changed here pass formatting checks.
- Defer workspace Clippy, nextest, the allocator modes, and Engine Budget example
  runs to CI or review. Ubuntu still needs to prove the real-tree linker path.
