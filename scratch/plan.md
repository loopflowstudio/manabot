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

The test profile enables incremental compilation for `managym-cards` and
`managym`. The dev profile keeps `incremental = false` for sccache. The
before/after times and profile comparison are in
`docs/benchmarks/card-rebuild.{md,json}`.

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
   emblems, melded_faces, cards_printed_in, cards_in_booster }` (fn pointers)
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

`cards/content_pack.rs` reads `CardSets`. Authored setups, ability
descriptions, world pools, Python deck bindings, and emblem tests read the
content pack.

## Passes

Pass 1 (`6e7e7e897`, `ff859b159`) inverted the graph. A real Ancestral Recall text edit passed its directed test with the engine library fresh.

Pass 2 (`ec9a568f9`, `9a0902f18`) ran three alternating cohorts of `bde0e6578` vs. `ff859b159`. The engine was a cache hit in all three fresh split targets and stayed Cargo-fresh after all six repeat test and warmed dev build edits.

Pass 3 (`acb932d4f`, `213b6fc44`) compared three incremental scopes in 12 timed runs and enabled incremental test builds for `managym-cards` and `managym`. The report records the repeat-edit gains, first-test costs and raw receipts.

Pass 4 (`a2998f6ec`, `13d6b7105`) made the content pack the engine's only
`CardSets` reader (printing lookups are pack methods outside `content_digest`),
replaced `ragnarok` with a melded-faces list registered last, and moved setups,
world pool, deck bindings and the emblem test onto the pack. The rebuilt macOS
extension kept the catalog digest and all 1,219 ids/keys/names (Ragnarok 1218);
the directed Ancestral Recall edit left `managym-engine` Fresh; the wheel kept
all 155 engine Rust files and `Cargo.lock` byte for byte. Kept as built: Q3a
incremental test profile (passed over 3b opt-in env var), Q4 `managym/extension.rs`.

Pass 5 (next; from the concept review of `13d6b7105`,
`scratch/concept-review.page.html`, headless recommendations taken, for
`ship-review` to surface):

1. **`CardSets.melded_faces` → `meld_results`** [Q1a; passed over 1b: keep the
   name, fix only the citation — the engine already says "meld result" in
   eleven places]. Rename the field (`managym/state/src/card.rs:1797`), the
   provider fn (`managym/cards/src/lib.rs:171,177`), the loop in
   `ContentPack::default` (`content_pack.rs:258`), its module comments and the
   AGENTS.md sentence. Fix the citation on the field and on `fin::ragnarok`
   (`fin.rs:192`). The review says CR 712.4c; the engine and `docs/engine.md`
   also cite CR 713.8 for meld ordering, so check the rule number against the
   current CR text and use the one that matches the other meld citations.
   Ids and content digest must not move.
2. **Authored setups resolve keys from `world_pool()` eligible rows** [Q2a;
   passed over 2b: keep `authored_cards_by_key`, a second copy of the
   eligibility rule]. Replace `setups.rs:109` with a by-key map over
   `world_pool()` rows where `eligibility == Eligibility::Eligible` and `key`
   is set; `build` reads `row.registry_name`. Keep the error text and the Pass 4
   fixture-rejection test (`setups.rs:188`), which should pass unchanged.
3. Checks: the setups and content pack unit tests, the cards token test, the
   directed card test, and a rebuilt extension's catalog digest/ids unchanged.

After Pass 5 the remaining obligation is the ubuntu link (needs a PR; see
Deferred findings). With Pass 5 green, advance.

## Docs written upfront (`write-docs`)

The final manifest and benchmark are reflected in these guides.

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

- Separate outcome (review Q3a, its own Task): the content pack records which
  rows are meld results and fixtures at registration instead of inferring it
  from an empty key and a Scryfall id (`ObjectDefinition::is_meld_result`).
  Today a keyed meld result would silently become deck-eligible. Touches
  `ObjectDefinition`, `pool.rs`, `flow/state_edit.rs`; needs a test that a
  keyed meld result is still rejected from decks.

- Pass 1 passed 111 release and CI-selection tests, checked the unpacked source
  distribution with `cargo check --locked --features python`, and played a
  complete 51-decision game and replayed a recorded decision using only the
  installed macOS CPython 3.13 wheel. The wheel retained `Cargo.lock` and all
  155 engine Rust files byte for byte.
- Workspace `cargo fmt --all -- --check` reported existing differences in 12
  unrelated files. The Rust files changed here pass formatting checks.
- Defer workspace Clippy, nextest, the allocator modes, and Engine Budget example
  runs to CI or review. Ubuntu still needs to prove the real-tree linker path:
  no PR exists yet, so no ubuntu job has linked a test binary, example or the
  wheel. Publishing runs it; on a link failure add `managym/build.rs` emitting
  `-Wl,-u,managym_card_sets`. CI's `Swatinem/rust-cache` exports
  `CARGO_INCREMENTAL=0`, so the incremental test profile should not change CI
  (read from docs, not run).
- Separate outcome: a fresh, card-untouched worktree pays ~20 s and 330 MiB
  once for its first card test under the incremental profile. Seeding its
  target from a built sibling (post-checkout hook or lf worktree step, the
  LOO-922 precedent, plus registering `manabot` worktrees in the shared
  sccache config) removes it; needs its own paired measurement.
