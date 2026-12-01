# Card tests

Directed behavior tests for individual cards, in the `managym-cards` crate
beside the sets. This folder mirrors `managym/cards/src/`: `tla.rs` holds
tests about cards filed in `src/tla.rs`, `lea.rs` those in `src/lea.rs`, and
so on.

After editing a card in `managym/cards/src/<set>.rs`, run its directed test
from the repository root (or drop `--manifest-path managym/Cargo.toml` inside
`managym/`):

```sh
cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards lea::ancestral_recall_draws_three -- --exact
```

```text
   Compiling managym-cards v0.3.1 (.../managym/cards)
   Compiling managym v0.3.1 (.../managym)
     Running tests/cards.rs (...)

running 1 test
test lea::ancestral_recall_draws_three ... ok
```

In the same target directory Cargo reuses the engine library. In a fresh
worktree registered with a warm `sccache`, the engine library is a cache hit.
The test profile builds the cards crate, its test binary and the top crate
incrementally. A full suite also rebuilds the engine's unit tests because
they link real cards. [Card rebuild measurements](../../../../docs/benchmarks/card-rebuild.md)

To run all tests for one set, use `cargo test -p managym-cards --test cards tla::`
from `managym/`, or `cargo nextest run -p managym-cards --test cards -E 'test(tla::)'`.

- File a test with the set of the card it is about, even when its scenario uses
  cards from other sets (basics, removal, filler creatures).
- Engine rules that are not about one card — injected abilities, fixture cards
  such as Crossroads of Destiny, token mechanics — stay in the engine's
  `managym/tests/rules/`.
- Single-card tests referenced by the
  [Comprehensive Rules example ledger](../../../README.md#comprehensive-rules-example-ledger)
  (`cards::<set>::<fn>` in `managym/tests/fixtures/cr_examples.jsonl`) live in
  their card's set file; update the ledger if you rename one so
  `cr_examples_ledger` stays green. An ignored referenced test must carry
  `#[ignore = "MTG-<n>: …"]` and needs no ledger edit when un-ignored.
- A set file is flat and in the card order of its set file's `cards()`. A
  setup used by one card's tests sits just before them; tests that exercise a
  mechanic across many cards follow at the end.
- Scenario helpers shared with the rules tests live in the engine's
  `managym/tests/support/`, mounted here by path: `game.rs` builds a game,
  `play.rs` drives it and `inspect.rs` reads it.
- Direct fixture moves can queue triggers at an existing priority decision.
  Step through trigger placement before calling `settle`, which also returns
  when the stack and suspended decisions are already empty.

Tests and coverage never qualify or gate a card. A card is supported when its
set file defines it (see `managym/src/world.rs`); a missing test is a gap to
fill, not a support decision.

## Coverage

```sh
uv run python managym/cards/tests/cards/coverage.py            # every set
uv run python managym/cards/tests/cards/coverage.py --set tla --untested
```

The report lists each defined card with the tests in its set file that name it
(by string literal) and how many other tests mention it. Rebuild the extension
after card changes so the pool is current.

## Effect vocabulary checks

On the default content pack, debug builds check every stream leaving
`TokenWriter::into_rules_tokens` against the program-token vocabulary
(`catalog_tokens()` ∪ `runtime_tokens()`).
A failure lists each missing `(kind, 0x…)` pair. This covers live effects,
suspended frames and last-known characteristics. The exact admission rules
are in the [engine guide](../../../../docs/engine.md#program-token-vocabulary).

Changes to an effect or runtime projection require the debug Rust suite and
the exhaustive effect witness. Run the witness from the repository root.

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym-cards --test cards -E 'test(observability::every_effect_variant_reaches_the_learning_tokens)'
```

Add each new variant to `effect_witnesses` and its exhaustive variant map in
`observability.rs`. This test collects missing tokens across all variants
and reports the spell or runtime serialization path for each one. For example,
`Effect::HaveAbilitiesOf` needs its variant, its closing structure and its
`definition` field even when no printed card contains the effect.

Project storage IDs as viewer-visible references and omit private provenance.
Register genuine runtime-only symbols in `runtime_tokens()`
(`managym/src/agent/record_vocabulary.rs`).
Use catalog values for incidental witness data.

After [rebuilding the native extension](../../../../AGENTS.md#commands), run
the admission checks for dense facts, v11 facts and shared effects.

```sh
uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py -q
```
