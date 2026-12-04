# Card tests

A card's behavior tests live in the file named for its first printing.
For example, `tests/cards/lea.rs` exercises cards defined in `src/lea.rs`.
Run Cargo from `managym/` so workspace-local Cargo configuration applies.
Type-check the catalog and run the card's test.

```sh
cargo check -p managym-cards
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

After a card edit in a warm target, the check recompiles its set crate
and the catalog. The directed test also rebuilds the thin `managym` crate
and the selected test binary. Untouched sets, tokens, engine and test support
stay fresh locally and can hit a warm shared cache in a new worktree.
[Card rebuild measurements](../../../../docs/benchmarks/card-rebuild.md)

## Test roots

The test target takes its name from the crate that compiles the set file.
For example, `sets/h_l/src/lib.rs` mounts `src/lea.rs`, so Cargo's `h_l`
target mounts `tests/cards/lea.rs` and runs it with `--test h_l`.

| `--test` root | Mounts (`managym/cards/tests/cards/`) |
|---|---|
| `fdn`, `fin`, `fra`, `hob`, `sos`, `tdm`, `tla`, `tle`, `vow` | That set's test file (`<set>.rs`) |
| `a_c`, `d_g`, `h_l`, `m`, `n_r`, `s_z` | Tests for the sets compiled by the matching bucket crate |
| `catalog` | `definitions.rs` and `scryfall.rs` |
| `observability` | `observability.rs` (exhaustive effect witness) |

To run all tests for one set, pass its test root. For a shared root, also
filter by set:

```sh
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test tla
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test h_l lea::
```

With nextest: `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test h_l -E 'test(lea::)'`.

Run one Cargo build at a time. For a change across several sets, pass all
affected roots together so Cargo builds shared dependencies once.

```sh
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fra --test h_l --test catalog
```

Run directed filters in `rules_tests`, `conformance_tests` or `scenario_tests`
only when the edit also touched `managym/state/` or `managym/src/`; leave the
full debug workspace suite to CI.

Register a new set file as described in the opening comment in
`managym/cards/src/lib.rs`. When you add `managym/cards/tests/cards/<set>.rs`,
mount it unconditionally at the top level of Cargo's `<name>` test target
with `#[path = "cards/<set>.rs"] mod <set>;`, adjusting the path relative
to the target's source. Keep helpers in the behavior modules or shared test
support. The usual source is `managym/cards/tests/<name>.rs`. An explicit
`[[test]]` can move that source while keeping the target name.

From the repository root, run the catalog guard with
`uv run --no-project python scripts/card_tests.py`. It checks set
registration, file mounts and runnable tests in Cargo's active targets.
The catalog's `definitions.rs` and `scryfall.rs` and the observability
witness `observability.rs` each require a file and their owning target.
The observability target must include the runnable
`observability::every_effect_variant_reaches_the_learning_tokens` test.
Local verification and CI require that test to pass in their nextest JUnit reports.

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
- Scenario helpers shared with the rules tests live in the
  `managym-test-support` crate (`managym/tests/support/`): `game.rs` builds a
  game, `play.rs` drives it, `inspect.rs` reads it and `cards.rs` holds shared
  card-test helpers. It depends on `managym-engine` rather than `managym-cards`,
  so card edits never recompile it.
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
the exhaustive effect witness. Run the witness from `managym/`.

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test observability -E 'test(observability::every_effect_variant_reaches_the_learning_tokens)'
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

After [rebuilding the native extension](../../../AGENTS.md#rust-commands-and-bindings), run
the admission checks for dense facts, v11 facts and shared effects.

```sh
uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py -q
```
