# Card tests

Directed behavior tests for individual cards, in the `managym-cards` crate
beside the sets. This folder mirrors `managym/cards/src/`: `tla.rs` holds
tests about cards filed in `src/tla.rs`, `lea.rs` those in `src/lea.rs`, and
so on.

While editing a card in `managym/cards/src/<set>.rs`, type-check with the one
check command (the same for every set, without linking), then run the directed
test for the root that mounts that set's test file (from the repository root;
drop `--manifest-path managym/Cargo.toml` inside `managym/`):

```sh
cargo check --manifest-path managym/Cargo.toml -p managym-cards
CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

```text
     Running tests/h_l.rs (...)

running 1 test
test lea::ancestral_recall_draws_three ... ok
```

`cargo check -p managym-cards` rechecks only the edited set's compilation unit
and the small `managym-cards` aggregator. The directed `cargo test` builds and
links only that edited set, `managym-cards`, the thin `managym` crate and the
targeted test binary. In the same target directory Cargo keeps `managym-engine`,
`managym-test-support`, tokens and all untouched sets fresh; in a fresh
worktree registered with a warm `sccache`, every untouched crate is a cache
hit. The test profile keeps incremental compilation only on `managym-cards`
(the aggregator and its split test binaries); every other crate stays
non-incremental so untouched crates remain cacheable across worktrees.
[Card rebuild measurements](../../../../docs/benchmarks/card-rebuild.md)

## Test roots

A set with its own test root uses its own name; every other set uses the
alphabetical bucket matching its first letter:

| `--test` root | Mounts (`managym/cards/tests/cards/`) |
|---|---|
| `fdn`, `fin`, `fra`, `hob`, `sos`, `tdm`, `tla`, `tle` | That set's test file (`<set>.rs`) |
| `a_c` | Other sets starting with `a`–`c` |
| `d_g` | Other sets starting with `d`–`g` |
| `h_l` | Other sets starting with `h`–`l` (including `lea`) |
| `m` | Other sets starting with `m` |
| `n_r` | Other sets starting with `n`–`r` |
| `s_z` | Other sets starting with `s`–`z` |
| `catalog` | `definitions.rs`, `scryfall.rs` and the set/test registration guard |
| `observability` | `observability.rs` (exhaustive effect witness) |

To run all tests for one set, pass its standalone root or filter inside its
bucket:

```sh
CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-cards --test tla
CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-cards --test h_l lea::
```

With nextest: `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test h_l -E 'test(lea::)'`.

For a change across several sets, pass every affected test root in one
invocation so Cargo compiles and links shared units once, keeping one Cargo
build at a time:

```sh
CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml -p managym-cards --test fra --test h_l --test catalog
```

Run directed filters in `rules_tests`, `conformance_tests` or `scenario_tests`
only when the edit also touched `managym/state/` or `managym/src/`; leave the
full debug workspace suite to CI.

When adding a new set file (`managym/cards/src/<set>.rs`) or a new set test
file (`managym/cards/tests/cards/<set>.rs`, such as the first `vow.rs` tests),
mount the test file in its own root (`managym/cards/tests/<set>.rs`) or its
first letter's bucket root, and register the set file per the opening comment
in `managym/cards/src/lib.rs`. Running `--test catalog` fails and names any
unregistered set file or unmounted card test file.

- File a test with the set of the card it is about, even when its scenario uses
  cards from other sets (basics, removal, filler creatures).
- Engine rules that are not about one card — injected abilities, fixture cards
  such as Crossroads of Destiny, token mechanics — stay in the engine's
  `managym/tests/rules/`.
- A set file is flat and in the card order of its set file's `cards()`. A
  setup used by one card's tests sits just before them; tests that exercise a
  mechanic across many cards follow at the end.
- Scenario helpers shared with the rules tests live in the
  `managym-test-support` crate (`managym/tests/support/`): `game.rs` builds a
  game, `play.rs` drives it, `inspect.rs` reads it and `cards.rs` holds shared
  card-test helpers. It depends on `managym-engine` rather than `managym-cards`,
  so card edits never recompile it.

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
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym-cards --test observability -E 'test(observability::every_effect_variant_reaches_the_learning_tokens)'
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
