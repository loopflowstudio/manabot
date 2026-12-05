Read when the change touches the `semantic_conformance` CLI (`coverage`, `fuzz`, `replay`, `check`) or `managym/src/conformance*`.

# Semantic conformance CLI

- Build once in debug so `debug_assert!`s are live (about one minute
  incremental): `cargo build --locked --manifest-path managym/Cargo.toml --bin
  semantic_conformance`, then call `managym/target/debug/semantic_conformance`
  directly from a directory under `.runs/`. `semantic_conformance --help` lists
  every command's options.
- Quick journeys: `coverage --cards tla.water_tribe_rallier,lea.lightning_bolt`
  (0.5 s), `--sets jou` plus CI's four-card canary (about 1 s each) and `--sets tla` (278 cases,
  about 60 s, 55 MB peak RSS) and `--sets all` (1,843 cases, about 85 s,
  55 MB). `--sets` includes reprints. Run the same command twice and compare reports
  without `elapsed_ms` to check determinism. Compare a card's row from `--cards`
  with the same row from `--sets` to check scope stability.
- Force a failure without load: `--case-timeout-ms 1` makes the first card time
  out during setup. That writes a receipt, a partial report with `stopped_at`
  and `not_run`, and exits 1. `replay <receipt>` prints `reproduced timeout at
  step 0`. Resume with `--cards "$(jq -r '.not_run | join(",")' r.json)"`; the
  resumed rows equal the full run's.
- A reused `--failure-dir` keeps receipts from earlier runs. Trust the report's
  `failures` list, not the directory listing.
- `check --root conformance/semantic-kernel-w17-v6` reports all 14 cases as
  drifted, on main as well: it compares against `evidence.json`, while
  `tests/semantic_conformance_tests.rs` pins the current
  `evidence-cant-block-static.json`. Use `cargo test --test
  semantic_conformance_tests` (23 tests, about 10 s) for the frozen cases.
- To find out whether a `never_reached` row is a counting bug or a start gap,
  add a throwaway unit test to `flow/ability_coverage.rs` tests: `Game::new`,
  `step(0)` twice, `scenario_clear_hand`, `scenario_force_card_in_hand`,
  `scenario_force_battlefield(.., false)`, `scenario_refresh_priority`, set
  `game.ability_coverage = Some(Box::default())`, cast, then print `counts`.
  Restore the file afterwards. Test decks need cards in the lib test pack;
  `Duress` works, `Raise Dead` does not.
- Every card under test gets a deck of basics. Its graveyard cards are not
  castable, so the hero has nothing to pay for unless the card is itself a
  spell. Land mana abilities, including basics, Guildgates and Temples, read
  `never_reached` because of that start, not because counting fails.
