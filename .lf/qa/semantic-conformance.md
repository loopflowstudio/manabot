Read when the change touches `conformance/`, its record/verify scripts, the `semantic_conformance` CLI (`coverage`, `fuzz`, `replay`, `check`) or `managym/src/conformance*`.

# Semantic conformance CLI

- Build once in debug so `debug_assert!`s are live (about one minute
  incremental): `cargo build --locked --manifest-path managym/Cargo.toml --bin
  semantic_conformance`, then call `managym/target/debug/semantic_conformance`
  directly from a directory under `.runs/`. `semantic_conformance --help` lists
  every command's options.
- Quick journeys: `coverage --cards tla.water_tribe_rallier,lea.lightning_bolt`
  (0.2 s), `--sets jou` plus CI's four-card canary (about 0.3 s each),
  `--sets tla` (286 cases, about 13 s, 54 MB peak RSS) and `--sets all`
  (1,843 cases, about 90 s, 54 MB). Run `--sets all` at a second seed too; the
  selector's heuristics were tuned at 24301. `--sets` includes reprints.
  Compare repeated reports without `elapsed_ms` to check determinism. Compare
  front and back rows from `--cards` and `--sets` to check scope stability.
- The injected-clock test `coverage_watchdog_writes_completed_cases_and_the_stopped_card`
  checks partial reports and receipts without load. For manual QA,
  `--case-timeout-ms 1` timed out during setup on the M4 Max. On a timeout
  the CLI exits 1 and writes a receipt and a report with `stopped_at` and
  `not_run`. Run `replay <receipt>` to see whether the timeout reproduces.
  Rerun the stopped card and remaining cards with `--cards` at the original
  seed and cap and a normal timeout. For a `start.post_counters` replay probe,
  add a counter entry with `jq`. An absent permanent name must fail during
  setup, and a paired `reference` receipt with counters must be refused.
- A reused `--failure-dir` keeps receipts from earlier runs. Trust the report's
  `failures` list, not the directory listing.
- `check --root conformance/semantic-kernel-w17-v6` and
  `cargo test --manifest-path managym/Cargo.toml --test semantic_conformance_tests`
  both check `conformance/semantic-kernel-w17-v6/evidence.json`. After an
  intended change, re-record all three canonical conformance receipts in place
  with `./scripts/record-conformance` (never add suffixed copies).
- To find out whether a `never_reached` row is a counting bug or a start gap,
  add a throwaway unit test to `flow/ability_coverage.rs` tests: `Game::new`,
  `step(0)` twice, `scenario_clear_hand`, `scenario_force_card_in_hand`,
  `scenario_force_battlefield(.., false)`, `scenario_refresh_priority`, set
  `game.ability_coverage = Some(Box::default())`, cast, then print `counts`.
  Restore the file afterwards. Test decks need cards in the lib test pack;
  `Duress` works, `Raise Dead` does not.

## Conformance receipts

- `./scripts/record-conformance` on an unchanged tree must leave
  `git status --short` empty (about 30 s warm; 4 min from a
  `git clone . .runs/qa/clone`). `./scripts/verify-authored-match-parity` works
  from any directory.
- Break the three receipts (delete them; wrap them in conflict markers), run the
  three checks in `conformance/README.md`, then confirm the recorder restores
  them. SIGINT to its process group must leave no partial files.
- A change to `scripts/verify_plan.py` or a helper it imports needs all of
  `tests/infra/test_verify_plan.py`: its temporary checkouts copy named scripts
  (`VERIFIER_SCRIPTS`).
