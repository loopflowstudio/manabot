Read when the change touches the external-engine scenario ledger (`managym/tests/fixtures/external_scenarios.jsonl`, `scripts/external_census.py`, its ignored bug witnesses or the README section that documents them).

# External scenario ledger and census

## Reach it

The census reads its root from the script's location, so a scratch root
leaves the checkout's ledger and `.cache/external/` alone:

```sh
R=$PWD/.runs/qa-census/root; rm -rf .runs/qa-census
mkdir -p $R/scripts $R/managym/tests
cp scripts/external_census.py scripts/card_tests.py $R/scripts/
ln -s $PWD/managym/cards $R/managym/cards
cp -R managym/tests/fixtures $R/managym/tests/
uv run --no-project python $R/scripts/external_census.py   # first run fetches both pins
```

The first run makes both sparse checkouts in about 5 s (38 MiB). Later runs
take 0.2 s offline. The output must match the seven lines in
`managym/README.md#external-engine-rules-scenarios-ledger`.

## Break it

- Edit the scratch ledger: drop a whole-file row (exit 1 naming the method),
  duplicate a row, append a broken or blank line (exit 1 with
  `external_scenarios.jsonl:<line>:`), or add a stale row (an absent upstream
  method or a `needs` slug matching a catalog card; exit 1 under `stale ledger
  rows:`).
- Append a line to an upstream test file, or make an empty commit in the
  cached checkout: each exits 1 naming the cache path and saying to delete it.
- Move `.cache/external` aside and run with
  `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://qa-offline.invalid/.insteadOf GIT_CONFIG_VALUE_0=https://github.com/`:
  exit 1 and no staging directory is left behind.
- New card batch: replace the `managym/cards` symlink with copies of `src/`
  and `sets/`, append a stub `CardDefinition` named for an XMage
  `cards/single/**/<Name>Test.java`, and the census lists that file's methods.

## Witnesses

Run the README's guard and query commands as written. Ignored witnesses run
by test root, not set: `zen` is in `s_z` (see the root table in
`managym/cards/tests/cards/README.md`). Every `#[ignore = "<task ID>: …"]`
must fail at the assertion its reason names, and `lf task status <task ID>`
must find the Task.
