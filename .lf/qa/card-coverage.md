Read when the change touches the card coverage audit (`scripts/cards/coverage.py`, `coverage_records.py`, `limited_sheets.py`) or its records in `.lf/wave/coverage/` (`targets.tsv`, `targets/`, `review.jsonl`).

# Card coverage audit

## Reach it

- The report imports the live engine. Check `managym/_managym*.so` is newer
  than the last change under `managym/cards/src` (`stat`, `git log -1`);
  otherwise rebuild once in dev before trusting admitted counts.
- Bulk input is the gitignored `.cache/scryfall/default-cards.jsonl.gz`
  (download with `curl` from Scryfall's bulk-data API when absent). A full
  `report --bulk` takes about 3.3 s and 120 MiB peak RSS.
- Run `uv run --no-sync python scripts/cards/coverage.py report ...` from the
  repository root. In zsh, a loop over argument strings needs `${=args}`.

## Edit records without touching the checkout

`RECORDS` is `<root>/.lf/wave/coverage` with `<root>` two levels above the
script, so copy a scratch root and run it there with the project's venv:

```sh
T=.runs/qa/root; mkdir -p $T/scripts $T/.lf/wave $T/managym
cp -R scripts/cards $T/scripts/; cp -R .lf/wave/coverage $T/.lf/wave/
ln -s $PWD/managym/cards $T/managym/cards
(cd $T && uv run --project "$OLDPWD" --no-sync python scripts/cards/coverage.py refresh --bulk "$OLDPWD/.cache/scryfall/default-cards.jsonl.gz")
diff -r .lf/wave/coverage $T/.lf/wave/coverage   # refresh must be a no-op
```

There, hand-edit `review.jsonl` the way a card author does (leftover row for
an admitted card, a `defects` entry, a duplicate, a broken line) and pass
`--tasks-json` from `lf task list --json` (open Tasks only) to see
`stale_defect`. `--cube <list>=<txt>` with a one-name-per-line export
rewrites only that list; an unknown name fails before anything is written.

## What to expect

- `admitted_untested` is gated at a zero baseline (no exception list, and basic
  lands are checked in both offline and `--bulk` modes). A clean full run of
  `uv run --no-sync python scripts/cards/coverage.py report` exits 0 with zero
  `admitted_untested` lines; non-gating problems (such as
  `missing_booster_index`, `missing_set_index`, `open_defect`, `stale_defect`,
  `admitted_review`, and `standard_outside_targets`) remain under `## Problems`
  without failing the command.
- Removing a card's string literal from its `<definition_set>.rs` (in a scratch
  root where `managym/cards/tests` is copied rather than symlinked) causes
  `coverage.py report` to print `admitted_untested: <key> (<name>) — no literal
  in <set>.rs` under `## Problems` and to stderr and exit 1. `report --set <set>`
  gates only cards in that selection; `--missing` and `--members` remain exit 0.
- CI enforces the full catalog in both `Rust Tests`
  (`(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall:: -- --test-threads 2)`)
  and `Python Unit Tests`
  (`uv run --no-sync python -m pytest tests/infra/test_card_coverage_audit.py -q`),
  with both string scanners tested against
  `managym/cards/tests/fixtures/rust_literals.{txt,json}`.
- `refresh_printings.py` writes into `<root>/managym/cards/src`, so run it in a
  scratch root too (copy `scripts/cards`, `managym/cards/src` and
  `managym/cards/tests`). Compare one set's membership by splitting column 2
  of `boosters.tsv` on spaces; a line diff also shows other sets' Scryfall
  drift, which is main's.
- `--set` accepts any case; an unknown code fails "Unknown target or authored
  set"; a non-target authored set (`lea`) prints Admitted/Tested only and
  refuses `--missing`.
