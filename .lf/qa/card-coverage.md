Read when the change touches the card coverage audit (`scripts/cards/coverage.py`, `coverage_records.py`, `limited_sheets.py`) or its records in `.lf/wave/coverage/` (`targets.tsv`, `targets/`, `review.jsonl`).

# Card coverage audit

## Reach it

- The report imports the live engine. Check `managym/_managym*.so` is newer
  than the last change under `managym/cards/src` or `managym/cards/data` (`stat`,
  `git log -1`);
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

There, hand-edit `review.jsonl` (a leftover planning row for an admitted card
stays inert with no `admitted_review` problem, while a `defects` entry, a
duplicate, or a broken line is checked) and pass `--tasks-json` from
`lf task list --json` (open Tasks only) to see `stale_defect`.
`--cube <list>=<txt>` with a one-name-per-line export rewrites only that list;
an unknown name fails before anything is written.

## What to expect

- To exercise the [coverage gate](../../managym/cards/tests/cards/README.md#coverage),
  copy `managym/cards` into the scratch root in place of the symlink. Remove
  the only literal for a card in its set test file. Run `coverage.py report`
  and check for exit 1 and an `admitted_untested` line naming that file on stderr.
- `refresh_printings.py` writes into `<root>/managym/cards/src/printings`, so run it in a
  scratch root too (copy `scripts/cards`, `managym/cards/src`, `managym/cards/data` and
  `managym/cards/tests`). Compare uncollated booster membership using column 4
  of the printing records. A line diff also shows bulk-data drift.
- `--set` accepts any case; an unknown code fails "Unknown target or authored
  set"; a non-target authored set (`lea`) prints Admitted/Tested only and
  refuses `--missing`.

## Trophy corpora

`refresh_trophy_corpus.py --set <set> --no-publish` on an unfrozen set with a
17Lands dump (`curl -sI` the URL first) builds for real into
`experiments/data/<set>/`; remove that directory afterwards. To walk a failed
publish without touching the bucket, drop `--no-publish` and set the three
`R2_*` variables to dummy values: the manifest must stay unchanged.
