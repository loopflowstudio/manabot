Read when the change touches the card coverage audit (`scripts/cards/coverage.py`, `coverage_records.py`, `limited_sheets.py`, `refresh_trophy_corpus.py`), its records in `.lf/wave/coverage/` (`targets.tsv`, `targets/`, `review.jsonl`), or `tests/fixtures/trophy_pool_cards/`.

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

- **Offline playability gate (no R2 credentials, empty cache):**

  ```sh
  env -u R2_ACCOUNT_ID -u R2_ACCESS_KEY_ID -u R2_SECRET_ACCESS_KEY \
    MANABOT_DATA_CACHE=/tmp/empty-manabot-cache \
    uv run --no-sync --extra dev python -m pytest tests/infra/test_card_coverage_audit.py -q
  ```

  All tests must pass with `0 skipped`. Also run
  `uv run --no-sync python scripts/cards/coverage.py report --set dft --close dft`
  to see exit 1 with `trophy_pool_unsupported_cards` offline, and without
  `--close dft` to see exit 0 under `## Trophy corpus status (informational)`.
  In a scratch root (copy `tests/fixtures/trophy_pool_cards` and symlink
  `experiments/data.manifest.json`), edit one `pools_sha256` or delete a record
  to see `stale_trophy_pool_cards`.
- **Regenerating pool card lists (`--cards-only`):**
  `uv run --no-sync python scripts/cards/refresh_trophy_corpus.py --set <set> --cards-only`
  on a frozen set hits the local cache with no bucket reads and must leave
  `tests/fixtures/trophy_pool_cards/<set>.json` unchanged (`git diff` empty);
  on an unfrozen set it exits non-zero without writing a file.
- **Building a fresh corpus:**
  `refresh_trophy_corpus.py --set <set> --no-publish` on an unfrozen set with a
  17Lands dump (`curl -sI` the URL first) builds for real into
  `experiments/data/<set>/` and writes
  `tests/fixtures/trophy_pool_cards/<set>.json`; remove both afterwards. To walk
  a failed publish without touching the bucket, drop `--no-publish` and set the
  three `R2_*` variables to dummy values: `experiments/data.manifest.json` must
  stay unchanged.
- **Pool-bytes consistency:** with the local cache or under Doppler, run
  `uv run --no-sync --extra dev --extra artifacts python -m pytest tests/training/test_trophy_corpora.py -q`
  to verify every committed record matches its frozen `pools-v1/corpus.json`
  bytes and distinct card set.
