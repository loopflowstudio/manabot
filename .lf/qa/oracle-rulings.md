Read when editing the Oracle rulings ledger, the census, or the card witnesses
the ledger references.

# Oracle rulings

Run the offline guard and scoped census in the
[Oracle rulings ledger guide](../../managym/README.md#oracle-rulings-ledger).
The census names the upstream snapshot and exits nonzero if a ruling or a
zero-ruling entry is missing, if either is stale, or if a `needs` card now exists.
A finished batch has zero missing and zero stale. Add a newly closed set and
its live ruling count to `CLOSED_SETS`. The offline guard checks that count
and covers both authored cards and reprints. It cannot detect upstream
edits by itself.

Use `--dump-missing` to write JSONL stubs to stdout. Verify any prefilled
witness against the ruling text and the CR before retaining it, paraphrase the
ruling, and drop the authoring-only `comment`. The missing zero-ruling keys
and census report are on stderr. The existing ledger stays unchanged.

The synthetic census tests exercise reprints, deduplication, date changes,
shared classification, stale needs, and malformed input without the network:

```sh
uv run --no-sync python -m pytest tests/infra/test_rulings_census.py -q
```

Run real witnesses in the owning card binary. For a ticketed ignore, run that
test with `--run-ignored only` and confirm the assertion fails for the reason
on the ticket. Passing the offline guard only proves the reference is valid.
