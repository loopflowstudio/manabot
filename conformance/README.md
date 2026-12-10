# Conformance fixtures

Three active w17 receipts check rules-engine determinism and Academy replay parity.
Each verifier owns one file. Git history holds earlier recordings.

## Re-recording after an intended change

All three active receipts bind stable card keys and only the definitions their
matchups reference, so adding unrelated cards to the catalog leaves every
receipt unchanged. Replay any drifted cases; once an intended rules change,
hash-version bump, or edit to a card in these matchups explains the
differences, re-record all three receipts in place.

```bash
./scripts/record-conformance
```

The command builds the release extension, records the semantic kernel and
authored match, then replays that match to record parity. On success, the
last line starts with `RUL5_PARITY_OK`. Review the diff and explain why the
digests moved in the commit or PR description.

On a sync conflict, take either side of the active receipts, remove any
suffixed copies or extra version directories, and run the recorder against
the combined tree. CI checks the corpus directories and their JSON files.

## Active receipts

| Verifier | Canonical receipt | Check command |
| --- | --- | --- |
| Semantic kernel | `conformance/semantic-kernel-w17-v6/evidence.json` | `cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- check --root conformance/semantic-kernel-w17-v6` |
| Authored-match authority | `conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0.json` | `uv run --extra dev python scripts/generate_authored_match_receipt.py --check` |
| Authored-match parity | `conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json` | `./scripts/verify-authored-match-parity` |

- **`semantic-kernel-w17-v6/`** — seeded cases (`manifest.json`) whose
  regenerated traces must match the per-case `trace_sha256` in `evidence.json`.
  This corpus also runs property, Phase-matrix (`phase-overlap.json`), and
  [differential conformance](../managym/README.md#differential-conformance-checks)
  checks (`managym/tests/semantic_conformance_tests.rs`, CI fuzzing, and
  [ability coverage fuzzing](../managym/README.md#ability-coverage-fuzzing)).
  The content digest binds the starting matchup decks by stable card key.
  Checkpoint state hashes also bind tokens and other definitions as they enter
  the state.
  A drifted case is written to
  `target/semantic-conformance/semantic-kernel-w17-v6/`; inspect a drifted case
  or any `fuzz`/`coverage` `FailureReceipt` with:
  ```bash
  cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- replay <file>
  ```
  A timeout receipt replays its recorded actions under the watchdog's process
  CPU budget on Unix or wall budget elsewhere. Coverage's partial report names
  the stopped card and lists untouched front-face keys in `not_run`.
- **`authored-match-w17-v2/`** — the authored-match authority receipt
  (`conformance.authored_match_receipt`,
  `scripts/generate_authored_match_receipt.py`,
  `tests/academy/test_authored_match_authority.py`), recording stable-key
  `encountered_definitions` and per-definition digests for the opening decks,
  sideboards and encountered cards in `match_definitions`. Its state witnesses
  bind the match state, legal actions and pending choice.
  Its declared policy uniformly chooses strategic offers and explicitly uses
  automatic payment at source-only decisions; directed payment tests cover
  manual taps.
- **`authored-match-parity-w17-v2/`** — Academy live, headless, and persisted
  replay parity (`conformance.authored_match_parity`,
  `./scripts/verify-authored-match-parity`,
  `tests/academy/test_authored_match_parity.py`). The verifier checks exact raw
  four-surface equality (`authority == live == headless == replay`) and
  canonicalizes numeric `CardDefId`s to stable keys before hashing the
  checked-in `viewer_state_sha256` and `viewer_observation_sha256` receipt
  columns. The receipt stores the live checkpoints once. Headless and persisted
  replay verify every field at each revision. The live check captures engine
  checkpoints through `conformance/authority_probe.py`. Run
  `uv run --extra dev python -m conformance.authored_match_parity verify` to
  check parity without rebuilding the extension.

## Frozen historical receipts and archive

Retained unchanged in source (bound to the revision that recorded them, with no
active verifier script):

- `public-commitment-parity-w17-v1/` and `public-commitment-parity-w17-v2/` —
  historical Academy public-commitment parity receipts.

Superseded w17 corpora (`semantic-kernel-w17-v1..v5`, `authored-match-w17-v1`,
`authored-match-parity-w17-v1`, and earlier per-PR suffixed receipts) remain in
git history.

Earlier worlds' corpora (semantic-kernel w8–w15, authored-match and parity v1
through w11, `public-commitment-parity-v1`, and the Learn w4 cohorts) are
archived byte-for-byte in S3 under `experiments/data/archive/conformance/`; see
the [repository archive](../docs/development.md#retained-evidence-and-archived-corpora)
for the fetch command. They verify only at the revision that recorded them.
