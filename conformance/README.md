# Conformance fixtures

Three active w17 receipts check rules-engine determinism and Academy replay parity.
Each verifier owns one canonical file and updates it in place; prior receipts
stay in git history rather than accumulating suffixed copies or new `-vN`
directories.

## Re-recording after an intended change

Inspect any failure first (replay drifted semantic cases or confirm the rules
or catalog change explains the diff). Once the change is intended, rebuild the
extension and re-record all three receipts in dependency order with one command:

```bash
./scripts/record-conformance
```

```text
recorded 14 replay cases / 2810 commands and 15 Phase rows
RUL5_PARITY_OK commands=174 checkpoints=175 viewers=1050 divergence=none object_ref=94@1 object_rejection=stale_object stale_address_rejection=stale_revision
```

`./scripts/record-conformance` builds the release `_managym` extension, then
runs the semantic-kernel recorder, the authored-match authority generator, and
the parity writer in order. The parity verifier derives authority pins from the
authority receipt rather than hardcoded constants and stores no source-file
hashes, so re-recording requires no manual Python edits and behavior-neutral
source edits leave the receipts unchanged:

```console
$ git status --short conformance/
 M conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json
 M conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0.json
 M conformance/semantic-kernel-w17-v6/evidence.json
```

Explain why digests moved in the commit or PR description.

## Active receipts

| Verifier | Canonical receipt | Check command |
| --- | --- | --- |
| Semantic kernel | `conformance/semantic-kernel-w17-v6/evidence.json` | `cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- check --root conformance/semantic-kernel-w17-v6` |
| Authored-match authority | `conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0.json` | `uv run --extra dev python scripts/generate_authored_match_receipt.py --check` |
| Authored-match parity | `conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json` | `./scripts/verify-authored-match-parity` |

- **`semantic-kernel-w17-v6/`** — seeded cases (`manifest.json`) whose
  regenerated traces must match the per-case `trace_sha256` in `evidence.json`,
  plus property and Phase-matrix (`phase-overlap.json`) checks
  (`managym/tests/semantic_conformance_tests.rs`, CI fuzzing, and
  [ability coverage fuzzing](../managym/README.md#ability-coverage-fuzzing)).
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
  `tests/academy/test_authored_match_authority.py`). Its declared policy
  uniformly chooses strategic offers and explicitly uses automatic payment at
  source-only decisions; directed payment tests cover manual taps.
- **`authored-match-parity-w17-v2/`** — Academy live, headless, and persisted
  replay parity (`conformance.authored_match_parity`,
  `./scripts/verify-authored-match-parity`,
  `tests/academy/test_authored_match_parity.py`). The live check captures
  engine checkpoints through `conformance/authority_probe.py`. Run
  `uv run --extra dev python -m conformance.authored_match_parity verify` to
  check parity without rebuilding the extension.

## In-place policy and sync conflicts

- Never copy a corpus, append a suffixed receipt filename, or create a new
  sibling version directory (such as `semantic-kernel-w17-v7/`).
  `tests/infra/test_conformance_inventory.py` enforces the exact file set under
  `conformance/` in CI.
- On a merge or sync conflict in an active receipt, take either side, delete
  any suffixed copies or extra version directories from the branch, run
  `./scripts/record-conformance`, and commit the refreshed receipts.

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
