---
extends: builtin
---
## In this repository

When a sync conflicts on or invalidates active conformance receipts under `conformance/`, take either side, delete any suffixed receipt copies or new versioned directories brought in by the branch, and run `./scripts/record-conformance` to re-record the three canonical receipts in place. Keep frozen receipts (`public-commitment-parity-w17-v1/` and `v2/`) intact.
