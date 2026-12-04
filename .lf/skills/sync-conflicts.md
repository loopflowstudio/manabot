---
extends: builtin
---
When a sync regenerates conformance receipts for the combined catalog, remove
superseded receipts introduced on this branch once no verifier reads them.
Preserve frozen evidence from the base branch.
