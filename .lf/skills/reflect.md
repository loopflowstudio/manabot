---
extends: builtin
---
## In this repository

When a test or lint can catch a recurring failure, put the fix there and
remove prose that repeats the check. Put rules that need judgment in the
deepest `AGENTS.md` that covers the affected code.
When adding a guide, link it in root and add a sibling `CLAUDE.md -> AGENTS.md`
symlink. Keep root within 18,000 bytes and each scoped guide within 23,000
bytes. When a scoped guide nears its limit, split it by directory.

Experiment reports and [the ledger](../../experiments/ledger.tsv) preserve
knowledge for future trials. Update a lever's row when its standing changes.
Verified wins move the standing recipe forward when they are integrated into
the applicable default.
