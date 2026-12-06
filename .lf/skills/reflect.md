---
extends: builtin
---
## In this repository

Follow the enforcement hierarchy in order:
1. **Default or template:** When a finding establishes a better default (hardware, hyperparameters, precision, recipe, or workflow), update the single-source-of-truth code default, recipe, or template — never leave it only in a report or guide.
2. **Executable check:** When a test, lint, or type check can catch a recurring failure, add it to CI and delete prose that repeats it.
3. **Scoped prose (last resort):** Put irreducible judgment rules in the deepest `AGENTS.md` covering that path — never put domain-specific single-PR rules in repo-wide `.lf/skills/*.md`.

Link any new `AGENTS.md` from root and add a sibling `CLAUDE.md -> AGENTS.md` symlink. Stay within the byte budgets in `tests/infra/test_context_docs.py`, and update [experiments/ledger.tsv](../../experiments/ledger.tsv) whenever a tested lever's standing changes.
