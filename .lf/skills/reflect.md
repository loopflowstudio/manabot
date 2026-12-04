---
extends: builtin
---
## In this repository

Follow the enforcement hierarchy in order:
1. **Default or template:** If a finding establishes a better default (hardware, hyperparameters, precision, recipe, or workflow), update the single-source-of-truth code default, recipe, or template future work copies — never leave it only in a report or guide.
2. **Executable check:** When a test, lint, or type check can catch a recurring failure, add it to CI and delete prose that repeats it.
3. **Scoped prose (last resort):** Put irreducible judgment rules in the deepest `AGENTS.md` covering that path — never put domain-specific single-PR rules into repo-wide `.lf/skills/*.md`.

When adding a new `AGENTS.md`, link it in root and add a sibling `CLAUDE.md -> AGENTS.md` symlink. Stay within the byte budgets enforced by `tests/infra/test_context_docs.py`. Update [experiments/ledger.tsv](../../experiments/ledger.tsv) whenever a tested lever's standing changes.
