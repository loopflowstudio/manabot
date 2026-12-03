Read when the change moves Wave or repository memory between committed files (`.lf/wave/*/MEMORY.md`, `GOAL.md` pointers) and `lf memory`.

# Wave memory

Memory a person relies on must survive the move and reach other Machines.

- Read each Wave the way a Task does: `lf memory list --wave <name> --local --json`.
  Compare against the deleted file from `main` (`git show main:<path>`): every
  non-heading line, whitespace-normalized, should appear in some entry's
  `body`. Use `python3 -I` for the comparison script; `uv run` in a fresh
  worktree starts an engine build.
- Shared, not just local: `lf memory sync`, then
  `git ls-remote origin 'refs/loopflow/plan/*'`, fetch that ref and check every
  entry id appears as `memories/<xx>/<id>.json` in its tree.
- `lf wave show <name> --json` for every touched Wave, and
  `uv run --no-project --python 3.13 --with pydantic --with pyyaml python -I -B scripts/check_loopflow_workflows.py`.
- `git grep -n 'MEMORY\.md' -- .lf/wave .lf/graphs .lf/skills .lf/qa docs/*.md`
  for live links. Chapter archives, protocol bundles and migration receipts are
  frozen evidence and keep their paths.
- Coverage's `GOAL.md` is read by the roadmap verifier's link pass
  ([coverage-research](coverage-research.md#check-only-the-local-links)).
