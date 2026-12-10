Read when the change touches agent guides (`AGENTS.md`, `CLAUDE.md` aliases), `experiments/ledger.tsv` or `manabot/RESEARCH.md`.

- To check real harness discovery, start each harness at the checkout root and
  ask a question whose answer lives only in a scoped guide, for example the
  `CardDefinition` fields in `managym/cards/AGENTS.md`. Ask which files it read
  and have it cite the path for each answer.
  - Run Codex with `codex exec --sandbox read-only -C . "$Q"`. In one run it
    used about 26k tokens.
  - Run Claude Code with `claude -p --allowedTools Read Glob Grep -- "$Q"`.
    Without `--`, `--allowedTools` consumes the prompt as a tool name.
  - macOS has no `timeout`, so run both in the foreground. Antigravity has no
    CLI on this machine.
- Claude Code may `cat` several guides at once. If the result exceeds the
  tool-output limit, it spills to a file and the agent skims it. Read its
  account of what it read.
- To check CI selection, pipe the branch diff through the selector with
  `git diff --name-only -z origin/main...HEAD | bash .github/ci/select-tests.sh --by-path`.
  Guides, aliases, the ledger and `RESEARCH.md` should select only
  `python_unit`.
- To verify local routing for an isolated guide edit, run
  `uv run --no-sync python -m pytest tests/infra/test_verify_plan.py -k context_docs -q`.
  The tests check that the edit selects only `tests/infra/test_context_docs.py`
  and skips the native extension build.
- To query the ledger the way an experiment author would, run the command in
  `docs/experiments.md#experiment-ledger` as written. Then check that the
  `PR #n` references still point at open PRs.
