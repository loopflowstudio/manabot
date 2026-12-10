Read when CI fails, a test fails locally, or the change touches CI or test timing (`.github/`).

- Tests that fail locally may fail on the base too. Classify them by running
  the base tree's own tests with this checkout's interpreter: from the base
  worktree, `PYTHONPATH=<worktree> <checkout>/.venv/bin/python -m pytest <files>`
  (print `managym.__file__` and `manabot.__file__` first). Viewer JSON changes
  need a per-decision base comparison of `semantic_observation_json(v)` for
  both seats and `search_witness_json()`: these bytes bind Academy frames,
  decision captures and search witnesses, and retained fixtures rarely cover
  live history.
- CI's Rust job stops at the first failing test, so a red run names one
  failure and hides the rest. Before declaring it fixed, run the workspace
  locally in debug with `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path
  managym/Cargo.toml --workspace --test-threads 2 --no-fail-fast` (about
  100 s of tests after the build). `gh run view <run> --log-failed | grep -E
  "FAIL \[|panicked at"` lists each earlier run's first failure.
- CI workflow or test-timing changes: the user surface is hosted CI on the
  pushed branch: `gh workflow run ci.yml --ref <branch>`. Read job and step
  timestamps with `gh run view <id> --json jobs`; read logs with
  `gh run view <id> --job <job-id> --log`. Compare install time with peers in
  the same run and inspect dependency logs for unexpected downloads.
  See `docs/development.md` (Job time) for the budget.
- PR CI failures while the run is still in progress: `gh run view --log-failed`
  refuses; read `gh api --allow-escape-sequences
  repos/loopflowstudio/manabot/actions/jobs/<job-id>/logs` and grep `^FAILED`.
  Check the PR's checks before QA ends; tests elsewhere in the tree can still
  assert the behavior the change replaced.
- Once a CI run has finished, `gh run view <run> --job <job-id> --log-failed`
  gives the pytest summary. CI names test directories in
  `.github/workflows/manabot-integration.yml` and `academy-integration.yml`;
  `tests/infra/test_ci_selection.py` fails when a `tests/**/test_*.py` file is
  outside every workflow.
- CI has no R2 secrets, so `experiment_data`-marked tests skip there. A test
  that passes locally can still fail CI because the bytes already sit in
  `experiments/data/`. Reproduce CI by moving the named paths aside and running
  with `MANABOT_DATA_CACHE=<empty .runs dir>`: the test must report `SKIPPED
  ... needs experiment data`, not error. Restore the files afterwards.
- Job selection: drive `.github/ci/select-tests.sh` as `ci.yml` does, with
  NUL-delimited paths on stdin:
  `printf '%s\0' tests/belief/test_tracker.py | bash .github/ci/select-tests.sh | grep =true`.
  Empty input selects every job; `--only <job>` rejects an unknown name with
  exit 1. `test_all_test_files_are_covered_by_ci_workflows` checks that each
  test file's selected jobs include a workflow that runs it.
- Judge Q&A closure: `test_real_catalog_judge_qa_ledger_is_closed` runs
  `judge_qa_census.py check` offline on the real checkout. Probe by deleting one
  line of `managym/tests/fixtures/judge_qa.jsonl`; the failure must list
  `missing ledger rows: 1` and the question URL. Restore the file afterwards.
- A float comparison that fails only on some runners or after a card-set PR is
  often a weight draw: adding catalog rows re-rolls seeded test models. Replay
  other draws with a `-p` plugin under `.runs/` that wraps `torch.manual_seed`
  to add an offset, and run the base and HEAD test on the same offsets.
- CI's `Training tests` job runs locally with its command from
  `manabot-integration.yml` and `-n 4`; add `--with boto3` to `uv run` when the
  checkout lacks it.
