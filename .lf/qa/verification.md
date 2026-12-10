Read when the change touches local verification or worktree build seeding (`scripts/verify_plan.py`, `scripts/card_tests.py`, `scripts/bench_card_rebuild.py`, `docs/development.md#verify-a-diff-locally`).

- Fresh checkout: `git worktree add --detach ../manabot.qa-<x> HEAD` from a
  manabot checkout runs the Machine's Loopflow `post-checkout` hook (about
  1 s). Check `managym/target/.loopflow-seed` names `"target": "managym/target"`
  and `uv run --no-project python "$(git rev-parse --git-path
  hooks/loopflow-build-cache.py)" status` prints a matching `seed` line. A seed
  under root `target/` is the old hook and Cargo never reads it.
- Card edit to passing test: change one line in `managym/cards/data/tla.json`,
  then `uv run --no-sync python scripts/verify_plan.py plan --base HEAD` (one
  nextest invocation over `--test tla`) and `run --base HEAD`. No `.venv` is
  needed for a Rust-only plan. The edit reruns `managym-cards`'s `build.rs`
  and rebuilds `managym-cards` and its dependants while `managym-state`,
  `managym-engine`, and `managym-test-support` stay fresh.
- Break it: change `"amount": 2` in `tla.aang_s_journey`'s `GainLife` effect to
  `3`. The run exits 100 naming
  `aangs_journey_finds_a_basic_land_and_kicked_also_a_shrine` and
  `.cache/verify-plan.json` stays absent.
- Card authoring mistakes: in a data file try a trailing comma, a `//` comment,
  a misspelled `effect` and a duplicate `key`. `cargo build -p managym-cards`
  (from `managym/`) must fail naming the file and the card or line. Append a
  card at the end of the array, run the format command in
  `managym/cards/AGENTS.md`, and check it moved to its sorted place.
- Python route in a fresh checkout: prepare with `uv sync --locked --python
  3.13 --extra dev --extra artifacts --extra play --no-install-package managym`
  (a plain sync builds the engine in release, which the verifier then rebuilds
  in dev). Without it the verifier stops before building and prints that
  command. A comment in `manabot/policy/readings.py` selects four Python files;
  the dev wheel build and 218 tests took 61 s.
- Inputs: `--base <unknown>` prints `'<rev>' names no commit`; a clean tree or
  a CSS-only diff prints "No local checks selected." plus each path's CI jobs
  and exits 0 with no receipt.
- Remove the QA worktree with `git worktree remove --force` when done.
