Read when the change touches local verification or worktree build seeding (`scripts/verify_plan.py`, `scripts/card_tests.py`, `scripts/bench_card_rebuild.py`, `docs/development.md#verify-a-diff-locally`).

- Fresh checkout: `git worktree add --detach ../manabot.qa-<x> HEAD` from a
  manabot checkout runs the Machine's Loopflow `post-checkout` hook (about
  1 s). Check `managym/target/.loopflow-seed` names `"target": "managym/target"`
  and `uv run --no-project python "$(git rev-parse --git-path
  hooks/loopflow-build-cache.py)" status` prints a matching `seed` line. A seed
  under root `target/` is the old hook and Cargo never reads it.
- Card edit to passing test: change one line in `managym/cards/src/tla.rs`,
  then `uv run --no-sync python scripts/verify_plan.py plan --base HEAD` (one
  nextest invocation over `--test tla`) and `run --base HEAD`. No `.venv` is
  needed for a Rust-only plan. On 2026-12-02 at load 4–6 the first run took
  46.5 s (every workspace crate recompiles once because checkout renews mtimes;
  the seed supplies third-party units) and a second edit 38.4 s (only
  `managym-cards-tla` and its dependants). One TLA replay test takes 16 s.
- Break it: change `Effect::gain_life(2)` in `aang_s_journey` to 3. The run
  exits 100 naming `aangs_journey_finds_a_basic_land_and_kicked_also_a_shrine`
  and `.cache/verify-plan.json` stays absent.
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
