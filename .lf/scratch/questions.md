# MTG-452 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep `manabot/verify/text_observation.py` in place rather than moving its helpers to `tests/fixtures/`.**
   - Probe found 5 surviving production modules (`manabot/belief/demo.py`, `manabot/verify/{action_cases,decision_memory,representation,trigger_order}.py`), `scripts/pinned_pilot.py`, 3 active experiments (`experiments/{deck_belief,hand_belief,scene_mode_binding}.py`), `tests/env/test_skip_forced_decisions.py`, and 81 test files importing from `manabot.verify.text_observation`. Production modules and scripts cannot import from `tests/fixtures/`. Keeping `manabot/verify/text_observation.py` intact preserves those production callers and the LLM text-observation representation proof without churning 81 test files.
   - Alternative passed over: split the 65-line root helpers into a new `manabot/env/roots.py` and move only `run_demo` into `tests/`.

2. **Use `etude.eval.tournament.evaluating` + `etude.eval.query.statsdb` (with `--extra evaluation` in `.github/workflows/baseline.yml`) for `recipes/baseline.py` / `verify/learning_regression.py` and `manabot/eval/run.py`.**
   - Probe confirmed `etude-sdk` uses `duckdb` (`extra == 'eval'`) as its sole table query layer (`statsdb`) and does not depend on `pyarrow`. Adding `--extra evaluation` to `baseline.yml` matches `manabot-integration.yml` and `card-evaluation.yml`, avoiding a custom Parquet reader or a second storage layer in Manabot, and requiring no Etude PR.
   - Alternative passed over: write a custom Parquet/JSON reader beside Etude to avoid DuckDB in `baseline.yml`.

3. **Name the standalone arbitrary-matchup Etude runner `manabot/eval/run.py` (avoiding filename collision with `manabot/sim/matchup.py`).**
   - Supports arbitrary two-player matchups (checkpoint vs checkpoint, checkpoint vs heuristic/random/scripted_greedy, code vs code) on `AuthoredMatchup`, `DeckMatchup`, or default Allies/Lessons through Etude `evaluating(..., resume=True)` + `manabot/eval/workers.py::eval_workers`, with its own compute envelope (`etude-policy-<precision>-auto-v1`) and result contract while preserving historical `policy-cpu-one-thread-one-pass` receipts untouched.
   - Alternative passed over: adding a `manabot eval` subcommand to `manabot/cli.py` (can still be added as a thin wrapper if desired without duplicating logic).

4. **Stabilize resumed-tournament checkpoint keys by seating checkpoints via `checkpoint_player(ref)` (checkpoint bytes/address + minimal semantic seat options) and excluding `world`, `writer_revision`, and `stored_programs` from `PlayerRegistration.identity_sha256`.**
   - Probe of `etude.eval.records.CheckpointPlayer.key` confirmed it hashes `f"checkpoint:{self.checkpoint.key}"` + `self.config`. Previously `card_evaluation.py` and `benchmark.py` stuffed a serialized `PlayerRegistration` (carrying `writer_revision` and `stored_programs`) into `CheckpointPlayer.config`, causing resumed tournaments across revisions to re-hash participants and replay completed matches. Removing mutable producer metadata from `CheckpointPlayer.config` and `PlayerRegistration.identity_sha256` makes checkpoint identity follow the checkpoint bytes.
   - Alternative passed over: keeping `PlayerRegistration` inside `CheckpointPlayer.config` with an allowlist of stripped fields.

5. **Replace `eval/pairing.py::play_pairing` with a 1-match delegation to `eval/vector.py::play_pairings` and zero per-deal `/dev/shm` scratch files.**
   - Probe timed `tests/eval/test_pairing_play.py::test_pairing_plays_native_disclosure_and_blanked_checkpoint[open-False-None]` at 11.28s on M4 Max (42.37s total for the file) due to serial scalar `play_cell`, per-decision fsynced capture journals, `recorded_viewer_frame`, `audit_view` SHA-256 hashing, and `/dev/shm` → disk copytree. Running all 4 legs concurrently in one `RecordedVectorEnv` and settling in-memory via `managym.replay.walk` eliminates both the disk I/O and the CI 60s wall-clock race (MTG-401 #2).

6. **Spell the card-page and CLI play/draw filter as `Seat` / `seats` / `--seat` (`card_page.py`, `cards.py`).**
   - Aligns with `game_seat` in evaluation tables (MTG-401 #4) with `"play"` ("On the play") / `"draw"` ("On the draw") options and `"Play and draw"` all-seats label.
   - Alternative passed over: exposing numeric `0`/`1` labels in the UI dropdown.

7. **MTG-401 #3 test status on `main`:**
   - Probe confirmed `tests/sim/test_puct_compatibility.py` and `tests/sim/test_conditional_search.py` already pass on `main` (25 passed in 23.62s) and already run in CI (`manabot-integration.yml` `sim` group). `test_puct_compatibility.py` still uses `sim/native_game.py` and `sim/evaluation_records.py`, so Pass 2 migrates its replay check onto `ScalarCapture` + `managym.replay.walk`.
   - `tests/verify/test_learning_regression.py` was explicitly ignored in `manabot-integration.yml` (`experiment` group) because its 16 serial scalar games were slow; Pass 2 migrates `report_recipe` to vectorized Etude play and un-ignores `test_learning_regression.py` in `manabot-integration.yml`.

8. **Preserve `experiments/evaluation_statistics_cost.py` as an archival reference script (not imported by any test or workflow) while deleting `experiments/report_prototype/` and `scripts/verify-eval-performance-report{,.mjs}`.**
   - `experiments/report_prototype/` is the sole consumer of `manabot/reports/{inference,evaluation}.py` and is explicitly called out for removal alongside those modules and the `Evaluation Perf report proof` CI step.
   - `experiments/evaluation_statistics_cost.py` compares historical commits `de878234`/`5af8490a` and is not imported anywhere; leaving it out of CI avoids rewriting historical benchmark prose while keeping `experiments/` clean of broken active scripts. (If `test_module_hygiene.py` scans `experiments/`, it only collects edges from `experiments/` to `manabot/`, so archival scripts never cause false positives.)

9. **Tag `manabot/managym/__init__.py` with `# compatibility: remove in 0.4.0 (manabot.managym engine alias)` and enforce deadline markers in `tests/infra/test_module_hygiene.py`.**
   - Matches existing `0.4.0` markers verified by `tests/infra/test_release.py::test_compatibility_removal_deadlines`.
