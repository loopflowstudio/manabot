# Experiment agent guide

Read [experiment practice](../docs/experiments.md) and [Etude experiment files](README.md#etude-experiment-files) before planning a run.

- **Close the loop into defaults:** Check [ledger.tsv](ledger.tsv) before designing a trial, record evidence in `experiments/reports/<name>.md`, update the ledger verdict, and integrate verified wins directly into the applicable code default, recipe, or template (hardware, hyperparameters, precision, or workflow) so future runs inherit them automatically.
- **Default training GPUs:** For new `tla-v3` rentals, default to packed **RunPod L40S** (`4–6` slots, best games/$: `47.0k–49.5k g/$` at `$1.09/hr`) or **RunPod RTX PRO 6000 Blackwell / G4** (`6–8` slots, best games/hr: `114.5k–118.8k g/h`, `42.5k–44.2k g/$` at `$2.69/hr`). Do not rent L4 unless reproducing an earlier L4 control ([GPU packing benchmark](reports/gpu_packing_bench.md)).
- **Template-first:** Copy the canonical 65-line `experiments/tla_trial_template.py` for new TLA trophy (`tla-v3`, `w384l8`) trials rather than copying legacy historical scripts like `tla_frontier.py`. Validate new training architectures with `validate_training_model` (attention head widths divisible by 8); frozen recipes keep their original widths.
- For local smoke without GitHub source-ref publication, run `uv run etude train` with the smoke config in a temporary `ETUDE_TRACK_DIR`, then `uv run etude smoke --step eval --step report --source`.
- Benchmark evaluation speedups with prior wins enabled in both arms via `recommended_eval_precision`; verify game behavior before making gains default and select reference modes explicitly for parity.
- Etude curves average across seeds; for per-seed readouts, put that seed's fixed seatings in its own panel with `Seating(seeds="one")`.
- Publish every experiment report in a PR and land via `deliver`. Exploratory runs need no prediction; for method/strength findings, commit the opening paragraph (question, numeric prediction, refuting result, cost cap) before scoring.
- The freeze is the commit and Etude run ID; record operational changes (capacity, crash fix, device, retry) as dated report lines, never new protocol versions. Record launcher cost once without reconstructing bills, reserves, or settlements.
- Launch `<=USD25` experiments under `--max-usd` (higher caps require approval first) and size caps for the on-demand startup allowance beyond `Job.max_hours`.
- Each experiment is `experiments/<name>.py` + `experiments/reports/<name>.md` only — no per-experiment protocol doc, serialized regime, digest check, or schedule test suite; put reusable machinery in `manabot/` or Etude.
- Frozen experiment tests use an explicit compatible-world fixture for synthetic outcomes plus separate real-runtime rejection tests, pin declared input capacities, and never rebind frozen protocols or run games/training under fixture identity.
