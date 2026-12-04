# Evaluation QA guide

## Local evaluation and replay smoke

- Run local evaluation inside isolated `.runs/` directories and pre-create `ETUDE_OUTPUT_DIR` when writing replays:
  ```sh
  mkdir -p .runs/eval-out .runs/eval-track
  ETUDE_TRACK_DIR=.runs/eval-track ETUDE_OUTPUT_DIR=.runs/eval-out \
    uv run --no-sync etude eval experiments/<name>.py --source .runs/eval-track
  ETUDE_TRACK_DIR=.runs/eval-track \
    uv run --no-sync etude report experiments/<name>.py --source .runs/eval-track
  ```
- Keep a study-specific `ETUDE_TRACK_DIR` whenever a smoke tournament shares a name with a full tournament.
- Mark new source files with `git add -N <path>` before running any local evaluation fixture that fingerprints tracked files.

## Throughput and precision checks

- Benchmark batched evaluation throughput with `experiments/eval_throughput.py`, comparing arms with prior wins enabled and matching `recommended_eval_precision` (selecting reference float32 explicitly for parity checks).
- Confirm all played games pass background Command replay verification and inspect `performance.json` rather than summing overlapping phase timers.

## Offline inference reports and worker isolation

- Verify offline LLM receipt readers stay Torch-free and engine-free:
  - Unit check: `uv run --no-sync python -m pytest tests/eval/test_inference_receipts.py -q`
  - End-to-end Perf proof: `./scripts/verify-eval-performance-report`
- When interrupting local multi-worker evaluation, send `SIGINT` to the Python driver PID (not an outer `uv` wrapper) and confirm no orphan `ChildProcess` workers remain.
