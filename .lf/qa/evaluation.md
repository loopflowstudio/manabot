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
- Mark new source files with `git add -N <path>` and stage any source deletions before evaluation fixtures fingerprint tracked files.

## Throughput and precision checks

- Benchmark batched evaluation throughput with `experiments/eval_throughput.py`, comparing arms with prior wins enabled and matching `recommended_eval_precision` (selecting reference float32 explicitly for parity checks).
- Confirm all played games pass background Command replay verification and inspect `performance.json` rather than summing overlapping phase timers.

## Search and worker isolation

- For search parity, compare `scripts/bench_local_update.py --reference main --worlds 4 16`. Compact receipts omit scalar session audits, so compare them only when both sides retained them. Compare actions and the first differing digest index before calling digest drift a search regression.
- When interrupting local multi-worker evaluation, send `SIGINT` to the Python driver PID (not an outer `uv` wrapper) and confirm no orphan `ChildProcess` workers remain.

## State re-injection and value lens

- Run the [local handoff smoke](../../experiments/reports/state_reinjection.md#local-handoff-smoke) to exercise restart training, raw checkpoint export, and value-lens capture and scoring. Gray Ogre mirrors can produce no contested roots. On the same CPU checkpoint, `score --self-rollouts` should reproduce the parent table.
- To check the Etude report layout, train the `parent-u400` job with the CPU fixture in an isolated track, then run `etude report experiments/state_reinjection.py --source <track> --out <html>`. Without evals, the training panels appear below the unplayed-seating notes.
