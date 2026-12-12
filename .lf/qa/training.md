# Training QA guide

## Local smoke without GitHub publication

- Run a bounded local training smoke inside an ignored `.runs/` track directory:
  ```sh
  ETUDE_TRACK_DIR=.runs/qa-track uv run --no-sync etude train experiments/<name>.py --job <job> --config '{"device":"cpu","updates":1,"streams":2,"workers":1}'
  ETUDE_TRACK_DIR=.runs/qa-track uv run --no-sync etude smoke experiments/<name>.py --step eval --step report --source .runs/qa-track
  ```
- Training uses Torch (CPU, MPS, CUDA). MLX is inference only. Test exact continuation on CPU and use the evaluation throughput fixture to compare Metal scoring.
- Never run full recipe-size self-play (`streams=256`, `w384l8`) on the laptop — scale down streams/width or use a rented GPU (see root `AGENTS.md` host safety rule).

- Scene graph-budget splits: local boards rarely reach `32,768` nodes. Through the real CLI, put a `sitecustomize.py` under `.runs/` on `PYTHONPATH` that lowers `Learner.__init__.__kwdefaults__["execution_nodes"]` (to ~600) and counts `Learner.accumulate` calls, then compare raw policy files against an unpatched run with the same config and `threads=1`; weights agree to ~1e-7.

- The default `tla_trophy` recipe is Scene `w384l12`: the CPU smoke config peaks at 15–18 GB RSS, over a 16 GB host. Narrow `scene=` in a `.runs/` recipe there.
- Run local smokes without `doppler run`: Etude Server credentials publish them to server.etude.gg. A cached corpus needs no secrets.
- Prove a Scene path is v11-free with a `sitecustomize.py` on `PYTHONPATH` that raises on `DeprecationWarning` matching `(?s).*removed in 0\.4\.0`. The v11 hosted default then lists as unavailable; that is the filter.
- Curriculum features (deck schedules, cohort telemetry, progress probe) run locally by wrapping `tests.fixtures.scheduled_self_play.self_play_settings("scene")` in an experiment file under `.runs/`, with `PYTHONPATH=$PWD`.
- Compare policy files between runs tensor by tensor: safetensors metadata carries the run name and `training_seconds`, so bytes always differ.

## Throughput and update benchmarking

- Measure matched single-host updates with `scripts/bench_training_update.py`:
  ```sh
  uv run --no-sync python scripts/bench_training_update.py --streams 4 --updates 2 --json .runs/bench.json
  ```
- Compare candidate vs base on the same machine, interleaving runs and checking raw/EMA weight, optimizer, and game digests.

## Interrupt, resume, and continuation checks

- To test real `SIGINT` / resume handling, spawn the Python training process under a pty (`pty.fork()` or direct subprocess, not `nohup`), send `SIGINT` to the Python PID (not a `uv` wrapper), then rerun with `--resume` and verify `attempts/<start_update>.json`, `config.json`, `Counts.inputs_sha256`, and `out/inputs/` companions match.
- Verify standalone checkpoint reload without `manabot.training` by importing and loading in a fresh subprocess with `manabot.training` blocked in `sys.meta_path`.

## Base-vs-HEAD comparison without dirtying the checkout

- Use an isolated Loopflow checkout for the base and keep the two builds sequential.
- Run `uv run --no-sync python -m pytest` from the repo root so checkout Python sources shadow any installed wheel; check `managym._managym.__file__` to confirm the freshly built `.so` is loaded rather than a stale base binary.
