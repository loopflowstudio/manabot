# Experiment agent guide

Read [experiment practice](../docs/experiments.md) and the [Etude declarations guide](README.md#etude-experiment-files) before planning a run.

### Experiments

- Experiments produce knowledge for future trials and move the standing recipe
  forward. Check the [experiment ledger](ledger.tsv) before designing a trial.
  Put evidence in the report and update the ledger with each tested lever's
  current standing. Integrate verified wins into the applicable default.
  [Ledger fields and verdicts](../docs/experiments.md#experiment-ledger)
- Etude's launcher-backed smoke training can publish Git source refs. For a
  local smoke that needs no GitHub publication, run `uv run etude train` with
  the job's smoke config in a temporary `ETUDE_TRACK_DIR`, then pass that
  directory to `uv run etude smoke --step eval --step report --source`.
  With `--job`, `--config` overlays the full job settings. Include smoke
  overrides that serialization omits at their defaults, such as `workers=1`.
- Local Etude training evaluates a job's entry point with `runpy`. When a timing
  job starts child recipes, resolve the child config and runner by import so
  the generated recipe can import both by module name.
- Keep timed Etude benchmark work files outside the run root. Etude's courier
  scans siblings of `out/` too. Publish cell receipts after timed work so
  compiler-cache and checkpoint uploads cannot compete with training.
- With the Etude 0.5.3 launcher, omit `--source` when the launch target
  specifies a single delivery bucket. The launcher then lists only the selected
  experiment. An explicit bucket source scans all experiments in that bucket.
- Etude groups compatible evaluation declarations into one machine job even
  when their time or cost caps differ. The search ladder marks the matchup in
  its worker environment to give each shard its own slot. Read all resulting
  launch IDs together when pairing the strength anchors.
- Base training, learnability and performance trials on `experiments/tla_frontier.py`
  and its model sizes. TLA games are comparable to Elemental in size and length.
  When a recipe chooses a new architecture, call
  `validate_training_model` to enforce attention head widths divisible by 8.
  Frozen recipes and checkpoint readers must still accept their original widths.
- Benchmark evaluation speedups with prior wins enabled in both arms. Use
  `recommended_eval_precision` for automatic selection. MLX and bf16-capable CUDA
  share the `BF16_MIN_HIDDEN_DIM` floor (160), and CUDA also requires aligned
  attention heads. Make verified gains the default for runs and benchmarks after
  checking game behavior on that backend and workload. Select reference modes
  explicitly for parity checks.
- Etude report curves average runs within a job. For a per-seed readout,
  select that seed's fixed checkpoint seatings in its own panel and declare
  `Seating(seeds="one")`; otherwise other seeds can make the curve a gap.
- Every experiment publishes its report in a PR for human review and lands
  it on `main` through `deliver`. Exploratory runs need no prediction or
  protocol. For a finding about a method or playing strength, commit the
  report's opening paragraph before scoring. Give the question, numeric
  prediction, refuting result and cost cap. When unsure, treat a run as exploratory.
- The freeze is the commit and Etude run ID. Changes keeping the question
  (capacity, crash fix, device, retry) are dated lines in the report, never new
  protocol versions. A scoring-source edit after sync changes the held
  environment even if it only changes a comment. To extend a matched
  calibration, declare new stages from the exact source recovered with
  `etude source <held-run>` and check the environment before submission.
  If reusing an environment installed editable from another checkout, run
  `uv run --no-sync python -m etude` in the recovered checkout so its source
  takes precedence over the editable install.
  Record the launcher's cost once; never reconstruct bills, reserves or
  settlements.
- Experiments costing at most USD25 launch under `--max-usd`; higher caps need
  approval first. Rental admission includes the on-demand startup allowance
  beyond `Job.max_hours`; size job and experiment caps for the whole window (a
  price offer does not guarantee provider capacity).
- Each experiment is `experiments/<name>.py` at a commit with
  `experiments/reports/<name>.md`—no per-experiment protocol doc, serialized
  regime, digest check or schedule test suite. Put reusable machinery in
  `manabot/` or Etude. Keep paired deals, replay verification, checkpoint
  compatibility and training seeds as the unit of evidence.

### Checks and evidence

- Frozen experiment scheduling/analysis tests use an explicit compatible-world
  fixture for synthetic outcomes, with separate real-runtime rejection tests.
  Pin declared input capacities rather than inheriting fresh defaults; never
  rebind frozen protocols or run games/training under the fixture identity.
- Experiment results under `experiments/data/` live in the artifact store. Before
  committing new results or merging a branch that tracked them, publish their
  bytes with `uv run --extra artifacts python -m manabot.data publish <path>`,
  commit `experiments/data.manifest.json`, and remove git tracking while retaining
  the local files. Verify with
  `uv run --extra dev pytest tests/infra/test_experiment_data_untracked.py -q`.
