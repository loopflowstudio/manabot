Read when the change touches training (`manabot/training`, recipes, models, backends, collection or decision memory).

- Model or training-path changes: use `uv run etude train manabot/recipes/local.py`
  for the local CPU smoke. Inspect update rows for per-phase collection and
  learning seconds: `etude.train.read.read(<home>/track, <experiment>,
  <run>).points(metric, clock="updates")` (`.metrics()` lists names). To try a
  learning field the recipe does not expose, copy `local.py` into `.runs/`
  with config fields that `model_copy` `settings(config).learning`; such a
  single-job file refuses `--seed` other than 0. When saved training state gains a field, check that
  emitted `coordinates/` values are scalar numbers. When adjusting input or
  embedding scales, perturb the feature at initialization and measure the
  resulting change in the full object token with its usual streams enabled.
  For installed-wheel QA, `scripts/release/smoke.py` trains one policy on the native
  lethal-target root through `etude train`, reloads its
  `out/policies/00000002-raw.safetensors`, and discovers that exact path
  through `managym.academy.bots`. Run from outside the checkout with
  `uv run --no-project --python <venv>/bin/python <script>`. Play
  checkpoints with `uv run manabot sim --hero-deck-file <f> --villain-deck-file
  <f> --set sim.hero=<checkpoint.safetensors>
  --set sim.villain=<checkpoint.safetensors> --set sim.num_games=10 --set sim.num_threads=1`. The deck files must equal the
  checkpoint's `world_binding["setups"]`, written as `N Name` lines with a
  `Sideboard` section, because the default sim match is refused. With
  `sim.num_threads=1`, fixed seeds make equal win, timeout and mean-step
  counts a check that every sampled action matched; with two threads the
  games share Torch's RNG and differ run to run. On a loaded laptop prefix
  `OMP_NUM_THREADS=1`: one 453-decision game took 27.8 s with Torch's default
  thread pool at load ~48 and 3.9 s with one thread. Sim
  logs a model failure as `Error getting action`, plays a random move and
  still prints win rates: count those lines before trusting a result. The
  regime's decks are `run.json` `regime.match` (`hero_deck`, `hero_sideboard`).
- MLX backend (`manabot.backends.mlx`, Apple Silicon with the `mlx` extra only):
  run it on the Mac that owns the measurement, not on a shared laptop. The
  published `experiments/data/mlx_pilot/capture/initial.pt` is now refused by
  the parity CLI's world binding (written at `b62ac3127`). Make a current
  capture instead with `manabot.backends.torch.capture.capture(out, regime,
  seed, experiment=...)`, using the regime of
  `tests/model/test_backend_capture.py` with `hidden_dim=384`,
  `attention_layers=8`, `num_attention_heads=8`, 8 streams and 32 transitions
  (about 2 minutes on CPU; `hidden_dim=64` takes 20 s). Convert its
  `initial.pt` with `uv run python -m manabot.backends.convert`, load it with
  `resolve("mlx").load_policy` and step a `VectorEnv` with `MatchConfig(world=WORLD_SETUP)`,
  preparing each batch with `policy.prepare(obs, inference=True)` and evaluating
  with `policy.evaluate` (logits `[B,A]`, values `[B]`); untrained-policy argmax
  differences are exact ties. `uv run python -m manabot.backends.parity <initial.pt>
  --capture <capture dir> --backend mlx --precision <dtype> --minibatches 4`
  takes seconds; `--json` keeps per-minibatch `loss_torch`/`loss_backend`, which
  show when a relative-loss failure comes from a near-zero loss.
- Tracked MLX training (baseline, local, Elemental with `backend: "mlx"`):
  `uv run --extra mlx etude train manabot/recipes/local.py --config
  '{"backend":"mlx","device":"mps"}' --until updates=1` takes about 11 s on an
  M4 Max under load, then `--resume --until updates=2`; Elemental with
  `{"updates": 2, "streams": 4, "backend": "mlx", "device": "mps"}` about 27 s.
  Cross-read every `out/policies/*.safetensors` of a Torch and an MLX run on
  both `resolve("torch")` and `resolve("mlx", precision="float32")`: encode a
  scalar `managym.Env` observation with `encode_policy_batch(space, [raw])`
  and prepare that batch. Agreement was below 1e-7 on 153 decisions. Seat an MLX-written
  Elemental policy in Academy with `--policy`, `--deck elemental_ur
  --opponent-deck elemental_gw`. For Ctrl-C on a pty, poll the master with
  `select` (the run prints nothing between "local" and its end, so a blocking
  read never sends `\x03`). `manabot training-report` hides `local` runs
  (kind `smoke`) until "Include labeled benchmarks…" is checked.
  No shipped recipe exposes `precision`. For bf16 MLX, subclass `LocalConfig`
  in a `.runs/` recipe with `precision` (and optional `pretrained`) fields and
  `model_copy` them into `settings(config)`. bf16 needs MPS, and `SelfPlay`
  refuses it on CPU inside `track`. A resume with a changed precision must
  refuse with `run_identity_conflict`. Read `execution/precision` from the
  run's `metrics/*.permanent.json` labels.
  Exact MLX recovery: on `device: "cpu"`, Ctrl-C a `--until updates=6` run on a
  pty, `--resume`, and compare `out/policies/00000006-*.safetensors` tensor
  bytes with an uninterrupted run in another `ETUDE_HOME`: they are identical.
  `--until updates=1` then `--resume --until updates=3` is a quicker version of
  the same check. On `mps` two uninterrupted runs already differ in most tensors
  after one update, so only CPU can show exact recovery. To reach a learner
  numerical incident, give the `.runs/` recipe a `learning` dict that
  `model_copy`s `settings(config).learning` and pass
  `{"learning_rate_min": 1e30, "learning_rate_max": 1e30, "epochs": 2}` with
  exact quota: both backends fail update 1 with `nonfinite_legal_logits`,
  write `batch/*` and `minibatch_*` evidence, report `rejected_steps: 1`, and
  keep the incident's weights finite (the accepted first step reaches 1e30).
  To reach a collection numerical incident through `etude train`, give a `.runs/` recipe a
  `pretrained` field: a NaN checkpoint is refused at load, but setting
  `value_head.5.weight` (or `policy_head.2.weight`) of an MLX-written
  `00000000-raw.safetensors` to 3e38 fails with `nonfinite_collection_values`
  (or `nonfinite_legal_logits` with `observation/*` tensors) under
  `out/numerical-incident/`. Do not name a `.runs/` script `mlx.py`: it shadows
  the package for scripts beside it. Etude keeps the save before the final
  update, so `out/state/` of a finished run may name an earlier update than
  its policies. Edit a seed in a copy's
  `continuation.json`; resume must refuse naming `continuation_sha256` and leave
  `out/` byte-identical. To block Torch for a CLI and its children, put a
  directory holding `torch/__init__.py` (`raise ImportError`) on `PYTHONPATH`.
  `manabot.eval.local --backend mlx` writes the same `request.json` as Torch
  but plays different games (each framework samples with its own RNG);
  `--status`/`--continue` take the `panel` directory. Per-game `decisions`,
  `game_seconds` and candidate `latency` are in `<out>/panel/rows.json`; a
  game that ran out of time names "game wall-clock budget exhausted" in
  `panel/failures/`. Rules changes merged from main can lengthen a fixed deal's
  games past `tests/training/test_mlx_workflow.py`'s 90-second panels; measure
  deal lengths that way before raising a budget. Rebuild the extension after
  such a merge: saves written before an appended input column refuse `--resume`
  by naming the changed readings, which is correct.
- MLX architectures, PPO and belief samplers: the two `experiments/belief.py`
  commands in `manabot/backends/mlx.md` take about 10 s and 25 s with Torch
  blocked. Compare the job's `out/belief.safetensors` across backends with
  `load_belief_sampler` on the rows of its own `out/histories.json`
  (`read_dataset`; targets are `example.target_hand`); 64 rows agreed below
  2e-7 in both directions. `python -m manabot.reports.belief` needs
  `--training-dataset` as well as `--dataset`, `--checkpoint` and
  `--checkpoint-sha256`. For non-default models, copy a single-job recipe
  into `.runs/` that builds `SelfPlay` over `gray_ogre_match()` with
  `batch_closure="exact-quota"`, `transitions=16` and `updates=1` (10–20 s an
  arm). Decision memory needs `policy_film`, a catalog `world`, no
  `recent_events`, explicit `collection_rows`/`bootstrap_rows`/`learner_rows`
  and record capacity for the match: 128 `max_decision_records` suits Gray
  Ogre, while a baseline TLA game passed 128 and ran with 1024. Warm-start
  with `pretrained=<control policy>`. Torch `live_tokens` off CUDA must refuse
  with "live tokens require CUDA on the torch backend" before a run exists.
  `manabot.eval.local` plays its own match, so a Gray Ogre policy is refused
  with "checkpoint setup differs from the execution match"; train on the
  baseline match (`fresh_iteration` over `baseline.settings`) to evaluate.
- Files from before a change: `git worktree add --detach .runs/base-wt
  <merge-base>`, copy the built `managym/_managym.*.so` in when Rust is
  unchanged, and run `PYTHONPATH=$PWD ../../.venv/bin/etude train …` from that
  directory. Without `PYTHONPATH` the editable install imports the current
  checkout and the files are not old (check `head -c 4`: a legacy sampler
  starts `PK`). Then `--resume` or load them from the checkout under test.
- `tests/training/test_mlx_workflow.py::test_mlx_local_evaluation_and_verification`
  fails with "paired arena evaluation incomplete or from other deals" when
  another workload shares the Mac: `panel/failures/` names "game wall-clock
  budget exhausted" and `rows.json` candidate `latency.p50` is 0.3–0.5 s
  against about 0.055 s on a quieter machine. Run the same test at the merge
  base before blaming the change; check `uptime` first.
- Training guide (`docs/training-loop.md`): run its example command verbatim
  (about 20 s on CPU), save and reload the policy as it says, call both
  maintained rules directly on a collected batch, and compare the tables'
  signatures with `inspect.signature`.
- Training recipes: run `uv run etude train manabot/recipes/local.py --experiment smoke`.
  Inspect `~/.etude/track/smoke/` (or `$ETUDE_HOME/track/smoke/`):
  `run.json`, logged rows, `out/state/current.json` and the save folder it
  names (`state.json` with the framework state files), and
  immutable `out/policies/`. A second new run with that name must refuse.
  For a planned stop, use a larger config update count with `--seconds 1`;
  expect exit 75, then `--experiment smoke --resume` to finish the same run. To extend a
  finished run, use `--experiment smoke --resume --until updates=N`; without a later target
  it must refuse. `etude continue --run RUN --until updates=N` makes a child
  run for a launched parent and leaves the first unchanged.
  Device and other recipe fields are passed with `--config JSON`; the seed
  is the run's `--seed`, not a config field. Check raw/EMA checkpoint tensors
  with matched small inputs. Fetch artifacts through Doppler without printing
  credentials. `manabot train`, its `--out` identity and `state.pt` are retired.
  After a train and a `--resume`, run `uv run --extra reports manabot
  training-report --source $ETUDE_HOME/track --out <f>.html` and read the
  page: learner transitions and transitions per active second must be numbers,
  not "unavailable" (they come from the loop's declared clocks). Screenshot it
  with the `academy/ui` Playwright script above (`npm ci` first in a fresh
  worktree). A run without a `training_seconds` clock, such as belief's
  sampler, honestly shows "unavailable" with four warnings.
  Set `ETUDE_HOME` to an ignored `.runs/` folder so QA runs stay out of
  `~/.etude`. `etude smoke experiments/elemental.py --keep --revision HEAD
  --updates 3200 --hours 11.9 --usd-per-run 9` trains for about 3 minutes, then
  evaluates for about 30 minutes on a laptop (600 one-game matches). A Python
  error in a game fails smoke eval within seconds, naming the error; only native
  failures become invalid rows, so still read the eval rows:
  `etude.eval.query.statsdb("elemental", "<kept>/track")`, then group `games`
  by `unit`, `valid` and `failure` (duckdb over
  `<kept>/track/elemental/*/blocks/*/games.parquet` also works; there is no
  pyarrow). The `failure` column is omitted when every value is null. Rerun only eval and report with
  `--step eval --step report --source <kept>/track`. That eval-only report has
  no training runs, so its heuristic panels stay empty; for the full picture,
  copy the training and eval run folders into one track and run
  `etude report experiments/elemental.py --source <it> --out <dir>`. Local eval
  evidence goes to `.runs/elemental/arena/<match-key>/attempt-*`; a retry adds
  an attempt beside earlier failed ones, so nothing needs deleting. To see a policy from `etude train` in Academy, start
  `./scripts/play` with the same `ETUDE_HOME`; discovery searches Etude's local
  track.
- TLA Limited decks (the MTG-282 pool corpus) overflow default observation
  capacities within a few dozen games; copy the `observation` block and the
  `game_errors` policy (`recover_capacity: true`) of
  `experiments/regimes/tla-frontier-c5fba4-w64.json`; `experiments/tla_frontier.py` trains that record on the current loop.
- To check combat metrics and their Etude panels, run the five-update
  `probe-demo` in [the training guide](../../docs/training.md#combat-probe) with
  `ETUDE_HOME` under `.runs/`. Read the update row with
  `updates_from_run(read(<home>/track, "probe-demo", "probe-demo"))`.
  Render it with `uv run etude report manabot/recipes/local.py
  --experiment probe-demo --source <home>/track --out <dir>`. Locate the
  attack and block panels by title when taking a Playwright screenshot.
  For chunk-size parity on the same positions and weights, run
  `tests/training/test_combat_probe.py`.
- Snapshot self-play (`SelfPlay.snapshot`, native slot loading): extract the
  `## Snapshot-aware self-play` recipe from `docs/training-loop.md` into a
  `.runs/` folder and run its three commands with `ETUDE_HOME` there (about
  30 s each on CPU), plus `--config '{"workers": 1}'` / `4` and
  `{"horizon": null, "record_games": 1, "statistics": true}`. Read
  `snapshot/starts`, `horizon_cuts`, `terminals` and `failed_branches` per
  update. With four streams the first group starts at update 3. Pair terminal
  game records and statistics by `(stream, seed, winner)` and check that the
  count matches `coordinates/games`. Walk the records to verify their final
  digests and check that branch interventions do not appear in the fresh
  game file. A saved opening replaced by a branch can reuse its seed.
  For returning users, copy a pre-change Etude home and resume the same
  recipe to a later update. A home written before any card-definition change
  since (`git log <rev>..HEAD -- managym/cards/src`) is refused by design:
  resume with `incompatible buffer <every changed buffer>; the card catalog
  changed since the run started`, and a warm start or `manabot sim` with
  `checkpoint content binding differs`; use a later home or build main's.
  After syncing main, rebuild the extension first: a stale `.so` hides the
  catalog change.
  Policy files differ in their `bc` metadata between runs, so compare tensor
  bytes (parse the safetensors header), not whole files. Compare saved recipes by `snapshot_id` and
  confirm that the prior policy file is byte-identical.
  For MLX, use the `mlx` extra and pass `"backend":"mlx"` to the recipe.
  Inspect `continuation.json` beside `learner.safetensors` in the current
  save. Its stream roots record which seed each slot will play after
  resuming. A zero-action `capture closed` row can name the saved opening
  of an interrupted attempt. Compare terminal rows to the completed-game
  counter.
  To journal a branch, poll the `vector-N.jsonl` evidence line and SIGKILL
  when a game's seed is older than the newest fresh seed (a branch keeps its
  root's seed). `--attempt` counts receipt lines; a change line raises
  `KeyError: 'attempt'`. The `docs/engine-python.md` batched example prints
  seeds 42/45 and `[42, 47]`.
- Training game journals (`diagnostics: detailed`): run `etude train manabot/recipes/local.py --experiment NAME --config '{"updates": 200, "diagnostics": "detailed"}'` from a supervised `Popen(start_new_session=True)`, poll `game-journals/operation.json` and `os.killpg(..., SIGKILL)` while `collection` is pending after update 1; copy `vector-N.jsonl` and replay it with `manabot.training.state.game_errors --attempt 1`. Kills land at `ready` boundaries; a pending native step is reachable only through the `os._exit` child fixtures. Compare on/off runs by safetensors tensor bytes (metadata differs by `run_id`; the dev venv has no `safetensors` package, so read the little-endian u64 header length, the JSON header and each tensor's `data_offsets` slice directly); `SelfPlay.workers=2` gives sharded files.
- Watchdog escalation and stand-down at `standard`: make a real slow step
  without load by pausing the run. Start `.venv/bin/etude train
  manabot/recipes/local.py` with `Popen(start_new_session=True)`. When
  `operation.json` shows `collection` pending at update ≥ 4, so the trailing
  rate exists, `os.killpg(pid, SIGSTOP)`. Wait 60–90 s, then send `SIGCONT`.
  The collection's rate falls below a quarter of trailing and writes an
  `escalate` row, snapshot and stacks. The next collection is journaled; the
  marker `sequence` jumps by hundreds as per-step markers appear, then the
  run writes a `stand_down` row. Afterwards the sequence grows by 2 per phase
  and `vector-0.jsonl` stops growing. For a stall, pass `"stall_seconds": 30`
  and pause longer than that. On a loaded laptop, learning alone can exceed
  30 s and escalate naturally. A journaled collection longer than
  `stall_seconds` does not stand down. Phase seconds are too noisy under load
  to show journaling overhead, so the marker sequence is the reliable signal.
  SIGKILL during the journaled collection to check that the snapshot and
  journal survive and replay.
- Ctrl-C a run as a terminal does: fork it on a pty (`pty.fork()`, then
  write `\x03` to the master). The first SIGINT is Etude's saved stop (exit
  75); a second is a hard interrupt. Without a tty, uv 0.9.22 forwards a
  process-group SIGINT to its child, which gets two and ends `failed` with no
  save, so `os.killpg` on `uv run etude …` does not show what a person sees.
  Signal `.venv/bin/etude` directly, or use the pty. A job started with `&`
  from a non-interactive shell ignores SIGINT.
- Training corpus and checkpoint ancestry: use a fresh ETUDE_HOME for
  `uv run --extra evaluation etude train manabot/recipes/local.py --config
  '{"statistics":true}' --until updates=1`. Resume with the same home and
  recipe, `--resume --until updates=2`, omitting the config. Use the guide
  in docs/evaluation.md on the resulting checkpoints and compare Island
  draws and choices with terminal records from
  `read_statistics(home / "track/local/out/statistics")` at capture update
  one less than the outcome update. For ancestry, train a one-update recipe
  in the same home with SelfPlay.pretrained set to the update-one policy in
  the parent's Etude checkpoint record. The child corpus should contain the
  parent's first update and the child's first update. Query historical
  frontier settings against the sealed run declaration as well as its counts.
  Run the guide as written: extract the four `python` blocks under
  "Querying the training corpus" with a regex and replace only the track
  root (and, to run every query on the file-form corpus, drop the three
  frontier `read` lines), so an import or query the guide no longer supports
  fails. The first block starts from a policy file,
  `<home>/track/<run>/out/policies/0000000N-raw.safetensors`; try each file a
  run wrote, a moved copy, a string path, a storage root without the run, and
  a file from an earlier pass's `.runs/` (older files record no experiment
  and take `experiment=`). For a consumer outside the
  checkout, build both wheels from the warm target
  (`uv run --extra play maturin build --release -i .venv/bin/python -m
  managym/Cargo.toml -o <dist>` and `uv build --wheel --package manabot -o
  <dist>`, under a minute), install the engine wheel plus
  `manabot[evaluation] @ file://<wheel>` in a `/tmp` venv with the CPU Torch
  index, and run the same script with `<venv>/bin/python -I` from `/tmp` on
  absolute storage paths. `<venv>/bin/etude train
  <site-packages>/manabot/recipes/local.py --until updates=1` trains there.
  An engine wheel built before a merge from main does not match the merged
  Python; rebuild it.
  `etude train <any file>.py` runs a recipe file from an ignored `.runs/`
  directory too, named by its stem: copy `manabot/recipes/local.py`'s `train`
  and `model_copy` the settings for a child run (`pretrained=<parent
  policies/0000000N-ema.safetensors>`, `match` with `decklists="closed"`), or
  rebuild `SelfPlay(**dump)` with `match=None`, a `UniformDecks(...,
  decklists="mixed")` deck source and `model.world = managym.WORLD_SETUP` for
  per-game disclosure. Runs written by an earlier commit of the same branch are
  returning data; read them again after a table rename.
- Collector changes: scripted environments in `tests/training`
  (`collector._env = ...` in `test_credit_assignment.py`,
  `test_two_seat_learning.py`, `test_game_errors.py`) stand in for the vector
  environment, so an attribute the collector newly reads fails there, not in
  the tests of the change. Run those files; CI does not run
  `test_game_errors.py`. Read a failed job while its run is still in progress
  with `gh api --allow-escape-sequences
  repos/<owner>/<repo>/actions/jobs/<job-id>/logs`.
- Snapshot-aware self-play (`SnapshotConfig`, `docs/training-loop.md#snapshot-aware-self-play`):
  extract the guide's `snapshot_recipe.py` block into `.runs/` and run its three
  commands verbatim with `ETUDE_HOME` there (about 25 s each on CPU). Read
  `snapshot/*`, `source_selection/<source>/*`, `decisions_per_game` and
  `optimizer_exposures` per update with `etude.train.read.read(...).points`;
  the bank is `extra.snapshot_bank` in `out/state/save-*/state.json`. With
  four streams and the guide's defaults the first group starts at update 3.
  Also try `{"horizon": null}`, `{"group_size": 1}`,
  `{"replay_fraction": 1.0, "fresh_floor": 0.0}` (fresh rates must be absent),
  `--seconds 8` then `--resume`, and a pty Ctrl-C. With `{"record_games": 1,
  "statistics": true}`, `read_records(Path(out / "games"))` (a `Path`, not a
  string) must hold only fresh games: a continuation's 15-action prefix
  replay is a defect, as is an empty `reset` record repeating a fresh seed
  (a four-stream Torch run through five updates retained 20 terminal
  recordings and 20 terminal statistics rows). `points(...)` returns
  `Points` with `.x`/`.y` arrays. Set `workers` on the documented recipe.
  Check startup refusals for `wdl_entropy` on a scalar critic or the default
  scorer for `action_value_spread` with a `.runs/` copy that changes
  `SnapshotConfig`. For a rejected cross-shard load, use
  `ShardedVectorEnv(2, 42, workers=2)` inside a detailed `CaptureScope`.
  After one legal step, request a fresh load on slot 0 and a fresh load
  with an empty setup on slot 1. Reopen both `vector-*.jsonl` files before
  retrying. Both should be ready with their committed prefixes, and the
  replacement should still use seeds 44 and 45.
- Decision memory in self-play (`ModelConfig.decision_memory`): the smallest
  real run is `tests/training/test_memory_self_play.py`'s `settings()`: Gray
  Ogre decks, the four `max_decision_*` capacities, and
  `SelfPlay.{collection,bootstrap,learner}_rows=2`. Train a
  `decision_memory="none"` control, then start a `"gru"` branch from its
  checkpoint with `SelfPlay.pretrained`; the branch's gates read 0.0 and its
  shared tensors equal the control's. A control without the log capacities is
  refused as a trunk. Test reliance by seating the same checkpoint with
  `config={"blank_decision_memory": True}` through `manabot.eval.pairing`.
  A scalar `managym.Env` captures no decision log unless built with
  `decision_memory=True` (manabot's `Env` sets it from `max_decision_records`);
  without it every batch's `decision_*` tables are empty and
  `batch.blank_decision_memory()` changes nothing. With it, a four-update GRU
  policy on Gray Ogre differed from its blanked log on 58 of 60 decisions
  (by about 1e-8, its gate still near zero).

  For a tracked run at a chosen device and precision, put that `SelfPlay`
  (with `device`, `precision` and `decision_memory` from a small pydantic
  config) in a `.runs/` recipe and run `etude train <recipe> --experiment
  <name> --config '{"device":"mps","precision":"bf16","updates":3}'` (about
  25 s on MPS; this exercises semantic-card and GRU-memory packed GRUs in
  collection and learning). Compare against the same recipe run from a
  merge-base worktree (`PYTHONPATH=$PWD ../../.venv/bin/etude train`):
  CPU float32 policies should be bit-identical, MPS float32 within 1e-6.
  Read `loss`, `gradient_norm` and `numerical/gradient_zero_tensors` with
  `read(track, exp, exp).points(m, clock="updates").y`. Deck files for
  `manabot sim` on Gray Ogre: `8 Mountain`/`8 Gray Ogre` and
  `8 Forest`/`8 Llanowar Elves`, each followed by an empty `Sideboard`.
  CUDA BF16 cannot be reached on the Mac: `MANABOT_REQUIRE_CUDA=1` makes the
  admission test fail with "CUDA admission requires a real CUDA device".
- Portable continuation and backend switching (`out/state/save-*/` with
  `learner.safetensors`, `sampling.safetensors`, `continuation.json`):
  `etude continue` needs a launched parent (on an `etude train` run it says
  "the launcher has no run"), and `--resume --config` with another backend
  refuses with `run_identity_conflict`. Emulate the launcher's continued child
  locally: copy the parent's `track/<exp>/out` to `track/<new>/out`, then
  `etude train manabot/recipes/local.py --experiment <new> --config
  '{"backend":"mlx","device":"mps"}' --until updates=N` (about 30 s). Read
  `run/sampling_reseeded` and `run/adam_steps_aligned` with
  `read(...).points(m, clock="updates")`: only the first resumed update has
  them (Torch→MLX on `local` showed 17 aligned clocks; MLX→Torch only the
  reseed). Save folders are numbered by save, not update: read `at` in
  `state.json`. For exactness, Ctrl-C a `--config '{"updates":4}'` run on a
  pty once `out/policies/00000002-raw.safetensors` exists (exit 75),
  `--resume`, and compare tensor bytes of `00000004-*.safetensors` with an
  uninterrupted run; only `bc.counts.training_seconds` differs. A legacy save
  holding `learner.pt` (written before portable saves) is refused on both Torch
  and MLX before model/reading diffing or tensor loading, pointing to manabot
  0.2.5 or warm-starting from the published policy, and leaves `out/`
  byte-identical. Real legacy saves to copy live in sibling checkouts'
  `.runs/` (`find ../manabot.* -path '*/.runs/*' -name learner.pt`); copy a
  `local` run's whole `ETUDE_HOME`, `--resume` it on Torch, and copy its `out/`
  into a new experiment with `{"backend":"mlx","device":"mps"}` for MLX.
  Their published policies predate the current card content, so warm-starting
  from them is refused for content drift; check the warm-start route with a
  `.runs/` recipe that sets `pretrained` to a current run's policy. A legacy
  belief sampler is a Torch zip: `torch.save` a current `belief.safetensors`'s
  tensors and metadata, then pass it and its SHA-256 to
  `python -m manabot.reports.belief` (the refusal is a traceback ending in the
  `ValueError`). Editing a seed in `continuation.json` must refuse naming that
  file and leave `out/` byte-identical (Etude marks the attempt `failed`).
- Torch MPS inference layout (`attention="bucketed_columns"`): run
  `uv run etude train manabot/recipes/local.py --config '{"device":"mps"}' --until updates=2`,
  then load the policy and its `ObservationSpace` with
  `resolve("torch").load_policy`, build a wide `ActorCritic` (for example
  `hidden_dim=384`, 8 heads) and play scalar `Env(Match(selected_match()), space,
  Reward(RewardConfig()))` games by CPU argmax, keeping each encoded decision.
  Encode 64 and 256 of them with `managym.encode_observation_batch` and compare CPU `prepare(rows,
  inference=True)`, MPS `prepare(rows, inference=True)` and the same MPS batch
  with `dataclasses.replace(batch, attention_columns=None)`. Choose moves with
  the trained policy and use the same wide model weights in each forward
  comparison. Compare legal logits and values within float32 tolerance and
  check that masked logits retain the illegal-action sentinel. Measure latency
  with alternating, warmed collection calls on a quiet machine.
- Downstream worker-process consumers (rollout pickling, `RolloutBatch.concatenate`,
  encoder shortcuts): extract `RyanSaxe/jace` at its audited commit outside the
  checkout, `uv sync --locked` it, then `uv pip install --reinstall --no-deps
  <built managym wheel> "manabot @ <checkout>"` (plus manabot's required
  `etude-sdk` if jace's lock is older) and `uv pip check`. Run `uv run --no-sync
  pytest tests/test_forks.py tests/test_fork_batch.py tests/test_rl.py
  tests/test_manabot_levers.py tests/test_full_data.py -q` (about 30 s). jace's own
  tests cover only worker startup failure; for a real queue transfer, call
  `MultiProcessCollector(WorkerPoolConfig(num_workers=2, envs_per_worker=1,
  steps_per_env=4, hidden_dim=16, attention_layers=1, seed=7,
  decision_memory="gru", enable_snapshots=True)).collect(...)` from a driver
  under `if __name__ == "__main__":` (spawn workers re-import it). To compare
  merges on the same worker output, wrap `jace.collect.pool.merge_rollout_batches`
  in the driver: the parent receives the unpacked worker batches there. At
  `1cfb00fe18` this gave 332 (stateless) and 285 (GRU, 669 prefixes) learner rows,
  identical `policy_rows` log probabilities from jace's dense merge and
  `RolloutBatch.concatenate`, about 60x faster. A one-env worker's native rows
  pickle to about 7 KB each.
- Two-seat exact-quota collection (`SelfPlay.batch_closure="exact-quota"`):
  run a `.runs/` recipe subclassing `BaselineConfig` with `batch_closure`,
  `streams=4`, `transitions=16`, `workers=1` and `2`, and confirm exact
  `streams * transitions` rows per update, `coordinates/idle_stream_steps == 0`,
  `time/collection/cut_bootstrap`, logged `rows_per_second`/`updates_per_hour`,
  absent `decisions_per_game`/`skipped_share`, and bit-identical policy tensors
  across `workers=1`/`2`, planned `--until` + `--resume`, and pty Ctrl-C (exit
  75) + `--resume`. For cross-update game completions and replay digests, use
  `streams=2, transitions=160, updates=3, record_games=1` and replay each line
  in `out/games/*.jsonl` against `end["digest"]`. For real native capacity
  recovery and pooled refill (`idle_stream_steps <= failures * (streams - 1)`,
  `< streams` for a single failure, `learned_samples` + `discarded_samples ==
  len(actions)`), set `max_permanents_per_player=7`
  with `GameErrorPolicy(recover_capacity=True, threshold=0.95, window=50,
  warmup=50)`. For the benchmark CLI, run `uv run python
  scripts/bench_training_update.py --streams 4 --updates 2 --batch-closure
  exact-quota --transitions 16`.
- Failed-game ledger replay (`out/game-attempts/*.jsonl`): copy
  `manabot/recipes/local.py` into `.runs/` and `model_copy` in
  `observation.max_permanents_per_player` and `GameErrorPolicy(recover_capacity=True,
  threshold=0.95, window=50, warmup=50)` with `streams=4, transitions=64`. At 7
  every game fails and the run ends in `GameErrorLimit` after 50 lines (the
  Task's "failed run"); at 11 one update gives a mix of `resource_limit` and
  `completed` lines. Replay with `uv run python -m
  manabot.training.state.game_errors <ledger> --attempt N`; `main()` re-runs
  the module in a bounded subprocess, so to run main's CLI, put main's file
  in place (`git show main:<path> > <path>`) rather than invoking a copy. A
  pre-change ledger is the same lines without top-level `identities`; resume
  over one with `etude train ... --resume --until updates=2`. Append a comment
  to a `managym/*.py` file for real source drift (revert after).
- Native vector threads (`SelfPlay.workers`, `VectorEnv(threads=)`): copy
  `manabot/recipes/local.py` into `.runs/` with `workers`, `streams` (8) and
  a `model_copy` override dict (for `batch_closure`/`learning_seats`), train
  `workers` 1 and 4, and compare `out/policies/*` tensor bytes: complete
  games, one-seat exact quota and the snapshot recipe are identical across
  worker counts and against the merge base built per "Files from before a
  change" (the base engine builds with `CARGO_TARGET_DIR` pointing at this
  checkout's `managym/target`, about 2 minutes). Before reading
  `time/collection/environment_step_and_encoding`, check the installed
  extension is a release build: a dev build (about 26 MB against about 21 MB
  for release on macOS) makes native stepping about 25 times slower and looks
  like a regression. For an external consumer, collect in two `spawn`
  workers, send each batch over a queue, `RolloutBatch.concatenate`, then
  `AdmittedRollout.admit_rows` before `with admitted.minibatches(...) as b`
  (it is a context manager); run with `-W error::DeprecationWarning`.
- Native policy preparation (`manabot/policy/prepare.py`, `managym/src/policy_input/`):
  `uv run python scripts/bench_policy_input.py` measures the 256-row host
  preparation cost at one, two and four threads; read it only at a load
  average near or below the core count (at ~11 on the M4 Max: 2.4–2.8 ms,
  1.04–1.15× at two workers; at ~50 it doubles). Compare the same checkpoint's
  outputs on Torch and float32 MLX over batches of 1, 37 and 120 rows.
  For the zero-copy CPU path, prepare `tla_batch(space, 256)` from that script
  with `ActorCritic(space, model("w160l8"))`, `transfer(prepared, "cpu")`, and
  check with `array_fields` that every leaf `np.shares_memory` its NumPy view
  and every float leaf starts on 64 bytes; logits must equal a forward over
  `torch.from_numpy(a).clone()` leaves, a training forward/backward must leave
  the NumPy leaves unchanged, and the tensors must still give equal logits
  after `del prepared, batch; gc.collect()`.
- Model switches, learning-field switches and health metrics (per-module
  norms, `logit_z_loss`): copy `local.py` into `.runs/` with config fields that
  rebuild `settings(config).model` via `model_validate({**dump, **switches})`
  (so validators run) and `learning.model_copy(...)`, and keep
  `streams: 2, transitions: 16`. One update takes about 6 s on CPU and 11 s on
  MLX. Health is sampled at update 1 and every 25th, so update 2 has no
  `numerical/module_*` rows. Check sums against an independent source: parse
  `out/policies/00000000-raw.safetensors` (F32 tensors, keys are bare module
  paths) and group with `manabot.training.updates.health.health_module_of`;
  it matched the logged pre-step module norms to every printed digit. For
  default-numerics parity with `main`, run `local.py --config '{"updates":1}'`
  from a merge-base worktree (copy `managym/_managym.*.so` in when the branch
  leaves Rust untouched; `PYTHONPATH=$PWD ../../../.venv/bin/etude train`) and
  compare tensor bytes. MLX on `device: "mps"` differs between two identical
  runs (up to about 2e-6 in 110 of 142 local tensors after one update); use
  `device: "cpu"` for bit-identity. For an MLX optimizer change, check on CPU
  that fresh `--until updates=3`, `updates=1` then `--resume` (in the branch,
  and from a merge-base-written save), and a Torch→MLX switched run (17
  `run/adam_steps_aligned` lagged leaves) all match the merge base byte for
  byte; `git worktree add --detach .runs/qa/base <merge-base>` and run from
  that directory. The venv has no `safetensors` package: compare files with
  `mlx.core.load` under `uv run --extra mlx`. Cross-read switched
  checkpoints by encoding about 60 random-play `managym.Env` observations of
  `Match(selected_match())` with `encode_policy_batch` and evaluating on
  `resolve("torch")` and `resolve("mlx", precision="float32")`.
- Peak VRAM (`coordinates/vram_peak_bytes`): run `local.py` on MLX
  (`--config '{"backend":"mlx","device":"mps"}' --until updates=2`, ~14 s), on
  CPU and on Torch `{"device":"mps"}` under separate `--experiment` names (one
  `ETUDE_HOME` refuses a changed backend with `run_identity_conflict`). MLX
  logged ~349–358 MB per update; CPU and Torch MPS omit the key. Then
  `--resume --until updates=3` the MLX run and run the guard snippet from
  `docs/training.md#peak-vram`. Render each experiment with `etude report`;
  in the 1400-wide screenshot the Process memory/Peak VRAM row starts near
  y=1800. CPU pages list the key in the "not logged by these runs" footer.
  CUDA needs a rented GPU.
- Report screenshots without `academy/ui/node_modules`: Playwright's cached
  `~/Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/Google Chrome
  for Testing.app/.../Google Chrome for Testing --headless=new
  --window-size=1400,9000 --virtual-time-budget=8000 --screenshot=<png>
  file://<report.html>`, then crop with `sips -c`. Etude's log-scale charts
  show "Nothing recorded for this selection" for a key whose only values are
  0.0, so read zero module norms from the run, not the page.
- Hand-belief co-training (`SelfPlay.hand_belief`): no shipped recipe sets it.
  Copy `manabot/recipes/local.py` into `.runs/` and `model_copy` the baseline
  settings with `transitions: 64`, the match's `decklists: "closed"`,
  `run_settings.record_games: 1.0` and `HandBeliefTraining(warmup_games=1,
  max_games_per_update=4)`; three updates take about 16 s on CPU and 48 s on
  MLX/MPS. Read `hand_belief/*` with `etude.train.read.read(...).points(m,
  clock="updates")`; `out/hands/<update>.safetensors` load in both backends'
  `hand_prediction.load_hand_predictor`. `--resume --until updates=N` keeps
  `hand_belief/buffer_games` growing from the saved buffer. `backend` is part
  of the run's config identity, so switching backends on `--resume` refuses
  with `run_identity_conflict`. An open match must refuse with "hand_belief
  co-training requires closed-decklist games".
- `uv run etude …` rebuilds and replaces `managym/_managym.*.so` when the
  engine source is newer than the installed build (MTG-548: an 8-minute
  one-update `local.py` run under load ~90, most of it the rebuild). After
  building the extension yourself, call `.venv/bin/etude` directly.
- Row budgets and checkpoint generations (`max_facts` and other `RowLimit`
  sizes, MTG-584): train a parent with a `.runs/` recipe that `model_copy`s
  `observation.max_facts=512` into `settings(config)` (about 15 s,
  `--until updates=1`), then a child at the default with `pretrained` and
  `teacher` set to it and a `Kickstart(policy_weight=1, fade_updates=4)`;
  `teacher_policy_kl` near 1e-6 at update 1 shows the teacher ran on the
  widened rows. Changing a stride (`max_stack_objects`) or `max_actions` must
  refuse before training with `pretrained policy has another observation
  config (<field>)` (or `teacher policy ...`). For the real trophy journey,
  `tla_trophy.settings` needs `experiments/data/mtg409/pools-v2/corpus.json`
  (`doppler run -p manabot -c prd -- uv run --extra artifacts python -m
  manabot.data fetch <path>`) and the standing kickstart teacher; sibling
  checkouts' `.runs/` often hold it as `00002000-raw.safetensors` (27,688,498
  bytes). Check its digest against `tla_trophy.teacher_input().sha256`. The
  8-head checkpoint requires the teacher binding with the 6x64 recipe. Use
  `tla_trophy.smoke_config` values (`device: cpu`,
  `streams: 2`, `rows: 64`), about 2.5 min for one update.
- To check run replication, train the local recipe with `--until updates=1`.
  Rebuild its settings from `config.json` and its retained inputs, then run
  `self_play` under a fresh `--experiment` with the recorded seed, backend
  and `updates=record["target_updates"]`. Compare each named raw and EMA
  tensor byte-for-byte at matching updates. Repeat with a warm start.
  [Run record and input reconstruction](../../docs/training.md#run-record)
- For historical recovery, try `--resume` on a copy of a pre-change save
  missing learning settings. Verify that the refusal names the save's commit
  and leaves `out/` untouched. For a warm start from its published policy,
  use a fresh experiment name and the checkpoint's model settings.
- To check warm forks and LR warmup, train `manabot/recipes/local.py` with
  `--config '{"updates":4}'` (about 25 s). Verify that
  `out/policies/00000002-learner.safetensors` survives after the parent's
  rolling save moves to update 4. An arm recipe in `.runs/` subclasses
  `LocalConfig` with `pretrained: str | None` and
  `checkpoint_learner: bool | None` fields, builds
  `settings(LocalConfig(updates=4))` (so the parent's learning schedule and
  rates carry over), applies `streams=2, transitions=16` and the set fields
  with `model_copy`, and calls `self_play`; give each arm its own
  `--experiment`. Etude refuses a changed recipe config on `--resume`
  (`run_identity_conflict`), so the returning-user check trains the base
  commit instead: `git archive $(git merge-base main HEAD) | tar -x -C
  .runs/<dir>`, copy `managym/_managym*.so` in, run
  `PYTHONPATH=$PWD <checkout>/.venv/bin/etude train manabot/recipes/local.py
  --config '{"updates":4}' --until updates=2` from that tree, then
  `--resume --until updates=4` on the branch with the same `ETUDE_HOME`.
  The `safetensors` package is not installed; read files with
  `manabot.policy.checkpoint.read_safetensors(Path(...))` and headers with
  `manabot.training.state.policy_sources.safetensor_header`.
  Check `learning_fork` in `out/runs/<arm>/_training/attempts/0.json`,
  `coordinates/optimizer_updates` starting above the parent's Adam step, and
  compare the arm's `00000000-raw` tensors with the parent's milestone by
  safetensors byte slices. For retry before the first save, kill the arm's
  process group once `learning_rate` has one point (no save exists yet),
  delete the staged start file and `--resume`; same seed reproduces the
  uninterrupted arm's optimizer counts exactly. For saves from before
  `warmup_updates`, `git archive <base> | tar -x` into `.runs/`, copy the
  current `_managym*.so` into its `managym/`, run `etude train` from inside
  that tree with `PYTHONPATH=$PWD` (a `-c` check confirms the import path),
  then `--resume` on the branch. Do not name a helper script `inspect.py`:
  it shadows the stdlib and NumPy fails to import.
- To fork a learner milestone across a catalog change, write the parent with
  an older engine: `git archive HEAD | tar -x -C .runs/qa/oldtree`, copy in a
  sibling checkout's `managym/_managym.cpython-313-darwin.so` from before the
  card addition (`git -C <dir> merge-base --is-ancestor <card commit> HEAD`
  fails), and check `len(managym.catalog_tokens()["keys"])` differs. Run the
  parent from inside that tree with `PYTHONPATH=$PWD`. Only a catalog-bound
  parent survives card additions: the arm recipe sets
  `model.world="world"`, `deck_source=experiments.tla_frontier.corpus()` and
  `match=None` (one source only). The local recipe's `MatchConfig` binds the
  full content manifest, so any added card refuses raw and learner forks alike
  (`checkpoint content binding differs`). Compare the arm's `00000000-learner`
  with the parent milestone by row sets: kept rows equal, new rows equal
  `parent[1:].mean(axis=0)` in `raw/` and `ema/`, zero `adam/` moments, and
  `param_steps` unchanged. Corrupt lookup buffers by writing into
  `buffer/semantic_cards.tokens` at its header offset. For retry, poll
  `coordinates/optimizer_updates` with `etude.train.read.read`, `killpg` the
  arm, and `--resume` with `out/inputs/policy-*.safetensors` intact (deleting it
  is refused by design); tensors match the uninterrupted arm.
