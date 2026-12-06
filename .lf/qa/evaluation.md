Read when the change touches evaluation, search or simulation (`manabot/eval`, `manabot/sim`).

- A checkout `.venv` can be empty (only `_virtualenv.py`). Fill it without
  rebuilding the engine: `uv sync --locked --extra dev --extra artifacts
  --extra evaluation --extra play --extra reports --no-install-package
  managym --no-install-project`, then run from the root with
  `PYTHONPATH=$PWD:<etude src>` so `managym` imports from the checkout and
  its in-place `.so`. `maturin` is not in that venv: build with
  `uvx --from 'maturin>=1.5,<2' maturin build -i .venv/bin/python -m
  managym/Cargo.toml -o .runs/<x>/wheels` (debug, about 45 s incremental).
  `experiments.eval_throughput --deals 4` on that debug build took 4 min
  end to end (22 s measured) and played 16 games with 1,585 checkpoint rows.

- Batched neural search (`managym.search.rollout_values`, staged
  `search_decision`): `uv run --extra mlx python -m experiments.search_sweep
  demo --checkpoint ~/.cache/manabot/sha256/e99899b9….safetensors` (the hosted
  w64) prints one JSON line per stage (probe 16, then refined) with timings,
  searched actions, evaluator identity and peak RSS in about 2 s. Receipt digests
  differ between runs and thread counts on MLX; for exact thread parity set
  `MANABOT_EVAL_DEVICE=cpu` and compare `--threads 1` with `--threads 8`
  (identical digests in MTG-677 QA). `--prior-floor 0.5` or `1.0` exercises
  the one-offer skip (`worlds: 0`, `searched_actions: []`).
- Local-update search changes: `uv run --extra dev python
  scripts/bench_local_update.py --reference main --worlds 4 16` compares
  rollout evidence and predictions with main. Compact vector receipts omit
  scalar session audits, so comparisons check the audit when both recorded
  it. `--reference`
  executes the reference's modules against this checkout's imports, so it
  fails with `ImportError` across a change that removes a name they import
  (MTG-433's dense transport), and at `3be5a0cfb2` even its default reference
  failed on `manabot.belief.sampling`; then run the default mode on each tree
  and compare its `parity` blocks. The `--rollout-evidence` arms check that
  full and compact rollouts agree on their shared evidence and predictions. To play
  games, build two players per arm with `make_player` and drive `act`,
  `prepare_step`, `env.step_semantic` and `observe_step` as
  `manabot/sim/native_game.py` does; the default `decision_seconds=1` times
  out full evidence at 16 worlds × depth 20 (about 0.9 s on the
  initialized fixture), so set the budget explicitly for full-evidence arms.
  `_bench_match` and `_initialized_checkpoint` from the bench script give the
  match and checkpoint; with equal player and reset seeds, every evidence and
  encoder arm must pick identical Commands for a whole game (two 93-decision
  games per arm at 4 worlds × depth 20 took about 90 s).
- Card-capture rejections in a retained evaluation (`match_failed: …
  CapturedCards`): the match's `evaluation.json` `error` names the validator
  message. Replay a stored leg in memory by reading its blob from the Etude
  store (`card_query.audit(..., replay=True)` does this for every game), or a
  retained `<out>/arena/<match>/failures/<deal>.<leg>.jsonl` record with
  `uv run python -m managym.replay <file>`; no checkpoint inference is needed.
- A frontier Small u1952 checkpoint uses v9. Local evaluation must reject it
  with a message naming v0.2.6. Its original evaluation is reproduced from
  the revision in `experiments/reports/best-player-on-main.md`.
- Served evaluation without a GPU: `evaluate(request, out_dir=...,
  execution=EvalExecution(device="cpu", deadline_unix=time.time() + 900))`
  runs the same serving child (and its checkpoint ABI checks) as CUDA; omitting
  `execution` plays scalar, which never compares ABI hashes. An experiment's
  `_registration` takes an Etude `Model` whose `checkpoint.key.address` and
  `artifact.uri` are a `file://` URI with `sha256`/`size_bytes`. To compare
  with `main`, `git worktree add --detach /private/tmp/<x> <merge-base>`, copy
  this checkout's `managym/_managym.cpython-313-darwin.so` into it (only when
  the Rust is unchanged), and run the driver with
  `PYTHONPATH=/private/tmp/<x>`; use the resolved `/private` path, or
  `_source()`'s `relative_to(ROOT)` fails. Remove the worktree afterwards.
- Local head-to-head and card data: with `ETUDE_HOME` under `.runs/`, train
  `uv run --no-sync etude train manabot/recipes/local.py` (about 11 s, 1.2 GB
  peak). Its checkpoints bind the exact Allies/Lessons decks, so
  `python -m manabot.eval.head_to_head --candidate <ema> --opponent heuristic
  --deal-seed 1 --include-mirrors --out .runs/<x>` exercises mirror-leg
  admission that code players skip; a `cards evaluate --spec` naming the
  checkpoint plays mirrors too. Re-running the same command must play nothing;
  adding a deal plays only that one. To test Ctrl-C, start the background job
  under `perl -e '$SIG{INT}="DEFAULT"; exec @ARGV' ...` (non-interactive shells
  start background jobs ignoring SIGINT) and kill its PID: it exits 130 and a
  rerun plays only the missing deals. Then run `cards verify --games 8`
  (about 15 s) and the `data`/`--html`/`audit --replay` commands in
  `docs/evaluation.md#card-data`; screenshot the page with
  `~/Library/Caches/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell
  --headless --screenshot=<png> "file://<page>#seat=draw"`.
- Vector trophy evaluation (`play_pairings`): drive
  `experiments/eval_throughput.py` as in its report's Reproduce section
  with `--deals 4` (16 games); MPS/MLX vector-64 takes about 10–12 s on the
  M4 Max, and `--slots 3` exercises backfill. Games live in-memory and in Etude
  evidence blobs; `keep_game_logs` or a failure writes `GameRecord` JSONL under
  `<out>/arena/<match>/failures/`. Float32 arms must agree and bf16 may differ.
  An engine merge can change every digest while actions stay identical (the
  state hash moved). Compare `actions` and the first differing digest index
  before calling it a regression. Throughput runners derive player seeds from
  the `eval-throughput` arena.
- Managed `play_batch` locally: `etude.eval.tournament.evaluating(
  Environment(...), experiment=..., matches=[Match(..., config=
  held_out_deal(i, precision).model_dump(), games=4)], directory=out / "track")`
  then `run.play_batch(experiments.tla_trophies.play_batch)` with
  `ETUDE_OUTPUT_DIR` set. Use an outside `CheckpointRef(address=...,
  artifact=...)` for a local file without tracking lines and declare
  `HEURISTIC_VERSION` on a fresh heuristic seat. Guard the entry point with
  `if __name__ == "__main__"` because Etude spawns its worker processes.
  Two deals take about 10 s on MPS. To go through the declaration a fresh
  experiment uses, build a `TrainingRunSummary` around one `CheckpointRecord`,
  take `held_out_jobs([run], precision=..., heuristic_version=HEURISTIC_VERSION)`,
  keep its first seating with `job.tournament.model_copy(update={"seatings": ...[:1]})`
  and call `evaluating(tournament, checkpoints=job.recorded().checkpoints, ...)`
  then `active.play_batch(job.play_batch)`; one deal took 5 s
  on MLX bf16 (`.runs/eval-throughput/mtg513/qa-1d10762c1/fresh_tournament.py`). Explicit-match runs never resume: rerunning one
  replays everything under a new name. A background job started with `&`
  ignores SIGINT; to simulate Ctrl-C restore
  `signal.signal(signal.SIGINT, signal.default_int_handler)` first.
- For managed throughput tuning, run the
  [128-deal panel](../../experiments/reports/eval_throughput.md#managed-batching-mtg-514)
  in fresh output directories with one checkpoint file and one release
  engine per host. Repeat the reference and the fastest candidate on the
  warmed host. Compare the agent's checkpoint-load time alongside wall time
  and verify all four legs per deal from the retained `arena/*/replay.json`
  receipts.
- Returning experiments (changes to `experiments/tla_trophies*.py`,
  `pairing.py` or anything an `Environment` hashes): check that each stored
  experiment still plans without conflict and without replaying, without
  playing a game. Replace `etude.controller.advance._play_here` with a stub
  that prints `len(spec.matches)` and returns `SimpleNamespace(played=0)`
  per spec, then call `advance(read_experiment(Path(file),
  experiment=name), source=storage_from_uri("r2://manabot/jobs/<name>"))`
  under `doppler run -p manabot -c prd`. Each pass takes seconds. A healthy
  pass prints "nothing to play" or "0 new, 0 running, N failed" for every
  stored tournament (failed matches are stored history; only
  `retry_failed=True` replays them) and the stub never fires. Driver:
  `.runs/eval-throughput/mtg513/qa-1d10762c1/plan_check.py FILE NAME`.
  `tournament_conflict` means an environment identity moved (compare
  `stored_runs(...).tournaments[name].tournament.environment` with the
  declaration's). Check `tla_trophies_floor`, `tla_frontier_snapshots` and
  `experiments/tla_trophies_colab.py` under its stored experiment name
  `tla_trophies_colab_500k_v2`. The file's own name has no stored runs.
  `tla_trophies` already conflicts on `main`.
- To verify live resume, run a named `Benchmark` with one
  `CheckpointSlot` seating through `uv run --locked --extra evaluation etude eval FILE --source DIR`.
  Add a distinct checkpoint to the same declaration and rerun. Expect one new
  played deal with the new checkpoint, the old result block's checksum to
  match and all four new legs to replay. A third pass reports
  `nothing to play`. Use a temporary track directory and retain each run's
  arena output separately.
- The throughput CLI needs the held-out corpus. Fetch it with
  `doppler run -p manabot -c prd -- uv run python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json`.
  For a defaults smoke test, supply `--output-dir` and `--deals 1`. Check
  `summary.json` for the selected device, resolved precision, vector runner,
  and four completed games. An explicit `--device cpu --precision bf16`
  exits with an argument error and leaves the output directory absent.
  Use `caffeinate -i` during throughput measurements on an idle Mac.
  To check automatic precision, run one deal on MLX with a w152l8 and a w160l8
  checkpoint (`--checkpoint`). w152 must choose float32 and w160 bf16, and MPS
  `--precision auto` stays float32. Each run takes 2–4 s measured and about
  10 s end to end. Each `arena/*/replay.json` must report `"passed": true`.
  In zsh an unmatched glob aborts the command, so pass checkpoint paths
  literally rather than through `ls *w152*`.
- Custom (registered) code opponents in the vector runner: build the anchor
  per deal with `admit_pairing(Match(players=(candidate, heuristic), ...),
  spec).request.candidate` → `register_anchor(..., "random",
  player_id="opponent")` with `source_sha256` from
  `source_digest(registration_source_paths(...))`, then seat
  `Code(name="random", config={"registration": ...})`. A registration bound
  to another deal's pairing fails with "player is not bound to the selected
  matchup". Mix these deals with built-in heuristic deals in one
  `play_pairings` call: heuristic legs record `("agent", "heuristic:64")` or
  the swapped pair, custom legs `("agent", "agent")`; all replay through
  `replay_game`. Driver: `.runs/qa506/drivers/custom_vector.py` (MTG-506 QA).
- Precision profiling (`experiments/eval_precision_profile.py`) without a
  GPU: a fresh checkout needs `uv venv --python 3.13`, then `uv sync --locked --extra
  evaluation --extra artifacts --extra dev --no-install-package managym` and a
  `managym.pth` holding the checkout path in `.venv/lib/python3.13/site-packages`
  (the in-tree `.so` serves when the Rust is unchanged since it was built).
  Use the locked Etude SDK for current QA. To reproduce the historical
  L4 run's exact SDK revision, create `.runs/etude-d876a7b1`, extract into it with
  `git -C <etude> archive d876a7b1 | tar -x -C .runs/etude-d876a7b1`, then run
  `uv pip install --no-deps -e .runs/etude-d876a7b1`. `etude fetch` and
  `manabot.data fetch` need `doppler run -p manabot -c prd --`. On CPU a
  one-deal `capture` took about 20 s (315 calls). A capture that fails after
  generating its `--random-width` weights leaves `<batches>.safetensors`
  behind; delete it before retrying. `--random-width 64 --heads 8 --deals 1
  --slots 8` then `replay --variant float32 --limit 8 --repeats 1
  --profile-calls 2` takes under a minute; with QK-normalized weights (the
  default) `summary.json`'s `profile_estimated_bucket_mean_seconds.attention`
  must be nonzero and `profile.json` must hold `policy.attention` spans. Replay supports `float32`
  on every device, both bf16 variants on CUDA and MPS, and `tf32` on CUDA.
  Rendering `.runs/eval-precision-profile/l4-a468879a7a` with `render_report`
  must reproduce that directory's `l4-tables.md` byte for byte. A refused
  replay (bf16 on CPU, another checkpoint's arena batches, or an empty grid)
  must leave no `--output-dir`.
- Metal evaluation of a fresh checkpoint (MTG-733 QA): `uv run python -m
  experiments.eval_throughput --output-dir <new> --runner vector
  --random-width 160 --deals 2` picks MLX bf16 by itself (8 games, about
  6 s end to end). Repeat with `--device mlx|mps|cpu --precision float32`
  into fresh directories and compare each leg's `actions` and `end` (MTG-733:
  all three devices and the bf16 auto run played identical games). A Scene checkpoint (one CPU update of
  `tla_frontier.settings(FrontierConfig(size=SMALL, policy_input="scene",
  ...))` through `fresh_iteration`, about 30 s) is refused by this v11-only
  CLI as an argument error and leaves no output directory; check its
  fallback with `select_device(None, checkpoints=(path,))`, which returns
  `mps` (explicit `--device mlx` names "Scene checkpoints require Torch and
  cannot use MLX"). Academy's Watch backend can be driven without a built UI:
  `build_policy_registry(policies={"alias": PolicySpec(...)}, discover=True)`
  (discovery supplies `heuristic` and the hosted `manabot`), then
  `create_watch(WatchRequest(players=[...], seed=7))` and `step_watch(id,
  live_watch(id).game.revision)` until the step reports `finished`.
- Throughput CLI smoke on the M4 Max: `--runner managed --deals 2` omits
  `--device` so workers pick MLX from `ETUDE_EVAL_DEVICE=metal`; pass
  `--device mps` to select Torch in the same Metal lane. Both
  `--runner vector` and `--runner managed` aggregate per-worker `BatchReport`s
  into `summary.json`. For trace parity use `--precision float32`, the same
  runner and worker count, and compare `actions`, `digests` and `end` leg by
  leg with `.runs/eval-throughput/mtg514/qa/compare.py A B`. To test Ctrl-C,
  run the module through
  `.venv/bin/python -c "import signal,runpy,sys; signal.signal(signal.SIGINT,
  signal.default_int_handler); sys.argv=[...]; runpy.run_module(
  'experiments.eval_throughput', run_name='__main__')"` in the background;
  it exits within 2 s and leaves no `multiprocessing` children. The partial
  output directory then refuses reuse, by design.
- Closed-decklist deck search (`manabot/belief/deck_*.py`,
  `manabot/sim/search/deck_worlds.py`): `uv run --no-sync python -m
  experiments.deck_belief baselines` (about 10 s on a debug engine, needs the
  fetched trophy corpus) prints the held-out table and one closed root. A
  driver script under `.runs/` needs `PYTHONPATH=$PWD` because the venv does
  not install `managym`. To pilot a whole closed game, rebuild
  `ViewerHistory.from_observation` at each of the viewer's decisions and call
  `closed_flat_mc_scores(..., decks=2, rollouts=1)`. On the debug engine, seed 5
  TLA took about 1.3 s per search for the uniform floor, and individual native
  rollouts reached 80 s with no cap hit. Budget for the debug build, or test
  single decisions. To see a stale batch fail in the engine, step the root after
  sampling and then call `hypothesized_worlds`.
- K-worker vector evaluation (`--workers`, `manabot.eval.workers`, MTG-523):
  the default worker count is capped at `legs // slots`, so a small smoke
  (`--deals 8` = 32 legs at 64 slots) picks one worker on MLX; pass
  `--workers 2` to exercise the pool. Eight deals at K=2 on the M4 Max took
  about 6 s end to end; CPU `--deals 4` picks four workers (about 22 s).
  To check crash handling, start a 32-deal K=2 run, find the parent with
  `pgrep -f "experiments.eval_throughput --output-dir <dir>"` (the `uv` wrapper
  is its parent), `kill -KILL` one of its `pgrep -P` children: the CLI exits 1
  with `evaluation worker N exited with code -9` and `deal <key> failed`, and
  leaves no children. For checkpoint vs checkpoint and warm reuse, drive
  `eval_workers` twice with `checkpoint_ref`, `held_out_deal`,
  `local_pairings` and a `random_checkpoint(..., 384, template=trained)`
  opponent; the warm call reports `load_seconds == 0` per worker. Driver:
  `.runs/qa523/drivers/pvp.py OUT` (about 15 s on MLX bf16).
- Native heuristic changes (`managym/src/agent/heuristic/`): any source edit
  changes the arena's source digest and so every checkpoint sampling seed, so
  a moved win count against a checkpoint says nothing on its own. To check
  that a refactor keeps decisions, replay a retained arena's recorded
  commands and ask a fresh `managym.Heuristic(max_actions=64)` at each
  heuristic-seat position: `_load_traces` and `_make_native_env` from the
  MTG-529 `scratch/study_losses.py` load the games, and the driver is
  `.runs/mtg529/qa/retained_choices.py` (640 games, 77,634 choices, about
  3 min on a debug build). Expect zero changes and every winner the same.
  Self-play decision counts from `--timing-deals` are a second check, since
  they use no sampling. Time on a release build: debug self-play took 47 s,
  release 0.77 s, for the same 34,792 choices.
- `experiments.native_heuristic_v4` needs the corpus and the w160l8
  checkpoint fetched (the report's reproduction block). A `.runs/` checkpoint
  symlinked into another worktree breaks when that worktree is removed:
  `checkpoint_ref` fails with `FileNotFoundError` naming the old worktree.
  32 held-out deals with `--timing-deals 32` take 34 s on release MLX.
- Synchronous Etude pool as an experiment author (MTG-527): train
  `manabot/recipes/local.py --until updates=2` under a `.runs/` `ETUDE_HOME`,
  then put two modules on `PYTHONPATH`: a callback `play_batch(matches, emit)`
  calling `play_deals(matches, emit, spec)` and an experiment whose `eval_jobs`
  returns `EvalJob(play_batch=...)` over the last one to three checkpoints. `etude eval FILE --source "$ETUDE_HOME/track"` played
  3 matches in 15 s and 18 three-checkpoint vector matches in 9 s on MLX; a
  rerun prints `nothing to play`. Seatings with equal environment, players and
  config share a match key across tournaments, so a second job over the same
  deals plays nothing new. A seating whose config breaks the spec fails alone
  (`match_failed`, counted once per checkpoint) while its batch peers play.
  Driver: `.runs/eval-throughput/mtg527/qa/author/lib/`.
- Plan checks against R2 from this branch's Etude: the shared
  `~/.etude/launcher.sqlite` reports `needs etude database upgrade (missing:
  experiment_limits)`. Do not upgrade the shared database from a branch; set
  `ETUDE_HOME` to an empty `.runs/` directory. Also set `PYTHONPATH=$PWD`, or
  `heuristic_source_paths()` resolves site-packages `managym` and fails with
  `identity_path_without_files`. With that cold cache,
  `tla_frontier_snapshots` planned in under 90 s (every tournament `nothing to
  play`), but `tla_trophies_floor` (217 eval runs) and
  `tla_trophies_colab_500k_v2` (200) were still in Etude's R2 cache reads after
  5 and 30 minutes (2026-11-29). Add
  `faulthandler.dump_traceback_later(300, exit=True)` to the driver so a stall
  shows its stack instead of hanging.
- Mixed row budgets (a new checkpoint against one written with smaller
  `max_facts`, MTG-584): drive `manabot.eval.vector.play_pairings` with two
  local `CheckpointRef`s (`ArtifactRef(uri=path.as_uri(), sha256=file_sha256(path),
  size_bytes=...)`), `PolicyCache(load_with_precision)`, a `DeckMatchup` of
  the checkpoints' decks with `matchup_mode="cross"` and `games=4` (cross deals
  have four legs; other counts fail `a pairing requires two players and every
  declared leg`). `read_trace` of each arena `candidate__opponent.jsonl` shows
  `observation_hypers.max_facts`: the mixed deal at the larger budget, the old
  checkpoint against `heuristic` at its own. On TLA trophy pools pair the
  smoke checkpoint with the `tla-v2` teacher (`playable("train")`, `deck(pool)`);
  two deals took about 2.7 min on CPU. `manabot sim` with the two checkpoints
  in either seat order is the scalar check (authored-deck files written from
  `managym.authored_deck_setup`).
- Credit-assignment probe (`scripts/credit_assignment_probe.py`,
  `manabot/eval/credit_assignment_probe.py`, `timing_drift.py`): fetch the
  real parent with `doppler run -p etude -c prd -- doppler run -p manabot -c
  prd --preserve-env=RUNPOD_API_KEY -- uv run --no-sync etude fetch
  'tla_fdn_champion/w384l8@65501' policies/00000400-raw.safetensors
  .runs/<x>` (106 MB, about a minute). A world-bound checkpoint such as this
  parent admits every legal deck, so `--population elemental` runs rather than
  refusing; pick the population it trained on. To check a refactor, run the
  same `branch-probe` from a detached worktree of the earlier commit (copy the
  built `.so`, `PYTHONPATH=$PWD`) and compare `summary.json` without
  `checkpoint_sha256`: `--roots 6 --rollouts 3` (41 s on CPU) gave identical
  results across the compress pass. On CPU, `filter-replay --streams 4
  --transitions 16` takes 4 s (1.8 GB) and `branch-probe --roots 12
  --rollouts 4` 78 s (1.8 GB). A `manabot/recipes/local.py` checkpoint is
  bound to its own roster and is refused by every `--population`. The probe
  runs on Torch: pass `--device mps --precision bf16` for bf16 (bf16 on
  `--device cpu` is an argument error). A checkout venv may lack MLX for the
  drift callback; add the locked wheels with `uv pip install --python
  .venv/bin/python mlx==<uv.lock version> mlx-metal==<same>`. For the drift callback, build
  `checkpoint_player(CheckpointRef(address=..., artifact=ArtifactRef(uri=
  file://..., sha256, size_bytes)))` for parent and fork and call
  `timing_drift.play(Match[TimingDeal](...))` with
  `MANABOT_EVAL_DEVICE=mlx|cpu`. Driver:
  `.runs/qa679/drivers/drift.py PARENT FORK bf16|float32`. One TLA deal takes
  6 s on MLX and 43 s on CPU. The parent compared with itself gives exactly
  zero on CPU and about 1e-5 KL per row on MLX bf16.
- Value lens (`scripts/run_value_lens.py`, `manabot/eval/value_lens.py`): run
  the [state re-injection smoke](../../experiments/reports/state_reinjection.md#local-handoff-smoke)
  verbatim (about 2 minutes, CPU). Gray Ogre mirrors give mostly deterministic
  continuations, so 4 roots can all be wins for the acting seat. To check the
  critic's seat perspective, capture a trained TLA/FDN learner:
  `fetch_etude_checkpoint(experiments.credit_assignment_forks.PARENT.artifact,
  Path(".runs/<x>/00000400-raw.safetensors"))`, then `capture --population
  tla-fdn --backend mlx --precision bf16 --games 32 --pilot 8 --half 8
  --streams 32` (800 games, about 10 minutes on a loaded M4 Max, 5.8 GB peak
  RSS; run it in the background). Expect overall `corr` well above zero (0.88
  on 2026-12-05). `--self-rollouts` with the parent itself on CPU must
  reproduce the parent table.
- The state re-injection report page renders from a local fixture run:
  `ETUDE_HOME=$PWD/.runs/<x>/home ETUDE_TRACK_DIR=<x>/track uv run etude train
  experiments/state_reinjection.py --job parent-u400 --config
  '{"arm":"midgame-restarts","fixture":true,"device":"cpu","updates":6,"checkpoint_every":6,"streams":6,"rows":64,"workers":1,"threads":1}'`,
  then `etude report ... --source <x>/track --out <x>/html`. Without evals the
  training panels sit below 256 unplayed-seating notes.
