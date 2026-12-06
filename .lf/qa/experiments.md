Read when the change touches experiment launches or reports (`experiments/`).

- Experiment reports and figures: arrive as a new reader with
  `MANABOT_DATA_CACHE` set to an empty directory, then `doppler run --project
  manabot --config prd -- uv run --extra artifacts python -m manabot.data fetch
  <paths>`. In zsh, pass a path list as an array (`"${P[@]}"`), since zsh does
  not word-split `$P`. Fetch only the files the figure code reads; whole
  evidence folders can exceed 1 GB. Redraw twice and compare digests, because a
  figure that changes bytes on every redraw also changes its manifest entry.
  Render SVGs with `rsvg-convert -z 2 -b white` and look at them.
  `fetch` skips files that already exist in the checkout ("already present"),
  whatever the cache holds. In the authoring checkout, fetch in a `git worktree
  add --detach /private/tmp/<x> HEAD` instead, running `uv run --project
  <checkout>` there, then `cmp` its files with the checkout's. Recompute the
  report's table cells from the fetched CSVs.
- Offline fit experiments (`experiments/cross_set_deck_belief.py`): run
  `--smoke` (about 40 s, 1.1 GiB), then both jobs through `etude train` with
  `ETUDE_HOME` and `ETUDE_TRACK_DIR` under `.runs/` and a `--config` setting
  `targets`, `smoke`, `device: cpu` and `workers: 1`; draw `etude report
  --source <track>`. For the real corpora, import the module in a `.runs/`
  script (`PYTHONPATH=.`), subclass `Config` to 2 steps and one seed, cut both
  dev rows and `Population.corpus` to 64 train decks (frozen held-out stays
  unscored), and call `run_fold` with a tracker stub that JSON-dumps every table
  with `allow_nan=False`. Uncut dev rows alone take over ten minutes a fit on
  CPU. Peak is 2.3 GiB.
- Staged launches: run each documented `etude launch ... --quote` verbatim
  under `doppler run -p etude -c prd -- doppler run -p manabot -c prd
  --preserve-env=RUNPOD_API_KEY --`. Check selected runs and ceiling, then
  confirm no launch with `etude runs --experiment <name>`. `etude report`
  exits 1 before the first run. If `~/.etude` reports `launcher.sqlite needs
  etude >= 0.5.3`, use `uv run --with 'etude-sdk[s3,eval]==0.5.3'
  --extra artifacts etude`. Set the ceiling with `etude limit set`, supply
  `--source`, validate presets with `etude check`, and confirm mismatched
  `Config(updates=…)` raises `ValueError`.
  For edits to live experiments, preserve resume identity. For each
  `etude.launch.client.default().standing(<experiment>)` record, pass the
  `launch.params` as `--kebab-name value` arguments to
  `read_training_jobs(Path(file), given)`. Compare the resulting `job.config`
  with `record.launch.spec.config` byte for byte. Comparing params alone
  misses the lowered config.
- Live reports: rsync
  `mini-heart.local:etude-eval/<study>/track/` into `.runs/`, then
  `ETUDE_TRACK_DIR=<copy> doppler run -p manabot -c prd -- uv run --extra
  reports --extra artifacts etude report experiments/<file>.py --source
  r2://manabot/jobs/<experiment> --out <dir>` (about a minute). Empty panels
  with "names tournament …, which nothing holds" indicate a stale track.
- TLA trophy trials (`experiments/tla_trial_template.py`, `manabot/eval/tla_control.py`):
  copy the template to `experiments/<qa>.py`, `git add -N` it, then
  `etude check` and `ETUDE_HOME=.runs/... doppler run -p manabot -c prd --
  uv run --extra artifacts etude smoke <file> --keep` (about 3.5 minutes). Smoke
  plays only the heuristic family: its u1 checkpoints sit on no control grid.
  Smoke training builds the engine from the working-tree snapshot, while smoke
  eval imports the checkout's `managym/_managym*.so`. If that extension
  predates a merged Rust commit, eval fails in seconds with `unexplained
  record_token key …; it was written at revision <Etude working tree snapshot>`.
  Rebuild the extension (`managym/AGENTS.md` "Rust commands and bindings") and rerun. Check
  `out/policies/00000001-raw.safetensors` `hypers` and the
  `logit_z_loss_coefficient` metric to confirm the standing recipe trained.
  Run `uv run python -m pytest tests/eval/test_tla_control.py -k
  lowers_verified_control_inputs` to check how Etude receives verified pins
  for a MEDIUM candidate on the `tla-v1` control grid. Compare pins with the R2
  records printed by `uv run --extra artifacts python -m
  manabot.recipes.tla_trophy_cohort r2://manabot/jobs
  EXPERIMENT RUN` under the Doppler wrapper above. Quote training with
  `--rent colab-l4-s2 --source r2://manabot/jobs --quote` under the nested
  doppler wrapper; without `--source` the launch refuses. Screenshot reports with
  headless Chrome (`--headless=new --window-size=1280,20000 --screenshot`); the
  curves sit below one note per unplayed per-deal seating. `--keep` leaves the
  store under `$TMPDIR/etude-smoke-*`; move it into `.runs/` and set
  `ETUDE_HOME` to it for `etude eval|report --source <it>/track` (a rerun must
  print `nothing to play`) and for the `docs/experiments.md` endpoint-readout
  snippet. If the locked SDK reports `launcher.sqlite needs etude >= 0.5.3`
  against the shared `~/.etude`, use the isolated smoke store. When comparing
  scheduling and readout with a base revision, use the same smoke records and
  trial declaration on both revisions. The heuristic `Code` records the
  checkout commit, so compare that provenance field separately.
- Hand belief (`experiments/hand_belief.py`): `live --games 64 --steps 50
  --device cpu --out .runs/<x>` takes about 110 s and must report 362/362
  exact roots and materialized hands; `demo --checkpoint <x>/opponent-hand-predictor.safetensors`
  takes 3 s. To check MLX, replace `experiments.hand_belief.load_hand_predictor`
  with the MLX loader before calling `demo(path, 7, "mps")`: the printed hands
  and scores must match Torch exactly.
- Warm-start experiments declaring a remote checkpoint input
  (`checkpoint_inputs_for(..., "pretrained")`, as in
  `credit_assignment_forks.py` and `tla_turn_lambda.py`) cannot run `etude
  smoke`. The local smoke machine has no storage, so it fails with
  `input_undelivered` even when the smoke config ignores the input. Train
  one arm locally instead: `ETUDE_HOME=.runs/<x> doppler run -p manabot -c
  prd -- uv run --no-sync etude train experiments/<file>.py --job <arm>
  --config '<smoke fields JSON, use_pretrained true>'`. Etude fetches the
  parent from R2. One update with `{"device":"cpu","updates":1,
  "checkpoint_every":1,"streams":2,"workers":1,"threads":1,"rows":64,
  "use_pretrained":true}` took 25–28 s and peaked at 4.6–5.7 GB on CPU
  (`fork-segment-070`, `fork-round-010`); reusing an `ETUDE_HOME` whose
  `cache/` holds the parent skips the fetch. Read `learning_rate`, `tau` and
  `advantage_scale` from the track to check the parent-matched schedule.
- Deck-schedule screens (`four_set_curriculum.py`, `tla_nested_curriculum.py`):
  run each job with `ETUDE_TRACK_DIR=.runs/<x>/track uv run --no-sync etude
  train <file> --job <arm> --seed <seed> --config
  '{"device":"cpu","updates":1,"checkpoint_every":1,"streams":2,"workers":1,"threads":1,"rows":64}'`,
  one at a time (4–6 GB peak, up to 4 minutes). Then `uv run
  --extra artifacts --extra evaluation etude smoke <file> --step eval --step
  report --source <track> --keep`: one E1 run takes 10–20 minutes (640
  matches), all six E2 runs about 30. One-game deals leave the second seed's
  jobs `not smoked (no checkpoints)`. Check match counts by lowering
  `eval_jobs` over `_curriculum_state` in `tests/eval/test_experiment_files.py`.
  Report subtitles must say `plays.score`. To reach blends beyond stage 0,
  use a small `tla_trophy.settings` recipe and narrow model. Compare
  `--until updates=2` then `--resume --until updates=4` with an uninterrupted
  run, tensor for tensor.
