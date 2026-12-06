Read when the change touches experiment launches or reports (`experiments/`).

- Experiment reports and figures: arrive as a new reader with
  `MANABOT_DATA_CACHE` set to an empty directory, then `doppler run --project
  manabot --config prd -- uv run --extra artifacts python -m manabot.data fetch
  <paths>` (in zsh pass an array `"${P[@]}"` since `$P` doesn't word-split).
  Fetch only files the figure reads; whole folders exceed 1 GB. Redraw twice and
  compare digests so bytes stay stable. Render SVGs with `rsvg-convert -z 2 -b
  white` and inspect them. `fetch` skips files already present in the checkout;
  to verify from the authoring checkout, fetch in a detached worktree
  (`/private/tmp/<x>`) with `uv run --project <checkout>` and `cmp` files.
  Recompute report table cells from fetched CSVs.
- Offline fit experiments (`experiments/cross_set_deck_belief.py`): run
  `--smoke` (~40 s, 1.1 GiB), then both jobs via `etude train` with `ETUDE_HOME`
  and `ETUDE_TRACK_DIR` under `.runs/` and `--config` setting `targets`, `smoke`,
  `device: cpu`, `workers: 1`; draw `etude report --source <track>`. For real
  corpora, import in a `.runs/` script (`PYTHONPATH=.`), subclass `Config` to 2
  steps and 1 seed, cut dev rows and `Population.corpus` to 64 train decks
  (held-out stays unscored), and call `run_fold` with a JSON-dumping tracker
  stub (`allow_nan=False`). Uncut dev rows take >10 min on CPU; peak is 2.3 GiB.
- Staged experiment launches (`etude launch ... --quote`): run documented
  commands verbatim under `doppler run -p etude -c prd -- doppler run -p manabot
  -c prd --preserve-env=RUNPOD_API_KEY --`. Confirm with `etude runs
  --experiment <name>` that nothing launched (`etude report` exits 1 with no
  runs). Against `~/.etude`, locked etude-sdk 0.5.1 fails with `launcher.sqlite
  needs etude >= 0.5.3`; quote with `uv run --with 'etude-sdk[s3,eval]==0.5.3'
  --extra artifacts etude`. Note `launch` has no `--max-usd` (use `etude limit
  set`) and server launches need `--source`. Check presets via `etude check` and
  `Config(updates=…)` `ValueError`. When editing an experiment with live runs,
  preserve resume identity: for each `etude.launch.client.default().standing(<exp>)`
  record, pass `launch.params` to `read_training_jobs(Path(file), given)` and
  compare `job.config` byte-for-byte with `record.launch.spec.config`.
- Live report from mini's evaluation: rsync `mini-heart.local:etude-eval/<study>/track/`
  into `.runs/`, then `ETUDE_TRACK_DIR=<copy> doppler run -p manabot -c prd --
  uv run --extra reports --extra artifacts etude report experiments/<file>.py
  --source r2://manabot/jobs/<experiment> --out <dir>` (~1 min). Empty panels
  with "names tournament …, which nothing holds" mean a stale local track.
- TLA trophy trials (`experiments/tla_trial_template.py`, `manabot/eval/tla_control.py`):
  copy the template to `experiments/<qa>.py`, `git add -N` it, run `etude check`
  and `ETUDE_HOME=.runs/... doppler run -p manabot -c prd -- uv run --extra
  artifacts etude smoke <file> --keep` (~3.5 min; plays heuristic only). Smoke
  training builds from the working-tree snapshot while eval imports the
  checkout's `managym/_managym*.so` — if stale, eval fails with `unexplained
  record_token key …`; rebuild per `managym/AGENTS.md` ("Rust commands and
  bindings"). Verify `out/policies/00000001-raw.safetensors` `hypers` and
  `logit_z_loss_coefficient`. Run `uv run python -m pytest
  tests/eval/test_tla_control.py -k lowers_verified_control_inputs` and compare
  pins against `uv run --extra artifacts python -m
  manabot.recipes.tla_trophy_cohort r2://manabot/jobs EXPERIMENT RUN` under
  Doppler. Quote with `--rent colab-l4-s2 --source r2://manabot/jobs --quote`.
  Screenshot reports with headless Chrome (`--headless=new
  --window-size=1280,20000 --screenshot`). Move `$TMPDIR/etude-smoke-*` into
  `.runs/` and set `ETUDE_HOME` for `etude eval|report --source <it>/track`
  (rerun prints `nothing to play`) and `docs/experiments.md` readout snippets;
  use the isolated store if `~/.etude` requires etude >= 0.5.3. Compare
  heuristic `Code` commit separately across base revisions.
- Hand belief (`experiments/hand_belief.py`): `live --games 64 --steps 50
  --device cpu --out .runs/<x>` (~110 s) must report 362/362 exact roots and
  materialized hands; `demo --checkpoint <x>/opponent-hand-predictor.safetensors`
  takes 3 s. For MLX, swap `experiments.hand_belief.load_hand_predictor` to the
  MLX loader before `demo(path, 7, "mps")` and check exact match with Torch.
- Warm-start experiments declaring remote checkpoint inputs
  (`checkpoint_inputs_for(..., "pretrained")`, e.g. `credit_assignment_forks.py`,
  `tla_turn_lambda.py`) fail `etude smoke` with `input_undelivered` (local smoke
  has no storage). Train one arm locally instead: `ETUDE_HOME=.runs/<x> doppler
  run -p manabot -c prd -- uv run --no-sync etude train experiments/<file>.py
  --job <arm> --config '{"device":"cpu","updates":1,"checkpoint_every":1,"streams":2,"workers":1,"threads":1,"rows":64,"use_pretrained":true}'`
  (~25–28 s, 4.6–5.7 GB CPU; reusing `ETUDE_HOME` caches the R2 parent). Check
  `learning_rate`, `tau`, and `advantage_scale` in the track.
- Deck-schedule screens (`four_set_curriculum.py`, `tla_nested_curriculum.py`):
  train each job one at a time via `ETUDE_TRACK_DIR=.runs/<x>/track uv run
  --no-sync etude train <file> --job <arm> --seed <seed> --config
  '{"device":"cpu","updates":1,"checkpoint_every":1,"streams":2,"workers":1,"threads":1,"rows":64}'`
  (4–6 GB, <=4 min). Then `uv run --extra artifacts --extra evaluation etude
  smoke <file> --step eval --step report --source <track> --keep` (10–20 min E1,
  ~30 min E2). Check real match counts by lowering `eval_jobs` over
  `_curriculum_state` from `tests/eval/test_experiment_files.py`, confirm each
  chart subtitle says `plays.score`, and test stage blends/resume with a narrow
  `tla_trophy.settings` model (`--until updates=2` then `--resume --until
  updates=4` vs uninterrupted, tensor for tensor).
