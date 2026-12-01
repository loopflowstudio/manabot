Read when the change touches the tactics suite (`manabot/tactics`, its positions, `admitted.json`) or the `validate` / `score` / `calibrate` commands.

- Retained checkpoints: `.runs/tactics-calibration/checkpoints/{w64,w160l8}/000NNNNN-raw.safetensors`
  (updates 0, 100, 200, 400, 700, 1000, 1500, 2000) with the cohort map
  `.runs/tactics-calibration/checkpoints.json`. A fresh checkout fetches them
  with `doppler run -p manabot -c prd -- uv run --extra reports etude fetch …`
  (see `experiments/reports/tactics_calibration.md`).
- Score: `uv run python -m manabot.tactics score --checkpoint <file> --out .runs/<x>`
  takes about 5–7 s on the M4 Max (4 CPU workers). `--solver random` and
  `--solver heuristic` take about 1 s. Rerunning into the same `--out`
  overwrites and must stay byte-identical; `cmp` the two `results.json`.
  `--solver random` uses one solver seed per deal (seed = deal seed), so it is
  not the ladder's 32-seed rate; 0/36 on 2026-11-30 matched the ladder exactly.
- Validate the whole suite (no paths) in the background: 135 s for 36
  accepts on 2026-11-30. One position takes about 3 s.
- Broken candidates: copy a suite position into `.runs/<x>/cand/` and edit it
  (unknown hand card, a target that fails the win, an extra field, empty
  `traps`, a trap equal to the win, a 7-card deck, a duplicate permanent with
  a bare target). Each must come back `abandon`/`modify` with its code;
  `--admit` on a file outside `manabot/tactics/positions/` must abandon and
  leave `admitted.json` unchanged (`git diff --stat`).
- Calibrate: `uv run python -m manabot.tactics calibrate --checkpoints
  .runs/tactics-calibration/checkpoints.json --out .runs/<x>` takes about
  60 s and must reproduce `experiments/reports/tactics_calibration.md`
  (ρ 0.731 `w160l8`, 0.233 `w64`).
- No tactics process should survive a run: `ps -axo pid,ppid,command | grep
  manabot.tactics`.

Ingestion (`manabot/tactics/ingest`, `python -m manabot.tactics.ingest`):

- The shared source cache is `.runs/tactics-ingest-cache/` (6 MB and 650 KB
  TLA replay prefixes, `cards.csv`, `abilities.csv`, coverage documents and
  Claude replies). Pass `--cache-dir` to reuse it; a new directory fetches
  from `data.17landscapes.com` (300 KB takes about 2 s, yields 23 mythic games
  and no lethal turns, so it shows only the empty funnel).
- `run --source coverage` with the shared cache replays stored Claude replies
  in under 1 s and makes no model call: 17 games, 7 turning points, 0
  positions.
- `run --source 17lands --max-bytes 6000000` takes about 7 minutes wall
  (most of it proofs); run it in the background. Compare
  `positions/*.json` byte for byte against the previous run directory named
  in `scratch/plan.md` (eight files since pass 4).
- `verify --set TLA <position>` takes 5–20 s per file, except
  `tla_fe825bf413d3f152_t9`, whose Flat MC check grows without bound in the
  native mana-payment search (deferred engine Task); skip it or kill it by
  PID.
- Wrong input: a missing `--out`, unknown `--source`, `--set ZZZ`,
  `--max-bytes 0`, a missing file and a non-JSON file each exit non-zero with
  one line.
- An interrupted `run` writes nothing (output is written at the end), so a
  rerun into the same `--out` starts clean; a finished `--out` is refused
  with "already holds data". `kill -INT` does not reach a job started with
  `&` from a non-interactive shell; stop it by PID with TERM.
- Position files from before pass 6 carry `limited_set` and now fail with
  `extra_forbidden`; the format was never published.
- Headless, `lf page open` keeps serving and does not return; stop it by
  PID after it prints the URL.
