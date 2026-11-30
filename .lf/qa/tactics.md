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
