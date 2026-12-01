Read when the change touches the tactics suite (`manabot/tactics`, its positions, `admitted.json`) or the `validate` / `score` / `calibrate` commands.

- After a main merge that touches `managym/`, rebuild the extension first
  (CLAUDE.md maturin command, about 75 s on the M4 Max) or positions can fail
  to build against a stale `.so`.
- Retained checkpoints: `.runs/tactics-calibration/checkpoints/{w64,w160l8}/000NNNNN-raw.safetensors`
  (updates 0, 100, 200, 400, 700, 1000, 1500, 2000) with the cohort map
  `.runs/tactics-calibration/checkpoints.json`. A fresh checkout fetches them
  with `doppler run -p manabot -c prd -- uv run --extra reports etude fetch …`
  (see `experiments/reports/tactics_calibration.md`).
- Score: `uv run python -m manabot.tactics score --checkpoint <file> --out .runs/<x>`
  takes about 3.5 s wall for all 105 positions (4 CPU workers);
  `w160l8` update 2000 solves 41/105, 36/81 on `--subset tla`, 20/40 on
  `--subset tla-launch`. `--backend mlx` gives the same 20/40. `--solver
  heuristic` (54/105) takes under 1 s, `--solver random` (32 trials each,
  163/3360) about 12 s. Rerunning into the same `--out` overwrites and must
  stay byte-identical; `cmp` the two `results.json`.
- A corrupt checkpoint file exits 1 and writes a report with every position
  `failed` and the `NotAContainer` reason repeated per position.
- Validate the whole suite (no paths) in the background: about 40 s for 105
  accepts and 110,689 proof nodes on 2026-11-30. One position takes 1–3 s.
- Broken candidates: copy a suite position into `.runs/<x>/cand/` and edit it.
  Expected codes: villain hand card → `hidden_villain_card`; mixed villain
  library → `nonuniform_library`; old category slug, empty `traps`, an extra
  `goal`, unknown card → `build_error` (pydantic / build message);
  `win_by` too small or villain life low enough to end early → `build_error`
  naming the line step that never ran; trap equal to the win → `modify`
  `trap_wins`; dropping `allow_prefixes` from a position whose alternative
  root move also wins → `modify` `unintended_line`. `--admit` on a file
  outside `manabot/tactics/positions/` must abandon and leave `admitted.json`
  unchanged (`git status`).
- Calibrate: `uv run python -m manabot.tactics calibrate --checkpoints
  .runs/tactics-calibration/checkpoints.json --subset tla-launch --out .runs/<x>`
  takes about 13 s for 16 checkpoints × 40 positions. On 2026-11-30, with
  the plan-free villain, it reproduced every row of the frozen
  `experiments/reports/tactics_win_or_lose_calibration.md` (ρ 0.667 `w160l8`,
  0.295 `w64`).
- No tactics process should survive a run: `ps -axo pid,ppid,command | grep
  manabot.tactics`.
