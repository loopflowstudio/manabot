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
  takes about 5 s wall for all 115 positions (4 CPU workers);
  `w160l8` update 2000 solves 44/115 (3/10 `playing_around`), 39/91 on
  `--subset tla`, 20/40 on `--subset tla-launch`. `--backend mlx` gives the
  same 20/40 but needs `uv run --extra mlx ...`: plain `uv run` syncs the
  extra away, and a missing extra fails every position with the same
  `ImportError` line. `--solver heuristic` (59/115, the `heuristic_solvable`
  count) takes about 2.5 s, `--solver flat_mc --subset tla-launch` (27/40)
  about 22 s, `--solver random` (32 trials each) about 12 s. Rerunning into
  the same `--out` overwrites and must stay byte-identical; `cmp` the two
  `results.json`, and against an earlier pass's retained `results.json`
  when the change should not move scores.
- A corrupt checkpoint file exits 1 and writes a report with every position
  `failed` and the `NotAContainer` reason repeated per position.
- Validate the whole suite (no paths) in the background: about 245 s for 115
  accepts and 113,396 proof nodes on 2026-12-01 (the ten hidden-hand
  positions dominate). Per-position `nodes` must equal `admitted.json`. One
  position takes 1–5 s.
- Broken candidates: copy a suite position into `.runs/<x>/cand/` and edit it.
  Expected codes: villain hand card → `hidden_villain_card`; mixed villain
  library → `nonuniform_library`; old category slug, empty `traps`, an extra
  `goal`, unknown card → `build_error` (pydantic / build message);
  `win_by` too small or villain life low enough to end early → `build_error`
  naming the line step that never ran; trap equal to the win → `modify`
  `trap_wins`; dropping `allow_prefixes` from a position whose alternative
  root move also wins → `modify` `unintended_line`. On a `playing_around`
  copy (`pay_for_the_counter`): removing the counterspell from villain's deck
  (pad Islands to 39) → `abandon` "needs at least two possible hands";
  `villain_hidden_cards: 0` or the field on another category → `build_error`;
  the win as a trap → `modify` `trap_wins` naming the hand. `--admit` on a file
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
