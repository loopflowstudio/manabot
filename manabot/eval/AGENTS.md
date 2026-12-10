# Evaluation agent guide

- Etude page builds reload repo neighbours; tests building pages while holding module refs must restore saved `sys.modules` entries and drop newly imported neighbours without removing new dependency imports (like Torch).
- For local eval writing replays, set and pre-create `ETUDE_OUTPUT_DIR` beforehand; set a study-specific `ETUDE_TRACK_DIR` for both local eval and report whenever smoke and full tournaments share a name.
- Run neural evals and multi-panel scoring on rented GPUs — never on `mini-r2`/`mini-heart`. High-RAM development Macs may run local `etude eval` after the RAM math in the root `AGENTS.md` (`ETUDE_EVAL_WORKERS=1`, one process, peak RSS leaves ≥1/8 host RAM free; bounded replay/Torch threads); run pure-CPU heuristic and Forge checks locally without renting GPUs.
- When scoring from a frozen source archive, set `ETUDE_SOURCE_DIR` to the archive root and disable Python bytecode writes so the enclosing Git index and generated files do not change the source digest.
- `managym.policy.encode_policy_observations` widens the action axis for full-offer consumers even with `first-legal`; for checkpoint-prefix parity, encode roots with `managym.encode_observation_batch` using the same fixed layout and overflow mode as the vector rollouts. Read native frames on slot-loaded vectors without a vector-wide reset via `semantic_decision_frames_json`.
- With `CheckpointSlot` + `seeds="every"` against one fixed opponent, compute games from all lines of that job/role in `ExperimentState.lines` so each checkpoint plays one game even when filtering lines.
- Pool fixed pairs across benchmarks by reusing per-deal seating names with `Matches(seating=...)`; declare the primary comparison first because duplicate pending matches are assigned to the first declaration.
- When including cross-experiment tournaments, name omitted colliding sources explicitly and always list evaluated jobs in `Include.jobs` for archive-only sources (an empty `Include.jobs` pulls every training job).
- Use `r2://manabot/jobs` for cross-experiment rental storage (the launcher issues direct checkpoint URLs within its prefix), and scope explicit `--source` listings to the experiment when checkpoints are pinned.
- For a cited tournament, assemble only its stored `TournamentRun` and join matching `done` deliveries on `(run, match)`.
- Etude can reuse a tournament member name when a new launch retries identical match keys; scope provenance-sensitive reads to the launch folder before joining member rows to worker attempts or original failures.
- For endpoint readouts, count each TLA deal only when all four legs score. An interrupted worker leaves `matches.retry = true` eligible to resume. A delivered deal with an invalid leg is unscored, not pending.
- Give any changed card rollup a new name, never put card evidence in the checkpoint namespace, and never rewrite retained eval tables/files (convert legacy per-file runs explicitly via `etude convert-eval`).
