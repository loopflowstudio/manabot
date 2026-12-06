# Evaluation agent guide

- If the diff verifier selects Etude evaluation tests, include `--extra evaluation` in the locked development sync for DuckDB.
- Etude page builds reload repo neighbours; tests building pages while holding module refs must restore saved `sys.modules` entries and drop newly imported neighbours without removing new dependency imports (like Torch).
- For local eval writing replays, set and pre-create `ETUDE_OUTPUT_DIR` beforehand; set a study-specific `ETUDE_TRACK_DIR` for both local eval and report whenever smoke and full tournaments share a name.
- With `CheckpointSlot` + `seeds="every"` against one fixed opponent, compute games from all lines of that job/role in `ExperimentState.lines` so each checkpoint plays one game even when filtering lines.
- Pool fixed pairs across benchmarks by reusing per-deal seating names with `Matches(seating=...)`; declare the primary comparison first because duplicate pending matches are assigned to the first declaration.
- When including cross-experiment tournaments, name omitted colliding sources explicitly and always list evaluated jobs in `Include.jobs` for archive-only sources (an empty `Include.jobs` pulls every training job).
- Use `r2://manabot/jobs` for rental storage when reading checkpoints from other experiments. The launcher issues direct checkpoint URLs within the machine's storage prefix. Scope explicit `--source` listings to the experiment when checkpoints are pinned.
- For a cited tournament, assemble only its stored `TournamentRun` and join matching `done` deliveries on `(run, match)`.
- Give any changed card rollup a new name, never put card evidence in the checkpoint namespace, and never rewrite retained eval tables/files (convert legacy per-file runs explicitly via `etude convert-eval`).
