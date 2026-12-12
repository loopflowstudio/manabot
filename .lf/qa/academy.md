# Academy QA guide

## Starting Academy locally

- Full dev stack (backend + Vite frontend, Ctrl-C stops both): `./scripts/play` (uses isolated `play-venv` via `UV_PROJECT_ENVIRONMENT`).
- Static production bundle check:
  ```sh
  ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build
  ACADEMY_FRONTEND_BUILD=academy/ui/build uv run --no-sync python -c 'import sys; from managym.cli import main; sys.exit(main())' academy --no-open --port <port>
  ```
  Bare `uvicorn managym.academy.server:app` serves the API but 404s the UI.
- Keep temporary databases, logs, and `ETUDE_HOME` under `.runs/`. Send `SIGINT` to the Python server PID (not an outer `uv` wrapper; `nohup` ignores `SIGINT`, so stop those with `SIGTERM`, and use a pty or direct child process when testing graceful shutdown).
- After Rust edits, rebuild and atomically install `managym/_managym*.so` before starting the server (see `managym/AGENTS.md#rust-commands-and-bindings`).

- Scene opponent: save one with `tests.fixtures.scene_checkpoint.save_scene_checkpoint(path, DecisionSettings())`, write `{"provider":"manabot","artifact":"<absolute path>","config":{}}`, and pass it as `--policy`. The baseline takes MLX when installed (`uv pip install mlx` in this venv); `MANABOT_EVAL_DEVICE=cpu|mps` covers Torch. Search needs `--decklists open` (`watch` too).
- A browser opening `/?game=<id>` takes the socket from a script (close 4000). Screenshot mid-script by closing the script's socket, shooting, then sending `{"type": "resume", "game": id}`.
- `/ws/play` scripts: `new_game.config` takes `{card: count}` decks, `villain_type` (`"passive"` casts nothing—give your deck targets; 40-card decks mill out ~turn 30—or `"random"`), optional `seed`, and `human_seat: 1` for on the draw (needed for Gemstone Caverns). Skip `work_status` replies, read `recovery.frame.match_id`, and send `{"type": "command", "command": {command_id, answers: [], match_id, expected_revision, offer_id, prompt_id}}`. Replies arrive as `command_outcome` (`update.frame`); drain the socket (~0.5 s idle; `thinking` frames carry no offers) before the next offer or hit `stale_revision`. Unknown cards fail as "Could not prepare the requested game" (name is in the server log).
- Priority passes through to your next turn, so an "until your next turn" effect shows on the board only if you hold your land drop and cast first.
- Surveil and library order use `arrange-panel`: click each `arrange-unplaced` card (`arrange-bucket-keep` for surveil), then `arrange-confirm`. Combat is a draft with no `action-option`: click `.board [data-testid=board-card]`s under `[data-testid=combat-draft][data-kind=attackers]`, then `primary-action`; `Space` confirms "No blocks".
- Headless Playwright scripts (`chromium` from `@playwright/test`, run inside `academy/ui/` for module resolution, no Chrome extension needed): press `Escape` to skip opponent read-out before reading offers or clicking `[data-testid=action-option]`. A finished game opens as a replay at position 0; set the range input to `max` for the final board.
- Art check: `/api/card-art/art/<slug>.jpg?of=object` is 200 with art, 204 when multiple definitions share a name (a second token of a name blanks both).
- Games saved by the base: `git archive <base> | tar -x -C .runs/qa/base`, `touch` extracted `managym/` files (archive mtimes reuse newer artifacts), run its `scripts/build_managym_extension.py` with this checkout's Python and its own `CARGO_TARGET_DIR`, serve with `PYTHONPATH` + `python -P` (print `managym.__file__`), then `resume` the same `ACADEMY_TRACES_DIR` on HEAD. To diff `/ws/play` transcripts between trees, drop ids, timestamps and the frame hashes (they cover the random match id). Offer-text or deck card-data edits diverge `state_digest` (`record_diverged`); verify Replay still opens.

## Browser and Playwright checks

- Finish `svelte-kit sync`, `npm run check`, and `npm run build` *before* launching Playwright or Vite dev servers (rebuilds mid-run trigger reloads and invalidate revision probes).
- Choose unused `ACADEMY_API_PORT` and `ACADEMY_FRONTEND_PORT` to avoid Playwright reusing a server from another checkout. Point `VIRTUAL_ENV` at this checkout's environment.
- Run from `academy/ui/`:
  - Unit & type checks: `npm run check && npm test`
  - Focused e2e: `npx playwright test e2e/laptop-comfort.spec.ts` (and `play.spec.ts`, `watch.spec.ts`, `replay.spec.ts`, `grouped-decisions.spec.ts`, `partition-piles.spec.ts`).
  - Release/launch/policy/search suites: `npm run test:e2e:release`, `npm run test:e2e:launch`, `npm run test:e2e:policy`, `npm run test:e2e:search`.
- If a failed launch test leaves a taken run name in `academy/ui/test-results/launch/`, delete that directory before rerunning.

## Manual visual and reconnect inspection

- Verify **Play**, **Watch**, and **Replay** at **1280×800** and **1440×900**:
  - Zero page scroll, battlefields >= 400 px combined, floating overlays closed by default.
  - Hand stays uncovered (no strip, chart, or tray overlaps it), hover never shifts layout, and no raw `{W}`/`{T}` mana symbols appear in visible text.
  - Offers appear once per panel; cards are ringed/lifted only for live offers; grouped combat/scry/surveil/partition drafts keep raw single-step offers collapsed until expanded.
- **Real WebSocket drop / reconnect:** put a local TCP forwarder between browser and uvicorn, drop the socket mid-decision, reconnect, and verify pending decision recovery, stale-revision rejection, and `/?game=<id>` resume from `play.sqlite` after a server restart.
- Match offer captions without anchoring to their first word (shortcuts prefix the caption). A press during the opponent read-out only dismisses it. Wait for `[data-testid=action-option]:enabled:not([aria-disabled])` before sending a decision.
- **Two-tab isolation:** open `/?game=<id>` in two tabs, submit in one, and verify the other rejects stale revisions without overwriting `sessionStorage['academy.tab.<game>']`.

## Policy event delivery

- Run `uv run python -m pytest tests/academy/test_policy_runtime.py -k 'test_observe_policies_delivers_recent_events_to_waiting_seat'`. Watch's waiting policy must get opponent draws with zone and controller intact but no card slot.
- To check recovery, serve two in-process factories with `managym.academy.launch.serve(policies=…, discover=False)` and log each seat's `view.observation.recent_events`. Step a Watch game, restart on the same traces directory, then reopen the game and compare the re-observed rows seat by seat.

## MTG Arena logs in Watch

- Fixtures live in `tests/fixtures/arena_logs/` (`client.log` with two games and no card table, gzipped 17Lands game with `cards.json` two levels up, Duke–Steuer pro log with its table in `pro_games/`).
- Build with `ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build`, then serve via `ACADEMY_FRONTEND_BUILD=$PWD/academy/ui/build uv run managym academy replay <log> [--game N] --no-open --port <unused> --traces-dir .runs/<dir>` and wait for `ACADEMY_PLAY_READY`. Multi-game logs without `--game` exit 2 with a game table.
- Recording IDs hash the log plus used card rows and reuse stored IDs as is; after projection changes, import into a fresh `--traces-dir`.
- History picker: `/games` → "Open a recorded game file" (`#game-file`, optional `#arena-card-table`, API `POST /api/watch/import/arena-log`). Verify the viewer's own hand ribbon shows names and History colours the viewer's seat blue without labeling log moves "auto".
