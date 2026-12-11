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

- A browser opening `/?game=<id>` takes the socket from a script (close 4000). Screenshot mid-script by closing the script's socket, shooting, then sending `{"type": "resume", "game": id}`.
- Over the socket the person is on the play; `config.human_seat: 1` puts them on the draw (the setup screen's "Draw"), which Gemstone Caverns needs.
- Priority passes through to your next turn, so an "until your next turn" effect shows on the board only if you hold your land drop and cast first.
- A `passive` villain casts nothing, so give your own deck the targets; a 40-card deck runs out around turn 30, which ends a script with no offers.
- Reach a deep decision with a `/ws/play` script (`new_game` with `{card: count}` decks and `villain_type: "passive"`, then `command` offers by label), then open `/?game=<id>` to click it.
- Surveil and library order use `arrange-panel`: press each `arrange-unplaced` card's button (surveil then `arrange-bucket-keep`; ordering has no buckets), then `arrange-confirm`.
- Combat is a draft with no `action-option`: when `[data-testid=combat-draft][data-kind=attackers]` shows, click your `.board [data-testid=board-card]`s, then `primary-action`.
- To click a prepared board headlessly, pass `config.seed`, then run a `chromium` script from `@playwright/test` on `/?game=<id>`; keep it inside `academy/ui/` while running (module resolution) and click `[data-testid=action-option]`. No Chrome extension needed.
- Recent moves play back after a load or a Command, so the board and offers lag; press Escape before reading either. A script with no browser build uses `ACADEMY_STATIC_BUILD=1 npm run build` plus `ACADEMY_FRONTEND_BUILD`.
- Games saved by the base: `git archive <base> | tar -x -C .runs/qa/base`, `touch` every extracted `managym/` file (archive mtimes make cargo reuse newer artifacts), build there with its own `CARGO_TARGET_DIR`, serve with `PYTHONPATH` at it and `python -P` (else the checkout shadows it; print `managym.__file__`), then `resume` the same `ACADEMY_TRACES_DIR` on HEAD. Any changed offer description, or any card-data edit to a card in either deck (it moves `state_digest` from step 1), ends a resumed game as `record_diverged`; check that its Replay still opens.

- `new_game.config` takes `{card: count}` decks and `villain_type: "random"`;
  skip `work_status` replies and read `recovery.frame.match_id` (a Command
  carries `command_id`, `answers: []`, `match_id`, `expected_revision`,
  `offer_id` and `prompt_id`, is sent as
  `{"type": "command", "command": {…}}`, and is
  answered by `command_outcome`, whose frame is `update.frame`). One Command
  can send several updates, so drain the socket (about 0.5 s idle; `thinking`
  frames carry no offers) before choosing the next offer
  (a reply's frame is `update.frame`, an observation's `recovery.frame`)
  or it is rejected as `stale_revision`. An unknown
  card fails as "Could not prepare the requested game" (the name is in the
  server log). In a click driver, `Escape` skips the opponent read-out and
  `Space` confirms "No blocks", which has no `action-option` button.
- Art check: `/api/card-art/art/<slug>.jpg?of=object` is 200 with art, 204 when
  the name is shared by several definitions (a second token of a name blanks both).
- For screenshots, run Playwright's `chromium` from a script in `academy/ui/`.
  A finished game opens as a replay at position 0; fill the range input to its
  `max` to see the last board.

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
