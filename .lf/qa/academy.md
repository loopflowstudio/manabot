# Academy QA guide

## Starting Academy locally

- Full dev stack (backend + Vite frontend, Ctrl-C stops both): `./scripts/play` (uses isolated `play-venv` via `UV_PROJECT_ENVIRONMENT`).
- Static production bundle check:
  ```sh
  ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build
  ACADEMY_FRONTEND_BUILD=academy/ui/build uv run --no-sync uvicorn managym.academy.server:app --port <port>
  ```
- Keep temporary databases, logs, and `ETUDE_HOME` under `.runs/`. Send `SIGINT` to the Python uvicorn PID (not an outer `uv` wrapper; `nohup` ignores `SIGINT`, so use a pty or direct child process when testing graceful shutdown).
- After Rust edits, rebuild and atomically install `managym/_managym*.so` before starting the server (see `managym/AGENTS.md#rust-commands-and-bindings`).

## Browser and Playwright checks

- Finish `svelte-kit sync`, `npm run check`, and `npm run build` *before* launching Playwright or Vite dev servers (rebuilds mid-run trigger reloads and invalidate revision probes).
- Run from `academy/ui/`:
  - Unit & type checks: `npm run check && npm test`
  - Focused e2e: `npx playwright test e2e/laptop-comfort.spec.ts` (and `play.spec.ts`, `watch.spec.ts`, `replay.spec.ts`, `grouped-decisions.spec.ts`, `partition-piles.spec.ts`).
  - Release/launch/policy/search suites: `npm run test:e2e:release`, `npm run test:e2e:launch`, `npm run test:e2e:policy`, `npm run test:e2e:search`.
- If a failed launch test leaves a taken run name in `academy/ui/test-results/launch/`, delete that directory before rerunning.

## Manual visual and reconnect inspection

- Verify all four `Board.svelte` modes (**Play**, **Watch**, **Replay**, **Study**) at **1280×800** and **1440×900**:
  - Zero page scroll, battlefields >= 400 px combined, floating overlays closed by default.
  - Hand stays uncovered (no strip, chart, or tray overlaps it), hover never shifts layout, and no raw `{W}`/`{T}` mana symbols appear in visible text.
  - Offers appear once per panel; cards are ringed/lifted only for live offers; grouped combat/scry/surveil/partition drafts keep raw single-step offers collapsed until expanded.
- **Real WebSocket drop / reconnect:** put a local TCP forwarder between browser and uvicorn, drop the socket mid-decision, reconnect, and verify pending decision recovery, stale-revision rejection, and `/?game=<id>` resume from `play.sqlite` after a server restart.
- **Two-tab isolation:** open `/?game=<id>` in two tabs, submit in one, and verify the other rejects stale revisions without overwriting `sessionStorage['academy.tab.<game>']`.
