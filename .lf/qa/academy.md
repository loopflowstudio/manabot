Read when the change touches Academy (`managym/academy`, `academy/ui`): the table, replays, launch, recovery or browser scripts.

- For the default Playwright config, choose unused `ACADEMY_API_PORT` and
  `ACADEMY_FRONTEND_PORT`. The config reuses servers on the selected ports,
  even from another checkout. Set `VIRTUAL_ENV` to the checkout's `.venv`
  for the backend's `uv run --active`. Tab enters an unused board region on
  its first control with an offer. Use arrow keys to move within the region.
- Academy browser scripts can wait for a ready offer with
  `[data-testid=action-option]:enabled:not([aria-disabled])`. A press during
  an opponent read-out only ends the read-out. If a click stalls while
  previewing an offer, check whether the rows move under the pointer.
- Capture tapped lands with a `fullPage` screenshot.
- Offer text starts with its shortcut number ("1 Play Forest"), so match
  offers unanchored, never `/^Play/`. A game's presentation events are in
  `<traces-dir>/play.sqlite`, `attempts.trace_json` → `events[].presentation`;
  feed them to `walkStops`/`buildCombatTable` in a scratch Vitest to explain
  a walk caption offline. Giant Spider (2/4) against Hill Giant + Lightning Bolt
  (`--opponent search --sims 8 --seed 7`) gives surviving damaged creatures,
  turn-boundary damage and 3–5-creature combats within 19 turns.
  Gray Ogre + Lightning Bolt against Vengeful Bloodwitch + Lightning Bolt
  (same opponent, `--seed 11`) gives signed +1/−1 plate deltas on trigger
  stops and a "did not resolve · illegal targets" fizzle within 14 turns.
  Under reduced motion nothing walks automatically, by design.
- Academy policy/session recovery: build the static SPA before browser servers
  (`ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build`). Then use
  `npm --prefix academy/ui run test:e2e -- --config playwright.policy.config.ts`
  for policy refusal, both Watch seats, original-Command reload and backend
  restart; `--config playwright.search.config.ts` covers explicit Search retry
  and saved evidence. Ports are scoped by `ACADEMY_POLICY_PORT` and
  `ACADEMY_SEARCH_PORT`. The release config covers unified replay, session
  continuation and laptop navigation. Keep generation/builds finished while
  browser proofs run; rebuilding replaces chunks under a preview server.
  A swapped human is native seat 1; check player-target role labels against
  actual native seats. Floating mana has its own disclosure outside player
  status; status retains full policy identity and provenance.
- Configured launch (`managym academy play|replay`, `managym.academy.launch.serve`):
  from a checkout first build the static SPA with
  `ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build`, then set
  `ACADEMY_FRONTEND_BUILD=$PWD/academy/ui/build` (otherwise `site.missing`).
  Plain `npm run build` uses adapter-auto and does not create that directory. Pass `--no-open --port <unused> --traces-dir /tmp/<dir>`;
  port 8000 is often taken. Open READY's `open` address in Playwright to start
  the game. To compare UI revisions, build each into its own directory and
  point a separate CLI server at each build. Use the same decks, `--opponent
  search --sims 16`, `--seed` and human choices to compare the same game.
  Open each launch in its own browser context. For an evaluation record, call
  `tests.fixtures.evaluation_record.evaluation_record(<dir>)` (one kept
  `play_pairings` leg). To test Ctrl-C, start the
  CLI with `start_new_session=True` and SIGINT restored, as below; with `nohup … &`
  SIGINT is ignored and the server looks hung (SIGTERM the Python child then).
  The dev `.venv` serves it with `uv run --extra play managym academy play …`.
  To serve a freshly built debug wheel instead, unzip it to `.runs/<dir>/site`,
  set `PYTHONPATH` to that directory and run a three-line script that sets
  `sys.argv = ["managym", ...]`, prints `managym.__file__` to confirm the
  wheel loaded, and calls `managym.cli.main()`. `--deck`/`--opponent-deck` take
  decklist files (`4 Fork` lines). To drive a game step by step from separate
  `node` invocations, launch Chromium once with `--remote-debugging-port` and
  attach each step with `chromium.connectOverCDP`; contexts from
  `chromium.connect` close when that client exits. Run the scripts from
  `academy/ui` (for `playwright`) and move them out afterwards. When
  `academy/ui/node_modules` is absent, run `npm ci` there first (about a minute).
  A heuristic opponent holding 16 Lightning Bolt aimed them at the player,
  not at creatures, in two MTG-685 games. To test a dies trigger, use a
  constructed engine position instead.
- Turn steps in the table: to stop where skip_trivial would pass, press a
  `[data-testid=bar-stop-<my|opponent>-<step>]` cell until `data-state=every`.
  First-strike damage: `20 Mountain / 20 Mindsparker / 20 Lightning Bolt`
  against `60 Plains`, `--opponent passive --seed 7`, a `combat_damage` stop
  and attacking Mindsparkers reach `COMBAT_FIRST_STRIKE_DAMAGE` on turn 19
  (about 3 min); the Damage cell is `aria-current=step` and the primary reads
  "To regular damage". Read the step from WebSocket frames (`"step":"…"`); the
  bar's current cell can lag the offers by a frame.
- Replay a configured launch's games in the browser: open the launch URL
  first in the same context (it owns the records), then `/replay?trace=<id>`
  (ids from `/api/traces`; `replay_available` is owner-gated) and press
  `Next`. Games saved by another checkout's browser are not yours: copy its
  `play.sqlite` with `sqlite3 -readonly <src> ".backup <dst>"` (the WAL holds
  recent rows) and read each in-process with
  `Recording(id, load_trace(id, dir))`, calling `metadata` and `read` on every
  position.
- Checkpoints as Academy opponents: launch `managym academy play` with
  `MANABOT_RUNS_DIR=<folder of .pt/.safetensors>` and `ETUDE_HOME=<home of an
  etude train run>`; `GET /api/opponents` lists what the picker shows (an
  unreadable file is omitted, not listed; a refused one is listed with
  `available: false` and its reason). The list is read at launch: restart
  the server after adding checkpoints. Without a server,
  `managym academy --policy <alias>.json opponents` (or `opponents --policy
  ...`) lists an explicit policy under its file stem; a missing artifact or
  malformed JSON exits 2 with `ACADEMY_PLAY_ERROR` `policy.unavailable`.
  No action raises a confirm dialog:
  "New game" opens setup in place and the game left stays unfinished in
  History. Check the header names the
  chosen policy before reading the opponent's plays. When this checkout has no
  `academy/ui/node_modules`, keep the script under `.runs/` and load Playwright
  from a sibling checkout with `createRequire('<sibling>/academy/ui/')('playwright')`.
- Snapshot replays (`GameSnapshot.to_replay_json()`): run the `docs/engine-python.md#save-and-restore-game-positions` example from an empty directory, then build a longer snapshot replay on authored decks with `player_policies=("agent", "agent")`, a `shuffle_libraries` and a `determinize` restore mid-game. Open it with `managym academy replay <snapshot.json> --no-open --port <unused> --traces-dir <dir>` (needs `ACADEMY_FRONTEND_BUILD`), press End and compare "Decisions · N" with the replay's action count; collect WebSocket and JSON bodies and check no `"seed"` or intervention names reach the browser. Tamper `state_digest`, `seed`, `actions`, `card_digest` and `schema` in copies: each must refuse. `recording-heading` ("Recorded game") is visually hidden: wait for it with `state: 'attached'`. The final frame of an interrupted snapshot replay has no decision and no perspective control; step back with the "Previous decision" button before checking "Show both hands", and compare both seats' plate Hand counts. To simulate older rules, edit a mid-game action and re-sign `replay_digest` with BLAKE3 over the sorted compact JSON (see `checksummed_replay` in `tests/env/test_game_snapshot.py`): `from_replay_json` must refuse, `walk` must stop `diverged` at that action.
- Game records in Academy (`managym.recording`, `managym academy replay
  <file|dir> --game N`): write records with the `docs/engine-python.md` Record
  games example (a complete game, and one closed after a few steps for
  interrupted), then open each from an engine-only wheel venv in a fresh
  Playwright context: the launcher's `open` address carries no credential, so
  a 403 there is a real failure. `[data-testid=recorded-decision-evidence]`
  holds Value/Update/Policy or "not retained". `etude train
  manabot/recipes/local.py --config '{"record_games": 0.25}'` prints the games
  command. Every self-play recipe takes the same flat keys: `etude train
  manabot/recipes/elemental.py --config '{"updates": 2, "streams": 4,
  "record_games": 1, "statistics": true}' --until updates=1` records eight
  Elemental games and statistics in about 9 s on CPU; a changed key on
  `--resume` must refuse with `run_identity_conflict`. `evaluation_record` writes
  `arena/<match>/failures/<deal>.<leg>.jsonl`. Count `read_records(<dir>)` against the games
  played: duplicates mean a second file in that directory. A different-world
  record can be made by editing `identities.world`/`card_digest` in a copy.
  Stall checks: `"stall_seconds": 0.3` in the local recipe config and
  `touch <out>/diagnostics.request` exercise the watchdog without load; read
  `escalations.jsonl` for one line per real stall.
- Source launch (no installed `managym` distribution, as `scripts/play` runs):
  `UV_PROJECT_ENVIRONMENT=<ignored .runs dir>/play-venv uv run --python 3.13
  --locked --only-group play-runtime python -c 'import importlib.metadata as m;
  m.version("managym")'` raises `PackageNotFoundError` there, so that venv
  reproduces it. Start the API from it with `ACADEMY_CARD_ART_DIR=<empty .runs
  dir>` and curl `/api/card-art/art/<slug>.jpg`: a cold card must return 200
  JPEG and write `<scryfall id>-art.jpg` plus its credit JSON. On the table,
  art is CSS backgrounds, not `<img>`: count `/api/card-art` responses and
  `requestfailed` events instead of `document.images`. The same venv runs the
  release Playwright config as `VIRTUAL_ENV` (the dev `.venv` lacks uvicorn);
  scope it with `ACADEMY_RELEASE_API_PORT`, `ACADEMY_RELEASE_FRONTEND_PORT`
  and `ACADEMY_RELEASE_PROOF_DIR`. `opponent-beats.spec.ts` took 2.3–3.1 min
  per run at load ~200.
- A fresh browser context on `/` of the dev table opens setup directly
  (Play vs Bot / Watch Bot vs Bot, **Deal & Play**); there is no "Set up a
  different game" link to press first.
- Hand ribbons and open hands: Watch starts at `/?watch=1` → **Start watching**;
  **Continue** advances one decision, **Next**/**Previous** step positions.
  Read the halves with `[data-plate-side="opponent"]`'s `data-player-index`,
  `[data-testid=hand-ribbon][data-ribbon=top|bottom]` (`data-out`),
  `card-back`, `plate-choosing` and `hand-toggle`. In Play, the
  `setup-open-hands` switch can be `check()`ed, but the live
  `open-hands` switch in Settings reverts until the server replies: `click()`
  it and wait, never `check()`. Opening the same `?game=` in a second context
  takes the game, so the first tab's switch goes disabled. To see what a
  frame change animates, hook `Element.prototype.animate` in
  `addInitScript` and log calls inside `[data-testid=hand-ribbon]`; polling
  rects misses the 180 ms travels. Passing every offer against the default
  bot ends a game in seconds, which reaches the result card (**Rematch**,
  **Swap play/draw**, **Deal new decks**) quickly. Review's open-hands count is
  under Settings → This game (`open-hands-count`). Settings is the
  `game-menu` `<summary>`, not a button named Settings. Watch's Continue/Next
  is `[data-testid=replay-transport] button[title^="Next position"]`; wait for
  it to enable between presses (its label flips Continue ↔ Next). The short
  case is Play at 1280×800 with **Decisions** open (board ≈531 px): check each
  `[data-testid=player-plate]` has `scrollHeight == clientHeight` and that the
  opponent's land row is not cut under the top ribbon's peek.
- Academy table: `./scripts/play --port <unused> --frontend-port <unused>`; wait
  for the `ACADEMY_PLAY_READY` line (it names Python, native ABI and module
  path), open the frontend URL, press Deal & Play (the landing's start button;
  mocked e2e setups at `/?setup=1` still say Start game), play a land and Pass Turn.
  Stop with SIGINT to the `scripts/play.py` Python process (`pgrep -f
  'scripts/play.py'`); SIGINT to the `./scripts/play` shell wrapper's PID
  leaves both servers running. To play specific cards, open "Import decklist
  files", check "Use imported decks for the next game", set both files
  (`setInputFiles` with counted lines such as `4 Heartbeat of Spring`), press
  "Check decklists", wait for `Ready —`, pick the `passive` opponent with
  `getByTestId('opponent-select').selectOption('passive')`, set
  `getByLabel('Mana payment')` to `auto` so scripts need not pay, and press
  Deal & Play; imported decks take any number of copies.
  Under heavy host load the first frontend probe in `scripts/play.py` keeps a
  fixed 30-second deadline whatever `--ready-timeout` says, so the launch
  fails with `ready.timeout`. Then start the two servers as it does: from the
  root, `uv run --python 3.13 --locked --only-group play-runtime uvicorn
  managym.academy.server:app --host 127.0.0.1 --port <api>`; from `academy/ui`,
  `ACADEMY_API_PORT=<api> npm run dev -- --host 127.0.0.1 --port <ui>
  --strictPort`; poll `/` and `/api/traces` until both return 200. Demos:
  open `/?demo=learn|precision|precision-mana`, wait a second after the
  `connected` badge, then press Start game (an immediate click can leave "No
  game in progress").
  Without a connected browser, run a Node Playwright script from `academy/ui`
  (`import { chromium } from '@playwright/test'`; a fresh worktree first needs
  `npm ci` there, about a minute; Chromium is cached; delete the script
  afterwards). Click only offers: `[data-testid=action-option]` rows (the
  "All legal choices" list sits outside `action-panel`, so a selector scoped
  to the panel misses discard and other list-only prompts) and the panel's
  `primary-action` button (`prompt-action` buttons appear only while Choices
  is folded); other buttons open the deck
  picker or start a game. The stack sits at the foot of the History rail
  under "On the stack · N", top first: read
  `getByTestId('stack-entry').allInnerTexts()` (a triggered ability reads
  `“Card — <trigger>: <effects>” You · resolves next`, an activated one its
  effects, e.g. `“Scry 1”`). Activations are offer rows labelled
  `Activate ability: <card>`, with ` (#n)` when several copies can activate.
  The configured-launch table (`managym academy play`) has no Rematch in its
  header, so detect the end by the right panel's "Game over — no next
  decision." text (or one Rematch button), not by counting two Rematch
  buttons, and bound play loops by time, since the bot can win first. Live bot work
  ("Searching · Seat 2") shows in the table masthead. Nothing needs a
  credential: any browser context opens any game, and a 403 is a real failure.
  Games-page Replay links are labelled `Replay game <id>`;
  select them with `locator('a', {hasText: /^Replay$/})`. The game-over
  dialog moves focus and scrolls the table, so screenshot it as it is.
  For a demo with specific cards, check that art for an uncached card loads
  through the same launch the person will use. Hover a card name to read
  `[data-testid=card-rules-text]`. During an active decision, hover cards and
  offers and tab through them. Keep the prompt, committed facts and hints
  distinct, and check that changing a preview leaves adjacent panels and action
  buttons in place. For a multi-step payment, make a contribution and check that the
  panel shows what committed, what remains payable and what is still floating.
- Live network recovery: browser offline emulation may leave an existing
  WebSocket connected. To prove recovery, put a local TCP forwarder between the
  browser and the real server, destroy its active socket pairs, stop listening
  until the disconnected/reconnecting badge appears, then listen again. Keep
  the backend process alive so its real session survives. Compare match,
  revision, frame hash, projection and offers after recovery; do not retain
  resume credentials in receipts. Close the forwarder after the browser exits.
  Accepted Commands carry their next frame in `update.frame`; recovery carries
  it in `recovery.frame`. Capture both when observing the wire. At game end the
  result deliberately receives focus and may scroll; assert document stability
  during active decisions. After Play Again, select the completed replay by its
  result label, since the newest entry is the unfinished next game.
- Trained-policy Play/Watch/Search: train a checkpoint at this checkout
  (`uv run etude train manabot/recipes/local.py`, about 30 s) and register
  `{"provider": "manabot", "artifact": "<abs path>/out/policies/<update>-raw.safetensors", "config": {}}`
  with `managym academy --policy <file>.json play|watch`. A checkpoint trained
  before syncing main can pass the picker yet fail Start with "Failed to load
  the selected opponent." (catalog vocabulary grew); retrain rather than debug
  it. A completed Play game's evidence opens
  from `/replay?trace=<id>` (ids from `/api/traces`) via "Inspect bot search".
  An Elemental recipe policy (`etude train manabot/recipes/elemental.py
  --config '{"updates": 2, "streams": 4}' --until updates=1`, about 10 s)
  binds the roster: launch it with `--deck elemental_ur --opponent-deck
  elemental_gw`, otherwise `setup.invalid` names the roster decks. Offer
  texts carry a number prefix (`1 Play Plains`), so match offers without `^`.
  X offers read `X = n`: `24 Plains / 16 United Front` against `40 Forest`
  with `--opponent passive` reaches one after four lands. Checkpoints with
  world or exact-deck bindings written before an appended input column load
  on their saved prefix.
- Record `uptime` when the Academy table stalls or Vite fails startup. MTG-320
  QA observed both at load averages around 300, but did not establish a cause.
  Repeat on an idle host before attributing a stall to the change or to load.
- Grouped decisions (combat drafts, Scry, Surveil, OrderLibrary): the live
  `decision_group` arrives beside the frame; drafts preview through `POST
  /api/games/<game>/decision-group-preview` and Confirm sends one `decision_group_command`
  WebSocket message (count `framesent` types). `[data-draft]` on a card is
  `can`, `in` or `armed`; confirm only once `[data-testid=primary-action]` has
  `data-draft-ready=true`. Collect creature ids before clicking: a locator over
  `[data-draft=can]` shifts as cards are drafted. A creature cast this turn is
  its own pile, so "Attack with 4" can sit beside "3 of 3 Raging Goblin".
  For library groups, import `12 Island / 12 Swamp / 20 Bilbo Baggins,
  Burglar / 16 Diresight` against `60 Plains` with `--opponent passive`:
  Take a Glance ({U}, Scry 2) is castable on turn 1 and Diresight (Surveil 2,
  then OrderLibrary when both are kept) on turn 3. Drive
  `[data-testid=arrange-panel]` by its buttons (`Put X on top|bottom`,
  `Put X in graveyard`, `Add X to order`) and `[data-testid=arrange-confirm]`;
  the raw per-card offers are in the closed `[data-testid=per-creature-choices]`.
  One raw step on Scry 2 leaves one card, below the group threshold, so the
  panel gives way to raw offers. Recorded rows are per native step with
  command ids `authority.decision_group.<id>.<n>` in
  `canonical_replay.decisions` of `<traces>/play.sqlite`. Land and spell offers
  are `[data-testid=action-option]` rows in "All legal choices", not in
  `[data-testid=action-panel]`. Placed rows move with `Move X to
  top|bottom` and `Unplace X`. Raging Goblin attacks need a script that plays
  Mountains, or the game decks out with no combat. To exercise an authority
  rejection from the real browser, `page.routeWebSocket(/.*/, ws => …)` with
  `ws.connectToServer()` and rewrite one outgoing `decision_group_command` plan (empty
  `bottom` on Scry 2): the server answers `rejected` with "Place remaining
  cards before confirming", the game stays at the Scry, and Confirm stays
  disabled until the draft is edited.
- PartitionPiles live: import `24 Island / 36 Curator of Destinies` against
  `60 Plains`, passive opponent, automatic mana; a script that clicks "Keep",
  "Play Island" and "Cast Curator of Destinies" reaches the split in about a
  minute. The `decision_group` arrives while the board still walks the cast and
  trigger: `[data-testid=partition-panel]` (like ArrangePanel) is absent and
  the rail Confirm is disabled until the walk ends, so detect the decision from
  received WebSocket messages (`decision_group.kind === 'partition_piles'`), never by
  clicking `primary-action` as "pass" — it becomes the split's Confirm. Toggle
  a card with its `[data-testid=partition-card] [data-testid=board-card]`.
  Recorded rows are `Put <card> in the face-down|face-up pile` under
  `authority.decision_group.<id>.<n>`, then the opponent's `Choose … pile`.
- Payment previews (`[data-testid=payment-preview]`, `POST
  /api/games/<game>/payment-preview`): the panel exists only once a payment
  offer has been previewed in the current decision, so read it with a count
  check. Arrival focus previews the first offer as soon as a game starts; a
  `page.route` for failure or delay must be installed before Start game.
  Compare `[data-payment-source]` ids with the frame's tapped permanent ids
  after the commit. `trigger_order_server` with `payment_fixture: true` in the
  `new_game` config gives a ready Lightning Strike payment with nine offers.
  Playwright's release configuration starts the fixture server for
  `e2e/mana-payment.spec.ts`.
  Rebuilding the SPA stops running `npm run preview` servers; restart them.
  For a fixture-free game, `managym academy play --deck <f> --opponent-deck
  <f> --opponent passive --seed 7` with `18 Mountain / 18 Forest / 12
  Badgermole Cub / 12 Lightning Bolt` against `60 Plains` reaches an
  all-sources cast (turn 3), a real source-choice prompt with triggered mana
  (turn 5, after earthbending the Mountain) and a Bolt target → payment flow
  (turn 7). Cub's earthbend trigger asks for a land target after it resolves.
  A launch starts one game: every context that opens its URL takes up that
  same game (the last one opened holds it), and once the game is over the
  URL opens its Replay. Restart the server for a fresh launch id.
  **Open replay** is a link, not a button. The tab's game is
  `localStorage['academy.game']`; its in-flight Command and last frame are
  `sessionStorage['academy.tab.<game>']`.
- Search (search-capable policy in Play/Watch): the hosted default
  (Manabot · TLA Trophies u1000, w64, loads as MLX float32 on Apple Silicon)
  supports Search, so `./scripts/play` needs no training. Setup defaults to
  Closed decklists for the held-out pool, where Search presets are disabled
  ("Search needs open decklists"): choose Open under Decklists first, then
  Quick (16×12) or Thorough (128×12). Wait for `networkidle` plus a second
  before clicking setup controls; earlier clicks are lost to hydration. In
  Watch, seat 1 defaults to Heuristic (no Search), so the policy's search
  combobox is the second `getByRole('combobox', {name: /search$/i})`. In
  MTG-677 QA at load ~60, Quick searches took ≤0.29 s and Thorough a median
  0.61 s (max 0.78 s); about 70% of bot decisions were settled by the 0.01
  prior floor with zero rollouts. The UI uses a 30-second ceiling. Exercise
  the completed-probe and retry paths with
  `managym.search.search_decision` on a position from
  `experiments.search_sweep.positions` and a small `decision_seconds`.
  For a custom checkpoint, `uv run etude train manabot/recipes/local.py`
  and register `{"provider": "manabot", "artifact": "<abs path>", "config": {}}`
  with `managym academy --policy <alias>.json play --opponent <alias>
  --search '{"worlds":16,"depth":12}'`. To time decisions
  without a browser, drive `create_watch`/`step_watch` in-process as
  `tests/academy/test_search_baseline.py` does. Retained evidence is in
  the attempts table's `trace_json`
  (`events[].bot_decision.mirror`, including `searched_actions`);
  a finished game's `/replay?trace=<id>` shows it under each bot choice's
  **Search detail**. To probe reconnect, set a larger Custom budget, click an
  offer that hands priority to the bot, and reload while the table says the
  bot is searching. The game must stay `active` and resume at the committed state.
- Live Academy QA without fixtures: build first, then start the ordinary
  `managym.academy.server:app` with `ACADEMY_TRACES_DIR` pointing into an ignored
  `.runs/` directory and `ACADEMY_PLAY_RECORD_ORIGIN=automated_validation`.
  A synced dev `.venv` (`--extra play --extra dev`) has uvicorn, FastAPI and
  the `manabot` bot providers: `.venv/bin/python -m uvicorn
  managym.academy.server:app` offers the hosted policy as opponent and in
  Replay's "Policy to analyse with". The play-runtime venv
  (`UV_PROJECT_ENVIRONMENT=<ignored .runs dir>/play-venv uv run --python 3.13
  --locked --only-group play-runtime uvicorn …`) has no providers, only Random
  and Passive. Without `UV_PROJECT_ENVIRONMENT`, `--only-group` syncs the
  shared `.venv` down to that group. Saved games are rows in
  `<traces>/play.sqlite` `attempts.trace_json` (`config` omits default
  settings). In zsh, pass multi-word script arguments explicitly, because
  `set -- $m` does not split. After a deliberate float, if Pass is the only legal
  action, forced-decision skipping passes it and the mana expires. To see a pool
  in the table, float from one of two untapped sources.
  Run `ACADEMY_API_PORT=<api> npm run preview -- --host 127.0.0.1 --port <ui>
  --strictPort` from `academy/ui`. Browser frame probes must read accepted
  Commands from `message.update.frame` as well as `message.recovery.frame`;
  otherwise a reload comparison uses a stale opening frame. For a short real
  target/recovery game, import `20 Mountain\n40 Lightning Bolt` against
  `40 Plains`, select Passive, play Mountains and cast Bolts at Villain.
  Replay's newest entry can be an unfinished Play Again attempt: select the
  completed result explicitly before checking Next frame. Playwright offline
  mode did not close an existing localhost WebSocket in the MTG-355 run; it
  alone does not prove disconnect/reconnect behavior.
- For a genuine local connection interruption, put a TCP forwarder between the
  browser and the ordinary same-origin Academy CLI server. Stop its listener and
  destroy both sockets of every forwarded pair; observe disconnected/reconnecting
  and disabled offers, then restore the listener. Compare the pending frame and
  recorded event identities before and after. Keep credentials out of receipts.
  Also reload the whole page: a delta reconnect alone cannot detect a persisted
  presentation cursor suppressing the tail when in-memory history is empty.
  Fresh reload can recover older facts absent from an authored demo's initial
  prefix; require committed facts to remain, with unique rows and no old motion.
  Let keyboard Home scrolling settle before measuring a reading anchor. Prompt
  kinds in frames are lowercase; `data-action-space-kind` uses uppercase names
  such as `CHOOSE_TARGET` and `LOOK_AND_SELECT`. Identical card copies fold
  into one canonical offer with `aliases[]`; click or drag any copy (for fanned
  cards in a hand ribbon, wait for animations to settle and grab the uncovered
  left slice `x + 14`; in a battlefield pile, index 0 sits on top so later
  copies expose their right edge `width - 6`).
  In Replay, open Consequences with a real pointer click at the final frame;
  setting `<details>.open` cannot detect a hand overflowing over its summary.
  Check the hand ends above history. Recorded terminal results have no next-game
  action and must leave keyboard navigation available; the live Play Again
  dialog retains its focus behavior.
- Play/Inspect QA: fresh storage starts in Inspect. In Play, activate the exact
  hand `[data-object-id]` by pointer or Enter, then commit its labeled
  `[data-offer-id]`; selection, Inspect card, mode switches and Escape send no
  Command. Only an unambiguous cast/play-land source supports drag: move at
  least 8 CSS px and release in `[data-testid=play-drop-area]`. Verify outside
  release and Escape during capture send nothing and leave no selection after
  the compatibility click. Observe WebSocket frames without rewriting them and
  compare each deliberate Command's match, revision, prompt and offer.
  Open History and settings before selecting a card and before a payment choice
  at 1280×800: inspect screenshots and compare `.decision-controls`, `.offer-list`
  and `[data-testid=automation-status]` rectangles. Parent panel bounds alone
  miss overflowing children. Repeat with 100 offers; the list must scroll
  independently while controls remain visible. Use Edit stops, change a whose-turn
  checkbox, wait for the authority update, then reload; check settings and pending
  frame as well as the separate persisted Play preference. A second tab must
  have no resumed game. Initial automatic history may precede a launch's received
  tail; compare that tail exactly to the saved source and the full saved prefix
  to Replay, retaining explicit unavailable-prefix labels.
- A checkout without `academy/ui/node_modules` needs `npm --prefix academy/ui
  ci` before the static build. In the board UI, start a policy game from the
  header's "New game" (selects, then "Start game") and click
  `[data-testid=action-option]:not([disabled])`; stop a `Popen` server with
  `os.killpg(pid, SIGINT)`.
- Manual mana payments in a real game: `managym academy play --deck <f>
  --opponent-deck <f> --opponent passive --seed 11` with `14 Kyoshi Village /
  10 Plains / 16 Youthful Knight` against `40 Plains` reaches Village + Plains
  (exact {1}{W}, no stop) on turn 5 and Village + 3 Plains on turn 9 when the
  script plays Village first, then Plains. The rail's turn number (`li.turn`
  `data-turn`) is the last log entry, not reliably the current turn; to cast
  "the turn after the last land", drive `GameSession.new_game`/`hero_command`
  by offer labels in Python and read `projection.turn.turn_number` and each
  permanent's `entered_this_turn`. Plain non-creature, non-animating lands
  played this turn are interchangeable with earlier copies; creatures,
  non-lands, and self-animating lands (e.g. Soulstone Sanctuary) stay distinct.
  Mid-payment color choices are MODAL frames with
  `decision_context.stage == "mana_color"`. The table's client Auto-tap
  (on by default) submits "Pay the cost" at every mandatory payment, so the
  browser never shows a native payment stop and Moves reads
  `Auto-tapped {1}{W} for <spell>`. To turn it off, open
  `[data-testid=game-menu]` (Settings) and click the switch
  `[data-testid=auto-tap-toggle]` (a hidden-styled `input[role=switch]`:
  wait for it `attached`, check `isChecked()`), close the menu and wait for
  the header chip `[data-testid=chip-auto-tap]` to read "Manual tap".
  "Pay the cost" renders as "Auto pay". A payment's taps fold into its
  "Cast …" move. During attacks the per-creature offers sit in a closed
  disclosure, so a driver waiting for a visible `action-option` stalls:
  also accept `[data-testid=primary-action][data-draft-ready=true]` and click
  it ("No attack"). A tapped land is drawn as a landscape box (`.turned`,
  aria-label "… — Tapped"), not a rotated picture; count `.turned` rather
  than judging a screenshot. Ward payments come from a real `GameSession` with
  `villain_type: "random"`, `{"Island": 22, "Waterfall Aerialist": 18}` and a
  Mountain/Kyoshi Village/Plains/Lightning Bolt hero (seeds 3, 5, 7 reach
  Bolt → Ward {2} stops at `stage == "resolution_payment"`).
  `14 Gruul Guildgate / 6 Mountain / 6 Forest / 14 Gray Ogre` (seed 11) reaches
  Guildgate + Forest + Mountain (exact {2}{R}, no stop). Gruul Guildgate
  enters tapped, so casting on the turn the second Guildgate is played is
  again exact; cast on a later turn to reach the two-Guildgate stop, color
  modal and second stop. To check a browser game's choices exactly, replay
  the hero's recorded `action_description`s from `attempts.trace_json` through
  `GameSession` with the recorded `config` (drop `hero_source`,
  `villain_source`, `seed_was_requested`). Rebuild the static SPA
  after any `academy/ui` change; a configured launch serves the stale build silently.
- Folded offers over identical objects in a real game: the offer's
  `subjects[0]` is the copy the engine acts on and `aliases[]` are the other
  copies as `SubjectRef`s (`alias.id.entity` is the board card's
  `data-object-id`); a `DeclareBlocker` offer's subjects are
  `choice:<blocker>`, `target:<attacker>` and its aliases are attackers; a click or drag on any copy sends the one offer and
  the engine plays, taps, targets or blocks the canonical copy. Read frames
  from the WebSocket (`payload.recovery?.frame ?? payload.update?.frame ??
  payload.frame`) and click rows by `[data-testid=action-option][data-offer-id=N]`
  rather than text. Reached with configured launches (`--order play` unless
  noted): `kyoshi` (14 Kyoshi Village / 10 Plains / 16 Youthful Knight)
  against `40 Plains` passive, seed 11: three Plains fold into one Play
  Plains on turn 1, five Knights into one cast, and Village + 3 Plains at
  `{1}{W}` by turn 7 with Auto-tap off. `22 Mountain / 30 Raging Goblin /
  8 Burst Lightning` against `60 Plains` passive, seed 5: three-to-four goblin
  attack drafts by turn 3. The same deck mirrored against `heuristic`,
  `--order draw`, seed 5: a block stop on turn 3 with one blocker against
  three attackers (two fold). `22 Mountain / 8 Raging Goblin / 30 Burst
  Lightning` against that goblin deck (heuristic, draw, seed 5): Burst
  Lightning targets on turn 3 with two folded attackers. Creatures that
  entered on different turns stay separate. Hand cards lose `.playable`
  during the turn read-out: wait for `[data-testid=walk-now]` to disappear
  before clicking or dragging board cards. After game over the captured
  frame may still show the last decision; detect the end by the visible "Rematch"
  button. Attack and block drafts confirm as one `decision_group_command`
  (no `command` messages); its `plan` may name an alias, which the engine
  resolves. A drafted block moves its attacker's pile to the front of the
  row (`alignCombatRows`), so read card boxes after the draft before judging
  where a block line ends. `60 Plains` against `60 Plains` passive, seed 3, passing every
  priority, reaches a cleanup discard from eight identical Plains on turn 2:
  there is no prompt, the graveyard simply gains one. `managym academy watch
  --player heuristic --player heuristic` opens paused at position 1/1: press
  Start watching if shown, then the replay bar's **Play**. Which goblin each prompt named is in `attempts.trace_json`
  `events[].actions[].focus`. To record a game on the pre-change engine,
  `git worktree add --detach /private/tmp/<x> <base>`, build its wheel with
  this checkout's `.venv/bin/maturin build --release` and `CARGO_TARGET_DIR`
  under `.runs/` (about 10 minutes), place its `.so` there and run the CLI
  from `/tmp` with `PYTHONPATH=/private/tmp/<x>`; the main checkout's `.so`
  may not match its Python.
- Board drags and combat drafts in a real game: import `22 Mountain / 30 Raging
  Goblin / 8 Burst Lightning` against `60 Plains` with Passive and Automatic
  payment; haste goblins give a multi-creature attack draft by turn 3 and
  Burst Lightning a stack-to-plate target drag. For blocks and a trigger
  target from the battlefield, play Elemental GR against Search 16 on
  Elemental GW (Badgermole Cub's earthbend asks for a land). After each
  accepted Command the server sends `command_outcome` twice: first with
  `work.state` `running` (the board is not live; keys and the draft runner
  wait), then `complete`. Wait for `[data-testid=game][data-live=true]`
  before the next key. During a live combat draft the per-creature rows sit
  in the closed `[data-testid=per-creature-choices]` disclosure, so their
  `innerText` is empty; number keys do nothing there. Drag with
  `page.mouse` down/move in steps/up; target `.board` cards with
  `:not(.hand *)`, since `.board` also contains the hand. A long QA session
  is easiest from one persistent Playwright process; a new context reaches
  the same game by `/?game=<id>`. Bash background jobs stop after their
  timeout, so give it `timeout` up to 2 h.
  The leftmost creature sits flush against the player plate: start an
  attack sweep on a creature or on empty row space, since a press on the
  plate is ordinary text selection. To change decks, press the board's "New
  game" (setup opens in place; the game stays resumable in History), choose
  the decks and Start game. The release
  proof's API server needs `VIRTUAL_ENV=<checkout>/.runs/play-venv` (or another
  env with uvicorn) for `uv run --active`; targeted specs reuse running dev
  servers when `ACADEMY_API_PORT`/`ACADEMY_FRONTEND_PORT` name them.
- Study (Review analysis, Show analysis, Games record) as a returning user:
  drive games with Playwright `launchPersistentContext(<.runs dir>)` so `/`
  returns to the unfinished game; any context may analyse any game, finished
  or not (Settings → Analysis → "Analyse with…", `[data-testid=analyse-with]`;
  the menu is `[data-testid=game-menu]`). For games written by an older build, `git worktree
  add --detach /private/tmp/<x> <base>`, build its SPA there, and run it with
  this checkout's `.venv/bin/python` from `/tmp` (cwd on `sys.path` otherwise
  loads this checkout) with `PYTHONPATH=/private/tmp/<x>` and
  `ACADEMY_FRONTEND_BUILD` pointing at its build; when the Rust diff is only
  additive, this checkout's `.so` serves (the main checkout's may be stale).
  Start the CLI as `python -c 'from managym.cli import main; main()' academy
  ...` (`-m managym.cli` exits silently); stop a `nohup … &` server with
  SIGTERM. Enable live overlays and charts mid-game, not only from turn 1, and
  check that axes, `%` units and hover readouts are legible. A real checkpoint
  from `etude train manabot/recipes/local.py`
  analysed a 130-event game in about 5–60 s depending on load.
  The Bolt-deck acceptance spec never meets long option names or a stack
  item; check Review's rail at a Lessons v Allies decision (Learn has nine
  options) and with **See its line** open, which passes no `onjump`.
- Battlefield badges in a real game (`managym academy play` with imported
  `--deck`/`--opponent-deck` files and `--opponent passive`): drive it with a
  Node Playwright script copied into `academy/ui` (move it out afterwards).
  Hand cards also carry `data-testid=board-card`, so scope by aria-label.
  In Play, clicking a permanent with one offer commits it (Fire Nation
  Cadets' pump), so open Inspect by hovering and waiting about one second,
  then read `[data-testid=inspect-card]`. Read the turn from
  `getByText(/^Turn \d+/)`. Each new context replays the same seeded deal, so
  use a different `--seed` or deck to reach other cards. After game over,
  "Review this game" opens the replay at position 1. Press End, then the
  "Previous" button, to reach the final board. With
  `UV_PROJECT_ENVIRONMENT` and `--only-group play-runtime`, managym is not
  installed, so uncached card art returns 500 (`PackageNotFoundError` in
  `card_art.py`). Use a cached card, or install the wheel, when art matters.
  Start several launch servers from Python `subprocess.Popen(...,
  start_new_session=True)`; macOS has no `setsid`. Attacking cards are
  rotated, so `getBoundingClientRect` overlap checks between chips and `.pt`
  report false overlaps on them; confirm those in a screenshot. Watch with
  `--player random` twice shows no `.policy` pill; the pill case is covered by
  `e2e/card-badges.spec.ts` ("recorded Watch badges") or a trained policy.
  Useful real-game cards: Watery Grasp and Path to Redemption (Auras that name
  themselves as a restriction source), Tiger-Dillo (own conditional
  restriction), Sokka with Ty Lee (granted Menace/Prowess named in Inspect).
  Printed "can't block": 12 each Swamp, Mountain, Falkenrath Forebear, Blood
  Hypnotist and Vampire Interloper against `60 Plains`, `--opponent passive
  --seed 3`. Playing a land and then casting each turn puts all three on the
  battlefield by turn 13. Battlefield cards are
  `[data-testid=board-card]:not([data-testid=hand-ribbon] *)`. Same-name
  cards stack, so hover with `force: true`. Opponent playback has no offers,
  so press Space until offers appear.
- Swap sides (Play → Settings → This game, `[data-testid=swap-sides]`): a
  policy launched from `etude train manabot/recipes/local.py` needs
  `--deck ur_lessons --opponent-deck gw_allies` (otherwise `setup.invalid`).
  Each fresh browser launch of the same `?launch=` URL starts a new game as a
  new player, so drive the whole game, swaps and reloads in one script. The
  flipped board publishes immediately after policy build (with `work.state`
  `running`) before the bot plays the seat you left; the settled turn can
  still take seconds (at load ~110 policy build was 1.2 s and the new
  runner's first decision 4.3 s, which a fresh game's first bot move also
  costs). To time the server path, start the CLI from a small script that
  wraps `GameSession.swap_sides`, `_build_swap_policy` and `_advance` with
  `perf_counter` and then calls `managym.cli.main()`. The live line's caption
  (`/decisions? read/`) shows how many readings it holds; after a swap it must
  restart from the new seat. In browser scripts, read optional elements with
  `count()`: `innerText().catch()` on an absent one waits the full 30 s
  timeout and looks like a slow server. For a dark screenshot, pass
  `colorScheme: 'dark'` when launching the context; `emulateMedia` after load
  can capture the theme's transition with unreadable text.
  A driver that clicks offers must filter with
  `[data-testid=action-option]:enabled:not([aria-disabled]) >> visible=true`:
  during a live combat draft the per-creature offers sit hidden under a
  collapsed disclosure and the decision commits with the `No attack`/confirm
  button, whose `kbd` reads `Space` (press Space when no offer is visible).
  `/api/traces/{id}`, `/recording` and `/decisions` refuse an unfinished game
  with `participant_credential_required`; fetch them inside the player's
  browser profile with headers `x-etude-participant-tokens` (localStorage
  `etude.play.record-credentials` plus `etude.play.player-credential`).
  `--decklists closed` works with swaps; restart the server to interrupt a
  game rather than waiting for it to end.
  `play-session.spec.ts` (release and default configs) fails six tests on
  this branch's base, looking for a "Seat 1 controller" select no GameSetup
  renders; compare against a revert before reading it as a regression.
- Priority stops in a real combat (MTG-475): `managym academy play --deck
  <f> --opponent-deck <f> --opponent heuristic --order play --seed 3 --no-open
  --port <unused> --traces-dir .runs/<dir>` with `24 Plains / 18 Savannah
  Lions / 18 Razor Rings` on both sides (the `heuristic` alias needs provider
  discovery: do not pass `--no-discover`). Seed 3 attacks with Rings castable
  on hero turn 5 and the heuristic attacks on turns 8–14. A launch URL
  opened in a new browser context resumes the same game (a launch starts one
  game); start another server for a fresh deal. Read
  `game[data-step]`, `[data-turn]`, `[data-turn-owner]` per decision; the
  StopBar cells are `[data-testid=bar-stop-<my|opponent>-<step>]` with
  `data-state` off/every/once, and a click cycles off → every → once. Seed
  legacy storage with an `addInitScript` guarded by a flag key, or reloads
  reseed it. Escape does not close the top-bar Menu; click
  `[data-testid=game-menu]` again. Auto passes are `auto: true` events in
  `attempts.trace_json`. A Once stop must hold the window it arrives at:
  check the priority offers appear there before the bar turns Off.
- Resume across a restart (MTG-488): `./scripts/play --port <api> --frontend-port
  <ui>` with `UV_PROJECT_ENVIRONMENT=$PWD/.runs/play-venv` and
  `ACADEMY_TRACES_DIR=$PWD/.runs/<dir>`; start with **Deal & Play**, decide a
  few times, close the persistent context, SIGINT the `scripts/play.py`
  Python process (a `nohup … &` launch still accepts SIGINT there), start it
  again on the same traces dir. Bare `/` in the same profile and History's
  **Resume** (`/?game=<id>`) both return to the pending decision; a fresh
  context opens `/replay?trace=<id>` with Play on from here
  (`[data-testid=play-on]`, then `[data-testid=start-played-from]`).
  `attempts` columns are `id`, `status`, `ending_reason`, `num_events`. In
  combat the per-creature offers are hidden: click visible offers only and
  fall back to `[data-testid=primary-action]` ("No attack"). A configured
  launch with `20 Mountain / 40 Lightning Bolt` against `40 Plains`, Passive,
  seed 7 ends in 9 turns with 17 clicks preferring Bolt → "Target Passive
  player".
- Scripted Play with chosen cards (no file upload needed): a fresh worktree has
  no `.venv`; `uv venv --python 3.13 && uv sync --extra play --extra dev`
  builds the release engine and installs it editable (about 10 min at load
  ~85). On `/?setup=1` the opponent picker's values are `policy` (the
  registered checkpoint), `random` and `passive`; there is no heuristic. After
  "Import decklist files" and the "Use imported decks" checkbox, `fill` the
  two textareas in order (`locator('textarea').nth(0|1)`) with counted lines.
  Clicking the summary from a script can leave the checkbox unclickable
  ("not stable", then "not visible"); open the `<details>` with
  `evaluate(d => { d.open = true; })` before checking it. The
  Play page has no Seed field, so deals vary. Combat is drafted on the board:
  the per-creature offers are hidden, so click every `.board
  [data-testid=board-card][data-draft=can]` and then `primary-action`, and
  restrict offer clicks to `:visible`. A passive opponent discards to hand
  size, which fills its graveyard by about turn 4.
- `managym academy replay` from a checkout whose venv has no `managym`
  console script: `ACADEMY_FRONTEND_BUILD=$PWD/academy/ui/build .venv/bin/python
  -c "import sys; from managym.cli import main; sys.argv=['managym']+sys.argv[1:]; main()"
  academy replay <file> --game 1 --no-open --port <unused> --traces-dir <dir>`.
  A fresh checkout needs `npm --prefix academy/ui ci` before the static build.
  Start it in the background and kill the Python PID (not a `uv` wrapper).
  Vector evaluation records against `heuristic:64` open in Replay. Inspect
  choices on both seats and check that revealing both hands leaves the
  acting viewer's history identical. Replay counts every reconstructed
  choice. The source file counts only the checkpoint's choices.
  `--game` is a zero-based line index in a deal file (`--game 4` in a
  four-leg file is `replay.game_unknown`). Start launchers that share a
  `--traces-dir` one at a time: two at once fail one with `replay.rejected`
  "database is locked; open the trace with the revision that wrote it".
  "Show both hands" starts on for evaluation games: `uncheck()` it before
  comparing History (the rail section under the `History` heading) and
  counting `[data-testid=card-back]`. An edited record (changed
  `player_policies`, or an action) still opens, stopped at the divergence:
  `recording-status` reads "Stopped at decision N · saved recording only".
  Drivers: `.runs/qa506/drivers/{walk,hist,status}.mjs`, copied into
  `academy/ui` to resolve `@playwright/test`.
- Live Play has no `heuristic` opponent; use `--opponent search-64 --sims 8`.
  Against a debug extension each search decision takes 10–20 s, so a
  150-second scripted game reaches about turn 9. Opponent read-outs block
  offers: press Space when no offer is enabled (`.runs/qa506/drivers/play.mjs`).
  On a loaded host (load average ~60) a debug `search-8` decision took over
  30 s; wait at least 30 s per offer before calling a game stuck. The server
  process shows the search as CPU; 0 % with "Choosing…" means the client is
  still walking the read-out. If `heuristic` is refused as
  `opponent.unavailable`, this venv has no `manabot` distribution (no
  `managym.bots` entry points); use `search-8` rather than resyncing a shared
  environment. A Playwright `launchServer` drops its contexts when a client
  disconnects, so each driver run opens its own context and the launch URL.
- Double-faced back faces (Ironfang, Insectile Aberration, TLA's Aang faces)
  have no art: their pool rows carry no `scryfall_id`, so
  `/api/card-art/art/<slug>.jpg` answers 204 and the board shows the type line
  over a blank plate.
- Playing against the built-in heuristic: it is not in `opponent-select`
  (Registered policy, Random, Passive). Select `policy`, then pick
  "Heuristic · scripted" in `checkpoint-select`. A bot script must commit
  combat with the panel's `primary-action` ("No blocks"); clicking the
  folded `action-option` rows only edits the draft, and the game stalls at
  the same decision count. Set Replay turn to Off (button named `Off`);
  at 1.4 s a game of about 70 decisions does not finish in four minutes.
- Card art without the SPA: `ACADEMY_CARD_ART_DIR=$PWD/.runs/<dir> uv run --no-sync
  uvicorn managym.academy.server:app --port <unused>`, then
  `curl /api/card-art/full/<slug>.jpg` (slug = lowercased name, non-alphanumerics
  to `-`) and `/api/card-art/credits?names=<name>`. A name shared by a card and a
  token (Ajani's Pridemate) returns the card's printing only to a deck entry
  (`?of=card` on the image, `cards=<name>` on credits); as an object on the table
  it returns 204 and no credit. Fixtures return 204.
- Scripted Play drivers: select offers with
  `[data-testid=action-option]:enabled:not([aria-disabled]):visible`. At
  attack and block declarations the raw offers sit in a collapsed disclosure
  and the visible control is "No attack" (Space), so press Space when no
  visible offer is clickable; otherwise the driver loops silently. Target
  choices read "Choose a target for <card>" in the panel after "Your
  decision". `managym academy play --deck a.txt --opponent-deck b.txt
  --opponent heuristic --order play --seed 7` with Lightning Bolt and Abrade
  reaches player and creature target lists within about 20 decisions.
- Offer rows' `innerText` starts with the keyboard shortcut (`1 Keep hand`);
  strip `^\d+ ` before matching labels. `scripts/refresh_academy_fixtures.py`
  rewrites fresh random `match_id`s (and so `frame_hash`es) into
  `choice-navigation-opening-v1.json` on every run; when only those lines
  change, the digests held, so restore the file.
- Academy on a debug engine without touching `managym/`: build with
  `uv run --project .. --extra play maturin build -i ../.venv/bin/python -m
  Cargo.toml -o ../.runs/<dir>/wheels` from `managym/` (about 25 min at load
  ~170), unzip the wheel into `.runs/<dir>/site`, create a play venv with
  `UV_PROJECT_ENVIRONMENT=$PWD/.runs/<dir>/play-venv uv sync --python 3.13
  --locked --only-group play-runtime`, then start the API from inside `site`
  with `PYTHONPATH=$PWD ../play-venv/bin/python -m uvicorn
  managym.academy.server:app` (plus `ACADEMY_TRACES_DIR`, `ACADEMY_CARD_ART_DIR`
  under `.runs/`). Print `managym.__file__` first: from the checkout root the
  stale `managym/*.so` loads instead. Start Vite from `academy/ui` as usual.
- Opening a live game's `/?game=<id>` in a second tab takes it over: the first
  tab shows "This game is now open in another tab. Reload this tab to play it
  here." and its offers stop accepting clicks, so a driver checking a second
  tab must reload the first before playing on.
- Abilities that pause mid-resolution: import `20 Mazemind Tome / 10 Veteran
  Motorist / 15 Mountain / 15 Plains` against `60 Forest`, Passive, automatic
  payment. Veteran Motorist's enter trigger opens the Scry 2 arrange panel by
  turn 3–4; Mazemind Tome's `{T}` Scry 1 is a raw "Keep X on top" choice.
  Several Tomes activated in response stack up to five abilities, and each
  scry removes one. Saved games' `Replay` links (`/replay?trace=<id>`) step
  with the "Next decision" button.
- Scripted Full control play (MTG-660): open Settings (`[data-testid=game-menu]`),
  uncheck `[data-testid=auto-pass-toggle]` (it sits under the open Stops
  disclosure). Wait for a decision with `:visible` on every alternative
  (`[data-testid=action-option]:enabled:not([aria-disabled]):visible,
  [data-testid=primary-action]:enabled:visible, [data-testid=combat-draft]:visible`):
  combat offers stay in the DOM hidden, so a selector without `:visible`
  resolves to them and waits forever. Attack by clicking
  `.board [data-testid=board-card]` cards while `combat-draft` has
  `data-kind=attackers`, then the `primary-action` ("Attack with N"); blocks
  confirm "No blocks" the same way. A Mountain deck cannot cast Savannah Lions
  ({W}); Razor Rings is castable only with an attacking or blocking creature, so
  Lightning Bolt in hand is what opens an empty-combat priority window.
- A rules change against a game saved before it: build the base engine in a
  detached worktree (APFS-clone `managym/target/release`, then the checkout's
  `.venv/bin/maturin build --release` on the base `Cargo.toml`, about 3 min),
  drop its `.so` into the worktree's `managym/`, and serve with a script that
  inserts the chosen root at `sys.path[0]` before importing `managym.cli`
  (run from `/private/tmp`; pass absolute paths). Record a game on the base
  server, stop it mid-game, restart the branch server on the same
  `--traces-dir` and open `/?game=<id>`: a changed rule shows "This game no
  longer plays as recorded at step N" with "Open its Replay", whose last
  position reads "Stopped · saved recording only".
- Games saved by an older trace format (returning user): export the base
  source with `git archive` into an ignored directory, build
  with this checkout's `.venv/bin/maturin build --release` (about 4 min),
  symlink `academy/ui/node_modules` from this checkout and run
  `ACADEMY_STATIC_BUILD=1 npm run build` there. Serve its API from
  `/private/tmp` with `sys.path.insert(0, '<base>')` and its `npm run preview`
  on other ports, record games into a `.runs/` traces dir (one finished, one
  left mid-game), copy the dir as a pristine baseline, then point this
  checkout's server at it. Check `attempts.trace_json` keys before and after:
  reading must not rewrite a row; the first save after `/?game=<id>` does.
- Replay's `recording-status` and the Analysis menu sit inside the closed
  Settings `<details>`: wait with `state: 'attached'` and read `textContent`.
  After "Analyse with…", the open menu covers **See its line**; click
  `game-menu` again to close it (Escape does not). The UI's "Position N" is
  1-based: Position 14 is `positions[13]`.
- `/ws/play` sends two `command_outcome` messages per accepted Command, the
  early commitment and the settled reply, with the same `update.receipt`;
  count Commands by `receipt.command_id`, not by messages.
- What a policy is told (`observe`): serve two in-process factories with
  `managym.academy.launch.serve(policies=…, discover=False)` that append each
  `view.observation.recent_events` to a JSONL file. Watch starts over HTTP
  (`POST /api/watch/setups/<64 hex>`, poll until `created`, then
  `/api/watch/<id>/step`); in Play pick `policy` in `opponent-select`, then the
  factory in `checkpoint-select`. Restarting the server on the same traces dir
  and reopening the game re-observes every position into new sessions, which
  should match the first log row for row.
