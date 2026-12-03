# Plan: Watch MTG Arena game logs in Academy independent of `managym` replay (`MTG-666`)

## Outcome

A person opens an MTG Arena game log — their own `Player.log`, a 17Lands game
from `MTG-665`, or a pro-game log compiled by `MTG-539` — with
`managym replay <log>` or **History → Open a recorded game file**, and steps
through the whole game in Academy's Watch view even when the engine defines
none of its cards. Boards show life, turn, phase/step, permanents (tapped,
counters, damage, attachments, P/T, tokens), stack, hands (card backs for
hidden cards), graveyards, exile, library counts, card faces and art for cards
outside the engine, and turn-by-turn history, inside 1280×800.

Success criterion (verbatim, Jack Heart):

> i would say its a success if we can [1] turn those games (17l + top player
> transcirpts) into arena game logs and [2] watch those games in academy, even
> independent of whether the engine can replay them

## Direction

Steer from the `MTG-539` session (2026-12-02), quoted as received:

> one Arena-log format owned by managym — MTG-539 lands a typed state record +
> writer in managym and routes managym/export_arena.py through it; MTG-666 owns
> the reader. Card identity in logs: Arena id, or a corpus-local negative id
> for known cards without an Arena printing, resolved through one cards.json
> table; an absent object is the only "unknown". State time is the native
> log-line timestamp. Build the reader against a real 17Lands log first;
> MTG-539 Pass 1 will hand one pro-game log (Duke–Steuer PT Phyrexia QF G5) +
> cards.json as a second fixture.

The first plan predated this steer; `scratch/concept-review.html` (2026-12-02)
reviewed it against the steer and every `Fix here` finding is folded in below.

## Design

- **One format: `Player.log` text** (`[UnityCrossThreadLogger]` lines with GRE
  JSON), optionally `.gz`. `export_arena.py`, `MTG-539`'s compiler and the real
  client all write it. No JSONL, JSON-array, `game_history` or
  `cardMetadata`/`players`/`metadata` containers. Full and diff
  `GameStateMessage`s both stay: a real log on this machine (8 MB) holds 209
  diffs, 2 fulls and four match-room events; `MTG-539` logs are full states only.
- **Reader in `managym`, projection in Academy.** The new
  `managym/arena_log_reader.py` module (no Academy imports) reads log text into games, each
  a list of full states: applying a diff yields a dict shaped like a full
  message. It splits games at match/game boundaries and keeps each state's
  log-line timestamp. The reader keeps reconstructed GRE dictionaries. Review adoption of
  `MTG-539`'s typed writer records after `lf sync` when they land on main
  (do not stack on its branch).
  `managym/academy/` gets the projection from a full state to a
  `LegacyHeroObservation` board, the narration, and persistence into
  `AttemptStore`.
- **Card identity through one table.** A log names cards by Arena id, or by a
  corpus-local negative id resolved by the corpus `cards.json`
  (id → name, face, `scryfall_id`). Import maps id → name through the table,
  then `managym/arena_ids.json`; boards carry names like every Academy board.
  Faces of names the engine lacks go into one local card table beside the
  recordings (in the Academy data dir); `card_faces.name_match` reads engine
  definitions first, then that table. Endpoints and frontend card code stay
  unchanged — no `?trace=` scope, no `external_cards.py` resolver, no Scryfall
  metadata client. Art goes through the existing `CardArt` cache by a
  validated-UUID `scryfall_id`. Engine wins on a shared name; a later import
  wins between corpora. An id absent from every table is a broken table except
  in a bare personal log, where it renders `Card #<id>` with types/P/T from the
  GRE object.
- **The log's viewer is `human_seat`.** A client log has one viewer, the seat
  whose client wrote it (`systemSeatIds`); the board stays oriented to it. A
  broadcast log (both hands) stores spectator hands in each event's
  `analysis_observation`, so the existing **Show both hands** toggle appears
  only there; its bottom seat defaults to seat 1. Keep one presentation track
  for the viewer. If a broadcast reports more cards than it identifies, a
  revealed position still draws the difference as backs.
- **Source named `mtg_arena_log`**, stored as the recording's `source_kind`,
  never as `opponent.kind` (`arena` already means the evaluation arena).
  `Recording` does not branch on the source: a row with no recorded decision
  makes no choice position (condition on the `legacy-choice` branch at
  `managym/academy/recording.py:484-485`). Timeline: `start`, then one `after:i`
  per meaningful beat.
- **One narrator**: presentation events from the difference between
  consecutive states (zone changes, life, tap, counters, attackers/blockers).
  Works for all three producers. Annotation-derived targets wait until a real
  game shows the gap.
- **No engine**: no `canonical_replay`, `views` stays `None`, no Study, no
  policy panels, no fabricated offers.
- **Suffixes**: add `.log` to `_TRACE_SUFFIXES` (`launch.py:57`); not `.txt`,
  which is a deck suffix.
- **Guards kept**: a `scryfall_id` must be a UUID before reaching a URL or
  path; nothing named in a log is fetched. A log with no game states is
  rejected ("no MTG Arena game states found"); a log cut off mid-game imports
  as `record_interrupted` with no winner.

### Decisions made for review (headless defaults; alternatives in `scratch/questions.md`)

1. **How `cards.json` reaches Academy:** `managym replay` finds `cards.json`
   beside the log or in a parent directory (`MTG-539`'s
   `content/pro_games/cards.json` above `arena_logs/`) and accepts `--cards`
   (passed through to `Academy.replay(source, game=None, cards=None)`);
   the History picker accepts the table selected together with the log or
   through an optional second field when the files are in different folders.
   *Passed over:* importing a table once into Academy (hidden state), or
   per-log inline cards (reverses the steer).
2. **Real fixture:** two games cut from the `Player.log` on this machine
   (`~/Library/Logs/Wizards Of The Coast/MTGA/`), screen names and account ids
   replaced, committed under `tests/fixtures/arena_logs/`. The repo is public;
   check the cut file for any remaining identifier before committing.
   *Passed over:* waiting for `MTG-665`'s 17Lands log (blocks Pass 1).
3. **Typed record:** start on plain dicts; sync `MTG-539` when its record lands.
4. **Imported players are `human`** (review finding 1); alternative a new
   `recorded` kind with a table rebuild.
5. **Academy stays local-only**, so the 50 MiB cap, gzip-bomb accounting,
   cross-game disclosure rules and mandatory security review are dropped
   (finding 7). Reverses if Academy ever takes uploads from others.

## User docs (written ahead of implementation)

- `docs/arena-export.md` — updated limit note and added **Watching Arena logs
  in Academy** (CLI and History picker flows, supported `Player.log` format,
  orientation and hidden cards, and the `cards.json` card table).
- `docs/academy.md` — added Arena log examples, **MTG Arena log** heading,
  `.log`/`.log.gz` and `--cards` notes under **Open a replay directly**,
  `cards=None` on `Academy.replay`, History picker / perspective notes, and
  `replay.unreadable` troubleshooting wording.
- `docs/engine-python.md` — updated the `export_arena` limit bullet to reflect
  read-only opening in Academy.

## Passes

1. **Real game on screen.** Complete in `5dbf06458`: read full, diff and queued GRE states, import CLI logs into decision-free Watch, and verify two sanitized client games plus an in-test exporter round trip.
2. **Cards and broadcasts.** Complete in `4aa587e50`: discover card tables, resolve non-engine faces and art, and open the 17Lands and Duke–Steuer fixtures with their recorded visibility.
3. **Browser and docs.** Complete in `bfbbc9a9f`: import Arena logs with optional card tables from History, select individual games, and verify the client, 17Lands, and final Duke–Steuer fixtures in Chromium.
4. **Fit the edges.** Complete in `24559f7a7`: History names Arena logs and their players, growing card tables retain recording IDs, card identity lives in `managym`, counters are named. Unrecorded-zone rule wrong for client/17Lands logs (review finding 1).
5. **Zone rule and small removals.** Complete in `51c3dba2f`. Recorded empty zones show zero, omitted rows stay blank, and the Arena importer owns the digest and face writes behind `/api/watch/import/arena-log`.

## Review targets

None open. The after-Pass-5 concept review (`scratch/concept-review.html`,
at `2bfc9583b`) found nothing to change: both Pass 5 targets met (every
client/17Lands board records Hand, Library, Graveyard and Exile; digest and
face writes have one owner each), and the 11 Arena Watch tests pass. Left for
ship-review: question 10 (zone-row rule, to confirm with MTG-539) and
question 9 (reader/writer naming merge, whichever Task lands second).

The zone-row format rule is ship-review question 10 in `scratch/questions.md`.
MTG-539's writer can express `object_count: None`. When the count is unknown,
the writer must omit the row. Pre-release imports reuse their stored boards
when reopened with the same recording ID.

Notes left as-is (small, not fixes): A detect logs by content
(`[UnityCrossThreadLogger]`) in one place; B list personal-log games by start
time and last turn; C read who was on the play; D `library_count` still 0 for
an unrecorded library but unread by the UI (engine board's field to retire);
E a personal log under a corpus `cards.json` is refused with the id named.
`Legacy*` board types remain the right target.

### Verification

- CLI and Chromium checked the second client game at 1280×800, including Next,
  turn 9 combat, the viewer's seat at the bottom, card backs and the final
  winner. It had 330 positions and zero browser errors. Displayed IDs are the
  fallback until a card table is supplied. Five Arena reader and Watch tests
  passed in 7.08s, one broader targeted Python run passed 62 with one skip in
  79.38s, and 31 Replay UI tests plus the static build passed. The diff runner
  selected broad Rust checks and was stopped without a receipt after a
  timestamp fix invalidated its starting inputs. Those checks go to CI.
- A separate 25.2 MB local client log yielded eight games in 13.33s while the
  machine was compiling. The largest game (621 updates) persisted in 3.30s.
- Pass 2 opened both real games via the CLI. The committed
  `tests/fixtures/arena_logs/17lands/games/dafore-powered-cube.log.gz` found
  its parent `cards.json` and opened 231 positions in 14.39s through server
  readiness. Dafore was the viewer and winner in Seat 2. The committed
  `tests/fixtures/arena_logs/pro_games/arena_logs/duke-steuer-g5.log` opened 26
  positions with explicit `--cards` in 11.00s. Its two opening hands have 7 and
  5 cards. Reid Duke won in Seat 1 on turn 12. Both timings include startup.
- The 17Lands card table supplies `name`, `type_line` and optional
  `scryfall_id`. The pro table uses `name`, `scryfall_id` and `scryfall_uri`.
  Arena client and UTC writer dates both parse. The first MTG-539 export
  omitted token flags and some card characteristics. Shark and Treasure
  resolve by negative id. A broadcast with an incomplete hand preserves the
  log's card count as backs.
- The SQLite query plans use indexes on name and slug. Focused Arena, face
  and art tests passed (24 in 8.10s). The compatibility run with played-game
  reveal, CLI selection and package boundaries passed 77 with one skip in
  82.30s. The full diff verification from `f82542d57` was stopped after it
  selected broad Rust builds. Those checks go to CI.
- Pass 3 opened all three log sources from History. Chromium stepped through
  all 26 Duke–Steuer positions at 1280×800 with zero console errors and showed
  the opening 7/5 hands, Shark, two Lotus Fields, the 30/30 Worldspine Wurm,
  and Duke's 20–19 win. The final MTG-539 export supplies those facts. Off-camera
  zones omitted by the export still display zero, as now documented.
- The gzipped 17Lands game opened with Dafore at the bottom, seven opposing
  card backs after the deal, and the recorded winner at position 231. The
  personal log selected its second game, with 330 positions. Existing JSON
  import sent the original text of a record with a maximum u64 identity.
- The release Watch browser spec passed all seven tests in 42.5s. Frontend
  checking and build passed in 47.13s and 20.92s. The game-file and replay
  unit tests passed 33 in 12.31s. Arena Watch and package boundary checks
  passed 61, with one skip, in 153.73s.
- The diff verifier from `f16b29c8c` selected broad Rust checks on the
  fixture updates and was stopped without a receipt. Those checks go to CI.
- Pass 4 started at `e6cd606feabaca90c2bc80440ecebbba7d719008`. The diff
  verifier selected broad Rust suites for the top-level Python files and
  was stopped during compilation with no receipt. The refreshed dev
  extension built in 5m 55s. Sixteen focused Python checks passed in 46.65s,
  covering import, export, Play resume, and package boundaries. Frontend
  checking passed in 22.25s, 40 frontend unit tests passed, and all seven
  Watch Chromium tests passed in 32.6s. Duke–Steuer showed a blank library
  count and a recorded graveyard count of zero at 1280×800. History showed
  both names as Human, the Arena origin, and no bot filter entry.
- The CLI confirmed the companion checkout's 17Lands and Duke–Steuer logs
  at 231 positions in 1.81s and 26 positions in 1.08s, including startup.
  The retained-attempt lookup uses the SQLite primary-key covering index.
  The 17Lands state 332 names Dauthi Voidwalker as the source of GRE counter
  156 on the exiled Malcolm, establishing the Void label.
  [Modern Horizons 2 release notes](https://magic.wizards.com/en/news/feature/modern-horizons-2-release-notes-2021-06-04)
- Pass 5 started at `48f8302f8bb6dc8e503b85fad65719f2aa6ecd2e`.
  The new regression check failed on the missing client graveyard before
  the fix. The scoped diff verifier passed in 13.47s, including 11 Arena
  Watch tests. `npm run check` passed in 19.69s, and all seven Watch Chromium
  tests passed in 31.6s (60.49s with the build). The CLI opened the 330-position
  client game in 7.33s and confirmed both seats had zero graveyard and exile
  cards. The 17Lands opening board has the same counts. Chromium showed blank
  library and exile counts for Duke–Steuer. Broad verification goes to CI.
- The compress pass compared all five fixture games against `c015d6124`.
  All 758 positions retained identical stored trace content and recording IDs.
  The 29 focused Python checks and four Chromium file-import cases passed.
  A cold browser run selected a JSON file before hydration. Binding the
  native file list recovered that selection and preserved its original bytes.
  Svelte checking reported zero errors and warnings. The Duke–Steuer file,
  explicit card table and saved id all reopened the same 26-position game.

- QA (scratch/qa.html) drove all three sources through the CLI and the
  History picker. It fixed two problems: 17Lands Private hand objects had no
  `viewers` and drew as backs, and History took "you" from the first human
  player and labelled that seat's moves "auto". It also clarified the
  cards.json-alone and missing-table errors. Arena tests (11) and the Watch
  Chromium spec (7) passed, and `npm run check` was clean.

- Publication review found that the 17Lands log explicitly reveals five
  opposing hand cards at state 137 and hides them again at state 138.
  Watch now follows that visibility and the log has 232 positions.
  All 26 focused Python checks and seven Watch Chromium tests passed.

## Done when

- A `Player.log`-format log with cards outside the engine (a real client game,
  and `MTG-539`'s pro-game log with `cards.json`) opens through
  `managym replay <log>` and the History picker, without engine execution or
  `manabot`/Torch imports.
- Stepping from turn 1 to game end shows the board facts in **Outcome**, card
  faces and art for non-engine cards (layout-stable fallback offline), hidden
  cards as backs, and the both-hands toggle on broadcast logs only.
- Targeted Python tests, `npm run check`, the new Playwright spec,
  `e2e/watch.spec.ts` and `tests/test_package_boundaries.py` pass.

## Deferred findings

- **Drop — hosting hardening** (finding 7): size caps, gzip-bomb accounting,
  cross-game disclosure, required security review. Academy is local and opens
  files its user chose; a real log here is 25 MB.
- **File Task — Scryfall lookup of bare Arena ids at import**, so a personal
  `Player.log` without a table shows names for non-engine cards instead of
  `Card #id`. One function and a cache, after the three passes.
- **File Task — rename the evaluation-arena `arena` names** in stored Academy
  data; separate outcome, stored-data migration.
- **Drop for now — annotation-derived narration** (spell targets). Revisit
  once a real game shows the gap.
- **Drop for now — Shift+Arrow turn jumping** on choice-less recordings;
  unrequested, decide with the game on screen.
