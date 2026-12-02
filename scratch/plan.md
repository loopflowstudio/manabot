# MTG-539 — Premiere On-Camera Pro Games: Catalog, Transcripts, Arena Logs

## Verbatim direction (Jack Heart, 2026-12-02; full text in `scratch/review-notes.md`)

> Lets identify the 10 best players of the last ten years: … then lets try to find all the premiere games they've played on camera and see if we can at least start with just getting a full game transcription of at least ~5 games a piece, trying to identify chatter on the internet about which games were particularly interesting dont worry about turning into puzzles yet.

> i like arne and eli over  yuta and paulo

> i would say its a success if we can [1] turn those games (17l + top player transcirpts) into arena game logs and [2] watch those games in academy, even independent of whether the engine can replay them

> i want to prove out the pipeline and make sure we can look at these games befoer we try to craft it into a full eval actually

Roster (2016–2026): Jean-Emmanuel Depraz (JED), Nathan Steuer, Javier Domínguez, Seth Manfield, Stefan Schütz, Simon Nielsen, Ken Yukuhiro, Reid Duke, Arne Huschenbeth, Eli Kassis.

Siblings: **MTG-665** (17Lands games from known Limited/Cube players → Arena logs; in kickoff) and **MTG-666** (watch Arena logs in Academy without engine replay; in concept-review). Stack parent **MTG-535** (graph at end).

## Outcome

1. `content/pro_games/catalog.json`: events → matches → games for all 10 players' premiere on-camera appearances, each game with its watch `sources` (video, start_s, end_s), decklist links, and an event searched but without a VOD recorded as such.
2. Chatter items on matches (permalink, short quote, what it is about, engagement figures; no commenter usernames) and a `selected` list of games with a one-line reason each. No computed interest score.
3. Transcripts for ~5 selected games per player (`content/pro_games/transcripts/<game_id>.json`) plus committed readable play-by-play (`readable/<game_id>.md`) and `INDEX.md`.
4. Each transcript compiles to an MTG Arena GRE log that Academy (MTG-666) can watch, independent of managym card support.
5. PR #669's rejected 17Lands lethal-cut prototype removed; shared `manabot/tactics/` edits reverted to MTG-535.

## Concept decisions (from `scratch/concept-review.html`, adopted headless; marked for ship-review)

Each was the review's recommendation; the alternative is named so ship-review can reverse it.

1. **Observed states are the transcript's record.** `GameTranscript.states[]` (one per look: `at_s`, frame ref, turn, step, life, zones → objects; unseen cards counted, never invented) with `plays[]` between states (`after_state`, kind, card, targets, text, `evidence: frame | caption | both | inferred`). A camera cut is two states with a marked gap and no plays. The validator checks that every difference between neighbouring states is explained by a play or a gap — no card rules. Object identity across states is the one derived fact, in one named function that flags ambiguous matches. *Passed over:* events authoritative with required per-turn board checkpoints (keeps two representations and an unnamed rules replay). Most expensive to reverse after Pass 3, so settled before any transcription.
2. **Evidence replaces `visibility × confidence`.** A play has `evidence`; an unseen card is an unknown object counted in its zone. Uncertainty notes stay in the transcript, keyed by state number, never in fake chat messages.
3. **Card identity: one corpus card table keyed by the id in the log.** Arena printings use their Arena id (Scryfall `game:arena` search fallback, see probes); known cards without an Arena printing get a stable corpus-local negative id recorded in `cards.json`; an absent object is the only meaning of "unknown". *Passed over:* `grpId: 0` plus a `name` field (two identity paths, a third meaning of zero). Hard to change once siblings read logs — tell MTG-665/666 with the first log.
4. **Game id from the domain:** `<event>/<round>/<player-a>-<player-b>/g<n>` (e.g. `pt-phyrexia-2023/qf/duke-steuer/g5`), with `sources: [video, start_s, end_s]`. Day streams and re-uploads map to one game.
5. **One Arena-log format, owned by managym.** A typed state record, a writer and a reader in managym (Academy cannot import manabot). `manabot.pro_games` builds states and calls the writer; `managym/export_arena.py` (296 lines; same `[UnityCrossThreadLogger]` framing) becomes a caller of it in this change. State time goes in the native log-line timestamp (event date + VOD offset), not `UIMessage`/`onChat`. MTG-666 adds/uses the reader. *Passed over:* MTG-666 owns both (this Task waits); three writers.
6. **Coverage is a report, not validity.** `validate` checks what is present is correct; `report` counts games per player and the distinct total. Target is ~5 per player; a head-to-head game counts for both players. The added "≥ 50 distinct games" target is dropped.
7. **Arena logs are build output.** Compile to a directory (gitignored under `.runs/pro-games/`), publish through the artifact store if Academy wants files; a test compiles every committed transcript. Readable Markdown is committed. Review estimate: ~1–2 MB per log; Pass 1 measures it.
8. **Corpus path `content/pro_games/`** (passed over gitignored `experiments/data/` and the wheel-bloating `manabot/pro_games/data/`). Reversible.
9. **Stack:** keep PR #669 on MTG-535 with zero `manabot/tactics/` diff; `lf sync main` is a one-command option at ship-review.

## Probes already run (2026-12-02; do not re-probe)

- VODs: official channel is **Play MTG** (`UCi-qnGn71s174-ipyy4GvKA`, 1,463 videos, `yt-dlp --flat-playlist` ~20 s); 2016–2019 events live on `@mtg` playlists. `--dump-single-json` gives game chapters (e.g. `eFBR-fFpV5g` has Game 1..5), views, comment counts and `automatic_captions.en`. Comments: `--write-comments --write-info-json --extractor-args "youtube:max_comments=50,all,0,0"`, read the `.info.json` (ignore the `deno` warning).
- Keyframes: `yt-dlp -f "bestvideo[height<=720]/best[height<=720]" -g` then `ffmpeg -ss <t> -i <url> -frames:v 1 -q:v 2` gives one 720p JPEG in 1–2 s; never hardcode format ids.
- Vision: `claude -p --model sonnet --output-format json --tools "Read" --strict-mcp-config --setting-sources "" --no-session-persistence --add-dir <frame_dir>` (prompt on stdin) read both players' names, life and full hands from a PT Phyrexia tabletop-overlay frame. Boards from an overhead camera across a whole game are **not** yet proven.
- Decklists: `mtgtop8.com` search POST (`player=…&compet_check[P]=1`) and `/mtgo?d=<id>` give plain-text 75s. `magic.gg` pages are client-rendered (cite only). `melee.gg`, `mtggoldfish.com` download and direct `reddit.com` return 403 — cite only, never bypass.
- Chatter: Arctic Shift (`arctic-shift.photon-reddit.com/api/posts/search`, `/api/comments/search`) returns `r/spikes`/`r/magicTCG` JSON.
- Scryfall `/cards/named?exact=` can return a printing without `arena_id`; `/cards/search?q=!"<name>"+game:arena` resolves it (Indomitable Creativity → 90723).
- Existing: `managym/export_arena.py`, `docs/arena-export.md`, pinned parser `tests/fixtures/seventeenlands/mtga_follower.py` via `tests/eval/arena_log_harness.py` (documented as checking a subset, not general Arena conformance).

## Module shape (`manabot/pro_games/`, Torch-free, unpublished, no `__all__`)

`schema.py` (roster, catalog, card table, `GameTranscript` with states/plays), `sources.py` (cached paced HTTP, `yt-dlp`, `ffmpeg`; cache under gitignored `.runs/pro-games/cache/`), `cards.py`, `catalog.py`, `chatter.py`, `transcribe.py` (captions + keyframes → states, then plays; one bounded refinement on flagged gaps), `identity.py` (object matching across states), `compile.py` (states → managym Arena-log states; readable Markdown; INDEX), `validate.py`, `__main__.py` (`catalog`, `transcribe`, `compile`, `validate`, `report`). Add `manabot.pro_games.__main__` to the Torch-free set in `tests/test_package_boundaries.py`. Subprocesses use argument lists; prompts treat captions/frames/comments as data.

## Passes

### Pass 1 — Remove the prototype; one game end to end, watched — NEXT
- Delete `manabot/tactics/ingest/`, `tests/tactics/test_tactics_ingest.py`, `test_tactics_coverage.py`, the four `tests/tactics/fixtures/` prototype files, `experiments/reports/pro_game_ingest.md`, `.lf/qa/tactics.md`, stale `scratch/qa.html`, `qa.page.html`, `tour.yaml`, `ship-review*.html`. `git checkout 2ca9c41b8 --` the PR's edits to `manabot/tactics/{admission,ladder,play,position,proof,score,validation}.py`, `admitted.json`, `tests/tactics/test_tactics_{admission,position_proof}.py`, `docs/evaluation.md`, `tests/test_package_boundaries.py` (then add `manabot.pro_games.__main__`).
- managym Arena-log state record + writer (+ reader if cheap, else MTG-666); route `export_arena.py` through the writer; existing `tests/eval/test_arena_log_conformance.py` must stay green; update `docs/arena-export.md`.
- `manabot/pro_games` schema (decisions 1–4), sources, cards, transcribe, identity, compile, validate; tests for schema, gap handling, negative card ids, identity matching, and parser conformance of a compiled log.
- Transcribe **Reid Duke vs. Nathan Steuer, PT Phyrexia QF G5** (`eFBR-fFpV5g`, chapter "Game 5").
- Teaches / report in the plan: plays checked against the video vs. plays wrong; states per game; log size; `claude -p` calls and cost for one game (sets the corpus estimate for Pass 3).
- Hand the log + `cards.json` to MTG-666 as its fixture (`lf steer MTG-666`), and tell MTG-665 the writer exists.

### Pass 2 — Catalog and chatter (independent of Pass 1's watch gate; may run alongside)
- Enumerate Play MTG + `@mtg` playlists/searches for all 10 players (aliases: Domínguez/Dominguez, Schütz/Schutz, JED). Events → matches → games with sources and decklist links; searched-without-VOD recorded.
- Chatter items per match; `selected` ~5 games per player with reasons, spread across formats, eras and broadcast styles (Arena 2019–23, tabletop overlay 2023+, classic tabletop 2016–19 with hidden hands).

### Pass 3 — Transcribe the selection (gated: Pass 1's game watched in Academy beside its VOD)
- Run the cached, resumable pipeline over the selection; resolve all cards; repair flagged gaps by targeted frames, keep honest gaps.

### Pass 4 — Compile, report, QA
- Compile every transcript; `validate` zero errors; `report` shows per-player counts; all logs pass the pinned parser; cross-check with MTG-666 that each opens in Academy; docs.

## Done when

- Catalog covers all 10 players with sources, decklists, chatter and a reasoned selection.
- ~5 transcribed games per player with readable Markdown; each compiles through the managym writer to a log the pinned parser accepts and Academy (MTG-666) plays.
- Prototype removed, `manabot/tactics/` matches MTG-535, `manabot.pro_games` Torch-free and off `PUBLIC_MODULES`; `uv run python scripts/public_api.py check` clean.

## Deferred findings

- **Academy reader for real Arena logs** (state diffs, one viewer, hidden opponent hand): MTG-666's work. Build it against a real 17Lands log first so the reader is not shaped by this corpus's full-state, both-hands dialect.
- **Transcription accuracy across broadcast styles**: a hand-checked set beyond Pass 1's one game. A Task once the corpus is used for evaluation.

## Open choices for ship-review

Decisions 1, 3, 5 above are the ones that are expensive to reverse once siblings consume logs; all were taken as the review recommended. Spend: transcription via `claude -p` is this Task's real cost — Pass 1 states the per-game figure; it is not "$0".

## Docs written (read by Pass 1)

- `docs/pro-games.md`: corpus layout (`content/pro_games/`), 10-player roster, CLI (`catalog`, `transcribe`, `compile`, `validate`, `report`), state-authoritative transcript model, `cards.json` negative IDs, prerequisites and caching.
- `docs/arena-export.md`: shared `managym.arena_log` state record (`ArenaGame`, `ArenaPlayer`, `ArenaState`, `ArenaZone`, `ArenaObject`, `write_log`), native `%Y-%m-%d %H:%M:%S` timestamps, `viewer_seats`, card ID conventions, `managym.export_arena` routing, and pinned-reader limits.
- `README.md`: added `arena-export.md` and `pro-games.md` to Guides and map; noted `content/pro_games/` in the `content/` row.
- `docs/evaluation.md`: reverted to `2ca9c41b8` (removed the rejected prototype's `## Tactics ingestion` section).

### Details settled / open questions from writing docs

- **Nested paths for slash-separated `<game_id>` (settled):** `<game_id>` maps verbatim to nested paths (`content/pro_games/transcripts/pt-phyrexia-2023/qf/duke-steuer/g5.json`, `readable/.../g5.md`, `.runs/pro-games/.../g5.arena.log`) with no filename escaping.
- **Both decks in `ArenaGame` vs `ConnectResp` (confirm with MTG-666 in Pass 1):** `GREMessageType_ConnectResp` carries one `deckMessage` (seat 1 / primary viewer for `mtga_follower.py`), while `matchGameRoomStateChangedEvent` carries both players' names and seat IDs. Does Academy (MTG-666) need seat 2's full 75-card decklist inside the `.arena.log` itself, or are visible cards plus `content/pro_games/cards.json` (or sidecar transcript metadata) sufficient?
- **Two-viewer logs (`viewer_seats=(1, 2)`) in `mtga_follower.py` (verify in Pass 1):** `mtga_follower.py` sets `self.seat_id = systemSeatIds[0]` while tracking `objects_by_owner` for both seats; Pass 1's conformance test should confirm a two-viewer compiled pro-game log passes `arena_log_harness.py` cleanly.
