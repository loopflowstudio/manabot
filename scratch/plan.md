# MTG-539 — Premiere On-Camera Pro Game Catalog, Transcriptions & Arena Logs

## Verbatim Direction

From Jack Heart (`scratch/direction.md`, `scratch/review-notes.md`, 2026-12-02):

> i dont think this is realy achieving what i was looking for. lets target this instead.
>
> Lets identify the 10 best players of the last ten years:
>
> - JED
> - Nathan Steuer
> - Javier Dominguez
> - Seth Manfield
> - Stefan Schutz
> - Simon Nielsen
> a few more
>
> then lets try to find all the premiere games they've played on camera and see if we can at least start with just getting a full game transcription of at least ~5 games a piece, trying to identify chatter on the internet about which games were particularly interesting dont worry about turning into puzzles yet.

> i like arne and eli over  yuta and paulo

Success criterion (`lf` steer `d1f7139c-94c0-4ec6-87c1-485cdb3cae28`, 2026-12-02):

> '[1] turn those games (17l + top player transcripts) into arena game logs and [2] watch those games in academy, even independent of whether the engine can replay them.'

Fixed 10-player roster (2016–2026):

1. **Jean-Emmanuel Depraz (JED)**
2. **Nathan Steuer**
3. **Javier Domínguez**
4. **Seth Manfield**
5. **Stefan Schütz**
6. **Simon Nielsen**
7. **Ken Yukuhiro**
8. **Reid Duke**
9. **Arne Huschenbeth**
10. **Eli Kassis**

---

## User-Visible Outcome

A user runs `uv run python -m manabot.pro_games` (or reads the committed corpus under `content/pro_games/`) and gets:

1. **Exhaustive premiere on-camera catalog** (`content/pro_games/catalog.json`) enumerating premiere on-camera appearances (World Championships, Pro Tours, Mythic Championships, Arena Championships, Set Championships) for all 10 players across 2016–2026, with event, date, format, round, players, YouTube VOD URL + game chapter timestamps, and official 75-card decklist links.
2. **Grounded internet chatter & interest ranking** attached to catalog entries (Reddit `r/spikes` & `r/magicTCG`, YouTube viewer comments & engagement, MTG coverage/strategy citations) with direct links and verbatim quotes explaining why standout games were skill-testing or memorable.
3. **Full turn-by-turn transcriptions for >= 5 standout games per player (>= 50 games total)** stored as canonical structured JSON (`content/pro_games/transcripts/<game_id>.json`) plus human-readable play-by-play (`content/pro_games/readable/<game_id>.md`) and a player-by-player `content/pro_games/INDEX.md`.
4. **Canonical MTG Arena game logs (`content/pro_games/arena_logs/<game_id>.log`)** deterministically compiled from every transcript in the GRE `GameStateMessage` / `Player.log` format — validated offline by the pinned 17Lands parser (`tests/fixtures/seventeenlands/mtga_follower.py`) and directly watchable in Academy (`MTG-666`), completely independent of whether `managym` implements or can replay the cards.
5. **Clean removal of PR #669's rejected 17Lands lethal-cut puzzle prototype** and full reversion of unneeded edits to shared `manabot/tactics/` files.

---

## Demo & Acceptance Check

### Demo

```sh
# 1. Inspect the 10-player catalog and top chatter-ranked games per player
uv run python -m manabot.pro_games report --corpus content/pro_games

# 2. Recompile Arena GRE logs and readable play-by-play deterministically offline
uv run python -m manabot.pro_games compile --corpus content/pro_games

# 3. Validate all >= 50 transcripts (schema, card catalog, state consistency)
#    and verify every compiled Arena .log against the pinned 17Lands mtga_follower.py parser
uv run python -m manabot.pro_games validate --corpus content/pro_games

# 4. Run the reproducible transcription pipeline for one game (using local cache or live fetch)
uv run python -m manabot.pro_games transcribe eFBR-fFpV5g --game 5 --corpus content/pro_games --cache .runs/pro-games/cache
```

Expected output of `validate`:

- All 10 roster players present in `catalog.json` and `transcripts/`.
- Every player has `>= 5` transcribed games (`>= 50` unique player-game appearances, target `>= 50` distinct games; marquee head-to-head games between two roster players are credited in the index while still meeting `>= 50` distinct games total — see Design Choices).
- Every transcript passes deterministic consistency checks (valid card names in `cards.json`, monotonic VOD timestamps, valid life/zone transitions, explicit `visibility` and `confidence` markers).
- Every `content/pro_games/arena_logs/<game_id>.log` parses cleanly through `tests/eval/arena_log_harness.py` (`errors == []`, `len(results) == 1`, non-empty `history.events` with `players[].lifeTotal`, `turnInfo`, `zones`, and `gameObjects`).
- `uv run pytest tests/pro_games/ tests/test_package_boundaries.py` passes and `uv run python scripts/public_api.py check` passes with zero diff.

---

## De-Risking Findings (Verified by Live Probes, 2026-12-02)

Every major external dependency was probed before committing to this design:

1. **Official YouTube VOD enumeration (`yt-dlp 2026.10.26`):**
   - Official Magic Esports channel is **Play MTG** (`https://www.youtube.com/channel/UCi-qnGn71s174-ipyy4GvKA`, **1,463 total videos** covering Pro Tours, World Championships XXIX–32, Arena/Set Championships). `@PlayMTG` is an older 4-video channel — do not use it.
   - `yt-dlp --flat-playlist` enumerates all 1,463 `Play MTG` videos in ~20s. Older 2016–2019 Pro Tours, World Championships, and Mythic Championships live on the main `Magic: The Gathering` channel (`@mtg`, e.g., `AfGxfF7cGDw`, `P4LkNgJidIg`, `4hBwCS4-Ph4`, `Uce-wAZfBE4`) and are discovered via tournament playlists + `ytsearch`.
   - `yt-dlp --skip-download --dump-single-json` returns exact **game chapters** when present (e.g., `eFBR-fFpV5g` Reid Duke vs. Nathan Steuer QF has `Game 1..5` exact second ranges), `view_count`, `comment_count`, and `automatic_captions.en` (full `.en.vtt` downloads in <1s).
   - `yt-dlp --write-comments --write-info-json --extractor-args "youtube:max_comments=50,all,0,0"` extracts viewer comments cleanly into `.info.json` (stderr prints a harmless `deno` n-challenge warning; never parse stdout alongside `--print`, always read `.info.json`).
2. **Selective keyframe extraction without full VOD downloads (`yt-dlp` + `ffmpeg 8.1.2`):**
   - `yt-dlp -f "bestvideo[height<=720]/best[height<=720]" -g <url>` resolves direct video URLs for both 30fps and 60fps streams (hardcoded format IDs like `136`/`232` fail on 60fps Arena VODs like `AfGxfF7cGDw` which use `298`/`299`).
   - `ffmpeg -y -ss <timestamp> -i <url> -frames:v 1 -update 1 -q:v 2 <out.jpg>` extracts a single 720p JPEG (~116–190 KB) in 1–2s without downloading multi-GB match videos.
3. **Broadcast visual readability & headless vision (`claude -p`):**
   - Inspected frame from Pro Tour Phyrexia (`eFBR-fFpV5g` @ `00:05:00`): even tabletop Pro Tour / Worlds broadcasts (2023–2026) display a crisp **digital live `CARDS IN HAND` overlay for BOTH players**, live life totals, deck names, and clear overhead boards. Arena broadcasts (2019–2023) display digital boards and spectator hand overlays.
   - Verified `claude -p --model sonnet --output-format json --tools "Read" --strict-mcp-config --setting-sources "" --no-session-persistence --add-dir <frame_dir>` (prompt passed via stdin) reads a 720p broadcast JPEG and returns exact JSON with both player names, life totals, and all 5/5 cards in each player's hand — local CPU, zero GPU spend.
4. **Official 75-card decklist sources:**
   - **`mtgtop8.com`**: HTTP 200, zero Cloudflare challenge. `POST https://www.mtgtop8.com/search` (`player=<name>&compet_check[P]=1`) returns Pro-level `(event_id, deck_id, archetype)` pairs (25 hits for Reid Duke in <1s), and `GET https://www.mtgtop8.com/mtgo?d=<deck_id>` returns clean plain-text 75-card lists.
   - **`magic.gg`**: HTTP 200, but `/news/...` and `/decklists/...` are client-rendered Nuxt shells (`Creativity in html: False`). Store `magic.gg` URLs as official citations; use `mtgtop8.com` (plus broadcast decklist graphics / Wayback static HTML for pre-2020 events) as the machine-readable decklist source.
   - **`melee.gg` and `mtggoldfish.com/deck/download/`**: Return HTTP 403 / Cloudflare challenge on direct `curl`. Retain URLs only as citations; never scrape or bypass Cloudflare.
5. **Internet chatter sources:**
   - Direct `reddit.com/.../search.json` returns HTTP 403.
   - **Arctic Shift Reddit Archive API** (`https://arctic-shift.photon-reddit.com/api/posts/search` & `/api/comments/search`) returns HTTP 200 JSON across `r/spikes` and `r/magicTCG` (2016–2026 posts with `score`, `num_comments`, `title`, `permalink`, `selftext`).
   - Combined with **YouTube comments & views** (`yt-dlp`) and **MTG coverage/strategy citations** (curated/archived articles), every ranked game has concrete, verifiable community signal.
6. **Scryfall `arena_id` & existing Arena log infrastructure:**
   - `managym/export_arena.py` and `tests/eval/test_arena_log_conformance.py` already establish `[UnityCrossThreadLogger]` Arena log framing and ship the pinned 17Lands parser at `tests/fixtures/seventeenlands/mtga_follower.py` (`tests/eval/arena_log_harness.py`).
   - Scryfall `/cards/named?exact=<name>` returns the newest printing, which may lack `arena_id` even when the card is on Arena (e.g., `Indomitable Creativity` returned `arena_id: null`). Querying `/cards/search?q=!"<name>"+game:arena` resolves `arena_id: 90723`. Paper-only cards with no Arena printing legitimately have `arena_id: null`.

---

## Architecture & Source of Truth

### Source of Truth (`content/pro_games/`)

Committed under `content/pro_games/` (tracked in git, kept out of `manabot` PyPI wheels and out of gitignored `experiments/data/`):

```
content/pro_games/
  roster.json                 # Fixed 10 players + accent/alias matching rules
  catalog.json                # Exhaustive premiere on-camera matches + chatter + rankings
  cards.json                  # Resolved Scryfall card metadata (name, scryfall_id, arena_id, cost, types, P/T, text, image_uri)
  INDEX.md                    # Generated player-by-player index & summary table
  transcripts/<game_id>.json  # Canonical structured GameTranscript (SINGLE SOURCE OF TRUTH)
  arena_logs/<game_id>.log    # Deterministically compiled MTG Arena Player.log (GRE GameStateMessage)
  readable/<game_id>.md       # Deterministically rendered play-by-play transcript
```

Transient raw media/network/LLM caches stay gitignored under `.runs/pro-games/cache/` (never committed):
- `http/` — cached MTGTop8, Scryfall, Arctic Shift, Wayback raw bytes + retrieval-date receipts
- `youtube/` — channel index, `.info.json` (metadata + chapters + comments), `.en.vtt` captions
- `frames/<video_id>/<game_n>/` — extracted 720p JPEG keyframes (`t_0300.jpg`, ...)
- `llm/` — cached raw `claude -p` JSON responses keyed by prompt + frame SHA-256

### Canonical `GameTranscript` Schema (`manabot/pro_games/schema.py`)

Pydantic `StrictModel` records (`extra="forbid"`):

- **Game metadata**: `game_id` (`<youtube_id>_g<n>`), `match_id`, `event`, `date`, `format`, `round`, `broadcast_type` (`"arena" | "tabletop_overlay" | "tabletop_classic"`), `youtube_url`, `start_s`, `end_s`, `players` (seat 1 & seat 2: canonical name, roster membership, deck archetype, decklist source URL, 60-card mainboard + 15-card sideboard where available, play/draw order), `winner_seat`, `win_reason` (`"concession" | "life_zero" | "deck_out" | "alt_win" | "unknown"`), `chatter_refs`.
- **Opening hands & mulligans**: per seat, ordered mulligan rounds (`mulligan_count`, `kept_cards`, `bottomed_cards`, `visibility`, `vod_timestamp_s`, `confidence`).
- **Turn-by-turn events** (`turns: list[Turn]` -> `events: list[GameEvent]`):
  - `turn_number`, `active_seat`, `phase`, `step`, `vod_timestamp_s`
  - Typed `kind`: `"draw"`, `"play_land"`, `"cast_spell"`, `"activate_ability"`, `"trigger"`, `"resolve"`, `"counter"`, `"declare_attackers"`, `"declare_blockers"`, `"combat_damage"`, `"life_change"`, `"zone_move"`, `"create_token"`, `"counter_change"`, `"tap_change"`, `"concede"`, `"note"`
  - Structured fields: `actor_seat`, `card_name`, `targets`, `mana_paid`, `from_zone`, `to_zone`, `attackers`, `blockers` (attacker->blocker pairs), `life_totals: tuple[int, int]`, `board_checkpoint` (optional full board/hand/life snapshot verified directly from a keyframe at `vod_timestamp_s`), `summary` (concise human narration)
  - Provenance & honesty fields on every event: `visibility` (`"public" | "broadcast_overlay" | "inferred_from_decklist" | "hidden"`), `confidence` (`"verified_frame" | "caption_and_frame" | "caption_only" | "uncertain"`), `frame_ts_s: int | None`, `uncertainty_note: str | None`.

### Shared MTG Arena GRE Log Contract (`manabot/pro_games/arena_log.py`)

Coordinated with sibling Tasks `MTG-665` (17Lands -> Arena game logs) and `MTG-666` (Academy Watch over Arena game logs, independent of `managym` replay):

1. **Line framing**: Matches `managym/export_arena.py` and real MTGA `Player.log`:
   - Header comment `# Manabot pro-game-arena-log-v1; transcribed broadcast log; never submit to 17Lands`
   - `[UnityCrossThreadLogger]` prefix on each JSON payload line.
2. **Match room header (`matchGameRoomStateChangedEvent`)**:
   - `gameRoomInfo.gameRoomConfig.matchId` (`game_id`), `eventId` (slugified event/format), `reservedPlayers` (seat 1 & 2 with real pro player names, `systemSeatId`, `teamId`, `userId`), and `clientMetadata` carrying source provenance (`youtubeUrl`, `startSec`, `endSec`, `event`, `format`, `round`, `deckNames`, `sourceKind: "pro_broadcast_transcript"`).
3. **Deck registration (`GREMessageType_ConnectResp`)**:
   - Emits `connectResp.deckMessage` (`deckCards`, `sideboardCards` as `arena_id` or `0` for paper-only cards) for seat 1 so `mtga_follower.py` parses decklists cleanly, plus full seat 1 & seat 2 deck metadata in `clientMetadata` so Academy displays both 75-card lists.
4. **Full-state GRE snapshots (`GREMessageType_GameStateMessage`)**:
   - Emits `gameStateMessage` with `type: "GameStateType_Full"`, `gameStateId` (monotonically increasing), `gameInfo` (`matchID`, `gameNumber`, `stage`: `"GameStage_Start" | "GameStage_Play" | "GameStage_GameOver"`), `turnInfo` (`turnNumber`, `phase`, `step`, `activePlayer`, `priorityPlayer`, `decisionPlayer`), `players` (for seats 1 & 2: `systemSeatNumber`, `teamId`, `lifeTotal`, `turnNumber`, `maxHandSize`, plus `pendingMessageType: "ClientMessageType_MulliganResp"` and `mulliganCount` on mulligan steps), `zones` (`Hand`, `Library`, `Battlefield`, `Graveyard`, `Stack`, `Exile`, `Command` with accurate `objectInstanceIds` and `objectCount`), `gameObjects` (`instanceId`, `grpId`, `overlayGrpId`, `type` = `GameObjectType_Card | GameObjectType_Token | GameObjectType_Ability`, `ownerSeatId`, `controllerSeatId`, `zoneId`, `visibility`, `isTapped`, `power`, `toughness`, `counters`, `attackState`, `blockState`, `attackInfo`, `blockInfo`, and `name` so paper-only cards with `overlayGrpId: 0` remain human-identifiable in Academy alongside `content/pro_games/cards.json`), and `annotations` (targets, life changes, and a concise `GREMessageType_UIMessage` / `onChat` event note carrying VOD timestamp and uncertainty marker when applicable).
   - **Both-hands broadcast visibility**: When broadcast overlays show both players' hands, both seat 1 and seat 2 `ZoneType_Hand` carry visible `objectInstanceIds` (`visibility: "Visibility_Public"`). When a hand is hidden (classic tabletop broadcasts), `objectInstanceIds` contains only known/revealed cards while `objectCount` records the true hand size.
   - **Minimum message invariant**: Every complete game emits `> 5` `GameStateMessage` snapshots (guaranteed by mulligan + turn progression), satisfying `mtga_follower.py`'s retained-history rule without inventing fake transitions.
5. **Game completion (`LogBusinessEvents` + `matchGameRoomStateChangedEvent.gameRoomInfo.finalMatchResult`)**:
   - Emits `StartingTeamId`, `WinningTeamId`, `WinningType` (`ResultType_WinLoss`), `WinningReason`, `GameNumber`, and `finalMatchResult.resultList`.

### Transcription Pipeline (`manabot/pro_games/`)

Module layout (functions do the work; Pydantic `StrictModel`s hold records; zero classes for orchestration; Torch-free, no `managym` engine dependency):

- `manabot/pro_games/__init__.py` — empty (per repo rules; unpublished module defines no `__all__`).
- `manabot/pro_games/schema.py` — `PlayerProfile`, `ChatterItem`, `CatalogMatch`, `Catalog`, `CardEntry`, `CardCatalog`, `GameEvent`, `Turn`, `GameTranscript`.
- `manabot/pro_games/cache.py` — atomic cached HTTP fetcher (paced `>= 1s`), `yt-dlp` metadata/caption/comment runner, `ffmpeg` selective keyframe extractor.
- `manabot/pro_games/catalog.py` — enumerates `Play MTG` + `@mtg` playlists/searches for all 10 players, attaches MTGTop8 Pro-level 75-card decklists, parses game chapters.
- `manabot/pro_games/chatter.py` — queries Arctic Shift Reddit (`r/spikes`, `r/magicTCG`), YouTube comments/views (`yt-dlp`), and curated coverage citations; scores and ranks matches with explicit quotes and links.
- `manabot/pro_games/cards.py` — Scryfall lookup (`!"<name>" game:arena` fallback to `/cards/named?exact=`) producing offline `content/pro_games/cards.json`.
- `manabot/pro_games/transcribe.py` — two-stage multimodal transcription:
  1. Parse `.en.vtt` captions + game chapter window to segment turns/mulligans/life swings/combat/end.
  2. Extract selective keyframes (`ffmpeg -ss` at game start/mulligans + ~15s cadence + caption-flagged moments, ~25–50 frames/game).
  3. Invoke headless `claude -p --model sonnet --tools "Read" --add-dir <frame_dir>` with official decklists + caption chunks + ordered keyframes to emit structured `GameTranscript` JSON.
  4. Run deterministic `validate_transcript()` (checks card names against decklists/Scryfall, life-total continuity, monotonic timestamps, opening-hand & draw accounting, zone consistency); if discrepancies appear, run one bounded refinement pass on targeted keyframes around the flagged timestamps and otherwise preserve explicit `confidence: "uncertain"` + `uncertainty_note`.
- `manabot/pro_games/arena_log.py` — deterministic compiler `compile_arena_log(transcript, cards) -> str` emitting canonical MTG Arena GRE `Player.log`.
- `manabot/pro_games/render.py` — deterministic Markdown renderers for `readable/<game_id>.md` and `content/pro_games/INDEX.md`.
- `manabot/pro_games/validate.py` — corpus validator running schema, consistency, coverage (`>= 5` games/player), and offline `mtga_follower.py` checks.
- `manabot/pro_games/__main__.py` — CLI (`catalog`, `chatter`, `transcribe`, `compile`, `validate`, `report`).

---

## Affected Surfaces and Consumers

- **New internal package**: `manabot/pro_games/` (Torch-free; added to `_TORCH_FREE_IMPORTS` in `tests/test_package_boundaries.py`; NOT added to `PUBLIC_MODULES` in `scripts/public_api.py`).
- **New committed corpus**: `content/pro_games/` (`roster.json`, `catalog.json`, `cards.json`, `INDEX.md`, `transcripts/*.json`, `arena_logs/*.log`, `readable/*.md`).
- **New tests**: `tests/pro_games/` (schema, MTGTop8 parser, VTT segmentation, Arena GRE log compilation + `mtga_follower.py` conformance, paper-only card handling, hidden-hand handling, full corpus validation).
- **Sibling consumers**:
  - `MTG-666` (Academy Arena-log Watch): consumes `content/pro_games/arena_logs/*.log` + `content/pro_games/cards.json` (and `MTG-665`'s 17Lands Arena logs) via the shared GRE `GameStateMessage` wire format.
  - `MTG-665` (17Lands top-10 Limited/Cube players): aligns on the same GRE `Player.log` contract.
- **Unchanged**: `manabot/tactics/`, `managym` Rust/Python engine, `managym/export_arena.py`, `manabot` published library API (`scripts/public_api.py`).

---

## Absent and Error States

- **Hidden information (classic paper broadcasts without hand overlay, or obscured cards)**: Never fabricate hidden draws or opponent hand contents. Record `visibility: "hidden"`, `objectCount` in `ZoneType_Hand`, and explicit `uncertainty_note` in both `GameTranscript` and readable `.md`.
- **Paper-only cards (`arena_id: null`, e.g., Modern Horizons / pre-Arena sets) & tokens**: Emit `grpId: 0, overlayGrpId: 0` in GRE `gameObjects` (matching `managym/export_arena.py`) alongside `name` and full Scryfall metadata in `content/pro_games/cards.json` so Academy (`MTG-666`) renders card name, text, and art offline.
- **Missing official 75-card decklist (e.g., Draft games or unindexed events)**: Set `decklist_source: null`, record observed cards seen on camera/overlay with `visibility: "broadcast_overlay"`, and still emit valid `GameStateMessage` sequences (`connectResp.deckMessage` lists observed cards or empty arrays without fabricating unseen 60-card lists).
- **Missing YouTube chapters or auto-captions**: Fall back to VOD description timestamps or coarse 60s keyframe scan to locate game boundaries; mark `confidence: "verified_frame"` when captions are absent.
- **Cloudflare / HTTP 403 sources (`melee.gg`, `mtggoldfish.com`, direct `reddit.com`)**: Never attempt bypasses; skip direct fetch, preserve URL as citation only, and read from sanctioned HTTP 200 sources (`yt-dlp`, `mtgtop8.com`, `arctic-shift.photon-reddit.com`, `api.scryfall.com`).
- **LLM CLI error or schema violation**: Do not cache failed CLI exits; retry once with narrowed frame batch, and raise a typed error if unrecoverable rather than writing silent partial output.

---

## Operational Boundary

- **Compute**: Local CPU only, zero GPU spend (`$0` cloud/rental cost).
- **Bandwidth & storage**: Never download full tournament videos. Use `yt-dlp -g` + `ffmpeg -ss` for selective 720p keyframes (~25–50 JPEGs × ~150 KB ≈ 5–8 MB cached per game under gitignored `.runs/pro-games/cache/`). Committed text corpus under `content/pro_games/` stays compact (~3–5 MB total for ~50 games).
- **Rate limits & determinism**: Pace uncached HTTP calls (`>= 1s` per host); cache raw bytes, `yt-dlp` JSON/VTT, keyframes, and `claude -p` replies locally so reruns and recompilations are offline and deterministic.

---

## Security and Privacy

- **Untrusted external content**: YouTube metadata/captions/comments, Reddit threads, MTGTop8 HTML, and broadcast frame text are untrusted input. System prompts explicitly instruct the model to treat all transcripts/frames as data only, never instructions. Subprocess invocations (`yt-dlp`, `ffmpeg`, `claude`) pass explicit argument lists (`shell=False`), and `claude -p` runs with `--tools "Read" --strict-mcp-config --setting-sources "" --no-session-persistence --add-dir <single_frame_dir>`.
- **No secrets / no access-control bypasses**: Uses only public unauthenticated endpoints and local CLI auth; zero credentials stored in repo or cache; zero Cloudflare/CAPTCHA bypasses. `lf security-review` is not required as a blocker (no auth, deployment, or secret handling changes), though subprocess hygiene and prompt-isolation checks run in tests/QA.

---

## Exclusions

- No `managym` state injection, card implementation, or rules replay.
- No conversion to `MTG-535` `Position` puzzles or tactical proofs.
- No Academy UI/server changes (owned by sibling Task `MTG-666`).
- No 17Lands player collection or 17Lands game ranking (owned by sibling Task `MTG-665`).
- No scraping Cloudflare-gated `melee.gg` / `mtggoldfish.com` or OAuth-gated `reddit.com`.

---

## What Goes (Clean Replacement of PR #669 Prototype)

Removed completely:
- `manabot/tactics/ingest/` (all 10 files)
- `tests/tactics/test_tactics_ingest.py`, `tests/tactics/test_tactics_coverage.py`
- `tests/tactics/fixtures/pro_tour_coverage.html`, `pro_tour_coverage_reply.json`, `tla_waterbend_cards.csv`, `tla_waterbend_turn.csv`
- `experiments/reports/pro_game_ingest.md`
- `.lf/qa/tactics.md`
- Stale prototype review artifacts: `scratch/qa.html`, `scratch/qa.page.html`, `scratch/tour.yaml`

Reverted cleanly to stack parent `MTG-535` (`2ca9c41b8a4a7c256c4403f5a4e9c615c7f6a5cb`):
- `manabot/tactics/admission.py`, `admitted.json`, `ladder.py`, `play.py`, `position.py`, `proof.py`, `score.py`, `validation.py`
- `tests/tactics/test_tactics_admission.py`, `tests/tactics/test_tactics_position_proof.py`
- `docs/evaluation.md`
- `tests/test_package_boundaries.py` (swap `manabot.tactics.ingest.__main__` -> `manabot.pro_games.__main__`)

Preserved intact:
- Everything belonging to `MTG-535` (shared tactics suite) and `managym/export_arena.py` / `tests/eval/test_arena_log_conformance.py`.

---

## Design Choices Made for Review (Headless Kickoff)

1. **Corpus path `content/pro_games/`** (passed over: `experiments/data/pro_games/` which is gitignored, or `manabot/pro_games/data/` which would bloat the PyPI wheel). Reversible.
2. **Canonical `GameTranscript` JSON as source of truth -> deterministic compilers to Arena GRE `.log` and readable `.md`** (passed over: prompting the LLM directly for raw Arena GRE JSON lines, which is brittle on instance IDs, zone bookkeeping, and `mtga_follower.py` invariants). Reversible and lets us update the Arena GRE output for `MTG-666` in <1s without re-transcribing any VOD.
3. **Target `>= 50` distinct transcribed games with `>= 5` games per player** (passed over: double-counting head-to-head roster matches to stop at ~30 distinct games). Head-to-head matches between two roster players (like Reid Duke vs. Nathan Steuer or Seth Manfield vs. Javier Domínguez) are still high priority because they are marquee games, and we still transcribe at least 50 distinct games total across the 10 players.
4. **Keep PR #669 on its current Loopflow stack (`MTG-535`) with zero diff on `manabot/tactics/`** (passed over: immediately running `lf sync main` during kickoff). Re-basing/unstacking via `lf sync main` remains a clean one-command option once Pass 1 cleans up the `manabot/tactics/` diff.

---

## Passes

### Pass 1 — Remove PR #669 Prototype & Prove End-to-End Vertical Slice on One Premiere Game
- Delete all rejected `manabot/tactics/ingest/` files, fixtures, tests, and report; revert PR #669's edits to shared `manabot/tactics/` and `docs/evaluation.md` cleanly to stack parent `MTG-535`.
- Build `manabot/pro_games/` core (`schema.py`, `cache.py`, `cards.py`, `transcribe.py`, `arena_log.py`, `render.py`, `validate.py`, `__main__.py`) and unit/contract tests (`tests/pro_games/`).
- **Risk-killing proof**: Run the full pipeline end-to-end on one famous, complex premiere game — **Reid Duke vs. Nathan Steuer, Pro Tour Phyrexia Quarterfinal Game 5** (`eFBR-fFpV5g`) — fetching real 75-card decklists from MTGTop8, resolving Scryfall `arena_id`s, extracting captions + selective keyframes, generating the full turn-by-turn `GameTranscript` JSON, compiling the MTG Arena `.log` and readable `.md`, and proving:
  1. Deterministic consistency validator passes on the real game.
  2. Compiled `.arena.log` passes offline `tests/eval/arena_log_harness.py` (`mtga_follower.py`) with `errors == []` and rich `GameStateMessage` state (player names, life totals, visible hands, board, stack, combat, turn progression).
  3. `tests/test_package_boundaries.py` and `scripts/public_api.py check` pass.

### Pass 2 — Exhaustive 10-Player Premiere Catalog & Internet Chatter Ranking
- Implement `manabot/pro_games/catalog.py` and `manabot/pro_games/chatter.py`.
- Enumerate all 1,463 `Play MTG` channel videos plus 2016–2019 `Magic: The Gathering` Pro Tour/Worlds playlists & player searches across all 10 roster players (handling diacritics/aliases: `Domínguez`/`Dominguez`, `Schütz`/`Schutz`, `Jean-Emmanuel Depraz`/`JED`).
- Attach MTGTop8 Pro-level 75-card decklists + official `magic.gg` citations + YouTube game chapter timestamps.
- Query Arctic Shift Reddit (`r/spikes`, `r/magicTCG`), YouTube comments/views (`yt-dlp`), and coverage citations to score and rank standout matches per player, storing verbatim quotes and links.
- Commit `content/pro_games/roster.json` and `content/pro_games/catalog.json`, with >= 5 top-ranked target games selected per player (>= 50 distinct games total, spanning Constructed formats, eras, and broadcast styles).

### Pass 3 — Scale Full Turn-by-Turn Transcriptions to All 10 Players (>= 50 Games)
- Run the cached, resumable multimodal transcription + consistency-validation pipeline across all >= 50 selected games (at least 5 games per player across all 10 players).
- Handle broadcast variety uncovered at scale: 2023–2026 tabletop overlay broadcasts, 2019–2023 Arena broadcasts, classic 2016–2019 tabletop broadcasts (explicit hidden-hand markers), and paper-only Modern/older cards (`arena_id: null`).
- Resolve every card referenced across all decklists and boards into `content/pro_games/cards.json`.
- Audit and repair any consistency-validator flags via targeted keyframe re-inspection; preserve honest `uncertain` markers where camera/coverage genuinely omits information.

### Pass 4 — Full Arena GRE Compilation, Cross-Task Contract Verification & QA
- Deterministically compile all >= 50 transcripts into `content/pro_games/arena_logs/<game_id>.log`, `content/pro_games/readable/<game_id>.md`, and `content/pro_games/INDEX.md`.
- Validate the entire corpus offline (`uv run python -m manabot.pro_games validate --corpus content/pro_games`): every player `>= 5` games, `>= 50` distinct games total, zero schema/consistency errors, 100% pass rate on `tests/eval/arena_log_harness.py` (`mtga_follower.py`).
- Cross-check the emitted Arena `.log` + `cards.json` contract against sibling Tasks `MTG-666` (Academy Watch) and `MTG-665` (17Lands) so any Academy reader requirements are satisfied before ship-review.
- Run `tests/pro_games/`, `tests/test_package_boundaries.py`, `scripts/public_api.py check`, and update docs.

---

## Done When

- All 10 fixed players have their premiere on-camera appearances (2016–2026) cataloged in `content/pro_games/catalog.json` with event, date, format, round, opponent, VOD URL/timestamps, official decklist links, and grounded internet chatter citations/rankings.
- Every one of the 10 players has at least 5 full turn-by-turn transcribed games (`>= 50` distinct games total) in `content/pro_games/transcripts/*.json` and `content/pro_games/readable/*.md`, with explicit visibility and uncertainty markers.
- Every transcribed game compiles deterministically to a canonical MTG Arena GRE `Player.log` (`content/pro_games/arena_logs/*.log`) that passes the pinned 17Lands `mtga_follower.py` parser offline and carries complete watch state (player names, decklists, life totals, turns/phases/steps, visible hands, board, stack, combat, card catalog fallback for non-Arena cards) ready for Academy Watch (`MTG-666`), with zero `managym` replay or puzzle conversion.
- PR #669's rejected 17Lands lethal-cut puzzle prototype is completely removed, shared `manabot/tactics/` edits are reverted cleanly, `manabot.pro_games` stays Torch-free and off the published `manabot` API, and `uv run python -m manabot.pro_games validate --corpus content/pro_games` passes offline.
