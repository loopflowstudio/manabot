# Pro-game corpus and transcription pipeline

`content/pro_games/` holds a catalog and turn-by-turn transcriptions of
premiere on-camera Magic: The Gathering games (2016–2026) played by ten top
players, compiled into MTG Arena GRE logs through
[`managym.arena_log`](arena-export.md) and human-readable play-by-play
Markdown. The internal, Torch-free `manabot.pro_games` CLI prepares evidence,
admits reviewed transcripts, validates the corpus, and compiles Arena logs.

This pipeline produces full game transcripts and Arena logs to inspect and
watch. It does not inject positions into `managym` or convert games into
tactics puzzles.

## Quickstart

Validating the committed corpus, compiling its Arena logs, and checking
per-player coverage all run offline with no network or model calls:

```bash
# Check schemas, card table, object identity, and state-to-state transitions
uv run python -m manabot.pro_games validate

# Compile Arena GRE logs under .runs/pro-games/
uv run python -m manabot.pro_games compile --out .runs/pro-games

# Print per-player coverage, distinct game count, and gap summary
uv run python -m manabot.pro_games report
```

The [corpus index](../content/pro_games/INDEX.md) links to the reviewed games,
including the Pro Tour Phyrexia pilot and samples from an Arena broadcast,
modern tabletop with hand overlays, and classic tabletop.
The [catalog](../content/pro_games/catalog.json) contains 61 matches across
21 events, with 136 game ranges and 39 selections covering five or six games
for each roster player. The catalog comes from a targeted search of official
uploads and playlists. Older and day-long broadcasts still need more indexing.

Head-to-head games count toward both players' totals and once in the distinct
count.

### Watch a compiled game in Academy

In an Academy build with Arena log support, open **History** (`/games`) and
expand **Open a recorded game file**. Select a compiled `.arena.log` from
`.runs/pro-games/`, choose `content/pro_games/cards.json` under **Arena card
table (optional)**, and click **Open Arena log**. The card table supplies names
and metadata for cards outside Arena's catalog.

Use **Next** to step through the recorded board positions. Consecutive snapshots
of the same position share a timeline stop. **Show both hands**
reveals the hand identities recorded by the broadcast. Cards with unknown
identities appear as card backs when the hand count is known. Read the linked
play-by-play for actions between positions, camera gaps, and uncertainty notes.
Turn headings name the recorded position the listed plays lead to.

### Transcribe a cataloged game

```bash
uv run python -m manabot.pro_games look pt-phyrexia-2023/qf/duke-steuer/g5 \
  --from 5528 --to 5534 --every 6
```

`look` uses the game's first cataloged source. It prints the path to the
English caption extract in JSON, followed by paths to 720p JPEGs named by
VOD second. It caches both under `.runs/pro-games/cache/` and needs
`yt-dlp` and `ffmpeg` on `PATH` for uncached footage. Both endpoints are
included, with frames every 20 seconds by default. It only writes to the cache.

The 39-game selection is a review queue. Start by checking that the VOD covers
the opening through the finish. Write the reviewed JSON with the cataloged
`video` source object and the fields described under [Transcript model](#transcript-model-transcriptsgame_idjson).
The [Duke–Steuer transcript](../content/pro_games/transcripts/pt-phyrexia-2023/qf/duke-steuer/g5.json)
shows the format. Review the narration against the video before admitting it.
Use the board and life overlays to place plays in time. Commentary and hand
overlays can lag the action. Record the number of hidden cards when the footage
establishes it and leave their identities absent.

```bash
uv run python -m manabot.pro_games admit pt-phyrexia-2023/qf/duke-steuer/g5 reviewed.json
```

`admit` resolves card references, fetches any missing MTGTop8 lists, and
validates the transcript before writing it as supplied. It refreshes the
game's readable play-by-play and the corpus index. To correct a game, edit
its transcript under `content/pro_games/transcripts/` and run
`admit <game_id>` with the file argument omitted. Compile again to refresh
the Arena log.

## CLI commands

Every subcommand accepts `--corpus <dir>` (default `content/pro_games`).
`look` and `admit` also accept `--cache <dir>` (default
`.runs/pro-games/cache`).

| Command | Inputs | What it does |
|---|---|---|
| `look <game_id> [--from s] [--to s] [--every n]` | Cataloged VOD | Caches frames and captions for the chosen range. |
| `admit <game_id> [reviewed.json]` | Supplied or already committed transcript | Checks the game, records newly resolved cards and lists, and refreshes the play-by-play and index. |
| `compile [game_id...] [--out <dir>]` | Offline | Writes `<out>/<game_id>.arena.log`. |
| `validate [game_id...]` | Offline | Checks catalog and card references, state order, transition coverage and ending placement. Reports ambiguous copy joins. |
| `report` | Offline | Counts cataloged matches, matches awaiting timestamps, games selected and transcribed per player, and gaps. |

## Roster (2016–2026)

1. Jean-Emmanuel Depraz (JED)
2. Nathan Steuer
3. Javier Domínguez
4. Seth Manfield
5. Stefan Schütz
6. Simon Nielsen
7. Ken Yukuhiro
8. Reid Duke
9. Arne Huschenbeth
10. Eli Kassis

Target coverage is roughly five transcribed games per player, spread across
formats, eras, and broadcast styles (Arena broadcasts 2019–2023, tabletop with
hand overlays 2023+, and classic tabletop 2016–2019 where hands are hidden).

## Corpus layout

```text
content/pro_games/
├── catalog.json                                       # events → matches → games, chatter, selected
├── cards.json                                         # corpus card table keyed by Arena or negative id
├── decks.json                                         # registered lists keyed by catalog decklist link
├── INDEX.md                                           # generated summary table of transcribed games
├── transcripts/
│   └── pt-phyrexia-2023/qf/duke-steuer/g5.json        # state-authoritative GameTranscript
└── readable/
    └── pt-phyrexia-2023/qf/duke-steuer/g5.md          # generated turn-by-turn play-by-play

.runs/pro-games/                                       # gitignored build output & cache
├── cache/                                             # cached HTTP, captions, and keyframes
└── pt-phyrexia-2023/qf/duke-steuer/g5.arena.log       # compiled Arena GRE log
```

### Game identity and catalog (`catalog.json`)

Games are identified from the domain rather than a YouTube video ID:
`<event>/<round>/<player-a>-<player-b>/g<n>` (for example,
`pt-phyrexia-2023/qf/duke-steuer/g5`). Each game carries a list of `sources`
(`video`, `start_s`, `end_s`), so day-long tournament streams and cut-down
match re-uploads map to one game without double-counting.

The catalog uses publisher-labeled game chapters and reviewed video ranges.
Keep the game's original number when an upload starts late in the match. Use
a game `note` to mark known cuts, and keep match-level YouTube IDs in
`videos` when individual ranges still need review. A match with only
`videos` has no transcript IDs yet.

Community discussion is stored as `chatter` items on matches with permalink,
topic summary and a short quote or engagement counts when available.
`selected` gives an editorial reason for each game. Viewer comments identify
moments to inspect. Use the broadcast as evidence for what happened in play.

The discovery pass searched 1,463 Play MTG uploads and 15 Magic: The Gathering
event playlists for the roster. Titles on day feeds often omit player names.
Roster appearances still need confirmation in the Arena Championship 10
Top 16 and Arena Championship 13 day feeds. [Play MTG uploads](https://www.youtube.com/channel/UCi-qnGn71s174-ipyy4GvKA/videos), [Magic event playlists](https://www.youtube.com/@mtg/playlists), [Arena Championship 10 Top 16](https://www.youtube.com/watch?v=7IzeKGFzbD8), [Arena Championship 13 Day 1](https://www.youtube.com/watch?v=ZQo9RnTNOhI).

Use `yt-dlp --flat-playlist --dump-json` on a channel or playlist to inspect
titles. Look for accented and unaccented versions of roster names. For each
candidate, compare the publisher's video description with the round results.
YouTube's automatic chapters can label a mid-game camera cut as a new game.
Check the footage when the publisher omitted the timestamps.

### Card table (`cards.json`)

One table maps every integer card ID written into compiled Arena logs:

- **Positive ID (`> 0`)**: real MTG Arena `grpId` resolved from Scryfall
  (`arena_id`, falling back to `!"<name>" game:arena` when the default
  printing has no Arena ID) or verified in Arena's card database. A verified
  Arena printing without a Scryfall record uses its exact Arena name, for
  example `A-Triumphant Adventurer`.
- **Negative ID (`< 0`)**: stable corpus-local ID assigned to a known printing
  with no Arena ID, with its card name and Scryfall metadata.
- **Absent object**: the only representation of an unknown or hidden card.
  Unseen cards are counted in their zone's `objectCount` and never given a
  placeholder card ID.

Use a card name or a Scryfall set code and collector number such as `tfra/4`.
The set and number select that printing. If multiple admitted printings
share a name, `admit` reports the printing references and requires an
explicit reference. Check the token printing against the effect that created it.

Each registered list is stored once in `decks.json` under the player's
decklist link in the catalog. The readable transcript shows both available
lists and the Arena `ConnectResp` carries the primary seat's list.

### Transcript model (`transcripts/<game_id>.json`)

The named JSON file is the game record and its nested path is the game ID.
Seat 1 and seat 2 follow the order of the player slugs in `players`. Record
the `starting_seat`, the `result` (`win_loss` or `draw`) and the
`winner_seat` for a win.

- **`states[]`**: one snapshot per observed moment (`at_s` VOD offset, frame
  reference within the chosen video, turn, phase/step, life totals and zones.
  Known zone totals include unseen cards. An omitted zone has unknown contents
  and count). A new turn follows from `turn` and `active_seat`. An extra turn
  has a new turn number with the same active seat.
- **`plays[]`**: narration leading to the zero-based `after_state`, in order
  by `at_s`. Plays can name an acting `seat`, a `target_seat`, a `card`
  and other affected card names in `targets`. Opening mulligans and keeps
  can lead to state 0. Each play has text and evidence (`frame`, `caption`,
  `both`, or `inferred`).
- **`ending`** records when and how the game ended using `at_s`, `how`,
  `text`, and `evidence`. The compiler passes `how` to the log as its
  result reason. Record lethal damage as a play and describe the resulting win
  in the ending.
- **Gaps**: when a broadcast cuts away to another table or skips turns, the
  transition between neighbouring states carries an explicit gap marker and no
  invented plays.
- **Notes**: add commentary or uncertainty to `note` on the relevant state.
- **Object identity**: `manabot.pro_games.identity` matches persistent objects
  across consecutive states deterministically and flags ambiguous matches during
  `validate`.

Validation compares consecutive observed zones. Name cards that move or
change in a play's `card` or `targets`, including tokens created or removed.
A change in a known count or life total needs an action with that seat as
actor or target. For example, an unseen draw names the drawing seat and
leaves the card unnamed. Tapping and untapping alone need no play entry.

## Sources and boundaries

- **VODs and comments** come from official YouTube channels via `yt-dlp`.
- **Decklists** come from MTGTop8 exports. Other decklist links, including
  official Draft lists, serve as references until their contents are available
  for import.
- **Reddit chatter** comes from public `r/spikes` and `r/magicTCG` threads.
  The catalog records permalinks and omits commenter usernames.
- **Arena logs**: compiled `.arena.log` files are build output under
  `.runs/pro-games/`, not committed to git. They are synthetic offline
  reconstructions; never submit them to 17Lands or any live service. See
  [Arena-style game logs](arena-export.md) for the shared `managym.arena_log`
  format and limits.
