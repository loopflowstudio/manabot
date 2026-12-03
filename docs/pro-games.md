# Pro-game corpus and transcription pipeline

`content/pro_games/` holds a catalog and turn-by-turn transcriptions of
premiere on-camera Magic: The Gathering games (2016–2026) played by ten top
players, compiled into MTG Arena GRE logs through
[`managym.arena_log`](arena-export.md) and human-readable play-by-play
Markdown. `manabot.pro_games` (internal, Torch-free) is the CLI that builds,
transcribes, validates, and compiles the corpus.

This pipeline produces full game transcripts and Arena logs to inspect and
watch. It does not inject positions into `managym` or convert games into
tactics puzzles.

## Quickstart

Validating the committed corpus, compiling its Arena logs, and checking
per-player coverage all run offline with no network or model calls:

```bash
# Check schemas, card table, object identity, and state-to-state transitions
uv run python -m manabot.pro_games validate

# Compile Arena GRE logs under .runs/pro-games/ and refresh readable Markdown + INDEX.md
uv run python -m manabot.pro_games compile --out .runs/pro-games

# Print per-player coverage, distinct game count, and gap summary
uv run python -m manabot.pro_games report
```

The [corpus index](../content/pro_games/INDEX.md) links to the reviewed pilot,
Reid Duke vs. Nathan Steuer in Game 5 of the Pro Tour Phyrexia quarterfinal.
The [catalog](../content/pro_games/catalog.json) contains 61 matches across
21 events, with 136 game ranges and 39 selections covering five or six games
for each roster player. The catalog comes from a targeted search of official
uploads and playlists. Older and day-long broadcasts still need more indexing.

Head-to-head games count toward both players' totals and once in the distinct
count.

### Transcribe a cataloged game

```bash
uv run python -m manabot.pro_games transcribe pt-phyrexia-2023/qf/duke-steuer/g5
```

This prepares a draft using English captions and 720p keyframes. It needs
`yt-dlp` and `ffmpeg` on `PATH` and an authenticated `claude` CLI. The draft
uses a paid model call. Source extracts and model responses are cached under
`.runs/pro-games/cache/`. Structural validation checks placement and the
observed changes explained by the narration. Review the draft against the VOD
for missed actions, incorrect identities and commentary about hypothetical
plays. The pilot used that review to recover actions the automated draft missed.
The cached reply under `extractions/` contains the named draft in
`structured_output`, including when an admission check fails.

Use `--observations <path>` to import a reviewed GameTrack JSON of card names.
It has the transcript structure below, with `starting_seat`, `winner_seat`,
`result`, `states`, and `plays`. The command adds the catalog source and both
registered decklists from MTGTop8 where available, resolves card names and
writes validated files. The 39-game selection is a review queue. Check that
each VOD covers the opening through the finish before drafting that game.

## CLI commands

Every subcommand accepts `--corpus <dir>` (default `content/pro_games`) and
`--cache <dir>` (default `.runs/pro-games/cache`).

| Command | Inputs | What it does |
|---|---|---|
| `transcribe <game_id>... \| --selected` | VOD and model, or `--observations <file>` | Resolves named cards, pulls MTGTop8 decklists and writes `transcripts/<game_id>.json`. |
| `compile [game_id...] [--out <dir>] [--logs-only]` | Offline | Writes `<out>/<game_id>.arena.log` and regenerates the play-by-play and index. |
| `validate [game_id...]` | Offline | Checks catalog references, card IDs, state order and transition coverage. Reports ambiguous copy joins. |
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
├── INDEX.md                                           # generated summary table of transcribed games
├── transcripts/
│   └── pt-phyrexia-2023/qf/duke-steuer/g5.json        # state-authoritative GameTranscript
└── readable/
    └── pt-phyrexia-2023/qf/duke-steuer/g5.md          # generated turn-by-turn play-by-play

.runs/pro-games/                                       # gitignored build output & cache
├── cache/                                             # cached HTTP, yt-dlp, keyframes, claude replies
└── pt-phyrexia-2023/qf/duke-steuer/g5.arena.log       # compiled Arena GRE log
```

### Game identity and catalog (`catalog.json`)

Games are identified from the domain rather than a YouTube video ID:
`<event>/<round>/<player-a>-<player-b>/g<n>` (for example,
`pt-phyrexia-2023/qf/duke-steuer/g5`). Each game carries a list of `sources`
(`video`, `start_s`, `end_s`), so day-long tournament streams and cut-down
match re-uploads map to one game without double-counting. Events searched that
have no available VOD are recorded explicitly as searched without a VOD.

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
  printing has no Arena ID).
- **Negative ID (`< 0`)**: stable corpus-local ID assigned to a known card
  that was never printed on Arena, storing its card name and Scryfall metadata.
- **Absent object**: the only representation of an unknown or hidden card.
  Unseen cards are counted in their zone's `objectCount` and never given a
  placeholder card ID.

When opening a compiled `.arena.log` in a viewer that displays cards outside
Arena's catalog, pass `content/pro_games/cards.json` alongside the log so
negative IDs resolve to card names and metadata. Both registered decklists
stay in the transcript. The Arena `ConnectResp` carries the primary seat's
list.

### Transcript model (`transcripts/<game_id>.json`)

Observed board states are the authoritative record, not a replayed event list:

- **`states[]`**: one snapshot per observed moment (`at_s` VOD offset, frame
  reference within the chosen video, turn, phase/step, life totals and zones.
  Known zone totals include unseen cards. An omitted zone has unknown contents
  and count).
- **`plays[]`**: narration between consecutive states (`after_state`, `kind`,
  timestamp, card, targets, affected zones or life totals, text, and `evidence`: `"frame"`, `"caption"`, `"both"`, or
  `"inferred"`).
- **Gaps**: when a broadcast cuts away to another table or skips turns, the
  transition between neighbouring states carries an explicit gap marker and no
  invented plays.
- **Notes**: uncertainty notes stay in the transcript keyed by state index and
  are never written into compiled Arena logs as fake chat messages.
- **Object identity**: `manabot.pro_games.identity` matches persistent objects
  across consecutive states deterministically and flags ambiguous matches during
  `validate`.

## Sources and boundaries

- **VODs and comments** come from official YouTube channels via `yt-dlp`.
- **Decklists** come from MTGTop8 exports. Other decklist links, including
  official Draft lists, serve as references. Those decks remain absent in
  the compiled transcript until their contents are available for import.
- **Reddit chatter** comes from public `r/spikes` and `r/magicTCG` threads.
  The catalog records permalinks and omits commenter usernames.
- **Arena logs**: compiled `.arena.log` files are build output under
  `.runs/pro-games/`, not committed to git. They are synthetic offline
  reconstructions; never submit them to 17Lands or any live service. See
  [Arena-style game logs](arena-export.md) for the shared `managym.arena_log`
  format and limits.
