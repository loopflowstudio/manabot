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

```text
Pro-game corpus report (content/pro_games)
  Cataloged: 42 events, 118 matches, 314 games (64 chatter items)
  Selected:  38 games  |  Transcribed: 38 games (38 distinct)

  Player                        Transcribed  Cataloged matches
  Jean-Emmanuel Depraz (JED)              5                 16
  Nathan Steuer                           6                 14
  Javier Domínguez                        5                 18
  Seth Manfield                           5                 17
  Stefan Schütz                           5                 11
  Simon Nielsen                           5                 13
  Ken Yukuhiro                            5                 12
  Reid Duke                               6                 19
  Arne Huschenbeth                        5                 10
  Eli Kassis                              5                 11

  Transitions: 1,420 states, 3,184 plays, 11 camera gaps (0 unexplained)
```

Head-to-head games between two players on the roster count toward both players'
totals; the distinct total is reported alongside them.

### Catalog and transcribe from VODs

Refreshing the catalog or transcribing a game fetches public metadata,
captions, decklists, and 720p keyframes, and calls the `claude` CLI for frame
and transcript extraction:

```bash
# Refresh premiere on-camera appearances, decklist links, and community chatter
uv run python -m manabot.pro_games catalog

# Transcribe one game by domain id
uv run python -m manabot.pro_games transcribe pt-phyrexia-2023/qf/duke-steuer/g5

# Transcribe every game in catalog.json's selected list (resumable from cache)
uv run python -m manabot.pro_games transcribe --selected
```

```text
Transcribing pt-phyrexia-2023/qf/duke-steuer/g5 (Reid Duke vs. Nathan Steuer)
  Decklists:  mtgtop8 (75 + 75 cards, 28 unique; 28 Arena ids, 0 negative ids)
  VOD:        eFBR-fFpV5g [3210s–4485s] — 46 keyframes, auto-captions loaded
  Extraction: 48 states, 112 plays, 1 gap (1 refinement pass, 0 unexplained)
  Wrote:      content/pro_games/transcripts/pt-phyrexia-2023/qf/duke-steuer/g5.json
```

**Prerequisites for `catalog` and `transcribe`:**

- `yt-dlp` and `ffmpeg` on `PATH` for YouTube metadata, chapters, comments,
  auto-captions, and 720p keyframe extraction.
- An authenticated `claude` CLI on `PATH` (`claude -p`) for `transcribe`.
  Vision extraction incurs Anthropic model usage; responses, HTTP fetches,
  and extracted frames are cached under `.runs/pro-games/cache/` (override
  with `--cache <dir>`) so re-runs do not re-fetch or re-bill unchanged work.

## CLI commands

Every subcommand accepts `--corpus <dir>` (default `content/pro_games`) and
`--cache <dir>` (default `.runs/pro-games/cache`).

| Command | Network / LLM | What it does |
|---|---|---|
| `catalog [--player <slug>] [--skip-chatter]` | Network (`yt-dlp`, MTGTop8, Arctic Shift) | Enumerates premiere on-camera appearances for the 10-player roster, resolves MTGTop8 decklist links, collects Reddit and YouTube chatter, and writes `catalog.json`. |
| `transcribe <game_id>... \| --selected` | Network + `claude -p` | Fetches captions and keyframes, resolves Scryfall card IDs into `cards.json`, extracts observed states and plays, runs one bounded refinement pass on flagged unexplained differences, and writes `transcripts/<game_id>.json`. |
| `compile [game_id...] [--out <dir>] [--logs-only]` | Offline | Compiles transcripts via `managym.arena_log` to `<out>/<game_id>.arena.log` (default `--out .runs/pro-games`) and regenerates `readable/<game_id>.md` and `INDEX.md`. Pass `--logs-only` to skip Markdown generation. |
| `validate [game_id...]` | Offline | Validates schemas, catalog references, `cards.json`, cross-state object identity matching, and that every difference between consecutive states is explained by plays or a marked gap. Exits non-zero on errors; coverage counts are reported by `report`, not treated as invalidity. |
| `report` | Offline | Prints per-player catalog and transcription counts, distinct game total, chatter counts, and gap/evidence totals. |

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

Community discussion is stored as `chatter` items on matches with permalink,
short quote, topic summary, and engagement counts; commenter usernames are not
stored. `selected` is an explicit list of game IDs with a one-line editorial
reason each rather than a computed score.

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
negative IDs resolve to card names and metadata.

### Transcript model (`transcripts/<game_id>.json`)

Observed board states are the authoritative record, not a replayed event list:

- **`states[]`**: one snapshot per observed moment (`at_s` VOD offset, frame
  reference, turn, phase/step, life totals, and zones with visible objects;
  unseen cards are counted per zone and never fabricated).
- **`plays[]`**: narration between consecutive states (`after_state`, `kind`,
  card, targets, text, and `evidence`: `"frame"`, `"caption"`, `"both"`, or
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

- **VODs and comments**: official Play MTG and `@mtg` YouTube channels via
  `yt-dlp`.
- **Decklists**: fetched from MTGTop8. `magic.gg`, `melee.gg`, and
  `mtggoldfish.com` URLs are cited as references only and never scraped.
- **Reddit chatter**: queried through Arctic Shift (`r/spikes`, `r/magicTCG`)
  without committing commenter usernames.
- **Arena logs**: compiled `.arena.log` files are build output under
  `.runs/pro-games/`, not committed to git. They are synthetic offline
  reconstructions; never submit them to 17Lands or any live service. See
  [Arena-style game logs](arena-export.md) for the shared `managym.arena_log`
  format and limits.
