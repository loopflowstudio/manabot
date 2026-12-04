# Public 17Lands games

Publicly shared [17Lands](https://www.17lands.com/) Limited and Cube games,
exported as MTG Arena logs so they can be watched in Academy even when cards
are outside the `managym` card catalog. The first corpus includes 20 games
from four players, and the source audit covers eleven players.

## Watch a gathered game in Academy

The selected games are available in the artifact store
under `experiments/data/17lands_pro_games/` (see
[Experiment data](../../README.md#experiment-data)). Fetch the corpus, then
open any `.log.gz` file directly with `managym replay`.

```bash
doppler run -p manabot -c prd -- \
  uv run --extra artifacts python -m manabot.data fetch experiments/data/17lands_pro_games

uv run managym replay \
  experiments/data/17lands_pro_games/dafore/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5-7-0.log.gz
```

```text
ACADEMY_PLAY_READY {"open": "http://127.0.0.1:8000/replay?trace=...", "traces_dir": "...", "url": "http://127.0.0.1:8000"}
  Academy: http://127.0.0.1:8000/replay?trace=...
  Ctrl-C stops the server
```

A source checkout has no packaged Academy UI, so `managym replay` stops with
`site.missing` until you build it once and point `ACADEMY_FRONTEND_BUILD` at
the build:

```bash
npm --prefix academy/ui ci
ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build
export ACADEMY_FRONTEND_BUILD=$PWD/academy/ui/build
```

Academy opens the game in **Replay** at the first recorded state, resolving card
names and faces from the corpus `cards.json` alongside the player folders.
Opponent screen names are replaced with `Opponent` in published logs and
committed test fixtures. Each `.log.gz` has a sibling `.md` turn-by-turn
transcription in the same folder, and `experiments/reports/17lands_pro_games.md`
summarizes player access, feature evaluation, and the full game index.

## Verify sources and gather locally

`manabot.seventeenlands` is an internal, Torch-free CLI with two commands:
`check` and `gather`.

### Verify live source attribution

`check` reads the first page of each public history share in
`content/seventeenlands/sources.json` live (paced at ≥0.5 s). Every account
name present on the page must match the player's screen-name pattern, and the
page must name at least one account. For individually published draft, deck,
and game links, it checks replay availability. Their event details identify
the event and its games. The player's publication supplies the attribution.

```bash
uv run python -m manabot.seventeenlands check
```

```text
hamtv           none  no public sources (0 sources)
chord_o_calls   linked event 8 replayable games (https://www.17lands.com/deck/5fb59aff1fde453aa956a9727ed0a674/0?view=deck)
lsv             ok    history LSV#13201 (https://www.17lands.com/user_history/801e23dc3ae44fa6b236a5ee215302d3)
...
veveil          ok    history Veveil#04357 (https://www.17lands.com/user_history/8749f8e34a9c4b69a878968d35818dac)
```

A player without history shares or individually published links reports
`none  no public sources (0 sources)`. A mismatched account raises
`AttributionMismatchError` and makes `check` exit non-zero. Pass
`--player <slug>` (repeatable) to check specific players or `--sources <path>`
to use another catalog file.

### Gather, rank, and export games

`gather` reads the catalog, filters event summaries, downloads and caches public
17Lands replays, measures game-state features, evaluates the ranking against
held-out player-linked games, and writes Arena logs, transcriptions, `index.json`,
and `cards.json`:

```bash
uv run python -m manabot.seventeenlands gather --out .runs/seventeenlands/out
```

```text
Gathering 11 players from content/seventeenlands/sources.json
  chord_o_calls: 0 history events, 17 replayable, 11 measured, 5 selected (0 flagged, 0 gone, 6 incomplete)
  ...
  veveil: 4 history events, 19 replayable, 11 measured, 5 selected (0 flagged, 0 gone, 1 incomplete)
Wrote 20 games to .runs/seventeenlands/out (index.json, cards.json)
```

| Option | Default | Meaning |
|---|---|---|
| `--out` | required | Output directory for logs, transcriptions, `index.json`, and `cards.json` |
| `--sources` | `content/seventeenlands/sources.json` | Player source catalog |
| `--cache-dir` | `.runs/seventeenlands/cache` | Local disk cache for raw 17Lands responses and bulk card catalogs |
| `--player` | all | Limit to one player slug; repeat for several |
| `--per-player` | `5` | Target number of ranked games to export per player with public sources |
| `--min-interval` | `0.5` | Minimum seconds between live 17Lands requests (floor `0.5`) |

Re-running `gather` with the same `--cache-dir` and `--out` reuses cached
responses and resumes without re-downloading completed games. The latest
selection replaces previous entries and their generated files in `--out`
after all selected card metadata has been fetched.

### Gather from a subscriber history locally

Copy `content/seventeenlands/sources.json` to a gitignored file such as
`.runs/seventeenlands/local-sources.json` and add the subscriber history to
the player's `shares`, with its `account` pattern and where it was shared.
Pass that catalog with `--sources`:

```bash
uv run python -m manabot.seventeenlands check --player chord_o_calls \
  --sources .runs/seventeenlands/local-sources.json
uv run python -m manabot.seventeenlands gather --player chord_o_calls \
  --sources .runs/seventeenlands/local-sources.json \
  --out .runs/seventeenlands/private-out
```

Keep that catalog and these outputs local. The local index includes the
subscriber history URL and the games selected from it.

## Output layout

```text
<out>/
  cards.json                                    # Arena grpId -> card metadata table
  index.json                                    # Per-game metadata, features, flags, rank, and evaluation
  <player>/
    <draft_id>-<match>-<game>.log.gz            # MTG Arena Player.log text (gzipped)
    <draft_id>-<match>-<game>.md                # Turn-by-turn Markdown transcription
```

- **Arena log (`.log.gz`)** contains `Player.log` text with a match-room
  event, `ConnectResp`, and one `[UnityCrossThreadLogger]` line for each
  recorded server message or client response. The export preserves message
  payloads and order, with chat content removed. A message without its own
  timestamp uses the event's `event_time`. The pinned 17Lands parser
  (`tests/eval/arena_log_harness.py`) verifies the log.
- **Card table (`cards.json`)** resolves deck and visible card identities by
  positive Arena `grpId` using Scryfall Default Cards, the 17Lands public card
  list, and the bundled `managym/arena_ids.json`. An Arena printing absent
  from Scryfall can use art from a printing of the same name. GRE ability
  IDs use a separate namespace.
- **Index (`index.json`)**: per selected game, records player slug, 17Lands
  event/draft and game ids, the `share` it came from (URL and primary publication venue),
  format, result, measured features, non-game flags and rank, together with
  one corpus-level ranking comparison (pairs, wins, ties) against held-out
  player-linked games.
- **Transcription (`.md`)**: turn-by-turn Markdown built from the same
  `managym` Arena-log reader states used to measure game features.

## Source catalog

`content/seventeenlands/sources.json` tracks the ten target players and
Bryan Hohns (Veveil). The original roster was HamTV,
Alex Nikolic (`chord_o_calls`), LSV, JustLolaMan, Dafore, Haumph (Paul Cheon),
nequam / goldslime, eken, nlaframboise (alias `nlaframbroise`), and JiRock.

Each player entry records:

- `shares`: 17Lands links the player published, each with `url`,
  `published_at` and `published_in`. The URL sets the scope: a
  `user_history` link is a whole history and requires an `account` pattern
  that 17Lands' live `account` must match; a `details`, `draft` or `deck`
  link names one event; a `history/<draft>/<match>/<game>` link names one
  game, which the ranking evaluation treats as the player's own pick.
- `searched`: channels, sites, feeds, and forums checked, so an empty source
  list documents an honest gap rather than an unsearched player.

The December 2, 2026 audit verified public histories for Dafore, LSV, and
Veveil, and two public Jeskai drafts from Alex Nikolic with 17 available
replays. Alex shares his full history through Patreon. Seven players have no
attributable public share in the places listed in the catalog.

The catalog never stores `mtga_account_id`, opponent screen names, curated game
picks, or status enums. Third-party links without primary provenance are
rejected.

## Game selection and evaluation

1. **History sample.** Each public history contributes up to four recent Cube
   events and four other draft or sealed events from its first page, using rows
   with verified account names. The summary screen requires a replay path and
   at least eight turns when a turn count is available. Each player contributes
   up to twelve history games per format group, favoring longer games and then
   fewer mulligans.
   Explicitly shared events and games enter the pool at the scope of their links.
   Replays with missing GRE states or turns are recorded in player coverage and
   excluded from ranking and export.
2. **Replay measurements.** The Arena-log reader supplies turns, life-lead
   changes across ties, the winner's lowest life, spell entries on top of
   pending stack objects, spell entries on the opponent's turn, and combats
   with at least two blockers on one attacker. It also supplies average viewer
   hand size at the start of their first main phases, spells per turn, and
   lands controlled at the end of each seat's fifth turn when recorded.
3. **Non-game flags.** `mana_screw` flags the viewer with at most two lands,
   at most two spells, and at least three visible nonlands in hand by their
   fifth turn. An observed early payment from a nonland suppresses this flag
   in Cube. `mana_flood` flags seven or more lands in play from the viewer's
   seventh turn onward, with three or more lands and at most one nonland in a
   fully visible hand. `one_sided_stomp` flags games ending by turn ten where
   the winner stayed at 15 life or higher and the loser reached five or lower.
   These flags describe recorded positions and serve as screening heuristics.
4. **Ranking and held-out check.** The order favors unflagged games, then the
   combined number of stack responses, off-turn spells and multi-block combats
   per turn. Ties favor more life-lead changes, a lower winner life minimum,
   a larger mean viewer hand, and more spells per turn, in that order. The
   index compares each measured game a player shared individually with each
   other measured game in that player's history sample. It totals the pairs,
   wins for shared games, and ties across players. The December audit found
   zero pairs, so the ranking remains unvalidated against player picks.

## 17Lands boundary

The pipeline reads individual-user share links
(`/api/user_history/events/<token>`, `/data/event_details`,
`/data/history_info/`, and `/data/history`), pacing live
requests at ≥0.5 s with disk caching and bounded backoff honoring `Retry-After`.
Card metadata comes from public bulk files. The exported logs are for
analysis and Academy replay. See the [17Lands usage guidelines](https://www.17lands.com/usage_guidelines)
and [public datasets](https://www.17lands.com/public_datasets).
