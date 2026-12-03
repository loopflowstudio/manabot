# Arena-style recording export

`managym.export_arena.export_log(record, viewer=0)` reconstructs a completed
record with the shared walker and projects its native card capture. The
`manabot cards export-log` command passes its replay-verified native capture
to that same exporter. Neither path submits anything to a service.

## Coverage and provenance

The offline table `managym/arena_ids.json` was refreshed from Scryfall's
[collection endpoint](https://scryfall.com/docs/api/cards/collection) on
2026-11-16. It retains each authored printing's Arena id, name, set and collector
number. `uv run python scripts/cards/arena_ids.py` refreshes it explicitly;
export itself needs no network.

World `w17`, card digest
`b9344ef332cc07e1475e6a8860907ea84401ea427cec04a5cd23781e78c5818c`:
470 definition rows, 460 authored Scryfall printings, 355 mapped definition rows
and 115 unmapped rows. This is printing-specific coverage; another printing of
an unmapped card may exist on Arena: every TLA card maps, but the five basic
lands are authored as Alpha printings and export as `0`. Tokens, back faces without a printing
identity and cards without an Arena id use `0`. Their movements remain present,
but an outside card database cannot identify them from that placeholder.

## Reader and limits

The conformance reader is the repository's pinned 17Lands client
`tests/fixtures/seventeenlands/mtga_follower.py`, SHA-256
`71117bdd8b1ef75cc019bbddfaeab9a69a02c5ef9efd741ec05a2e660918f77d`.
`tests/eval/arena_log_harness.py` replaces its service client with an in-memory
sink and disables network access. Tests check opening hands, deck ids, draws,
turns, seats, results and absence of opponent hand/library identities. Passing
this reader establishes that subset, not general Arena protocol conformance.

The output starts with an explicit synthetic marker and retains own deck and
hand, public card-zone objects, movement turn numbers, opening phase/step and
result messages. It contains neither the opponent's private cards nor hidden
object identities. The exporter does not emit Arena mulligan prompts;
the reader reports its unavailable count, `-1`. It requires more than five
state messages; shorter captures are refused instead of padded.

Against the private engine record, the export loses seeds and replay inputs,
policy annotations, unchosen legal options, hidden cards from the other seat,
precise phase/step and active-player changes between captured movements,
non-card effects and resolutions, and the identities of unmapped cards.
A transformed face without its own printing identity uses the placeholder.
The export remains text-readable without executing an engine, and Academy opens
it read-only ([Watching Arena logs in Academy](#watching-arena-logs-in-academy)).
Keep the engine record when exact replay, choices, Study or custom statistics
matter.

## Watching Arena logs in Academy

Academy opens MTG Arena logs directly from the command line or **History**
without executing the engine, even when the engine defines none of the cards in
the game:

```bash
uv run --no-project managym replay Player.log --game 0
uv run --no-project managym replay duke-steuer-g5.log --cards cards.json
```

```text
ACADEMY_PLAY_READY {"open": "http://127.0.0.1:8000/replay?trace=<id>", "traces_dir": "/home/you/academy/traces", "url": "http://127.0.0.1:8000"}
  Academy: http://127.0.0.1:8000/replay?trace=<id>
  Ctrl-C stops the server
```

In the browser, open **History** (`/games`), expand **Open a recorded game
file**, and select a `.log` or `.log.gz` file. Select its `cards.json` with
the log, or use **Arena card table (optional)** to choose it separately.
Click **Open Arena log**. If the log contains several games, choose one under
**Recorded game** and click **Open selected game**.

### What Academy reads

Academy reads plain or gzipped `Player.log` text: `[UnityCrossThreadLogger]`
lines carrying GRE JSON (`GameStateMessage` full states and diffs, match and
game boundaries, and native log-line timestamps). That single format covers a
personal MTG Arena `Player.log`, 17Lands logs, pro-game logs compiled into
Arena format, and logs written by `managym.export_arena.export_log`.

- **Multi-game files.** Games split at match and game boundaries. Omit
  `--game` on a multi-game log to list the games and pick one by zero-based
  index (`--game 0`), or pick it in the History picker.
- **Timeline and views.** The recording is labelled **MTG Arena log**. Because
  logs record game states rather than legal action spaces, stepping advances
  from `start` through each state change with turn-by-turn history derived from
  board differences, with no choice positions, no **Try another line** (Study),
  and no policy panels. No `manabot` or Torch installation is needed.
- **Orientation and hidden cards.** A client log keeps the viewer who recorded
  it (`systemSeatIds`) at the bottom, with the opponent's hidden hand drawn as
  card backs and no **Show both hands** toggle. A broadcast log with both hands
  defaults to Seat 1 at the bottom and offers **Show both hands**. Cards the
  broadcast did not record stay face-down when the hand count is known.
- **Board detail.** Academy shows the details recorded by each source. A
  transcript with sampled board positions may omit characteristics such as
  token status or current power and toughness. A zone count stays blank
  when the log has no row for the zone. Each zone row records a known size.
  Use `objectCount` when the membership list is incomplete. With no
  `objectCount`, the size is the number of `objectInstanceIds`; an omitted
  list means an empty zone. Omit the zone row if its size is unknown.
- **Incomplete or empty logs.** A log cut off mid-game imports as interrupted
  with no winner. A file with no game states is refused (`no MTG Arena game
  states found`).

### Card table (`cards.json`)

Logs identify cards by positive Arena id (`grpId`) or by a corpus-local
negative id for known cards without an Arena printing; an absent object is the
only representation of an unknown card.

On the command line, Academy looks for `cards.json` beside the log or in a
parent directory, or uses the file passed to `--cards`. In History, select
`cards.json` alongside the log. Each entry maps a stringified id to its
card name, printed face fields, optional rules text, and optional Scryfall
printing UUID. Only `name` is required.

```json
{
  "-1": {
    "name": "Murktide Regent",
    "cost": "{5}{U}{U}",
    "colors": ["U"],
    "type_line": "Creature — Dragon",
    "keywords": ["Delve", "Flying"],
    "power": 3,
    "toughness": 3,
    "oracle_text": "Delve\nFlying\nMurktide Regent enters with a +1/+1 counter on it for each instant and sorcery card exiled with it.\nWhenever an instant or sorcery card leaves your graveyard, put a +1/+1 counter on Murktide Regent.",
    "scryfall_id": "20c4aae1-7665-4df7-bd51-a1d95bf8a17d"
  }
}
```

- **Resolution order.** Import resolves each id through `cards.json` first and
  the bundled `managym/arena_ids.json` second.
- **Faces and art.** For cards the engine defines, engine definitions win. For
  cards outside the engine, imported faces are kept in a local card table
  beside Academy's recordings (a later import wins on a shared non-engine
  name). When `scryfall_id` is a valid UUID, art loads through Academy's
  [Card art](academy.md#card-art) cache; offline or without art, cards keep
  Academy's layout-stable fallback. Nothing named in a log triggers a metadata
  fetch.
- **Missing ids.** When a `cards.json` table is supplied, an id missing from
  both `cards.json` and `managym/arena_ids.json` fails import as a broken
  table. When a bare personal `Player.log` is opened with no `cards.json`,
  unmapped ids render as `Card #<id>` using the types and power/toughness
  present in the GRE object. The engine exporter's `0` placeholder always
  renders as `Card #0`.
