# Arena-style game logs

`managym` owns one MTG Arena GRE log representation and writer
(`managym.arena_log`) shared by engine exports (`managym.export_arena`) and
transcribed pro games (`manabot.pro_games`). Neither path submits anything to a
service.

## Shared log writer (`managym.arena_log`)

Callers construct a sequence of observed states (`ArenaGame` → `ArenaState` →
`ArenaZone` / `ArenaObject`) and serialize them with `write_log`:

```python
from datetime import datetime, timezone

from managym.arena_log import (
    ArenaGame,
    ArenaObject,
    ArenaPlayer,
    ArenaState,
    ArenaZone,
    write_log,
)

game = ArenaGame(
    match_id="pt-phyrexia-2023/qf/duke-steuer/g5",
    players=(
        ArenaPlayer(seat=1, name="Reid Duke", deck_cards=(90723,)),
        ArenaPlayer(seat=2, name="Nathan Steuer", deck_cards=(70504,)),
    ),
    viewer_seats=(1, 2),
    starting_seat=1,
    winner_seat=1,
    result="win_loss",
    states=(
        ArenaState(
            turn=1,
            active_seat=1,
            phase="Phase_Main1",
            timestamp=datetime(2023, 2, 19, 12, 14, 32, tzinfo=timezone.utc),
            life={1: 20, 2: 20},
            zones=(
                ArenaZone(
                    kind="Hand", owner_seat=1, object_count=7,
                    objects=(ArenaObject(instance_id=1, grp_id=90723, owner_seat=1),),
                ),
                ArenaZone(
                    kind="Hand", owner_seat=2, object_count=7,
                    objects=(ArenaObject(instance_id=2, grp_id=70504, owner_seat=2),),
                ),
            ),
        ),
    ),
)

log_text = write_log(game)
```

```text
# Manabot arena-card-log-v1; synthetic offline projection; never submit to 17Lands
[UnityCrossThreadLogger]{"greToClientEvent":{"greToClientMessages":[{"type":"GREMessageType_ConnectResp",...}]}}
[UnityCrossThreadLogger]2023-02-19 12:14:32 {"greToClientEvent":{"greToClientMessages":[{"type":"GREMessageType_GameStateMessage",...}]}}
[UnityCrossThreadLogger]LogBusinessEvents {"StartingTeamId":1,"WinningTeamId":1,...}
[UnityCrossThreadLogger]{"matchGameRoomStateChangedEvent":{"gameRoomInfo":{"finalMatchResult":{...}}}}
```

Use `format_line(envelope, timestamp=..., label=...)` when the source already
carries complete client or server envelopes. It returns one line without a
newline and leaves the envelope fields intact.

Format conventions shared across all callers:

- **Zones and turn vocabulary.** `ArenaZone.objects` holds the visible objects
  in that zone. The writer derives GRE zone IDs from the seat and zone kind.
  `ArenaPhase` and `ArenaStep` define the supported GRE phase and step labels.
- **Synthetic header.** Line 1 marks the log as synthetic so it is never
  mistaken for a live client capture or submitted to 17Lands.
- **Native timestamps.** When `ArenaState.timestamp` is set, `write_log`
  formats it in the native `[UnityCrossThreadLogger]<timestamp>` prefix (used
  for event date plus VOD offset in transcribed broadcasts). Untimed captures
  omit the prefix. Annotations and uncertainty notes stay outside the log;
  `write_log` never emits synthetic `UIMessage` or chat entries.
- **Result reason.** `ArenaResultReason.GAME` writes `ResultReason_Game`
  for game outcomes. Use `ArenaResultReason.CONCEDE` for recorded concessions.
  The labels follow the [Arena protocol's result enum](https://github.com/riQQ/MtgaProto/blob/master/messages.proto).
- **Viewer visibility.** `viewer_seats` (`(1,)` for a single-seat engine
  export, `(1, 2)` for a broadcast with both hands visible) sets
  `systemSeatIds`. When the total is observed, `ArenaZone.object_count`
  includes both visible and unseen cards. The primary viewer's registered deck
  is in `ConnectResp` and both names are in the room envelope.
- **Card identities (`grp_id` / `overlayGrpId`).**
  - `> 0`: real MTG Arena printing ID (Scryfall `arena_id`).
  - `< 0`: stable corpus-local ID for a known card without an Arena printing,
    resolved through a sidecar card table (such as `content/pro_games/cards.json`).
  - Omitted object: an unseen or unknown card (counted only in `object_count`).
  - `0`: used only by `managym.export_arena` for unmapped authored engine
    printings, tokens, and back faces without a printing identity.

## Engine recording export (`managym.export_arena`)

`managym.export_arena.export_log(record, viewer=0)` reconstructs a completed
`managym.recording.GameRecord` with the shared walker, projects its native card
capture into an `ArenaGame` for that single viewer, and calls
`managym.arena_log.write_log`. `manabot cards export-log` passes its
replay-verified native capture to `export_capture`, which routes through the
same writer.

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
For two-viewer logs (`viewer_seats=(1, 2)`), the pinned single-seat reader
tracks `systemSeatIds[0]` as its primary seat.

Engine exports retain own deck and hand, public card-zone objects, movement
turn numbers, opening phase/step and result messages, and contain neither the
opponent's private cards nor hidden object identities. Neither writer fabricates
Arena mulligan prompts; the pinned reader reports its unavailable count, `-1`.
`mtga_follower.py` requires more than five state messages; shorter engine
captures are refused instead of padded.

Against a private engine `GameRecord`, an Arena log loses seeds and replay
inputs, policy annotations, unchosen legal options, hidden cards from unviewed
seats, precise phase/step and active-player changes between captured movements,
non-card effects and resolutions, and the identities of unmapped engine cards.
A transformed face without its own printing identity uses the `0` placeholder
in `export_arena`. Arena logs remain text-readable without executing an engine;
keep the engine record when exact replay or custom statistics matter.
