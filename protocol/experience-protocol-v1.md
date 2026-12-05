# Academy experience protocol v1

A frame gives one viewer the board, prompt and legal offers at one revision.
The browser submits an offer from that frame. The server commits it, records
the transition and returns the next frame. Rust defines the shared types.
The schema, fixture and cross-language checks are described in the
[protocol README](README.md).

## Submitting an offer

A click on the rail and a drag on the board select the same offer. In the
[Lightning Bolt fixture](fixtures/bolt-target.json), the spell has been cast
and seat 0 is choosing a target. This WebSocket message selects offer 1 from
prompt 3 at revision 2.

```json
{
  "type": "command",
  "command": {
    "command_id": "fixture-target-command",
    "match_id": "fixture-match",
    "expected_revision": 2,
    "prompt_id": 3,
    "offer_id": 1,
    "answers": []
  }
}
```

The offer ID is the action's index within that prompt. The server checks the
match, revision, prompt and offer before stepping the engine. Reopening the
same live prompt preserves its ID. A later prompt can reuse an offer number
for a different action. The browser includes the same command ID when it
retries a submission.

For a grouped decision the browser sends a `decision_group_command` with the
same match and prompt coordinates, the frame hash and the drafted plan. The
server previews the plan at the published native decision address and checks
each compiled step against the engine as it commits. Payment and grouped
previews leave the live game at its current decision.
[Grouped decisions](../docs/academy.md#grouped-decisions)

## Replies and recovery

| Reply on `/ws/play` | Where the browser reads the board |
| --- | --- |
| `observation` or `game_over` | `recovery.frame` |
| `command_outcome` with status `accepted` | `update.frame` |
| `command_outcome` with status `duplicate` | `recovery.frame`, with the original receipt |
| `command_outcome` with status `rejected` | `recovery.frame` when resynchronization is needed |

The server can acknowledge the human move before the opponent finishes
thinking. Its receipt names the revision and frame hash immediately after the
human move. Later updates can advance the board while carrying the same
receipt. Each presentation batch contains the events since the preceding
publication. Skipping an animation leaves the committed board intact.

On reconnect, the browser checks the recovery envelope for the pending
command's receipt. If the receipt is absent and the same decision is still
open, it resends the original envelope. If the decision has moved on, the
player sees the recovered board and can choose again. A gap between an
update's base revision and the displayed revision also triggers recovery.
[Pending input, waits and recovery](../docs/academy.md#pending-input-waits-and-recovery)

## Work in progress

A `work_status` message reports the operation, sequence, kind, start time and
state. Its scope identifies the setup being loaded or the match and revision
being advanced. During mutable work a reconnect receives the last safe
recovery envelope and the current work status. The browser waits for work to
finish before enabling another submission.

Watch starts with `POST /api/watch/setups/{handle}`. The tab supplies the
handle. Repeating the same request reconciles the existing setup. A changed
configuration for that handle is refused. A GET reads its progress and result.
Reading Watch progress or a recorded position never advances the game.
A failed Watch step requires an explicit retry at its expected revision.
Up to 16 setups can run concurrently. Active setups keep their handles.
Admission of a new setup prunes finished results after 15 minutes.
[Academy server guide](../managym/academy/README.md)
