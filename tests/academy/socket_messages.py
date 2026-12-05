"""Read settled table replies in tests that do not inspect work transitions.

Lifecycle tests read the socket directly to assert early commitment and cached
recovery. Other tests ignore progress and early copies of committed replies.
"""

from typing import TYPE_CHECKING, Any

from starlette.testclient import WebSocketTestSession

if TYPE_CHECKING:
    from managym.academy.server import GameSession


def settled_message(socket: WebSocketTestSession) -> dict[str, Any]:
    while True:
        message = socket.receive_json()
        if message["type"] == "work_status":
            continue
        running = (message.get("work") or {}).get("state") == "running"
        if running and (
            (
                message["type"] == "command_outcome"
                and message.get("status") == "accepted"
            )
            or (
                message["type"] == "observation"
                and (message.get("recovery") or {}).get("reason") == "explicit_resync"
            )
        ):
            continue
        return message


def make_command(
    frame: dict[str, Any], offer: dict[str, Any], command_id: str
) -> dict[str, Any]:
    return {
        "command_id": command_id,
        "match_id": frame["match_id"],
        "expected_revision": frame["revision"],
        "prompt_id": frame["prompt"]["id"],
        "offer_id": offer["id"],
        "answers": [],
    }


def find_offer(
    frame: dict[str, Any], *, action_type: str, label: str | None = None
) -> dict[str, Any]:
    return next(
        offer
        for offer in frame["offers"]
        if offer["action_type"] == action_type
        and (label is None or offer["label"] == label)
    )


def play_frame(message: dict[str, Any]) -> dict[str, Any]:
    if message["type"] == "command_outcome":
        assert message["status"] == "accepted", message
        return message["update"]["frame"]
    assert message["type"] in {"observation", "game_over"}, message
    return message["recovery"]["frame"]


def send_offer(
    socket: WebSocketTestSession, message: dict[str, Any], offer_id: int
) -> None:
    frame = play_frame(message)
    socket.send_json(
        {
            "type": "command",
            "command": make_command(
                frame, {"id": offer_id}, f"play.{frame['revision']}"
            ),
        }
    )


def commit_action_index(game: "GameSession", index: int) -> dict[str, Any]:
    """Bind a native test policy's choice through the published offer."""
    frame = game.current_recovery("explicit_resync")["frame"]
    context = game.published_prompt
    assert context is not None
    offer = next(
        offer
        for offer in frame["offers"]
        if context.action_by_offer[offer["id"]] == index
    )
    outcome = game.hero_command(make_command(frame, offer, f"test.{frame['revision']}"))
    assert outcome["status"] == "accepted", outcome
    return outcome
