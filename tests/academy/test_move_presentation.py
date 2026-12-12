"""Land plays, discards, mills and reveals reach the person's presentation track
as the public objects they became, so the table can tell and point at every move."""

from pathlib import Path
from typing import Any

from test_recording_narration import play_passing

from managym.academy import server
from managym.academy.server import CURATED_PACK

CONFIG: dict[str, Any] = {
    # The person never plays a land, so their hand passes seven and they
    # discard at cleanup; the opponent plays Mountains.
    "hero_deck": {"Island": 20},
    "villain_deck": {"Mountain": 10, "Lightning Bolt": 10},
    "villain_type": "random",
    "seed": 5,
    "auto_pass": False,
}


def test_land_plays_and_discards_name_the_objects_on_the_table(
    tmp_path: Path,
) -> None:
    game = server.GameSession(tmp_path)
    game.new_game(CONFIG)
    play_passing(game, 60)
    kinds = [event["kind"] for event in game.presentation_events]
    projection = game.current_message()["recovery"]["frame"]["projection"]
    human = projection["agent"]["player_index"]

    lands = [kind for kind in kinds if kind["kind"] == "land_played"]
    battlefield = {p["id"]: p["name"] for p in projection["opponent"]["battlefield"]}
    assert lands and all(kind["player"] == 1 - human for kind in lands)
    assert {battlefield.get(kind["object"]["entity"]) for kind in lands} == {"Mountain"}

    discards = [kind for kind in kinds if kind["kind"] == "discarded"]
    graveyard = {card["id"]: card["name"] for card in projection["agent"]["graveyard"]}
    assert discards and all(kind["player"] == human for kind in discards)
    assert {
        graveyard.get(obj["entity"]) for kind in discards for obj in kind["objects"]
    } == {"Island"}


def test_the_opponents_milled_cards_are_named_on_one_graveyard_line(
    tmp_path: Path,
) -> None:
    game = server.GameSession(tmp_path)
    game.new_game(
        {
            "hero_deck": {"Island": 20},
            "villain_deck": {"Swamp": 12, "Undead Butler": 8},
            "villain_type": "random",
            "seed": 5,
            "auto_pass": False,
        }
    )
    play_passing(
        game,
        60,
        stop_when=lambda: any(
            event["kind"]["kind"] == "milled" for event in game.presentation_events
        ),
    )

    events = {event["seq"]: event for event in game.presentation_events}
    (mill,) = [event for event in events.values() if event["kind"]["kind"] == "milled"]
    resolution = events[mill["cause"]]
    assert resolution["kind"]["kind"] == "ability_resolved"
    assert resolution["labels"]["stacks"][str(resolution["kind"]["stack"])] == (
        "Undead Butler"
    )
    opponent = game.current_message()["recovery"]["frame"]["projection"]["opponent"]
    assert mill["kind"]["player"] == opponent["player_index"]
    graveyard = {card["id"]: card["name"] for card in opponent["graveyard"]}
    objects = mill["kind"]["objects"]
    assert len(objects) == len({obj["entity"] for obj in objects}) == 3
    printing_keys = {"Swamp": "lea.swamp", "Undead Butler": "vow.undead_butler"}
    labels = mill["labels"]
    for obj in objects:
        key = f"{obj['entity']}:{obj['incarnation']}"
        name = graveyard[obj["entity"]]
        assert labels["objects"][key] == name
        assert labels["object_keys"][key] == printing_keys[name]


def test_the_opponent_s_reveals_are_told_and_named_in_the_log(
    tmp_path: Path,
) -> None:
    """GW Allies reveals the creatures it puts into its hand; the person sees
    them as presentation events by name."""
    game = server.GameSession(tmp_path)
    game.new_game(
        {
            "hero_deck_name": CURATED_PACK.villain_deck_id,
            "villain_deck_name": CURATED_PACK.hero_deck_id,
            "villain_type": "random",
            "seed": 1,
            "auto_pass": False,
        }
    )
    play_passing(
        game,
        120,
        stop_when=lambda: any(
            e["kind"]["kind"] == "revealed" for e in game.presentation_events
        ),
    )
    human = game.current_message()["recovery"]["frame"]["projection"]["agent"][
        "player_index"
    ]

    reveals = [
        event["kind"]
        for event in game.presentation_events
        if event["kind"]["kind"] == "revealed"
    ]
    assert reveals and all(kind["player"] == 1 - human for kind in reveals)
    named = {card for kind in reveals for card in kind["cards"]}
    assert named
