"""Outcome routing and count-weighted reporting, including unrecorded history."""

from copy import deepcopy

from manabot.training.rollout.self_play import SelfPlayCounter
import managym


def test_both_seats_deck_swaps_and_drawn_games() -> None:
    counter = SelfPlayCounter()
    counter.record(("lessons", "allies"), 1)
    counter.record(("allies", "lessons"), 0)
    counter.record(("lessons", "allies"), None)
    rows = counter.drain().outcomes
    lessons_play = next(r for r in rows if r["deck"] == "lessons" and r["seat"] == 0)
    assert (lessons_play["wins"], lessons_play["losses"], lessons_play["draws"]) == (
        0,
        1,
        1,
    )
    assert sum(r["wins"] for r in rows) == 2
    assert sum(r["losses"] for r in rows) == 2
    assert sum(r["draws"] for r in rows) == 2
    assert counter.drain().outcomes == []


def test_mirror_and_recovery_keep_seat_counts() -> None:
    counter = SelfPlayCounter()
    counter.record(("allies", "allies"), 0)
    snapshot = deepcopy(counter)
    counter.drain()
    rows = snapshot.drain().outcomes
    assert len(rows) == 2
    assert sum(r["wins"] for r in rows) == 1
    assert sum(r["losses"] for r in rows) == 1
    assert next(r for r in rows if r["seat"] == 0)["wins"] == 1


def test_identity_includes_sideboard_and_ignores_dictionary_order() -> None:
    assert (
        managym.Deck({"a": 2, "b": 1}).identity
        == managym.Deck({"b": 1, "a": 2}).identity
    )
    assert managym.Deck({"a": 2}).identity != managym.Deck({"a": 2}, {"b": 1}).identity
