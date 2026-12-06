"""Native card capture stays complete at interrupted resolution boundaries."""

import json

import pytest

import managym
from managym.card_capture import CapturedCards
from managym.export_arena import CardMapping, export_capture


def _offers(env: managym.Env) -> set[str]:
    decision = env.decision()
    assert decision is not None
    return {offer.label for offer in decision.offers}


def _choose(env: managym.Env, label: str) -> None:
    decision = env.decision()
    assert decision is not None
    env.submit(next(offer.id for offer in decision.offers if offer.label == label))


def _capture(env: managym.Env) -> CapturedCards:
    return CapturedCards.model_validate_json(env.card_capture_json())


def _omit_move(env: managym.Env, sequence: int) -> None:
    payload = json.loads(env.card_capture_json())
    moves = payload["capture"]["moves"]
    del moves[sequence]
    for i, move in enumerate(moves):
        move["sequence"] = i
    with pytest.raises(ValueError, match="capture omitted a committed movement"):
        CapturedCards.model_validate(payload)


def _position(
    spell: str,
    land: str,
    *,
    mana: int,
    target: str | None = None,
    opposing_permanents: tuple[str, ...] = (),
    sideboard: dict[str, int] | None = None,
) -> managym.Env:
    env = managym.Env(seed=7)
    env.enable_card_capture()
    env.reset(
        [
            managym.PlayerConfig(
                "a", {land: 20, spell: 19, **({target: 1} if target else {})}, sideboard
            ),
            managym.PlayerConfig(
                "b", {"Forest": 40, **dict.fromkeys(opposing_permanents, 1)}
            ),
        ]
    )
    for _ in range(2):
        _choose(env, "Keep hand")
    move = managym.GameStateEdit.move_to_battlefield
    env.edit_game_state(
        [move(0, land) for _ in range(mana)]
        + ([move(0, target)] if target else [])
        + [move(1, name) for name in opposing_permanents]
    )
    return env


@pytest.mark.parametrize(
    ("target", "opposition", "entry_offer", "other_offer"),
    [
        (
            "Sakashima of a Thousand Faces",
            (),
            "Decline",
            "Target Sakashima of a Thousand Faces",
        ),
        (
            "Gray Ogre",
            ("Orb of Dreams", "Authority of the Consuls"),
            "Orb of Dreams: Enter tapped",
            "Authority of the Consuls: Enter tapped",
        ),
    ],
    ids=["enter-as-copy", "order-replacement"],
)
def test_interrupted_and_resumed_token_entry(
    target: str, opposition: tuple[str, ...], entry_offer: str, other_offer: str
) -> None:
    env = _position(
        "Self-Reflection",
        "Island",
        mana=6,
        target=target,
        opposing_permanents=opposition,
    )
    _choose(env, "Cast Self-Reflection")
    assert _offers(env) == {entry_offer, other_offer}

    interrupted = _capture(env)
    assert all(card.origin != "generated" for card in interrupted.final_cards)

    _choose(env, entry_offer)
    resumed = _capture(env)
    (token,) = [card for card in resumed.final_cards if card.origin == "generated"]
    assert (token.name, token.zone, token.incarnation) == (target, "Battlefield", 0)
    (entry,) = [
        move for move in resumed.capture.moves if move.card.copy_id == token.copy_id
    ]
    assert entry.from_ is None
    assert entry.card == token
    _omit_move(env, entry.sequence)


@pytest.mark.parametrize(
    ("spell", "land", "mana", "brought_in", "choices"),
    [
        (
            "Pop Quiz",
            "Island",
            3,
            "Firebending Lesson",
            ("Take lesson Firebending Lesson",),
        ),
        (
            "Extrapolate the Impossible",
            "Swamp",
            2,
            "Forest",
            ("Select Forest", "Choose Forest"),
        ),
    ],
    ids=["learn", "outside-game-selector"],
)
def test_outside_game_entry_keeps_the_original_sideboard(
    spell: str, land: str, mana: int, brought_in: str, choices: tuple[str, ...]
) -> None:
    sideboard = {"Firebending Lesson": 1, "Forest": 1}
    env = _position(spell, land, mana=mana, sideboard=sideboard)
    _choose(env, f"Cast {spell}")
    for choice in choices:
        _choose(env, choice)

    captured = _capture(env)
    outside = {
        card.name: card for card in captured.capture.initial if card.origin == "outside"
    }
    assert outside.keys() == sideboard.keys()
    assert all(card.zone is None and card.incarnation == 0 for card in outside.values())
    physical = outside[brought_in]
    (entry,) = [move for move in captured.capture.moves if move.cause == "outside"]
    assert (entry.from_, entry.card.zone, entry.card.incarnation) == (None, "Hand", 0)
    assert entry.card.copy_id == physical.copy_id
    assert entry.card in captured.final_cards
    (untouched,) = [card for name, card in outside.items() if name != brought_in]
    assert untouched in captured.final_cards

    log = export_capture(
        captured, 0, CardMapping(printings=()), match_id="sideboard", winner=None
    )
    connect, *_ = log.splitlines()[1:]
    (message,) = json.loads(connect.removeprefix("[UnityCrossThreadLogger]"))[
        "greToClientEvent"
    ]["greToClientMessages"]
    assert message["connectResp"]["deckMessage"]["sideboardCards"] == [0, 0]
    _omit_move(env, entry.sequence)
