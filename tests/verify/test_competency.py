"""Exercise the seat-balanced control micro-format and its probes."""

from manabot.backends import resolve
from manabot.verify.competency import MICRO_AGGRO, MICRO_CONTROL, play_probed_games


def test_micro_decks_are_forty_cards_and_six_or_fewer_names() -> None:
    assert sum(MICRO_AGGRO.values()) == 40
    assert sum(MICRO_CONTROL.values()) == 40
    assert len(MICRO_AGGRO) <= 6
    assert len(MICRO_CONTROL) <= 6


def test_probed_games_smoke() -> None:
    out = play_probed_games(
        {"kind": "random"},
        {"kind": "random"},
        hero_deck=MICRO_CONTROL,
        villain_deck=MICRO_AGGRO,
        num_games=2,
        seed=11,
        backend=resolve("torch"),
    )
    assert len(out["records"]) == 2
    assert len(out["probes"]) == 2
    # Seat balance: game 0 on the play, game 1 on the draw.
    assert out["records"][0]["hero_seat"] == 0
    assert out["records"][1]["hero_seat"] == 1
    for probe in out["probes"]:
        assert probe["counter_casts"] <= probe["counter_windows"]
        # bolt_biggest counts max-power picks among multi-creature boards
        # only, so it can never exceed the number of multi-choice decisions.
        assert probe["bolt_biggest"] <= probe["bolt_multi_choice"]
        assert probe["hold_breaks"] <= probe["hold_windows"]
