import pytest

from manabot.tactics.admission import SUITE_ROOT
from manabot.tactics.choices import PositionError, resolve_choice
from manabot.tactics.play import (
    build_position,
    continuation,
    finish,
    matchup,
    play_line,
    solved,
)
from manabot.tactics.position import Position, Target, read_position
import managym

LETHAL = SUITE_ROOT / "positions/lethal/burn_the_blocker.json"


def test_injection_and_side_sensitive_choices() -> None:
    position = read_position(LETHAL)
    root = build_position(position, 0, matchup(position))
    assert root.obs.decklists_closed
    assert root.obs.opponent.main_counts is None
    assert root.obs.opponent_cards == []
    rallier = next(
        perm
        for perm in root.obs.opponent_permanents
        if perm.characteristics.name == "Water Tribe Rallier"
    )
    assert (rallier.tapped, rallier.damage, rallier.plus1_counters) == (True, 1, 1)
    targeting = play_line(root, position, position.win[:2])
    hero = resolve_choice(targeting.obs, Target(side="hero", card="First-Time Flyer"))
    villain = resolve_choice(
        targeting.obs, Target(side="villain", card="First-Time Flyer")
    )
    assert hero != villain
    with pytest.raises(PositionError, match="offered actions"):
        resolve_choice(targeting.obs, Target(side="hero", card="Water Tribe Rallier"))


def test_board_goal_ends_before_forced_next_upkeep() -> None:
    position = Position.model_validate(
        {
            "name": "next_upkeep",
            "family": "resource_timing",
            "note": "Obsessive Pursuit first drains life on turn three.",
            "decks": {
                "hero": {"Island": 39, "Obsessive Pursuit": 1},
                "villain": {"Island": 40},
            },
            "setup": {
                "hero": {
                    "life": 1,
                    "hand": ["Island"],
                    "battlefield": [{"name": "Obsessive Pursuit"}],
                },
                "villain": {},
            },
            "villain": {"then": "pass"},
            "win": [{"kind": "pass"}],
            "traps": [[{"kind": "play_land", "card": "Island"}]],
            "goal": {"kind": "life_at_least", "life": 1},
            "horizon_turns": 2,
        }
    )
    end = finish(
        build_position(position, 0, matchup(position)), position, continuation("pass")
    )
    assert end.obs.game_over
    assert end.obs.turn.turn_number == 3
    assert int(end.obs.turn.step) == int(managym.StepEnum.BEGINNING_UPKEEP)
    assert end.env.winner_index() == 1
    assert solved(end, position)
