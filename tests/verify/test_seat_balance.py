"""Seat balancing swaps which PlayerConfig the engine receives as player 0.

The managym engine always gives player 0 the first turn. These tests cover the
Match swap and that it reaches the engine: an asymmetric matchup whose winner
is deck-determined must flip player index with the seat.
"""

import pytest

from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ObservationConfig, RewardConfig
from manabot.verify.games import STANDARD_DECK

MOUNTAIN_ONLY = {"Mountain": 40}


@pytest.mark.parametrize("game_offset", [0, 1])
def test_matchup_loop_restores_decks_on_each_seat(game_offset):
    from manabot.sim.search.flat_mc import play_games

    # The eight-card library loses to the sixteen-card library from either seat.
    # Cross both reset directions, including a batch starting on the draw.
    result = play_games(
        {"kind": "random"},
        {"kind": "random"},
        hero_deck={"Mountain": 8},
        villain_deck={"Island": 16},
        num_games=4,
        seed=0,
        game_offset=game_offset,
    )
    seats = [row.hero_seat for row in result.records]
    assert seats == [(game_offset + index) % 2 for index in range(4)]
    assert [row.winner for row in result.records] == [1 - seat for seat in seats]


def test_match_swapped_exchanges_seats():
    match = Match(MatchConfig(hero_deck=MOUNTAIN_ONLY, villain_deck=STANDARD_DECK))
    swapped = match.swapped()

    assert swapped.hero == match.villain
    assert swapped.villain == match.hero
    assert swapped.hero_deck == match.villain_deck
    assert swapped.villain_deck == match.hero_deck

    # Player 0 in the engine is the first config; swapping must reorder.
    configs = match.to_rust()
    swapped_configs = swapped.to_rust()
    assert configs[0].name == swapped_configs[1].name
    assert configs[1].name == swapped_configs[0].name
    # Original must be untouched.
    assert match.hero_deck == MOUNTAIN_ONLY


def test_env_reset_seed_reaches_engine_rng():
    env = Env(
        Match(MatchConfig()),
        ObservationSpace(ObservationConfig()),
        Reward(RewardConfig()),
        seed=0,
    )

    def deal(seed: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
        obs, _ = env.reset(seed=seed)
        return tuple(card.characteristics.name for card in obs.agent_cards), tuple(
            card.characteristics.name for card in obs.opponent_cards
        )

    original = deal(123)
    assert original == deal(123)
    assert original != deal(124)
