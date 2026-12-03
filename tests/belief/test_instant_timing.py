"""The replay timing report distinguishes holding an offer from using it."""

from experiments.instant_timing import (
    InstantCast,
    game_timing,
    instant_offers,
    instant_profiles,
)
import managym
from managym.enums import ActionEnum, StepEnum
from managym.recording import GameEnd, GameInputs, PlayerSetup


def test_timing_counts_an_off_turn_hold_and_later_end_step_cast() -> None:
    players = [
        managym.PlayerConfig("burn", {"Mountain": 32, "Lightning Strike": 8}),
        managym.PlayerConfig("lands", {"Forest": 40}),
    ]
    env = managym.Env(seed=7, skip_trivial=True)
    obs, _ = env.reset(managym.GameSetup(players, decklists="closed"))
    profiles = instant_profiles()
    actions: list[int] = []
    cast = False
    done = False
    for _ in range(1_200):
        choice = next(
            (
                i
                for i, action in enumerate(obs.action_space.actions)
                if int(action.action_type) == ActionEnum.PRIORITY_PLAY_LAND
            ),
            None,
        )
        if (
            choice is None
            and not cast
            and obs.turn.turn_number >= 6
            and int(obs.turn.step) == StepEnum.ENDING_END
        ):
            choice = next((i for i, _, _ in instant_offers(obs, profiles)), None)
            if choice is not None:
                assert obs.turn.active_player_id != obs.agent.id
                cast = True
        if choice is None:
            choice = next(
                (
                    i
                    for i, action in enumerate(obs.action_space.actions)
                    if int(action.action_type) == ActionEnum.PRIORITY_PASS_PRIORITY
                ),
                0,
            )
        actions.append(choice)
        obs, _, done, truncated, _ = env.step(choice)
        assert not truncated
        if done:
            break
    assert done and cast
    game = GameInputs(
        seed=7,
        players=[PlayerSetup.retain(player, "closed") for player in players],
        actions=actions,
        end=GameEnd(status="complete", winner=env.winner_index()),
    )
    counts = game_timing(game, True, profiles)
    assert counts.casts == {
        InstantCast("Lightning Strike", "opponent", StepEnum.ENDING_END, False): 1
    }
    assert 0 < counts.held_turns <= counts.offered_turns
