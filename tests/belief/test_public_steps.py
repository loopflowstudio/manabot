"""Read the private native public-step stream through a scalar game."""

import json

import managym
import managym._managym as native


def test_public_steps_export_rebases_the_committed_land_and_pass() -> None:
    env = managym.Env(seed=7, skip_trivial=False)
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("first", {"Mountain": 40}),
            managym.PlayerConfig("second", {"Island": 40}),
        ],
        decklists="closed",
    )
    obs, _ = env.reset(setup)
    native._enable_public_steps(env)
    layout = managym.ObservationLayout()
    initial = native._public_steps(env, layout, 0, since=0)
    assert initial["boards"].batch_size == 1
    assert initial["board_ids"] == [0]
    assert initial["step_header"] == []
    assert json.loads(initial["facts"]) == []

    def choose(action_type: managym.ActionEnum) -> managym.Observation:
        index = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type == action_type
        )
        return env.step(index)[0]

    while obs.turn.turn_number == 0:
        obs = choose(managym.ActionEnum.CHOOSE_MODE)
    while not any(
        action.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
        for action in obs.action_space.actions
    ):
        obs = choose(managym.ActionEnum.PRIORITY_PASS_PRIORITY)

    before = native._public_steps(env, layout, 0, since=0)["cursor"]
    obs = choose(managym.ActionEnum.PRIORITY_PLAY_LAND)
    obs = choose(managym.ActionEnum.PRIORITY_PASS_PRIORITY)

    first = native._public_steps(env, layout, 0, since=before)
    second = native._public_steps(env, layout, 1, since=before)
    assert first["facts"] == second["facts"]
    assert [fact["id"] for fact in json.loads(first["facts"])] == list(
        range(before, first["cursor"])
    )
    assert first["step_header"][0][1] == 0
    assert second["step_header"][0][1] == 1
    assert first["passes"] == [(first["passes"][0][0], 0)]
    assert second["passes"] == [(first["passes"][0][0], 1)]
    assert first["role_offsets"] == second["role_offsets"] == [0, 1, 1]
    assert first["step_roles"][0][0] > 0
    assert second["step_roles"][0][0] > first["step_roles"][0][0]
    board = first["step_positions"][0][3]
    assert first["lands_played"][board] == 1
    assert first["boards"].batch_size == len(first["board_ids"])
    assert first["boards"].tables()["decklists"][2] == b""
    assert not hasattr(managym, "_public_steps")
