"""Read the private native public fact stream through a scalar game."""

import managym
import managym._managym as native


def test_public_facts_export_rebases_the_committed_land_and_pass() -> None:
    env = managym.Env(seed=7, skip_trivial=False)
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("first", {"Mountain": 40}),
            managym.PlayerConfig("second", {"Island": 40}),
        ],
        decklists="closed",
    )
    obs, _ = env.reset(setup)
    native._enable_public_facts(env)
    layout = managym.ObservationLayout()
    initial = native._public_groups(env, layout, 0)
    assert initial["boards"].batch_size == 1
    assert initial["cursor"] == 0
    assert initial["game_over"] is initial["won"] is False
    assert all(len(column) == 0 for column in initial["group_header"].values())
    assert initial["roles"] == {"object": [], "role": [], "ordinal": []}
    assert initial["passes"] == {"step": [], "seat": []}
    assert initial["tail_closed"] is False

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

    before = native._public_groups(env, layout, 0)["cursor"]
    obs = choose(managym.ActionEnum.PRIORITY_PLAY_LAND)
    obs = choose(managym.ActionEnum.PRIORITY_PASS_PRIORITY)

    first = native._public_groups(env, layout, 0, since=before)
    second = native._public_groups(env, layout, 1, since=before)
    assert first["cursor"] == second["cursor"] == before + 2
    header = first["group_header"]
    pass_step = first["passes"]["step"][0]
    assert header == {
        "kind": [1],
        "actor": [0],
        "passers": [1],
        "first_step": [pass_step],
        "last_step": [pass_step],
        "turn": [obs.turn.turn_number],
        "choice": [0],
        "amount": [0],
        "amount2": [0],
        "definition": [0],
        "first_fact": [before],
        "last_fact": [before + 1],
        "board": [0],
    }
    assert second["group_header"] == {**header, "actor": [1], "passers": [2]}
    assert first["pass_offsets"] == second["pass_offsets"] == [0, 1]
    assert first["passes"] == {"step": [pass_step], "seat": [0]}
    assert second["passes"] == {"step": [pass_step], "seat": [1]}
    assert first["tail_closed"] is second["tail_closed"] is False
    assert first["role_offsets"] == second["role_offsets"] == [0, 1]
    first_object = first["roles"]["object"][0]
    second_object = second["roles"]["object"][0]
    assert second_object > first_object > 0
    assert first["roles"] == {"object": [first_object], "role": [1], "ordinal": [0]}
    assert second["roles"] == {"object": [second_object], "role": [1], "ordinal": [0]}
    assert first["lands_played"] == [1, 1]
    assert first["boards"].batch_size == 2
    assert first["boards"].tables()["decklists"][2] == b""
    assert not hasattr(managym, "_public_groups")
    assert not hasattr(managym, "_enable_public_facts")

    end = native._public_groups(env, layout, 0, since=first["cursor"])
    assert end["cursor"] == first["cursor"]
    assert all(len(column) == 0 for column in end["group_header"].values())
    assert end["boards"].batch_size == 1

    for _ in range(8):
        obs = choose(managym.ActionEnum.PRIORITY_PASS_PRIORITY)
        extended = native._public_groups(env, layout, 0, since=before)
        if len(extended["group_header"]["kind"]) > 1:
            break
    assert extended["group_header"]["passers"][0] == 3
    assert len(extended["group_header"]["kind"]) > 1
    assert extended["pass_offsets"][1] >= 2
    assert extended["passes"]["step"][:2] == [pass_step, pass_step]
    assert extended["passes"]["seat"][:2] == [0, 1]
    assert extended["group_header"]["first_fact"][0] == before
