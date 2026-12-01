"""Read the private native public fact stream through a scalar game."""

import json

from manabot.env.observation import ObservationSpace, column
from manabot.policy.spans import ObservationSelection
from manabot.verify.text_observation import reset_to_first_main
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
    initial = native._public_groups(env, layout, 0, since=0)
    assert initial["boards"].batch_size == 1
    assert initial["board_ids"] == [0]
    assert initial["now"] == 0
    assert initial["group_header"] == []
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

    before = native._public_groups(env, layout, 0, since=0)["cursor"]
    obs = choose(managym.ActionEnum.PRIORITY_PLAY_LAND)
    obs = choose(managym.ActionEnum.PRIORITY_PASS_PRIORITY)

    first = native._public_groups(env, layout, 0, since=before)
    second = native._public_groups(env, layout, 1, since=before)
    assert first["facts"] == second["facts"]
    assert [fact["id"] for fact in json.loads(first["facts"])] == list(
        range(before, first["cursor"])
    )
    assert first["group_header"][0][1] == 0
    assert second["group_header"][0][1] == 1
    assert first["passes"] == [(first["passes"][0][0], 0)]
    assert second["passes"] == [(first["passes"][0][0], 1)]
    assert len(first["group_header"]) == len(second["group_header"]) == 1
    assert first["group_header"][0][2] == 1
    assert second["group_header"][0][2] == 2
    assert first["group_header"][0][-1] is False
    assert first["role_offsets"] == second["role_offsets"] == [0, 1]
    assert first["group_roles"][0][0] > 0
    assert second["group_roles"][0][0] > first["group_roles"][0][0]
    first_fact, last_fact, pre_play, board = first["group_positions"][0]
    assert first_fact == before
    assert last_fact == first["cursor"] - 1
    assert first["lands_played"][pre_play] == 0
    assert first["lands_played"][board] == 1
    assert first["boards"].batch_size == len(first["board_ids"])
    assert first["boards"].tables()["decklists"][2] == b""
    assert not hasattr(managym, "_public_groups")
    assert not hasattr(managym, "_enable_public_facts")

    for _ in range(4):
        obs = choose(managym.ActionEnum.PRIORITY_PASS_PRIORITY)
        extended = native._public_groups(env, layout, 0, since=before)
        if extended["group_header"][0][-1]:
            break
    assert extended["group_header"][0][2] == 3
    assert extended["group_header"][0][-1] is True
    assert extended["passes"][:2] == [(first["passes"][0][0], seat) for seat in (0, 1)]
    assert extended["group_positions"][0][0] == first_fact


def first_main() -> tuple[managym.Env, int]:
    env = managym.Env(seed=7, skip_trivial=False)
    setup = managym.GameSetup(
        [
            managym.PlayerConfig(name, {"Mountain": 36, "Gray Ogre": 4})
            for name in ("first", "second")
        ],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    actor = reset_to_first_main(env, setup)
    for seat in range(2):
        env.scenario_clear_hand(seat)
    return env, actor


def step(
    env: managym.Env, action_type: managym.ActionEnum, *, declared: bool | None = None
) -> None:
    actions = env.decision_observation().action_space.actions
    index = next(
        i
        for i, action in enumerate(actions)
        if action.action_type == action_type
        and (declared is None or action.declared is declared)
    )
    env.step(index)


def test_public_facts_now_shows_the_resolved_permanent() -> None:
    env, actor = first_main()
    for _ in range(3):
        env.scenario_force_battlefield(actor, "Mountain", ready=True)
    env.scenario_force_card_in_hand(actor, "Gray Ogre")
    env.scenario_refresh()
    native._enable_public_facts(env)
    space = ObservationSpace()

    step(env, managym.ActionEnum.PRIORITY_CAST_SPELL)
    announced = native._public_groups(env, space.layout, actor, since=0)
    assert announced["now"] == announced["group_positions"][0][3]
    for _ in range(2):
        step(env, managym.ActionEnum.PRIORITY_PASS_PRIORITY)

    resolved = native._public_groups(env, space.layout, actor, since=0)
    assert resolved["game_over"] is False
    assert resolved["board_ids"] == announced["board_ids"]
    assert resolved["now"] == len(resolved["board_ids"])
    commit = resolved["group_positions"][0][3]
    selection = ObservationSelection(
        space, ((resolved["boards"], commit), (resolved["boards"], resolved["now"]))
    )
    assert selection.project("stack_valid").sum(axis=1).tolist() == [1, 0]
    assert selection.project("agent_permanents_valid").sum(axis=1).tolist() == [3, 4]

    empty = native._public_groups(env, space.layout, actor, since=resolved["cursor"])
    assert empty["group_header"] == []
    assert empty["board_ids"] == resolved["board_ids"][-1:]
    assert empty["now"] == len(empty["board_ids"])


def test_public_facts_now_reports_the_winner_and_closes_lethal_combat() -> None:
    env, attacker = first_main()
    env.scenario_force_battlefield(attacker, "Gray Ogre", ready=True)
    env.scenario_set_life(1 - attacker, 2)
    env.scenario_refresh()
    native._enable_public_facts(env)
    space = ObservationSpace()

    for _ in range(2):
        step(env, managym.ActionEnum.PRIORITY_PASS_PRIORITY)
    combat = native._public_groups(env, space.layout, attacker, since=0)
    assert combat["now"] == len(combat["board_ids"])
    selection = ObservationSelection(space, ((combat["boards"], combat["now"]),))
    assert (
        selection.project("agent_player")[
            0, 0, column("agent_player", "step_beginning_of_combat")
        ]
        == 1
    )

    for _ in range(2):
        step(env, managym.ActionEnum.PRIORITY_PASS_PRIORITY)
    step(env, managym.ActionEnum.DECLARE_ATTACKER, declared=True)
    for _ in range(3):
        step(env, managym.ActionEnum.PRIORITY_PASS_PRIORITY)
    live = native._public_groups(env, space.layout, attacker, since=0)
    assert live["group_header"][-1][-1] is False

    step(env, managym.ActionEnum.PRIORITY_PASS_PRIORITY)
    assert env.winner_index() == attacker
    for viewer in range(2):
        final = native._public_groups(env, space.layout, viewer, since=0)
        assert final["game_over"] is True
        assert final["won"] is (viewer == attacker)
        assert final["group_header"][-1][-1] is True
        assert final["board_ids"] == live["board_ids"]
        assert final["now"] == len(final["board_ids"]) == final["boards"].batch_size - 1
        selection = ObservationSelection(space, ((final["boards"], final["now"]),))
        loser = "opponent_player" if viewer == attacker else "agent_player"
        assert selection.project(loser)[0, 0, column(loser, "life")] == 0
