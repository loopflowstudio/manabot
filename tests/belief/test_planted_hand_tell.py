"""Exercise the planted timing and reserve with actual native offers."""

from collections.abc import Callable

import numpy as np
import pytest

from experiments.instant_readout import InstantReadout, instant_table
from experiments.planted_hand_tell import LOST_DAYS, QUENCH, planted_choice
from manabot.belief.hand_prediction import HandConditions, hand_catalog
from manabot.belief.hand_trajectories import HandTrajectoryRoot
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.policy.spans import ObservationSelection
import managym
from managym.enums import ActionEnum, ActionSpaceEnum, StepEnum


def pass_or_decline(obs: managym.Observation) -> int:
    return next(
        (
            i
            for i, action in enumerate(obs.action_space.actions)
            if int(action.action_type) == ActionEnum.PRIORITY_PASS_PRIORITY
            or action.declared is False
        ),
        0,
    )


def advance(
    env: managym.Env,
    obs: managym.Observation,
    *,
    active: int,
    actor: int,
    step: StepEnum,
    prompt: ActionSpaceEnum = ActionSpaceEnum.PRIORITY,
    choose: Callable[[managym.Observation], int] = pass_or_decline,
) -> managym.Observation:
    for _ in range(80):
        if (
            obs.agent.player_index == actor
            and obs.agent.is_active == (active == actor)
            and int(obs.turn.step) == step
            and int(obs.action_space.action_space_type) == prompt
        ):
            return obs
        obs, _, done, truncated, _ = env.step(choose(obs))
        assert not done and not truncated
    raise AssertionError(f"did not reach {step.name} for seat {actor}")


def setup(removal: str = LOST_DAYS) -> tuple[managym.Env, managym.Observation]:
    env = managym.Env(seed=7, skip_trivial=False)
    obs, _ = env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig(
                    "blue",
                    {
                        "Island": 26,
                        "Plains": 1,
                        "Swamp": 2,
                        "Azula, Cunning Usurper": 1,
                        removal: 6,
                        **({QUENCH: 2} if QUENCH != removal else {}),
                        "Yip Yip!": 2,
                        "Gran-Gran": 4,
                    },
                ),
                managym.PlayerConfig(
                    "other",
                    {
                        "Mountain": 33,
                        "Island": 2,
                        "Earth Rumble Wrestlers": 2,
                        "Zuko, Exiled Prince": 2,
                        "Gran-Gran": 1,
                    },
                ),
            ],
            decklists="closed",
            mana_payment=("auto", "auto"),
        )
    )
    obs = advance(env, obs, active=0, actor=0, step=StepEnum.PRECOMBAT_MAIN_STEP)
    env.scenario_clear_hand(0)
    env.scenario_force_card_in_hand(0, removal)
    for _ in range(5):
        env.scenario_force_battlefield(0, "Island", ready=True)
    return env, env.scenario_refresh()


def action_type(obs: managym.Observation, chosen: int) -> int:
    return int(obs.action_space.actions[chosen].action_type)


def cast_index(obs: managym.Observation, name: str) -> int:
    ids = {card.id for card in obs.agent_cards if card.characteristics.name == name}
    return next(
        i
        for i, action in enumerate(obs.action_space.actions)
        if int(action.action_type) == ActionEnum.PRIORITY_CAST_SPELL
        and action.focus[0] in ids
    )


@pytest.mark.parametrize(
    ("window", "active", "step", "creature"),
    [
        ("attacker", 1, StepEnum.COMBAT_DECLARE_ATTACKERS, "Earth Rumble Wrestlers"),
        ("trigger", 1, StepEnum.COMBAT_BEGIN, "Zuko, Exiled Prince"),
        ("tapped_blue", 0, StepEnum.PRECOMBAT_MAIN_STEP, "Earth Rumble Wrestlers"),
        ("profitable_attack", 0, StepEnum.COMBAT_BEGIN, "Earth Rumble Wrestlers"),
        ("end_step", 1, StepEnum.ENDING_END, "Earth Rumble Wrestlers"),
    ],
)
def test_timed_lost_days_cast_targets_the_creature(
    window: str, active: int, step: StepEnum, creature: str
) -> None:
    env, _ = setup()
    env.scenario_force_battlefield(1, creature, ready=True)
    if window == "tapped_blue":
        env.scenario_force_battlefield(1, "Gran-Gran", ready=True)
    if window == "profitable_attack":
        env.scenario_force_battlefield(0, "Gran-Gran", ready=True)
    obs = env.scenario_refresh()
    if window != "tapped_blue":
        assert (
            action_type(obs, planted_choice(obs, lambda o: cast_index(o, LOST_DAYS)))
            == ActionEnum.PRIORITY_PASS_PRIORITY
        )

    def play(o: managym.Observation) -> int:
        if (
            window == "attacker"
            and int(o.action_space.action_space_type)
            == ActionSpaceEnum.DECLARE_ATTACKER
        ):
            return next(
                i for i, action in enumerate(o.action_space.actions) if action.declared
            )
        return pass_or_decline(o)

    if window in ("attacker", "end_step"):
        obs = advance(env, obs, active=1, actor=0, step=StepEnum.COMBAT_BEGIN)
        assert planted_choice(
            obs, lambda o: cast_index(o, LOST_DAYS)
        ) == pass_or_decline(obs)
    obs = advance(env, obs, active=active, actor=0, step=step, choose=play)
    cast = planted_choice(obs, pass_or_decline)
    assert cast == cast_index(obs, LOST_DAYS)
    obs, *_ = env.step(cast)
    target = planted_choice(obs, pass_or_decline)
    permanent = next(
        p for p in obs.opponent_permanents if p.characteristics.name == creature
    )
    assert obs.action_space.actions[target].focus[0] == permanent.id


def test_reserves_for_lost_days_even_when_quench_is_cheaper() -> None:
    env, _ = setup()
    for name in ("Gran-Gran", QUENCH):
        env.scenario_force_card_in_hand(0, name)
    obs = env.scenario_refresh()
    assert (
        action_type(obs, planted_choice(obs, lambda o: cast_index(o, "Gran-Gran")))
        == ActionEnum.PRIORITY_PASS_PRIORITY
    )
    env.scenario_force_battlefield(0, "Island", ready=True)
    obs = env.scenario_refresh()
    assert planted_choice(obs, lambda o: cast_index(o, "Gran-Gran")) == cast_index(
        obs, "Gran-Gran"
    )


def test_reserve_applies_to_a_cast_from_the_opponents_exile() -> None:
    env, _ = setup(QUENCH)
    env.scenario_force_card_in_hand(0, "Azula, Cunning Usurper")
    env.scenario_force_battlefield(0, "Swamp", ready=True)
    env.scenario_force_battlefield(0, "Swamp", ready=True)
    env.scenario_force_battlefield(1, "Gran-Gran", ready=True)
    obs = env.scenario_refresh()
    obs, *_ = env.step(cast_index(obs, "Azula, Cunning Usurper"))
    for _ in range(20):
        stolen = {
            card.id
            for card in obs.opponent_cards
            if card.characteristics.name == "Gran-Gran"
        }
        cast = next(
            (
                i
                for i, action in enumerate(obs.action_space.actions)
                if int(action.action_type) == ActionEnum.PRIORITY_CAST_SPELL
                and action.focus[0] in stolen
            ),
            None,
        )
        if obs.agent.player_index == 0 and cast is not None:
            assert planted_choice(obs, lambda _: cast) == pass_or_decline(obs)
            return
        obs, *_ = env.step(pass_or_decline(obs))
    raise AssertionError("Azula did not offer the opposing card as a spell")


@pytest.mark.parametrize("white_mana", [False, True])
def test_risky_attack_requires_payable_trick(white_mana: bool) -> None:
    env, _ = setup(QUENCH)
    env.scenario_force_battlefield(0, "Gran-Gran", ready=True)
    env.scenario_force_battlefield(1, "Earth Rumble Wrestlers", ready=True)
    env.scenario_force_card_in_hand(0, "Yip Yip!")
    if white_mana:
        env.scenario_force_battlefield(0, "Plains", ready=True)
    obs = advance(
        env,
        env.scenario_refresh(),
        active=0,
        actor=0,
        step=StepEnum.COMBAT_DECLARE_ATTACKERS,
        prompt=ActionSpaceEnum.DECLARE_ATTACKER,
    )
    opposite = next(
        i
        for i, action in enumerate(obs.action_space.actions)
        if action.declared is not white_mana
    )
    assert (
        obs.action_space.actions[planted_choice(obs, lambda _: opposite)].declared
        is white_mana
    )


def test_instant_readout_uses_full_hand_and_pass_buckets() -> None:
    _, obs = setup()
    space = ObservationSpace()
    batch = encode_policy_batch(space, [obs])
    keys = tuple(
        hand_catalog().by_name[name].key for name in (LOST_DAYS, QUENCH, "Island")
    )
    conditions = HandConditions(
        keys, np.array([[1, 1, 0, 0], [1, 1, 1, 0], [2, 2, 0, 0]]), hidden_size=1
    )
    root = HandTrajectoryRoot(
        0,
        1,
        ObservationSelection.from_batch(space, batch),
        conditions,
        np.array([1, 0, 0]),
    )
    readout = InstantReadout.from_root(root)
    with np.errstate(divide="ignore"):
        probability = readout.probability(lambda _: np.log([[0.25, 0.0, 0.75]]), 0)
    assert probability.tolist() == [1.0, 0.25, 1.0]
    np.testing.assert_allclose(readout.physical(), [1.0, 1 / 3, 1.0])
    rows = instant_table([1, 5, None], [readout] * 3, {"keyframes": [probability] * 3})
    lost_days = {r["bucket"]: r for r in rows if r["event"] == "lost_days"}
    assert lost_days["passed_with_mana"]["roots"] == 2
    for bucket in ("passed_at_most_two", "passed_5_plus", "no_pass"):
        assert lost_days[bucket]["truth"] == 1.0
        assert lost_days[bucket]["predicted"] == {"keyframes": 0.25}
