from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.verify.text_observation import reset_to_first_main
import managym


def test_v11_prepares_scry_after_mirrorhall_mimic_exploits_itself() -> None:
    env = managym.Env(seed=23)
    setup = managym.GameSetup(
        [
            managym.PlayerConfig(
                name, {"Island": 32, "Mirrorhall Mimic": 4, "Stitched Assistant": 4}
            )
            for name in ("a", "b")
        ]
    )
    actor = reset_to_first_main(env, setup)
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, "Mirrorhall Mimic")
    for _ in range(4):
        env.scenario_force_battlefield(actor, "Island", ready=True)
    env.scenario_force_battlefield(1 - actor, "Stitched Assistant")
    obs = env.scenario_refresh()
    assistant = next(
        p.id
        for p in obs.opponent_permanents
        if p.characteristics.name == "Stitched Assistant"
    )

    def choose(
        obs: managym.Observation, kind: managym.ActionEnum, focus: int | None = None
    ) -> managym.Observation:
        index = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type == kind and (focus is None or action.focus == [focus])
        )
        return env.step(index)[0]

    def resolve_to_choice(obs: managym.Observation) -> managym.Observation:
        for _ in range(8):
            if obs.action_space.action_space_type != managym.ActionSpaceEnum.PRIORITY:
                return obs
            obs = choose(obs, managym.ActionEnum.PRIORITY_PASS_PRIORITY)
        raise AssertionError("resolution choice not reached")

    obs = choose(obs, managym.ActionEnum.PRIORITY_CAST_SPELL)
    obs = resolve_to_choice(obs)
    obs = choose(obs, managym.ActionEnum.CHOOSE_TARGET, assistant)
    obs = resolve_to_choice(obs)
    mimic = next(
        p.object_id
        for p in obs.agent_permanents
        if p.characteristics.name == "Stitched Assistant"
    )
    assert mimic is not None
    obs = choose(obs, managym.ActionEnum.SELECT_CARD, mimic)
    obs = resolve_to_choice(obs)
    assert obs.action_space.action_space_type == managym.ActionSpaceEnum.SCRY
    assert any(
        card.characteristics.name == "Mirrorhall Mimic"
        and card.zone == managym.ZoneEnum.GRAVEYARD
        for card in obs.agent_cards
    )
    last_known = managym.catalog_token_value("last known definition")
    overrides_faces = managym.catalog_token_value("copy overrides faces")
    assert any(
        {last_known, overrides_faces} <= {value for _, value in frame.effect_execution}
        for frame in obs.continuation
    )

    space = ObservationSpace()
    batch = managym.encode_observation_batch([obs], space.layout)
    policy = ActorCritic(space, ModelConfig(hidden_dim=16, record_vocabulary="catalog"))
    policy.prepare(batch)
