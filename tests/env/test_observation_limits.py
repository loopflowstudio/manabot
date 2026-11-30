"""A run can widen row limits while keeping its checkpoint's object coordinates."""

import json
import pickle

import numpy as np
from pydantic import ValidationError
import pytest

from manabot.backends.torch.bot import evaluate_observation
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.architecture import architecture_identity
from manabot.model.world import checkpoint_world, validate_checkpoint_world
from manabot.verify.text_observation import reset_to_first_main
import managym


def test_limit_defaults_and_layout_pickle() -> None:
    defaults = managym.ObservationLimits()
    assert defaults.permanents_per_player == 256
    assert ObservationConfig().limits == defaults
    assert {f"max_{name}" for name in defaults.as_dict()} == {
        name
        for name in ObservationConfig.model_fields
        if name.startswith("max_") and name != "max_focus_objects"
    }
    limits = managym.ObservationLimits(relations=66, effects=12, actions=64)
    assert hash(limits) == hash(pickle.loads(pickle.dumps(limits, protocol=0)))
    assert pickle.loads(pickle.dumps(limits)) == limits
    layout = managym.ObservationLayout(limits=limits, focus_objects=3)
    restored = pickle.loads(pickle.dumps(layout))
    assert restored.shapes == layout.shapes
    assert restored.limits == limits
    assert ObservationConfig().model_dump().get("max_relations") is None
    assert ObservationConfig(max_relations=66).model_dump()["max_relations"] == 66


def test_config_rejects_partial_decision_memory_limits() -> None:
    with pytest.raises(
        ValidationError, match="decision memory requires all companion capacities"
    ):
        ObservationConfig(max_decision_records=8)


def test_legacy_layout_keywords_forward_with_warning() -> None:
    with pytest.warns(DeprecationWarning, match="0.4.0"):
        layout = managym.ObservationLayout(max_actions=10, max_focus_objects=3)
    assert layout.limits.actions == 10
    assert layout.shapes["action_focus"] == (10, 3)
    with pytest.raises(ValueError, match="cannot be combined"):
        managym.ObservationLayout(limits=layout.limits, max_actions=10)
    with pytest.raises(ValueError, match="cannot be combined"):
        managym.ObservationLayout(focus_objects=3, max_focus_objects=3)


@pytest.fixture(scope="module")
def crowded_board() -> managym.Observation:
    env = managym.Env(seed=17, skip_trivial=False)
    deck = {"Mountain": 1, "Gray Ogre": 96, "Lightning Bolt": 1}
    setup = managym.GameSetup([managym.PlayerConfig(name, deck) for name in ("a", "b")])
    actor = reset_to_first_main(env, setup)
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, "Lightning Bolt")
    env.scenario_force_battlefield(actor, "Mountain", ready=True)
    for _ in range(96):
        env.scenario_force_battlefield(actor, "Gray Ogre", ready=True)
    obs = env.scenario_refresh()
    opening, _ = managym.Env(seed=17).reset(Match().to_rust())
    frame = json.loads(opening.continuation_json())[0]
    # One valid public delayed-trigger header per row.
    frame.update(kind=10, decision=4, mode=None, targets=[])
    return managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps([frame] * 66)
    )


def test_relation_and_permanent_limits_reach_native_archive_and_policy(
    crowded_board: managym.Observation,
) -> None:
    layout = managym.ObservationLayout()
    batch = managym.encode_observation_batch([crowded_board], layout)
    assert layout.limits.relations == 256
    tables = batch.tables()
    assert np.frombuffer(tables["relations"][1], np.int32).tolist() == [0, 66]
    assert np.frombuffer(tables["agent_permanents"][1], np.int32).tolist() == [0, 97]
    assert managym.ObservationBatch.from_bytes(batch.to_bytes()).tables() == tables

    small = managym.ObservationLayout(limits=managym.ObservationLimits(relations=64))
    with pytest.raises(
        managym.ObservationCapacity, match="continuation relations 66 > 64"
    ):
        managym.encode_observation_batch([crowded_board], small)

    small = managym.ObservationLayout(
        limits=managym.ObservationLimits(permanents_per_player=96)
    )
    with pytest.raises(managym.ObservationCapacity, match="agent_permanents 97 > 96"):
        managym.encode_observation_batch([crowded_board], small)

    space = ObservationSpace(ObservationConfig(max_actions=1, max_relations=64))
    runtime = ObservationSpace(ObservationConfig(max_actions=1))
    policy = ActorCritic(
        space, ModelConfig(hidden_dim=16, num_attention_heads=2), bucketed_shapes=True
    ).eval()
    with policy.inference_scope() as inference:
        # The baseline's serving path widens actions from one to the legal count.
        probabilities, value = evaluate_observation(inference, runtime, crowded_board)
    assert len(probabilities) == len(crowded_board.action_space.actions) > 1
    assert sum(probabilities) == pytest.approx(1.0)
    assert np.isfinite(value)


def test_checkpoint_binding_allows_row_limits_and_preserves_object_strides() -> None:
    saved = ObservationSpace(ObservationConfig(max_relations=64, max_effect_members=16))
    runtime = ObservationSpace()
    configs = Match().to_rust()
    checkpoint = {"world_binding": checkpoint_world(configs, saved)}
    validate_checkpoint_world(checkpoint, runtime, configs)
    assert architecture_identity(ModelConfig(), saved) == architecture_identity(
        ModelConfig(), runtime
    )
    other = ObservationSpace(
        ObservationConfig(
            max_permanents_per_player=runtime.config.max_permanents_per_player + 1
        )
    )
    with pytest.raises(ValueError, match="incompatible agent_permanents"):
        validate_checkpoint_world(checkpoint, other, configs)
