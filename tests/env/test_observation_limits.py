"""A run can widen row limits while keeping its checkpoint's object coordinates."""

import json
import pickle

import numpy as np
import pytest

from manabot.backends.torch.bot import evaluate_observation
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.architecture import architecture_identity
from manabot.model.world import checkpoint_world, validate_checkpoint_world
import managym


def test_limit_defaults_and_layout_pickle() -> None:
    defaults = managym.ObservationLimits()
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
def wide_continuation() -> managym.Observation:
    obs, _ = managym.Env(seed=17).reset(Match().to_rust())
    frame = json.loads(obs.continuation_json())[0]
    # One valid public delayed-trigger header per row.
    frame.update(kind=10, decision=4, mode=None, targets=[])
    return managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps([frame] * 66)
    )


def test_relation_limits_reach_native_archive_and_policy(
    wide_continuation: managym.Observation,
) -> None:
    layout = managym.ObservationLayout()
    batch = managym.encode_observation_batch([wide_continuation], layout)
    assert layout.limits.relations == 256
    assert np.frombuffer(batch.tables()["relations"][1], np.int32).tolist() == [0, 66]
    assert (
        managym.ObservationBatch.from_bytes(batch.to_bytes()).tables() == batch.tables()
    )

    small = managym.ObservationLayout(limits=managym.ObservationLimits(relations=64))
    with pytest.raises(
        managym.ObservationCapacity, match="continuation relations 66 > 64"
    ):
        managym.encode_observation_batch([wide_continuation], small)

    space = ObservationSpace(ObservationConfig(max_actions=1, max_relations=64))
    runtime = ObservationSpace(ObservationConfig(max_actions=1))
    policy = ActorCritic(
        space, ModelConfig(hidden_dim=16, num_attention_heads=2), bucketed_shapes=True
    ).eval()
    with policy.inference_scope() as inference:
        # The baseline's serving path widens actions from one to the legal count.
        probabilities, value = evaluate_observation(
            inference, runtime, wide_continuation
        )
    assert len(probabilities) == len(wide_continuation.action_space.actions) > 1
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
