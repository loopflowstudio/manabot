"""A run can widen row limits while keeping its checkpoint's object coordinates."""

import json
import pickle

import numpy as np
from pydantic import ValidationError
import pytest

from manabot.backends.torch import rollout as torch_rollout
from manabot.backends.torch.bot import evaluate_observation
from manabot.backends.torch.policy import ActorCritic
from manabot.env.decision_memory import MEMORY_FIELDS
from manabot.env.match import Match
from manabot.env.memory_store import MemoryStore, PrefixIdentity
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.architecture import architecture_identity
from manabot.model.world import checkpoint_world, validate_checkpoint_world
from manabot.policy.captured_observations import pack_observation, unpack_observation
from manabot.policy.inference import InferenceLayout
from manabot.policy.spans import ObservationSelection, batch_layout
from manabot.training.rollout.actions import PackedActions
from manabot.verify.text_observation import reset_to_first_main
import managym
from managym.policy import encode_policy_observations


def test_limit_defaults_and_layout_pickle() -> None:
    defaults = managym.ObservationLimits()
    assert defaults.permanents_per_player == 256
    assert defaults.facts == 2048
    assert defaults.stack_objects == 32
    assert defaults.relations == 1024
    assert ObservationConfig().limits == defaults
    assert {f"max_{name}" for name in defaults.as_dict()} == {
        name
        for name in ObservationConfig.model_fields
        if name.startswith("max_") and name != "max_focus_objects"
    }
    limits = managym.ObservationLimits(relations=66, effects=12, actions=64)
    assert hash(limits) == hash(pickle.loads(pickle.dumps(limits, protocol=0)))
    assert pickle.loads(pickle.dumps(limits)) == limits
    layout = managym.ObservationLayout(
        limits=limits, focus_objects=3, policy_history=True
    )
    assert layout.focus_objects == 3
    assert layout.policy_history
    assert repr(layout) == (
        f"ObservationLayout(policy_history=True, focus_objects=3, limits={limits!r})"
    )
    for protocol in (0, pickle.HIGHEST_PROTOCOL):
        restored = pickle.loads(pickle.dumps(layout, protocol=protocol))
        assert restored == layout
        assert restored.shapes == layout.shapes
        assert hash(restored) == hash(layout)
        assert batch_layout(restored) is batch_layout(layout)
    assert layout != managym.ObservationLayout(limits=limits, focus_objects=3)
    assert layout != managym.ObservationLayout(limits=limits, policy_history=True)
    assert layout != managym.ObservationLayout(focus_objects=3, policy_history=True)
    assert ObservationConfig().model_dump()["max_relations"] == 1024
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


@pytest.mark.parametrize("bucketed_shapes", [False, True])
def test_relation_and_permanent_limits_reach_native_archive_and_policy(
    crowded_board: managym.Observation,
    bucketed_shapes: bool,
) -> None:
    layout = managym.ObservationLayout()
    batch = managym.encode_observation_batch([crowded_board], layout)
    assert layout.limits.relations == 1024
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
        space,
        ModelConfig(hidden_dim=16, num_attention_heads=2),
    ).eval()
    served = InferenceLayout.fastest("cpu", True, rows=2 if bucketed_shapes else 1)
    strided = ObservationSpace(ObservationConfig(max_permanents_per_player=96))
    with policy.inference_scope(layout=served) as inference:
        with pytest.raises(
            managym.ObservationCapacity, match="agent_permanents 97 > 96"
        ):
            evaluate_observation(inference, strided, crowded_board)
        # Serving widens actions from one to the legal count, and narrow relations.
        probabilities, value = evaluate_observation(inference, space, crowded_board)
        expected, _ = evaluate_observation(inference, runtime, crowded_board)
    assert probabilities == pytest.approx(expected)
    assert len(probabilities) == len(crowded_board.action_space.actions) > 1
    assert sum(probabilities) == pytest.approx(1.0)
    assert np.isfinite(value)


@pytest.mark.parametrize("bucketed_shapes", [False, True])
@pytest.mark.parametrize("relations", [64, 256, 1024])
def test_serving_widens_relations_for_a_trigger_heavy_offer(
    crowded_board: managym.Observation,
    relations: int,
    bucketed_shapes: bool,
) -> None:
    frames = json.loads(crowded_board.continuation_json())
    # One more row than the default holds when the saved limit is the default.
    count = 1025 if relations == 1024 else 513
    heavy = managym.Observation.from_json(
        crowded_board.toJSON(), continuation_json=json.dumps(frames[:1] * count)
    )
    space = ObservationSpace(ObservationConfig(max_relations=relations))

    batch = encode_policy_observations([heavy], space.layout)
    assert batch.layout.limits.relations == max(relations, count)
    assert np.frombuffer(batch.tables()["relations"][1], np.int32).tolist() == [
        0,
        count,
    ]

    policy = ActorCritic(
        space,
        ModelConfig(hidden_dim=16, num_attention_heads=2),
    ).eval()
    served = InferenceLayout.fastest("cpu", True, rows=2 if bucketed_shapes else 1)
    with policy.inference_scope(layout=served) as inference:
        probabilities, value = evaluate_observation(inference, space, heavy)
    assert len(probabilities) == len(heavy.action_space.actions)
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


def test_selection_packs_and_concatenates_at_producer_capacity(
    crowded_board: managym.Observation,
) -> None:
    space = ObservationSpace(ObservationConfig(max_actions=1))
    count = len(crowded_board.action_space.actions)
    capacity = count + 2
    runtime = ObservationSpace(ObservationConfig(max_actions=capacity))
    batch = managym.encode_observation_batch(
        [crowded_board], runtime.layout, "first-legal"
    )
    narrow = ObservationSelection(space, ((batch, 0),))
    restored = managym.ObservationBatch.from_bytes(batch.to_bytes())
    joined = ObservationSelection.concatenate(
        [narrow, ObservationSelection(runtime, ((restored, 0),))]
    )
    assert joined.layout == joined.batch.layout == runtime.layout
    mask = np.broadcast_to(np.arange(capacity) < count, (2, capacity))
    logs = np.where(mask, -np.log(count), -np.inf)
    packed = PackedActions.pack(joined, logs, validator=torch_rollout)
    assert packed.capacity == capacity
    assert packed.legal_counts.tolist() == [count, count]
    np.testing.assert_array_equal(joined.project("actions_valid"), mask)
    np.testing.assert_array_equal(packed.log_probabilities, logs[mask])

    truncated = managym.encode_observation_batch(
        [crowded_board], space.layout, "first-legal"
    )
    with pytest.raises(ValueError, match="native observation layouts differ"):
        ObservationSelection.concatenate(
            [narrow, ObservationSelection(space, ((truncated, 0),))]
        )
    empty = narrow.select(slice(0, 0))
    assert empty.layout == narrow.layout
    assert empty.project("actions").shape == (0, *narrow.layout.shapes["actions"])
    # A capture with no rows still names its producer and encoding mode.
    captured = unpack_observation(pack_observation(empty), space)
    assert captured.layout == runtime.layout
    assert captured.batch.to_bytes() == batch.gather([]).to_bytes()
    # Older empty-selection pickles supplied just the layout as the fourth argument.
    assert (
        ObservationSelection(space, (), None, runtime.layout).batch.layout
        == runtime.layout
    )
    reloaded = pickle.loads(pickle.dumps(empty))
    assert reloaded.layout == narrow.layout
    assert reloaded.batch.layout == narrow.layout
    assert ObservationSelection.concatenate([empty, reloaded]).layout == narrow.layout
    with_empty = ObservationSelection.concatenate([empty, narrow])
    assert with_empty.layout == narrow.layout
    assert with_empty.coordinates == narrow.coordinates


def test_memory_capture_uses_producer_capacity() -> None:
    config = ObservationConfig(
        max_decision_records=1,
        max_decision_reference_details=1,
        max_decision_references=1,
        max_decision_members=1,
    )
    layout = managym.ObservationLayout(
        limits=managym.ObservationLimits(
            decision_records=64,
            decision_reference_details=2048,
            decision_references=128,
            decision_members=512,
        )
    )
    space = ObservationSpace(config)
    env = managym.Env(seed=111, decision_memory_include_own=True)
    env.reset(Match().to_rust())
    for _ in range(9):
        env.step(0)
    batch = managym.encode_observation_batch([env], layout)
    selection = ObservationSelection(space, ((batch, 0),))
    identity = PrefixIdentity("widened", env.current_agent_index(), "root")
    prefix = MemoryStore((64, 2048, 128, 512)).capture(selection, 0, identity)
    tables = batch.tables()
    counts = tuple(np.frombuffer(tables[key][1], np.int32)[1] for key in MEMORY_FIELDS)
    assert prefix.counts == counts
    assert prefix.record_count > config.max_decision_records
    with pytest.raises(ValueError, match="decision-memory capacity mismatch"):
        MemoryStore((1, 1, 1, 1)).capture(selection, 0, identity)
