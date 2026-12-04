"""The MLX backend's layout conversions agree with the PyTorch modules they replace.

Apple Silicon only (the optional `mlx` extra); elsewhere the module is skipped.
Whole-policy parity on real checkpoints is `manabot.backends.parity`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from tests.belief.support import fixture_decision
from tests.fixtures.layouts import layout
from tests.model.checkpoint_fixture import read_checkpoint
from tests.training.backend_fixtures import policy_weights, self_play_batch
from tests.training.memory_chunks import chunk_input

mx = pytest.importorskip("mlx.core")

# ruff: noqa: E402 (optional MLX imports follow importorskip)

from mlx.utils import tree_flatten

from manabot.backends import resolve
from manabot.backends.convert import convert
import manabot.backends.mlx as mlx_backend
from manabot.backends.mlx.arrays import (
    default_precision,
    flat_numpy,
    precision_dtype,
    to_numpy,
)
from manabot.backends.mlx.checkpoint import (
    MLXBackend,
    assemble,
    canonical_from_mlx,
    mlx_parameters,
)
from manabot.backends.mlx.collection import CollectionSession as MLXCollectionSession
from manabot.backends.mlx.gru import PackedGRU
from manabot.backends.mlx.learner import Learner as MLXLearner
from manabot.backends.mlx.object_attention import attend_objects, exclusive_projection
from manabot.backends.mlx.policy import MLXActorCritic, ObjectAttention
from manabot.backends.mlx.rl import (
    NumericalError,
    action_logs,
    policy_logs,
    policy_logs_and_partition,
)
from manabot.backends.mlx.runtime import preserve_rng
from manabot.backends.parity import (
    COSINE_TOLERANCE,
    LOGIT_TOLERANCE,
    LOSS_TOLERANCE,
    STEP_PARAMETER_TOLERANCE,
    TOLERANCES,
    gradient_agreement,
    minibatch_loss,
)
import manabot.backends.torch as torch_module
from manabot.backends.torch.checkpoint import (
    load_metadata,
    save_checkpoint,
)
from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.learner import Learner as TorchLearner
from manabot.backends.torch.policy import ActorCritic
from manabot.belief.encoding import BeliefCheckpointBinding, encode_belief
from manabot.belief.state import CompatibleDealBeliefModel
from manabot.env.decision_memory import MEMORY_FIELDS
from manabot.env.match import Match
from manabot.env.memory_store import MemoryStore, PrefixIdentity, RetainedMemory
from manabot.env.observation import (
    STACK_SOURCE_INDEX,
    ObservationSpace,
    encode_policy_batch,
)
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.policy.checkpoint import (
    ParameterArrays,
    canonical_parameters,
    read_safetensors,
    read_saved_container,
    write_safetensors,
)
from manabot.policy.prepare import (
    CompactAttention,
    Prepared,
    Tables,
    pack,
    reference_distribution,
)
from manabot.policy.protocol import Precision, Settings, Targets
from manabot.policy.readings import legacy_readings
from manabot.policy.spans import ObservationSelection
from manabot.recipes import baseline, elemental
from manabot.recipes.builders import gray_ogre_self_play
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.self_play import (
    Counts,
    create,
    device_settings,
    fresh_iteration,
    learn,
)
from manabot.training.rollout.matchups import elemental_roster
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.health import NumericalHealth, OptimizerHealth
from manabot.training.updates.ppo import update_iteration
from manabot.verify.choice_corpus import collect_choices
from manabot.verify.learning_regression import inspect_policy
from manabot.verify.representation import kellan_upgrade_root
import managym
from tests.fixtures.observation_rows import observation_arrays
from tests.model.prepared_routes import device_input


def _mlx_names(torch_named: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return mlx_parameters(canonical_parameters(torch_named))


def test_packed_gru_matches_torch_states_and_gradients() -> None:
    """States, final states and every gradient of the hand-written recurrence
    VJP match PyTorch's GRU on sequences of mixed lengths."""
    torch.manual_seed(3)
    width = 8
    reference = torch.nn.GRU(width, width, batch_first=True)
    state = {k: v.detach().numpy() for k, v in reference.state_dict().items()}
    gru = PackedGRU(width, width)
    prefix = "facts.program_sequence"
    for key, value in _mlx_names(
        {f"{prefix}.{name}": tensor for name, tensor in state.items()}
    ).items():
        setattr(gru, key.rsplit(".", 1)[1], mx.array(value))

    lengths = [3, 5, 1, 5, 2]
    rng = np.random.default_rng(0)
    tokens = rng.normal(size=(sum(lengths), width)).astype(np.float32)
    every_weight = rng.normal(size=(sum(lengths), width)).astype(np.float32)
    last_weight = rng.normal(size=(len(lengths), width)).astype(np.float32)
    schedule = pack(lengths)
    rows = mx.array(schedule.gather)

    def run(table: mx.array) -> tuple[mx.array, mx.array]:
        outputs, finals = gru.run(table, rows, schedule.sizes)
        return outputs[mx.array(schedule.unpack)], finals[mx.array(schedule.restore)]

    def loss(parameters: dict[str, mx.array], table: mx.array) -> mx.array:
        gru.update(parameters)
        every, last = run(table)
        return (every * mx.array(every_weight)).sum() + (
            last * mx.array(last_weight)
        ).sum()

    every, last = (np.array(part) for part in run(mx.array(tokens)))
    gradients, table_gradient = mx.grad(loss, argnums=(0, 1))(
        dict(gru.parameters()), mx.array(tokens)
    )

    table = torch.from_numpy(tokens).requires_grad_()
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    total = torch.zeros(())
    for index in range(len(lengths)):
        sequence = table[offsets[index] : offsets[index + 1]][None]
        expected, hidden = reference(sequence)
        np.testing.assert_allclose(
            every[offsets[index] : offsets[index + 1]],
            expected[0].detach().numpy(),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            last[index], hidden[0, 0].detach().numpy(), atol=1e-6
        )
        total = (
            total
            + (
                expected[0]
                * torch.from_numpy(every_weight[offsets[index] : offsets[index + 1]])
            ).sum()
            + (hidden[0, 0] * torch.from_numpy(last_weight[index])).sum()
        )
    total.backward()

    expected_gradients = _mlx_names(
        {
            f"{prefix}.{name}": parameter.grad.numpy()
            for name, parameter in reference.named_parameters()
        }
    )
    for key, value in expected_gradients.items():
        np.testing.assert_allclose(
            np.array(gradients[key.rsplit(".", 1)[1]]), value, atol=1e-5
        )
    np.testing.assert_allclose(np.array(table_gradient), table.grad.numpy(), atol=1e-5)


def test_split_attention_projections_match_packed_multihead_attention() -> None:
    torch.manual_seed(4)
    width, heads, count = 16, 4, 6
    reference = torch.nn.MultiheadAttention(width, heads, batch_first=True)
    layer = ObjectAttention(width, heads, 2 * width, ownership=False)
    torch_named = {
        f"attention.mha.{name}": tensor.numpy()
        for name, tensor in reference.state_dict().items()
    }
    for key, value in _mlx_names(torch_named).items():
        module, leaf = key.split(".")[-2:]
        setattr(getattr(layer.mha, module), leaf, mx.array(value))
    objects = torch.randn(2, count, width)
    padding = torch.tensor([[False] * count, [False] * 4 + [True] * 2])
    expected, _ = reference(
        objects, objects, objects, key_padding_mask=padding, need_weights=False
    )

    mask = mx.where(mx.array(~padding.numpy()), 0.0, -mx.inf)[:, None, None, :]
    inputs = mx.array(objects.numpy())
    actual = layer.mha(inputs, inputs, inputs, mask)
    np.testing.assert_allclose(np.array(actual), expected.detach().numpy(), atol=1e-5)


def test_mlx_exclusive_projection_at_zero_value_has_finite_gradients() -> None:
    attended = mx.array([[1.0, -2.0], [-3.0, 4.0]])
    value = mx.zeros_like(attended)

    def total(y: mx.array, v: mx.array) -> mx.array:
        return exclusive_projection(y, v).sum()

    attended_grad, value_grad = mx.grad(total, argnums=(0, 1))(attended, value)
    np.testing.assert_array_equal(exclusive_projection(attended, value), attended)
    np.testing.assert_array_equal(attended_grad, mx.ones_like(attended))
    np.testing.assert_array_equal(value_grad, value)


def test_mlx_switched_live_attention_matches_padded_backward() -> None:
    with preserve_rng():
        mx.random.seed(29)
        layer = ObjectAttention(16, 4, 32, ownership=False)
    live = CompactAttention(
        batches=mx.array([0, 0, 1, 1, 1]),
        slots=mx.array([0, 1, 0, 1, 2]),
        key_mask=mx.array([[0.0, 0.0, -mx.inf], [0.0, 0.0, 0.0]])[:, None, None, :],
    )
    objects = mx.array(np.random.default_rng(29).normal(size=(2, 3, 16)), mx.float32)

    def padded(inputs: mx.array) -> mx.array:
        return attend_objects(
            layer.mha, inputs, live.key_mask, qk_norm_scale=1.3, exclusive=True
        )[live.batches, live.slots]

    def compact(inputs: mx.array) -> mx.array:
        return attend_objects(
            layer.mha,
            inputs[live.batches, live.slots],
            live,
            qk_norm_scale=1.3,
            exclusive=True,
        )

    np.testing.assert_allclose(compact(objects), padded(objects), atol=1e-6, rtol=1e-5)
    expected = mx.grad(lambda x: padded(x)[:, 0].square().sum())(objects)
    actual = mx.grad(lambda x: compact(x)[:, 0].square().sum())(objects)
    assert bool(mx.isfinite(actual).all())
    assert bool(mx.any(actual != 0))
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_sequential_children_move_under_layers() -> None:
    weight = np.zeros((2, 2), np.float32)
    names = {
        "player_embedding.projection.2.weight": (
            "player_embedding.projection.layers.2.weight"
        ),
        "extra_attention.3.mlp.0.bias": "extra_attention.3.mlp.layers.0.bias",
        "value_head.5.weight": "value_head.layers.5.weight",
    }
    for torch_name, mlx_name in names.items():
        assert list(_mlx_names({torch_name: weight})) == [mlx_name]


def lesson_match() -> Match:
    return Match(
        MatchConfig.authored("ur-lessons-vs-gw-allies", "ur_lessons", "gw_allies")
    )


def stack_source_decision(space: ObservationSpace) -> managym.Observation:
    """A lesson-match decision with an ability on the stack whose source is
    on the battlefield, reached by seeded random play."""
    env = managym.Env(seed=0, skip_trivial=True)
    env.reset(lesson_match().to_rust())
    rng = np.random.default_rng(0)
    for _ in range(600):
        obs = env.observation_for_player(env.current_agent_index())
        stack = observation_arrays(space, obs)["stack"]
        if (stack[:, STACK_SOURCE_INDEX] > 0).any():
            return obs
        env.step(int(rng.integers(len(obs.action_space.actions))))
    raise AssertionError("no ability with a source reached the stack")


@pytest.fixture
def baseline_model() -> ModelConfig:
    return ModelConfig(
        hidden_dim=16,
        attention_layers=2,
        num_attention_heads=4,
        world="ur-lessons-vs-gw-allies",
        value_kind="scalar",
        value_aggregation="masked_mean",
        policy_film=True,
        focus_film=True,
        stream_norm=True,
    )


def test_fresh_backends_export_the_same_input_contract(
    baseline_model: ModelConfig, tmp_path: Path
) -> None:
    space = ObservationSpace()
    for backend in (resolve("torch"), resolve("mlx")):
        policy = backend.runtime.create_policy(space, baseline_model)
        backend.save_policy(
            policy,
            space,
            tmp_path / backend.name,
            player_configs=lesson_match().to_rust(),
        )
    torch_file, mlx_file = (
        read_saved_container(tmp_path / name) for name in ("torch", "mlx")
    )
    assert mlx_file.readings == torch_file.readings
    assert mlx_file.dimensions() == torch_file.dimensions()
    assert {name: p.shape for name, p in mlx_file.parameters.items()} == {
        name: p.shape for name, p in torch_file.parameters.items()
    }
    assert mlx_file.buffers.keys() == torch_file.buffers.keys()
    for name, expected in torch_file.buffers.items():
        np.testing.assert_array_equal(
            mlx_file.buffers[name], expected, strict=True, err_msg=name
        )


def _converted(tmp_path: Path) -> tuple[Path, Path, ActorCritic]:
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=8,
            num_attention_heads=2,
            world="ur-lessons-vs-gw-allies",
            value_aggregation="masked_mean",
        ),
    )
    original = tmp_path / "policy.pt"
    save_checkpoint(agent, space, original, player_configs=lesson_match().to_rust())
    torch.save(read_checkpoint(original), original)
    target, tensors = convert(original)
    assert tensors == len(agent.state_dict())
    return original, target, agent


def test_converted_checkpoint_is_one_file_carrying_the_original_source(
    tmp_path: Path,
) -> None:
    original, target, agent = _converted(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "policy.pt",
        "policy.safetensors",
    ]
    _, metadata = read_safetensors(target)
    source = load_metadata(original)["source"]
    assert json.loads(metadata["source"]) == source
    assert metadata["converted_from"] == str(original)

    policy, _ = resolve("mlx").load_policy(str(target))
    state = {k: v.detach().numpy() for k, v in agent.state_dict().items()}
    buffers = set(Tables.BUFFERS.values())
    expected = _mlx_names({k: v for k, v in state.items() if k not in buffers})
    loaded = dict(tree_flatten(policy.parameters()))
    assert set(loaded) == set(expected)
    for key, value in expected.items():
        np.testing.assert_array_equal(np.array(loaded[key]), value)


def test_a_refused_converted_checkpoint_names_the_original_revision(
    tmp_path: Path,
) -> None:
    _, target, _ = _converted(tmp_path)
    arrays, metadata = read_safetensors(target)
    metadata["source"] = json.dumps(
        {"commit": "7c1e9a2", "dirty": False, "etude_run": "3a1380d9"}
    )
    binding = json.loads(metadata["world_binding"])
    binding["input_schema"]["agent_permanents"]["shape"] = [40, 37]
    metadata["world_binding"] = json.dumps(binding)
    write_safetensors(target, arrays, metadata)
    with pytest.raises(ValueError) as refused:
        resolve("mlx").load_policy(str(target))
    assert "written at revision 7c1e9a2, Etude run 3a1380d9; run it from there" in str(
        refused.value
    )


@pytest.mark.parametrize(
    ("variant", "bucketed"),
    [
        pytest.param({}, False, id="masked-mean"),
        pytest.param({}, True, id="masked-mean-bucketed"),
        pytest.param(
            {"attention_qk_norm": True, "attention_exclusive": True},
            True,
            id="stabilized-attention",
        ),
        *[
            pytest.param(
                {
                    "decision_memory": encoder,
                    "decision_memory_summaries": summaries,
                    "value_aggregation": "value_token",
                },
                True,
                id=f"{encoder}-{summaries}",
            )
            for encoder in ("gru", "transformer")
            for summaries in (1, 4)
        ],
        pytest.param({"recent_events": True}, True, id="recent-events"),
        pytest.param(
            {"belief_count_buckets": 3, "belief_card_vocab_size": 3},
            True,
            id="belief-rows",
        ),
        pytest.param({"value_kind": "categorical_wdl"}, True, id="categorical-wdl"),
        pytest.param({"value_aggregation": "value_token"}, True, id="value-token"),
        pytest.param(
            {"value_aggregation": "attention_readout"}, True, id="attention-readout"
        ),
        pytest.param(
            {
                "value_aggregation": "historical_mean",
                "world": None,
                "record_vocabulary": "hashed",
            },
            True,
            id="historical-mean-hashed",
        ),
        pytest.param(
            {
                "attention_on": False,
                "attention_qk_norm": False,
                "stream_norm": False,
                "attention_layers": 1,
                "value_aggregation": "historical_mean",
            },
            True,
            id="attention-off",
        ),
    ],
)
def test_policy_architecture_matches_torch_forward_gradients_and_step(
    tmp_path: Path,
    variant: dict[str, object],
    bucketed: bool,
    baseline_model: ModelConfig,
) -> None:
    """One real board batch through both policies, objectives and clipped Adam steps."""
    torch.manual_seed(11)
    config = ModelConfig.model_validate(baseline_model.checkpoint_payload() | variant)
    memory = config.decision_memory != "none"
    space = ObservationSpace(
        ObservationConfig(
            policy_history_version=int(config.recent_events),
            max_decision_records=128 if memory else 0,
            max_decision_reference_details=2048 if memory else 0,
            max_decision_references=256 if memory else 0,
            max_decision_members=2048 if memory else 0,
        )
    )
    agent = ActorCritic(space, config)
    torch_rows = layout(bucketed=bucketed)
    mlx_rows = layout(backend="mlx", bucketed=bucketed, live_tokens=memory)
    # Give zero-initialized residual/FiLM layers non-zero weights so every
    # branch (stack_source, policy_film, links, focus_film) actually fires.
    with torch.no_grad():
        for name, param in agent.named_parameters():
            if param.abs().max() == 0:
                param.copy_(torch.randn_like(param) * 0.1)
    checkpoint = policy_weights(agent)
    behavior = (
        ActorCritic(space, baseline_model) if config.belief_count_buckets else agent
    )
    rollout = self_play_batch(
        behavior, lesson_match(), TorchCollectionSession(device="cpu", seed=3), 8
    )
    indexes = np.arange(rollout.actions.size)
    rows = rollout.observations(indexes)
    obs = rows.observation
    actions = rollout.actions.reshape(-1).copy()
    behavior_logs = rows.log_probabilities.copy()
    if obs.memory is None and not config.belief_count_buckets:
        # The first row holds an ability on the stack with a source on the
        # battlefield, so the stack-source join fires.
        extra = encode_policy_batch(space, [stack_source_decision(space)])
        obs = ObservationSelection(space, ((extra, 0), *obs.coordinates[1:]))
        count = int(extra.action_counts[0])
        actions[0] = 0
        behavior_logs[0] = -np.inf
        behavior_logs[0, :count] = -np.log(count)

    policy = assemble(checkpoint)
    belief_rows = None
    if config.belief_count_buckets:
        decision, schema = fixture_decision()
        belief = (
            CompatibleDealBeliefModel()
            .update(
                previous=None,
                world_space=decision.world_space,
                viewer_history=decision.viewer_history,
            )
            .belief
        )
        belief_rows = encode_belief(belief, schema).rows(
            batch_size=rollout.actions.size
        )
        backend = resolve("mlx")
        path = tmp_path / "policy.safetensors"
        backend.save_policy(
            policy,
            space,
            path,
            player_configs=lesson_match().to_rust(),
            belief_schema=schema,
        )
        policy, _ = backend.load_policy(path)
        policy.admit_belief(schema)
        assert policy.belief_binding == BeliefCheckpointBinding.from_schema(schema)
    round_tripped = canonical_from_mlx(flat_numpy(policy.parameters()))
    assert round_tripped.keys() == checkpoint.parameters.keys()
    for name, expected in checkpoint.parameters.items():
        np.testing.assert_array_equal(round_tripped[name], expected)

    torch_batch = agent.prepare(obs, layout=torch_rows, belief=belief_rows)
    mlx_batch = policy.prepare(obs, layout=mlx_rows, belief=belief_rows)
    torch_logits, torch_values = agent.evaluate(torch_batch)
    if memory:
        assert mlx_batch.memory is not None and max(mlx_batch.memory.lengths) > 0
        assert len(set(np.diff(mlx_batch.live_offsets))) > 1
        padded = assemble(checkpoint)
        live = ActorCritic(space, config)
        live.load_state_dict(agent.state_dict())
        for candidate, candidate_rows in (
            (padded, layout(backend="mlx", bucketed=bucketed)),
            (live, layout(bucketed=bucketed, live_tokens=True)),
        ):
            for actual, reference in zip(
                candidate.evaluate(
                    candidate.prepare(obs, layout=candidate_rows, belief=belief_rows)
                ),
                (torch_logits, torch_values),
                strict=True,
            ):
                np.testing.assert_allclose(
                    actual, reference, atol=LOGIT_TOLERANCE, rtol=0
                )
    if config.recent_events:
        assert mlx_batch.events is not None and mlx_batch.events.validity.any()
    mlx_logits, mlx_values = policy.evaluate(mlx_batch)
    legal = torch_batch.legal
    assert float(np.abs(mlx_logits - torch_logits)[legal].max()) <= LOGIT_TOLERANCE
    assert float(np.abs(mlx_values - torch_values).max()) <= LOGIT_TOLERANCE
    if config.attention_exclusive:
        compact = assemble(checkpoint)
        prepared = compact.prepare(obs, layout=layout(backend="mlx", live_tokens=True))
        assert prepared.compact_attention is not None
        compact_logits, compact_values = compact.evaluate(prepared)
        np.testing.assert_allclose(
            compact_logits, torch_logits, rtol=0, atol=LOGIT_TOLERANCE
        )
        np.testing.assert_allclose(
            compact_values, torch_values, rtol=0, atol=LOGIT_TOLERANCE
        )

    # Collection can trim globally empty columns. The token remains neutral and
    # every focus index still addresses its original object after attention.
    probs, values = policy.evaluate_probabilities(
        policy.prepare(obs, inference=True, layout=mlx_rows, belief=belief_rows)
    )
    ref_probs, ref_values = agent.evaluate_probabilities(
        agent.prepare(obs, inference=True, layout=torch_rows, belief=belief_rows)
    )
    np.testing.assert_allclose(probs, ref_probs, rtol=0, atol=LOGIT_TOLERANCE)
    np.testing.assert_allclose(values, ref_values, rtol=0, atol=LOGIT_TOLERANCE)
    value_targets = np.linspace(-0.5, 0.5, rollout.actions.size, dtype=np.float32)
    if config.value_kind == "categorical_wdl":
        # Give each logit its own target, including draws.
        value_targets = np.eye(3, dtype=np.float32)[np.arange(rollout.actions.size) % 3]
    targets = Targets(
        actions=actions,
        advantages=np.linspace(-1.0, 1.0, rollout.actions.size, dtype=np.float32),
        value_targets=value_targets,
        actor_mask=np.ones(rollout.actions.size, dtype=bool),
        behavior_logs=behavior_logs,
        reference=reference_distribution(obs, "action_type_uniform"),
    )
    settings = Settings(
        learning_rate=2.5e-4,
        clip=0.2,
        collection_kl=0.1,
        tau=0.1,
        max_grad_norm=0.05,
        reference_forward_kl=0.002,
        logit_z_loss=0.002 if config.attention_exclusive else 0,
    )
    torch_learner = TorchLearner(agent, "cpu", minibatch_rows=rollout.actions.size)
    mlx_learner = MLXLearner(policy, minibatch_rows=rollout.actions.size)

    torch_loss = minibatch_loss(
        torch_module, agent, torch_learner, torch_batch, targets, settings
    )
    mlx_loss = minibatch_loss(
        mlx_backend, policy, mlx_learner, mlx_batch, targets, settings
    )
    ref_loss = float(torch_loss.detach())
    got_loss = float(mlx_loss)
    assert abs(got_loss - ref_loss) / max(abs(ref_loss), 1e-12) <= LOSS_TOLERANCE

    expected_grads = _mlx_names(torch_learner.gradients(torch_loss))
    agreement = gradient_agreement(mlx_learner.gradients(mlx_loss), expected_grads)
    assert agreement.min_cosine >= COSINE_TOLERANCE, (
        f"worst gradient {agreement.worst}: {agreement.min_cosine}"
    )

    torch_learner.set_learning_rate(settings.learning_rate)
    mlx_learner.set_learning_rate(settings.learning_rate)
    torch_loss2 = minibatch_loss(
        torch_module, agent, torch_learner, torch_batch, targets, settings
    )
    torch_learner.step(torch_loss2, settings.max_grad_norm)
    mlx_learner.step(mlx_loss, settings.max_grad_norm)
    expected_after = _mlx_names(torch_learner.parameters())
    actual_after = mlx_learner.parameters()
    for name, value in actual_after.items():
        assert (
            float(np.abs(value - expected_after[name]).max())
            <= STEP_PARAMETER_TOLERANCE
        ), name


def test_mlx_gru_reuses_only_stable_records_in_the_same_lifetime() -> None:
    space, raw = chunk_input()
    capacities = tuple(space.shapes[key][0] for key in MEMORY_FIELDS)
    store = MemoryStore(capacities)
    prefix = store.capture(raw, 0, PrefixIdentity("game", 0, "root"))
    policy = (
        resolve("mlx")
        .runtime.create_policy(
            space,
            ModelConfig(
                hidden_dim=16,
                world=managym.WORLD_SETUP,
                decision_memory="gru",
                decision_memory_summaries=4,
                policy_film=True,
            ),
        )
        .to("cpu")
    )
    policy.attention.memory_gate = mx.array(0.5)
    served = layout(backend="mlx", bucketed=True, live_tokens=True)
    with policy.inference_scope(layout=served) as scope:
        for history, expected_records in (
            (prefix, 65),
            (prefix, 1),
            (replace(prefix, native_epoch=2), 65),
            (replace(prefix, identity=PrefixIdentity("fork", 1, "branch")), 65),
        ):
            selected = ObservationSelection(
                raw.space, raw.coordinates, RetainedMemory((history,), capacities)
            )
            prepared = scope.prepare(selected)
            assert prepared.memory is not None
            assert len(prepared.memory.numbers) == expected_records
            actual = policy.evaluate(prepared)
            dense = policy.evaluate(policy.prepare(raw, layout=served))
            for value, expected in zip(actual, dense, strict=True):
                np.testing.assert_allclose(
                    value, expected, rtol=0, atol=LOGIT_TOLERANCE
                )
        assert len(scope.memory.nodes) == 64
    with pytest.raises(RuntimeError, match="closed"):
        policy.evaluate(prepared)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_mlx_live_self_play_branches_from_control_and_trains_memory(
    tmp_path: Path,
    baseline_model: ModelConfig,
    device: str,
) -> None:
    backend = resolve("mlx", precision="float32")
    torch.manual_seed(11)
    observation = ObservationConfig(
        max_decision_records=128,
        max_decision_members=2048,
        max_decision_reference_details=8192,
        max_decision_references=512,
    )
    space = ObservationSpace(observation)
    trunk = ActorCritic(space, baseline_model, readings=legacy_readings(space))
    start = tmp_path / "control.safetensors"
    save_checkpoint(trunk, space, start, player_configs=lesson_match().to_rust())
    control, _ = backend.load_policy(start)
    config = baseline_model.model_copy(update={"decision_memory": "gru"})
    arm = backend.runtime.create_policy(space, config, pretrained=control)
    assert arm.readings == control.readings
    assert all(v == 0 for v in arm.memory_gates().values())
    weights = flat_numpy(arm.parameters())
    for name, value in flat_numpy(control.parameters()).items():
        np.testing.assert_array_equal(weights[name], value)

    settings = gray_ogre_self_play(horizon=1).model_copy(
        update={
            "pretrained": start,
            "observation": observation,
            "model": config,
            "device": device,
            "match": lesson_match().config,
            "batch_closure": "exact-quota",
            "learning_seats": "one",
            "collection_rows": 1,
            "bootstrap_rows": 1,
            "learner_rows": 4,
            "transitions": 8,
        }
    )
    result = fresh_iteration(
        settings, backend=backend, seed=11, out=tmp_path / "trained"
    )
    assert result.counts.updates == 1 and result.counts.optimizer_updates > 0
    assert any(v != 0 for v in result.raw.memory_gates().values())
    restored, _ = backend.load_policy(result.checkpoint)
    assert restored.memory_gates() == result.raw.memory_gates()


@pytest.mark.parametrize("world", [None, managym.WORLD_SETUP])
def test_hashed_records_match_torch_with_a_live_shared_effect(
    world: str | None,
) -> None:
    torch.manual_seed(23)
    env = kellan_upgrade_root()
    space = ObservationSpace()
    obs = env.observation_for_player(env.current_agent_index())
    assert (observation_arrays(space, obs)["effect_details"][..., 0] >= 11).any()
    rows = encode_policy_batch(space, [obs])
    config = ModelConfig(hidden_dim=16, world=world, record_vocabulary="hashed")
    reference = ActorCritic(space, config)
    with torch.no_grad():
        # A fresh policy's zero residuals would hide a wrong record embedding.
        for parameter in (
            reference.facts.output.weight,
            reference.shared_effects.reducer.output.weight,
        ):
            parameter.normal_(std=0.1)
    policy = assemble(policy_weights(reference))
    for actual, expected in zip(
        policy.evaluate(policy.prepare(rows)),
        reference.evaluate(reference.prepare(rows)),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=LOGIT_TOLERANCE)


def test_fresh_attention_readout_preserves_shared_initial_weights(
    baseline_model: ModelConfig,
) -> None:
    backend = resolve("mlx")
    space = ObservationSpace()
    with backend.seeded_inference(31, cpu_only=True):
        masked = backend.runtime.create_policy(space, baseline_model)
    with backend.seeded_inference(31, cpu_only=True):
        readout = backend.runtime.create_policy(
            space,
            baseline_model.model_copy(
                update={"value_aggregation": "attention_readout"}
            ),
        )
    expected = flat_numpy(masked.parameters())
    actual = flat_numpy(readout.parameters())
    assert set(actual) - set(expected) == {
        f"value_readout.{key}"
        for key, _ in tree_flatten(readout.value_readout.parameters())
    }
    for name, initial in expected.items():
        np.testing.assert_array_equal(actual[name], initial, err_msg=name)


def test_mlx_wdl_loss_keeps_the_normalizer_for_large_equal_logits() -> None:
    logits = mx.full((1, 3), 1e8)
    targets = mx.array([[0.5, 0.25, 0.25]])
    loss = mlx_backend.rl.categorical_value_loss(logits, targets)
    np.testing.assert_allclose(to_numpy(loss), [np.log(3)], atol=1e-6)


def test_mlx_advantage_selection_preserves_ties_and_row_order() -> None:
    advantages = mx.array([0.0, -2.0, 3.0, 2.0])
    rl = mlx_backend.rl
    assert rl.magnitude_quantile(advantages, 0.5) == 2.0
    assert rl.selected_rows(advantages, 0.5, 1.0).tolist() == [2, 1]
    assert rl.selected_rows(advantages, 0.5, 1.0, kind="quantile").tolist() == [1, 2, 3]
    assert rl.selected_moves(advantages, 0.5, 2.5).tolist() == [
        False,
        False,
        True,
        False,
    ]


def test_collected_wdl_probabilities_train_one_damped_update(
    baseline_model: ModelConfig,
) -> None:
    config = baseline_model.model_copy(update={"value_kind": "categorical_wdl"})
    torch.manual_seed(17)
    reference = ActorCritic(ObservationSpace(), config)
    policy = assemble(policy_weights(reference))
    batch = self_play_batch(
        policy, lesson_match(), MLXCollectionSession(device="mps", seed=17), 4
    )
    obs = batch.observations(np.arange(batch.actions.size)).observation
    prepared = reference.prepare(obs)
    with torch.no_grad():
        _, logits = reference.forward_distribution(
            torch_module.arrays.on_device(prepared, "cpu")
        )
    expected = logits.softmax(-1).numpy()
    assert batch.outcome_probabilities is not None
    np.testing.assert_allclose(
        batch.outcome_probabilities.reshape(-1, 3), expected, atol=LOGIT_TOLERANCE
    )
    np.testing.assert_allclose(
        batch.values.ravel(), expected[:, 2] - expected[:, 0], atol=LOGIT_TOLERANCE
    )
    assert policy.value_semantic == "signed_outcome"
    np.testing.assert_allclose(
        policy.win_probabilities(policy.prepare(obs)),
        reference.win_probabilities(prepared),
        atol=LOGIT_TOLERANCE,
    )
    learning = DampedPolicyLearning(
        gradient="damped_policy", min_advantage=0, advantage_quantile=0
    )
    size = batch.actions.size
    mlx_update = update_damped_iteration(
        mlx_backend, MLXLearner(policy, minibatch_rows=size), batch, learning, 1
    )
    torch_update = update_damped_iteration(
        torch_module,
        TorchLearner(reference, "cpu", minibatch_rows=size),
        batch,
        learning,
        1,
    )
    assert mlx_update["critic_exposures"] == torch_update["critic_exposures"] == size
    assert mlx_update["value_loss"] == pytest.approx(
        torch_update["value_loss"], rel=LOSS_TOLERANCE
    )


def test_gray_ogre_ppo_matches_torch_on_one_clipped_step() -> None:
    torch.manual_seed(17)
    settings = gray_ogre_self_play(horizon=1)
    space = ObservationSpace(settings.observation)
    reference = ActorCritic(space, settings.model)
    batch = self_play_batch(
        reference,
        Match(settings.match),
        TorchCollectionSession(device="cpu", seed=17),
        6,
    )
    # Exercise both loss terms and distinct actor/critic denominators on a
    # short nonterminal rollout, independently of when the first game ends.
    batch = replace(
        batch,
        rewards=np.linspace(-1, 1, batch.actions.size, dtype=np.float32).reshape(
            batch.actions.shape
        ),
    )
    learning = settings.learning.model_copy(
        update={"filter_scope": "actor", "max_grad_norm": 0.01}
    )
    size = batch.actions.size
    policy = assemble(policy_weights(reference))
    rows = batch.observations(np.arange(size)).observation
    for actual, expected in zip(
        policy.evaluate(policy.prepare(rows)),
        reference.evaluate(reference.prepare(rows)),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=LOGIT_TOLERANCE)
    torch_learner = TorchLearner(reference, "cpu", minibatch_rows=size)
    mlx_learner = MLXLearner(policy, minibatch_rows=size, execution_rows=2)
    expected = update_iteration(
        torch_module, torch_learner, batch, learning, 0, np.random.default_rng(13)
    )
    actual = update_iteration(
        mlx_backend, mlx_learner, batch, learning, 0, np.random.default_rng(13)
    )

    assert actual.keys() == expected.keys()
    assert actual["numerical"].keys() == expected["numerical"].keys()
    for key in ("module_parameter_norm", "module_gradient_norm"):
        assert actual["numerical"][key].keys() == expected["numerical"][key].keys()
    assert actual["numerical"]["module_parameter_norm"] == pytest.approx(
        expected["numerical"]["module_parameter_norm"]
    )
    assert (
        actual["numerical"]["optimizer_steps"]
        == expected["numerical"]["optimizer_steps"]
        == 1
    )
    assert (
        0
        < actual["actor_exposures"]
        == expected["actor_exposures"]
        < actual["critic_exposures"]
        == size
    )
    assert expected["gradient_norm"] > learning.max_grad_norm
    for key in ("gradient_norm", "loss", "value_loss", "policy_loss"):
        assert actual[key] == pytest.approx(
            expected[key], rel=LOSS_TOLERANCE, abs=1e-6
        ), key

    # Adam's first moment after one step is proportional to the complete
    # clipped gradient, including every execution chunk.
    moments = {
        name: state["exp_avg"].numpy()
        if (state := torch_learner.optimizer.state.get(param))
        else np.zeros(tuple(param.shape), np.float32)
        for name, param in reference.named_parameters()
    }
    mlx_moments = {
        key.removesuffix(".m"): value
        for key, value in flat_numpy(mlx_learner.optimizer.state).items()
        if key.endswith(".m")
    }
    agreement = gradient_agreement(mlx_moments, _mlx_names(moments))
    assert agreement.min_cosine >= COSINE_TOLERANCE, agreement.worst
    after = mlx_learner.parameters()
    for name, value in _mlx_names(torch_learner.parameters()).items():
        np.testing.assert_allclose(
            after[name], value, rtol=0, atol=STEP_PARAMETER_TOLERANCE, err_msg=name
        )


@pytest.mark.parametrize("bucketed", [False, True])
def test_mlx_learner_encodes_only_referenced_catalog_programs(
    baseline_model: ModelConfig, monkeypatch: pytest.MonkeyPatch, bucketed: bool
) -> None:
    space = ObservationSpace()
    policy = resolve("mlx").runtime.create_policy(space, baseline_model)
    rows = layout(backend="mlx", bucketed=bucketed)
    env = managym.Env(seed=7)
    env.reset(lesson_match().to_rust())
    inputs = encode_policy_batch(
        space, [env.observation_for_player(env.current_agent_index())]
    )
    batch = policy.prepare(inputs, layout=rows)
    inference = policy.prepare(inputs, inference=True, layout=rows)
    assert batch.programs is not None and inference.programs is not None
    assert 0 < len(batch.programs.rows) < len(inference.programs.rows)

    # Count actual GRU sequences so ignoring the prepared subset fails even
    # when the unused full-catalog outputs produce the same logits.
    sequences: list[int] = []
    run = PackedGRU.run

    def counted(
        gru: PackedGRU,
        table: mx.array,
        rows: mx.array,
        sizes: Sequence[int],
        state: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        assert policy.semantic_cards is not None
        if gru is policy.semantic_cards.encoder:
            sequences.append(sizes[0])
        return run(gru, table, rows, sizes, state)

    monkeypatch.setattr(PackedGRU, "run", counted)
    actual = policy.evaluate(batch)
    expected = policy.evaluate(replace(batch, programs=inference.programs))
    assert sequences == [len(batch.programs.rows), len(inference.programs.rows)]
    for selected, full in zip(actual, expected, strict=True):
        np.testing.assert_allclose(selected, full, rtol=1e-5, atol=1e-6)


def test_bfloat16_host_arrays_widen_to_float32() -> None:
    widened = to_numpy(mx.array([1.25, -0.5], dtype=mx.bfloat16))
    assert widened.dtype == np.float32
    np.testing.assert_array_equal(widened, [1.25, -0.5])


def test_mlx_selection_draw_uses_reported_logits_and_private_seed(
    baseline_model: ModelConfig,
) -> None:
    backend = resolve("mlx", precision="bfloat16")
    space = ObservationSpace()
    policy = backend.runtime.create_policy(space, baseline_model)
    env = managym.Env(seed=7)
    env.reset(lesson_match().to_rust())
    obs = managym.encode_observation_batch(
        [env.observation_for_player(env.current_agent_index())], space.layout
    )
    logits, values = policy.evaluate(policy.prepare(obs, inference=True))
    scores = mx.array(logits[0])
    predictor = backend.collection.SelectionPredictor(policy, seed=17)
    key = mx.random.key(17)
    for _ in range(2):
        key, draw = mx.random.split(key)
        result = predictor.predict(obs)
        assert result.action == int(mx.random.categorical(scores, key=draw))
        assert result.value == float(values[0])
        np.testing.assert_array_equal(
            result.probabilities, to_numpy(mx.softmax(scores))
        )


@pytest.mark.parametrize("recipe", ["baseline", "elemental"])
def test_mlx_fresh_recipe_exports_both_live_policies(
    tmp_path: Path, recipe: str
) -> None:
    mlx = resolve("mlx", precision="float32")
    torch_backend = resolve("torch")
    settings = (
        baseline.settings(baseline.BaselineConfig(device="mps"))
        if recipe == "baseline"
        else elemental.settings(elemental.ElementalConfig(device="mps", streams=2))
    ).model_copy(
        update={
            "streams": 2,
            "games_per_stream": 1,
            "transitions": 1,
        }
    )
    seed = 19
    initial, initial_ema = create(settings, seed=seed, backend=mlx)
    assert initial_ema is not None
    starting = initial.parameters()
    for name, value in flat_numpy(initial_ema.parameters()).items():
        np.testing.assert_array_equal(value, starting[name])
    for name, value in initial.agent.buffers().items():
        np.testing.assert_array_equal(initial_ema.buffers()[name], value)

    result = fresh_iteration(settings, backend=mlx, seed=seed, out=tmp_path / recipe)
    assert result.counts.updates == 1 and result.counts.games == 2
    assert result.counts.optimizer_updates > 0
    assert result.counts.environment_decisions == result.counts.learner_transitions > 0
    assert result.checkpoint.name == "00000001-ema.safetensors"
    assert result.ema is not None
    decay = settings.learning.ema
    raw, ema = flat_numpy(result.raw.parameters()), flat_numpy(result.ema.parameters())
    assert any(not np.array_equal(raw[name], value) for name, value in starting.items())
    for name, value in starting.items():
        np.testing.assert_allclose(
            ema[name],
            value * decay + raw[name] * (1 - decay),
            atol=1e-7,
            rtol=1e-7,
            err_msg=name,
        )

    env = managym.Env(seed=7)
    env.reset(Match(settings.match).to_rust())
    obs = encode_policy_batch(
        result.raw.observation_space,
        [env.observation_for_player(env.current_agent_index())],
    )
    legal = (
        np.arange(obs.layout.shapes["actions"][0])
        < np.asarray(obs.action_counts)[:, None]
    )
    for label, source in (("raw", result.raw), ("ema", result.ema)):
        saved = result.checkpoint.with_name(f"00000001-{label}.safetensors")
        record = mlx.metadata(saved)["bc"]
        assert (
            record["counts"] == result.counts.coordinates()
            and record["weights"] == label
        )
        expected_logits, expected_values = source.evaluate(
            source.prepare(obs, inference=True)
        )
        canonical = canonical_from_mlx(flat_numpy(source.parameters()))
        stored = mlx.read_policy(str(saved))
        assert canonical.keys() == stored.parameters.keys()
        for name, value in stored.parameters.items():
            np.testing.assert_array_equal(value, canonical[name])
        for reader in (mlx, torch_backend):
            loaded, _ = reader.load_policy(saved)
            logits, values = loaded.evaluate(loaded.prepare(obs, inference=True))
            np.testing.assert_allclose(
                logits[legal], expected_logits[legal], atol=1e-4, rtol=0
            )
            np.testing.assert_allclose(values, expected_values, atol=1e-4, rtol=0)

    if recipe == "elemental":
        (ledger,) = (tmp_path / recipe / "game-attempts").glob("*.jsonl")
        matchups = [
            json.loads(line)["attempt"]["matchup"]
            for line in ledger.read_text().splitlines()
        ]
        assert len(matchups) == 2
        roster = {player.name for player in elemental_roster(Match(settings.match))}
        pairs = {(m["hero"], m["villain"]) for m in matchups}
        assert len(pairs) == 2 and all(set(pair) <= roster for pair in pairs)
        return
    saved = result.checkpoint
    cases, _, findings = collect_choices(
        tmp_path / "choices", 4000, time.perf_counter() + 30, closest=True
    )
    assert not findings and cases
    snapshot_mlx = inspect_policy(saved, cases[:2], updates=1, backend=mlx)
    snapshot_torch = inspect_policy(saved, cases[:2], updates=1, backend=torch_backend)
    assert snapshot_mlx.checkpoint_sha256 == snapshot_torch.checkpoint_sha256
    assert snapshot_mlx.maximum_invariance_error <= 1e-4
    for mlx_choice, torch_choice in zip(
        snapshot_mlx.choices, snapshot_torch.choices, strict=True
    ):
        assert mlx_choice.case == torch_choice.case
        assert mlx_choice.log_odds == pytest.approx(torch_choice.log_odds, abs=1e-4)
        assert mlx_choice.value == pytest.approx(torch_choice.value, abs=1e-4)


def test_mlx_filtered_iteration_advances_ema_and_invalidates_cached_programs(
    baseline_model: ModelConfig,
) -> None:
    backend = resolve("mlx")
    settings = baseline.settings(baseline.BaselineConfig(device="mps")).model_copy(
        update={"model": baseline_model}
    )
    settings = settings.model_copy(
        update={
            "learning": settings.learning.model_copy(
                update={"ema": 0.75, "min_advantage": 100.0}
            )
        }
    )
    learner, ema = create(settings, seed=21, backend=backend)
    assert ema is not None
    batch = self_play_batch(
        learner.agent,
        lesson_match(),
        backend.collection.CollectionSession(device="mps", seed=21),
        2,
    )
    # Make the two catalogs differ, as they would after an earlier optimizer step.
    ema.eval()
    ema.cache_programs()
    initial = ema.semantic_cards.token_embedding.weight
    learner.agent.semantic_cards.token_embedding.weight = initial + 0.25
    diagnostics = learn(
        settings,
        learner,
        ema,
        Counts(),
        batch,
        np.random.default_rng(3),
        backend=backend,
    )
    assert diagnostics["numerical"]["optimizer_steps"] == 0
    np.testing.assert_allclose(
        np.asarray(ema.semantic_cards.token_embedding.weight),
        np.asarray(initial + 0.0625),
        atol=1e-6,
    )
    assert ema._static.program_cache is None
    obs = batch.observations(np.array([0, 1])).observation
    prepared = ema.prepare(obs)
    actual = ema.evaluate(prepared)
    ema.clear_cache()
    for observed, expected in zip(actual, ema.evaluate(prepared), strict=True):
        np.testing.assert_array_equal(observed, expected)


def test_configured_mlx_precision_and_device_scope(baseline_model: ModelConfig) -> None:
    backend = resolve("mlx", precision="bfloat16")
    settings = baseline.settings(baseline.BaselineConfig(device="cpu")).model_copy(
        update={"model": baseline_model}
    )
    before = mx.default_device()
    with pytest.raises(ValueError, match="differs from MLX policy precision"):
        with device_settings(settings, backend=backend):
            assert mx.default_device() == mx.cpu
            create(settings, seed=7, backend=backend)
    assert mx.default_device() == before
    agent = backend.runtime.create_policy(
        ObservationSpace(settings.observation), settings.model
    )
    assert agent.precision == "bfloat16"


@pytest.mark.parametrize("exceptional", [False, True])
def test_mlx_seeded_diagnostics_restore_outer_random_stream(exceptional: bool) -> None:
    backend = resolve("mlx")
    backend.seed(71)
    mx.random.uniform().item()
    expected = mx.random.uniform().item()
    backend.seed(71)
    mx.random.uniform().item()
    try:
        with backend.seeded_inference(21, cpu_only=True):
            mx.random.uniform().item()
            if exceptional:
                raise LookupError
    except LookupError:
        assert exceptional
    assert mx.random.uniform().item() == expected


def test_mlx_inference_catalog_cache_follows_device_and_precision() -> None:
    space = ObservationSpace()
    source = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=8,
            num_attention_heads=2,
            world=managym.WORLD_SETUP,
        ),
    )
    policy = assemble(policy_weights(source), precision="float32").to("gpu")
    policy.prepare_inference()
    assert not policy.training
    cached = policy._static.program_cache
    assert cached is not None
    policy.to("gpu")
    assert policy._static.program_cache is cached

    policy.clear_cache()
    assert policy._static.program_cache is None
    policy.prepare_inference()
    policy.to("cpu")
    assert policy._static.program_cache is None
    policy.to("gpu").prepare_inference()
    policy.set_precision("bfloat16")
    assert policy._static.program_cache is None
    policy.prepare_inference()
    assert policy._static.program_cache is not None
    with pytest.raises(ValueError, match="change precision outside"):
        policy.set_precision("float32")


def test_prepared_batch_refuses_another_configuration(tmp_path: Path) -> None:
    _, target, _ = _converted(tmp_path)
    policy, space = resolve("mlx").load_policy(str(target))
    env = managym.Env(seed=7)
    env.reset(Match().to_rust())
    batch = policy.prepare(
        encode_policy_batch(
            space, [env.observation_for_player(env.current_agent_index())]
        )
    )
    with pytest.raises(ValueError, match="another policy configuration"):
        policy(replace(batch, binding="another model"))


@pytest.mark.parametrize("cache_catalog", [False, True])
def test_mlx_policy_serves_and_samples_through_the_shared_interface(
    tmp_path: Path, cache_catalog: bool
) -> None:
    _, target, _ = _converted(tmp_path)
    policy, space = resolve("mlx").load_policy(str(target))
    policy.to("cpu")
    assert not policy.training
    env = managym.Env(seed=7)
    env.reset(Match().to_rust())
    inputs = encode_policy_batch(
        space, [env.observation_for_player(env.current_agent_index())]
    )
    legal = (
        np.arange(space.config.max_actions) < np.asarray(inputs.action_counts)[:, None]
    )
    batch = policy.prepare(inputs, inference=True)
    logits, values = policy.evaluate(batch)
    assert policy.device_type == "cpu"
    assert policy.parameter_count > 0
    assert policy.resident_bytes > 4 * policy.parameter_count
    assert policy.world_binding
    np.testing.assert_allclose(
        policy.win_probabilities(batch), 1 / (1 + np.exp(-values)), atol=1e-7
    )
    with policy.inference_scope(cache_catalog=cache_catalog) as scope:
        result = scope.infer(inputs)
        np.testing.assert_array_equal(result.logits, logits)
        assert (policy._static.program_cache is not None) == cache_catalog
        assert result.transfers == 0
        assert result.transfer_bytes == 0
        action = policy.sample_rows(result.logits, legal, [13], False)
        assert action == policy.sample_rows(logits, legal, [13], False)
        assert legal[0, action[0]]
        assert (
            policy.sample(batch, deterministic=True).tolist()
            == logits.argmax(-1).tolist()
        )
    with pytest.raises(RuntimeError, match="closed"):
        scope.infer(inputs)
    with policy.inference_scope() as changed:
        policy.player_embedding.projection.layers[0].weight = (
            policy.player_embedding.projection.layers[0].weight + 1
        )
        with pytest.raises(RuntimeError, match="changed"):
            changed.infer(inputs)


def test_mlx_inference_scope_serves_without_enter_and_closes_once(
    tmp_path: Path,
) -> None:
    _, path, _ = _converted(tmp_path)
    policy, space = resolve("mlx").load_policy(path)
    policy.train()
    scope = policy.inference_scope()
    try:
        assert not policy.training
        scope.infer(_played(space, 1))
        assert policy._static.program_cache is not None
        policy.train()
        with pytest.raises(RuntimeError, match="inference policy changed"):
            scope.cache_programs()
    finally:
        scope.__exit__(None, None, None)
    assert policy.training
    assert policy._static.program_cache is None

    policy.eval()
    scope.__exit__(None, None, None)
    assert not policy.training


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_mlx_catalog_cache_requires_eval_and_rejects_changed_weights(
    tmp_path: Path, precision: Precision
) -> None:
    _, path, _ = _converted(tmp_path)
    policy, space = resolve("mlx", precision=precision).load_policy(path)
    policy.train()
    with pytest.raises(RuntimeError, match="cache_programs requires evaluation mode"):
        policy.cache_programs()
    policy.eval()
    with policy.forward_precision():
        policy.cache_programs()
    prepared = policy.prepare(_played(space, 1), inference=True)
    policy.evaluate(prepared)

    layer = policy.semantic_cards.token_embedding
    for _ in range(2):
        layer.weight = layer.weight + 0.25
        mx.eval(layer.weight)
        with pytest.raises(RuntimeError, match="cached inference policy changed"):
            policy.evaluate(prepared)
    policy.clear_cache()
    policy.evaluate(prepared)


def test_mlx_scope_rejects_a_changed_observation_binding(tmp_path: Path) -> None:
    _, _, agent = _converted(tmp_path)
    policy = assemble(policy_weights(agent))
    space = policy.observation_space
    env = managym.Env(seed=7)
    env.reset(Match().to_rust())
    obs = encode_policy_batch(
        space, [env.observation_for_player(env.current_agent_index())]
    )
    served = layout(backend="mlx", bucketed=True)
    with policy.inference_scope(layout=served) as scope:
        prepared = scope.prepare(obs)
        space.config.max_facts = 8
        with pytest.raises(
            RuntimeError, match="inference policy changed within its scope"
        ):
            scope.prepare(obs)
    with pytest.raises(
        ValueError, match="prepared batch belongs to another policy configuration"
    ):
        policy.evaluate(prepared)


def test_mlx_inference_checks_master_and_cast_weights(tmp_path: Path) -> None:
    _, target, _ = _converted(tmp_path)
    policy, _ = resolve("mlx", precision="bfloat16").load_policy(target)
    assert not policy.training
    policy.train()
    with policy.inference_scope() as scope:
        assert not policy.training
        with policy.forward_precision():
            with pytest.raises(RuntimeError, match="master weights"):
                policy.inference_scope()
            with policy.forward_precision():
                scope.cache_programs()
            layer = policy.player_embedding.projection.layers[0]
            layer.weight = layer.weight + 1
            with pytest.raises(RuntimeError, match="changed"):
                scope.cache_programs()
        scope.cache_programs()
        policy.set_precision("float32")
        with pytest.raises(RuntimeError, match="changed"):
            scope.cache_programs()
    assert policy.training

    policy.set_precision("bfloat16")
    with policy.inference_scope() as scope:
        layer.weight = layer.weight + 1
        with policy.forward_precision(), pytest.raises(RuntimeError, match="changed"):
            scope.cache_programs()


type LearnerTerms = tuple[np.ndarray, np.ndarray, float, ParameterArrays]


def _played(space: ObservationSpace, rows: int) -> managym.ObservationBatch:
    """`rows` decisions of seeded random play, across as many games as it takes."""
    env = managym.Env(seed=7)
    env.reset(Match().to_rust())
    rng = np.random.default_rng(7)
    observations = []
    while len(observations) < rows:
        obs = env.observation_for_player(env.current_agent_index())
        observations.append(obs)
        _, _, terminated, truncated, _ = env.step(
            int(rng.integers(len(obs.action_space.actions)))
        )
        if terminated or truncated:
            env.reset(Match().to_rust())
    return encode_policy_batch(space, observations)


def _learner_terms(
    policy: MLXActorCritic, prepared: Prepared[np.ndarray], returns: np.ndarray
) -> LearnerTerms:
    """Two-action logits, values, loss and unclipped gradients of one minibatch
    whose behaviour policy is uniform over its legal actions."""
    rows = len(returns)
    logits, values = policy.evaluate(prepared)
    legal = prepared.legal
    uniform = legal / legal.sum(-1, keepdims=True)
    targets = Targets(
        np.zeros(rows, np.int64),
        returns,
        np.ones(rows, np.float32),
        np.ones(rows, bool),
        np.where(legal, np.log(uniform, where=legal), -np.inf).astype(np.float32),
        uniform.astype(np.float32),
    )
    learner = MLXLearner(policy, minibatch_rows=rows)
    settings = Settings(1e-4, 0.2, 0.1, 0.05, 0.3)
    loss = minibatch_loss(mlx_backend, policy, learner, prepared, targets, settings)
    return logits[:, :2], values, float(loss), learner.gradients(loss)


def test_switched_attention_matches_torch_cpu_autocast_in_bfloat16(
    baseline_model: ModelConfig,
) -> None:
    config = baseline_model.model_copy(
        update={"attention_qk_norm": True, "attention_exclusive": True}
    )
    space = ObservationSpace()
    obs = _played(space, 6)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        reference = ActorCritic(space, config).eval()
    policy = assemble(policy_weights(reference), precision="bfloat16").eval()
    torch_input = device_input(reference, obs)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        expected_logits, expected_values = reference(torch_input)
    logits, values = policy.evaluate(policy.prepare(obs))
    legal = torch_input.legal.numpy()
    tolerance = TOLERANCES["bfloat16"]
    np.testing.assert_allclose(
        logits[legal],
        expected_logits.float().numpy()[legal],
        atol=tolerance.logits,
        rtol=0,
    )
    np.testing.assert_allclose(
        values, expected_values.float().numpy(), atol=tolerance.values, rtol=0
    )


def _assert_terms_close(expected: LearnerTerms, actual: LearnerTerms) -> None:
    for a, b in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6)
    assert actual[3].keys() == expected[3].keys()
    for key in expected[3]:
        np.testing.assert_allclose(
            actual[3][key], expected[3][key], atol=2e-6, err_msg=key
        )


def test_bucket_trim_preserves_mlx_logits_values_and_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grouped attention restores interleaved rows of unequal live lengths;
    compact fact routes reach the same objects as padded ones."""

    _, _, agent = _converted(tmp_path)
    space = agent.observation_space
    pool = ObservationSelection(
        space,
        tuple((batch, row) for batch in [_played(space, 64)] for row in range(64)),
    )
    live = sum(
        pool.project(f"{key}_valid").sum(1)
        for key in (
            "agent_player",
            "opponent_player",
            "agent_cards",
            "opponent_cards",
            "agent_permanents",
            "opponent_permanents",
            "stack",
        )
    )
    # Four distinct lengths in the order longest, shortest, second, third put
    # nonadjacent rows in both attention groups.
    by_length = {int(length): row for row, length in enumerate(live)}
    lengths = sorted(by_length)
    assert len(lengths) >= 4, lengths
    chosen = [lengths[-1], lengths[0], lengths[-2], lengths[1]]
    obs = pool.select(np.array([by_length[length] for length in chosen]))
    checkpoint = policy_weights(agent)
    widths: list[int] = []
    table_widths: list[int] = []
    attend_objects = ObjectAttention.__call__

    def record_width(
        layer: ObjectAttention, objects: mx.array, *args: mx.array
    ) -> mx.array:
        widths.append(objects.shape[1])
        return attend_objects(layer, objects, *args)

    monkeypatch.setattr(ObjectAttention, "__call__", record_width)
    returns = np.array([1, -1, -0.5, 0.75], np.float32)
    expected_logits, expected_values = agent.evaluate(agent.prepare(obs))
    results = []
    for bucketed in (False, True):
        policy = assemble(checkpoint)
        rows = layout(backend="mlx", bucketed=bucketed)
        prepared = policy.prepare(obs, layout=rows)
        assert (prepared.bucket_needs is not None) == bucketed
        assert (
            prepared.agent_cards.shape[1] < space.shapes["agent_cards"][0]
        ) == bucketed
        assert prepared.is_agent.shape == prepared.validity.shape
        # Learner rows can reuse the measured extents from admission.
        needs = policy.check_observation(obs, layout=rows)
        np.testing.assert_equal(
            asdict(prepared),
            asdict(policy.prepare_admitted(obs, layout=rows, needs=needs)),
        )
        assert prepared.facts.compact == bucketed
        table_widths.append(prepared.validity.shape[1])
        widths.clear()
        results.append(_learner_terms(policy, prepared, returns))
        if bucketed:
            assert len(set(widths)) == 2
            assert max(widths) < prepared.validity.shape[1]
        else:
            assert set(widths) == {prepared.validity.shape[1]}
        np.testing.assert_allclose(
            results[-1][0], expected_logits[:, :2], atol=LOGIT_TOLERANCE
        )
        np.testing.assert_allclose(
            results[-1][1], expected_values, atol=LOGIT_TOLERANCE
        )
    logits, values = results[1][:2]
    # Inference and single-length batches keep the cheaper single attention call.
    widths.clear()
    infer_logits, infer_values = policy.evaluate(
        policy.prepare(obs, inference=True, layout=rows)
    )
    assert len(set(widths)) == 1
    np.testing.assert_allclose(infer_logits[:, :2], logits[:, :2], atol=2e-6)
    np.testing.assert_allclose(infer_values, values, atol=2e-6)
    for identical_rows in ([0], [0, 0]):
        widths.clear()
        same = obs.select(np.array(identical_rows))
        same_logits, same_values = policy.evaluate(policy.prepare(same, layout=rows))
        assert len(set(widths)) == 1
        np.testing.assert_allclose(
            same_logits[:, :2], logits[identical_rows, :2], atol=2e-6
        )
        np.testing.assert_allclose(same_values, values[identical_rows], atol=2e-6)

    # Odd batches still split into two groups.
    widths.clear()
    odd_rows = [0, 1, 2]
    odd_logits, odd_values = policy.evaluate(
        policy.prepare(obs.select(np.array(odd_rows)), layout=rows)
    )
    assert len(set(widths)) == 2
    np.testing.assert_allclose(odd_logits[:, :2], logits[odd_rows, :2], atol=2e-6)
    np.testing.assert_allclose(odd_values, values[odd_rows], atol=2e-6)

    padded_width, bucket_width = table_widths
    assert bucket_width < padded_width
    _assert_terms_close(*results)


@pytest.mark.parametrize(("rows", "groups"), [(64, 2), (192, 3), (256, 4)])
def test_large_bucketed_batches_pack_more_attention_groups(
    tmp_path: Path, rows: int, groups: int
) -> None:
    """Large batches pack more, shorter attention groups with unchanged outputs."""

    _, _, agent = _converted(tmp_path)
    space = agent.observation_space
    # Random play gives boards of many sizes.
    obs = _played(space, rows)
    rng = np.random.default_rng(7)
    returns = rng.uniform(-1, 1, rows).astype(np.float32)
    checkpoint = policy_weights(agent)
    results = []
    for bucketed in (False, True):
        policy = assemble(checkpoint)
        prepared = policy.prepare(obs, layout=layout(backend="mlx", bucketed=bucketed))
        packed = prepared.packed_attention
        if bucketed:
            assert packed is not None and len(packed.groups) == groups
            widths = [group.shape[1] for group in packed.groups]
            assert widths == sorted(widths) and len(set(widths)) == groups
        else:
            assert packed is None
        results.append(_learner_terms(policy, prepared, returns))
    _assert_terms_close(*results)


def test_mixed_precision_preserves_master_updates(tmp_path: Path) -> None:
    """Half forwards preserve small updates in float32 masters and Adam state."""
    precision: Precision = "bfloat16"

    _, _, agent = _converted(tmp_path)
    space = agent.observation_space
    env = managym.Env(seed=7)
    env.reset(Match().to_rust())
    first = env.observation_for_player(env.current_agent_index())
    env.step(0)
    obs = encode_policy_batch(
        space, [first, env.observation_for_player(env.current_agent_index())]
    )
    policy = assemble(policy_weights(agent))
    assert policy.precision == "float32"
    learner = MLXLearner(policy, precision=precision, minibatch_rows=2)
    dtype = precision_dtype(precision)
    assert learner.precision == policy.precision == precision
    batch = policy.prepare(obs)
    settings = Settings(1e-5, 0.2, 0.1, 0.05, 0.01)
    targets = Targets(
        np.zeros(2, np.int64),
        np.array([1, -1], np.float32),
        np.ones(2, np.float32),
        np.ones(2, bool),
        np.where(batch.legal, np.log(0.5), -np.inf).astype(np.float32),
        np.where(batch.legal, 0.5, 0).astype(np.float32),
    )
    with learner.forward_precision():
        assert policy.programs().dtype == dtype
        assert all(p.dtype == dtype for _, p in tree_flatten(policy.parameters()))
    policy.eval()
    policy.cache_programs()
    inference_logits, inference_values = policy.evaluate(batch)
    logits, values = policy.forward_distribution(batch)
    assert logits.dtype == values.dtype == mx.float32
    np.testing.assert_array_equal(inference_logits, np.array(logits))
    np.testing.assert_array_equal(inference_values, np.array(values).reshape(-1))
    before = learner.parameters()
    loss = minibatch_loss(mlx_backend, policy, learner, batch, targets, settings)
    assert loss.dtype == mx.float32 and bool(mx.isfinite(loss))
    gradients = learner.gradients(loss)
    norm = np.sqrt(
        sum(np.square(g.astype(np.float64)).sum() for g in gradients.values())
    )
    assert norm > settings.max_grad_norm
    learner.set_learning_rate(settings.learning_rate)
    with policy.forward_precision(), pytest.raises(ValueError, match="before stepping"):
        learner.step(loss, settings.max_grad_norm)
    learner.step(loss, settings.max_grad_norm)
    after = learner.parameters()
    changed = False
    for name, value in after.items():
        assert value.dtype == np.float32
        grad = gradients[name] * min(1, settings.max_grad_norm / norm)
        expected = before[name] - settings.learning_rate * grad / (np.abs(grad) + 1e-5)
        np.testing.assert_allclose(value, expected, atol=1e-7, rtol=1e-6)
        changed |= bool(np.any(value != before[name]))
    assert changed
    assert all(
        p.dtype == mx.float32
        for _, p in tree_flatten(learner.optimizer.state)
        if isinstance(p, mx.array) and mx.issubdtype(p.dtype, mx.floating)
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (152, "float32"),
        (160, "bfloat16"),
        (384, "bfloat16"),
    ],
)
def test_omitted_precision_follows_the_width_rule(
    width: int, expected: Precision
) -> None:
    """A policy, backend and learner built without a precision run bfloat16
    from the threshold width, with float32 masters and outputs."""

    assert default_precision(width) == expected
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=width,
            num_attention_heads=8,
            world="ur-lessons-vs-gw-allies",
            value_aggregation="masked_mean",
        ),
    )
    weights = policy_weights(agent)
    policy, learner = MLXBackend().load(weights)
    assert policy.precision == learner.precision == expected
    assert all(p.dtype == mx.float32 for _, p in tree_flatten(policy.parameters()))
    assert policy.programs().dtype == precision_dtype(expected)
    # An explicit precision always wins over the width.
    for explicit in ("float32", "bfloat16"):
        assert assemble(weights, precision=explicit).precision == explicit
        assert MLXBackend(explicit).load(weights)[0].precision == explicit


def test_half_policy_loading_and_float32_action_logs(tmp_path: Path) -> None:
    precision: Precision = "bfloat16"

    _, path, _ = _converted(tmp_path)
    policy, _ = resolve("mlx", precision=precision).load_policy(str(path))
    assert policy.precision == precision
    served, _ = MLXBackend(precision=precision).load_policy(str(path))
    assert served.precision == precision
    assert served.programs().dtype == precision_dtype(precision)
    assert policy.programs().dtype == precision_dtype(precision)
    policy.cache_programs()
    policy.set_precision("float32")
    assert policy.programs().dtype == mx.float32
    assert all(p.dtype == mx.float32 for _, p in tree_flatten(policy.parameters()))
    # Torch regimes spell "bf16"; the refusal names MLX's dtype spellings.
    with pytest.raises(ValueError, match="expected one of float32, bfloat16"):
        policy.set_precision("bf16")  # type: ignore[arg-type]

    logits = mx.array(
        [[0.123, 0.124, 20], [-3, 2, 0]], dtype=precision_dtype(precision)
    )
    valid = mx.array([[True, True, False], [True, True, True]])
    logs, partition = policy_logs_and_partition(logits, valid)
    expected = policy_logs(logits.astype(mx.float32), valid)
    assert logs.dtype == mx.float32
    np.testing.assert_array_equal(np.array(logs), np.array(expected))
    expected_partition = mx.logsumexp(
        mx.where(valid, logits.astype(mx.float32), -mx.inf), axis=-1
    )
    np.testing.assert_array_equal(partition, expected_partition)
    actions = mx.array([1, 2])
    selected = action_logs(logs, actions)
    assert selected.dtype == mx.float32
    np.testing.assert_array_equal(np.array(selected), np.array(logs)[[0, 1], [1, 2]])
    np.testing.assert_allclose(np.array(mx.exp(logs).sum(-1)), 1, atol=1e-7)


def test_half_overflow_refuses_update(tmp_path: Path) -> None:

    _, path, _ = _converted(tmp_path)
    policy, _ = resolve("mlx", precision="bfloat16").load_policy(str(path))
    learner = MLXLearner(policy, minibatch_rows=1)
    before = learner.parameters()

    def overflow() -> tuple[mx.array, ...]:
        with learner.forward_precision():
            return (
                policy.semantic_cards.token_embedding.weight.sum() * mx.array(mx.inf),
            )

    loss = learner.loss(overflow)[0]
    health = NumericalHealth(optimizer_steps=0, rejected_steps=0, sampled_steps=0)
    with pytest.raises(NumericalError, match="nonfinite_objective") as caught:
        learner.step(
            loss, 0.1, recorder=OptimizerHealth(health, 1, backend=mlx_backend)
        )
    assert (
        caught.value.health
        == health
        == dict(optimizer_steps=0, rejected_steps=1, sampled_steps=0)
    )
    for key, value in learner.parameters().items():
        np.testing.assert_array_equal(value, before[key])
    assert int(learner.optimizer.step) == 0
