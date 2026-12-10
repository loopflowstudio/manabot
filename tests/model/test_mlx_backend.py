"""Portable Torch policies score the same native decisions on Apple Metal."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from unittest.mock import patch

from etude.checkpoints import CheckpointRef
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import save_checkpoint, save_scene_policy
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.belief import CompatibleDealBeliefModel, encode_belief
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval.agent_loader import load_with_precision, mlx_available
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import file_sha256
from manabot.infra.profiler import Profiler
from manabot.policy.checkpoint import (
    read_container,
    read_metadata,
    read_safetensors,
    write_safetensors,
)
from manabot.policy.inference import InferenceLayout, PolicyEvaluator
from manabot.policy.prepare import V11Prepared
from manabot.scene.checkpoint import read_scene_checkpoint
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneRows
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene
from tests.belief.support import fixture_history, fixture_schema, fixture_space
from tests.fixtures.scene_nodes import enable_messages, reordered_opt_rows
from tests.model.scene_reference import ProgramRanges


@pytest.fixture(autouse=True)
def metal() -> None:
    if not mlx_available():
        pytest.skip("requires Apple Silicon and the MLX extra")


@torch.inference_mode()
@pytest.mark.parametrize(
    "config",
    [
        SceneConfig(30, 5, 2, encoder=encoder, card_frames=frames)
        for encoder in ("transformer", "gru", "separate-gru")
        for frames in (False, True)
    ]
    + [
        SceneConfig(160, 5, 8, card_frames=True),
        SceneConfig(64, 2, 2, program_depth=4, mlp_mult=4),
        SceneConfig(64, 2, 2, program_depth=4, mlp_mult=4, backbone="rmsnorm_swiglu"),
    ],
)
def test_metal_scene_matches_torch_on_native_rows(
    tmp_path: Path,
    config: SceneConfig,
) -> None:
    from manabot.backends.mlx.checkpoint import MLXBackend
    from manabot.backends.mlx.scene_policy import MLXScenePolicy

    torch.manual_seed(609)
    reference = ScenePolicy(**asdict(config)).eval()
    enable_messages(reference)
    rows = reordered_opt_rows(card_frames=config.card_frames).select(slice(0, 3))
    prepared = reference.prepare(rows, inference=True)
    assert len(set(prepared.graph.node_lengths)) == 2
    assert len(set(rows.action_counts)) == 2
    assert (prepared.graph.node_count > 1).any()
    assert prepared.programs.schedule is not None
    expected_logits, expected_values = reference.scene_inference().forward_distribution(
        on_device(prepared, "cpu")
    )
    path = tmp_path / "scene.safetensors"
    save_scene_policy(
        reference, reference.observation_space, path, player_configs=None, extra=None
    )
    if not config.uses_swiglu:
        # Exercise both historical writer formats through the Metal loader.
        arrays, metadata = read_safetensors(path)
        architecture = json.loads(metadata["architecture"])
        hypers = json.loads(metadata["hypers"])
        fields = ("backbone",)
        if config.program_depth == 2 and config.mlp_mult is None:
            fields += ("program_depth", "mlp_mult")
        for key in fields:
            del architecture[key]
            del hypers["agent_hypers"][key]
        metadata.update(
            architecture=json.dumps(architecture), hypers=json.dumps(hypers)
        )
        write_safetensors(path, arrays, metadata)

    for precision, atol, rtol in (("float32", 1e-4, 1e-4), ("bfloat16", 3e-3, 3e-2)):
        policy, space = MLXBackend(precision).load_policy(path)
        assert isinstance(policy, MLXScenePolicy)
        assert policy.config == config
        assert space == reference.observation_space
        assert policy.world_binding == read_metadata(path)["world_binding"]
        run = policy.host_forward(Profiler(enabled=False))
        batch = policy.prepare(rows)
        logits, values = run(batch, True)
        assert values is not None and values.dtype == np.float32
        assert logits.dtype == np.float32 and logits.shape == batch.legal.shape
        np.testing.assert_allclose(
            logits, expected_logits.numpy(), atol=atol, rtol=rtol
        )
        np.testing.assert_allclose(
            values, expected_values[:, 0].numpy(), atol=atol, rtol=rtol
        )

        for i in range(len(rows)):
            single_logits, single_values = run(
                policy.prepare(rows.select(slice(i, i + 1))), True
            )
            np.testing.assert_allclose(
                single_logits, logits[i : i + 1], atol=atol, rtol=rtol
            )
            np.testing.assert_allclose(
                single_values, values[i : i + 1], atol=atol, rtol=rtol
            )


def test_metal_scene_caches_card_rules_across_games_and_skips_critic(
    tmp_path: Path,
) -> None:
    from manabot.backends.mlx import scene_policy
    from manabot.backends.mlx.checkpoint import MLXBackend

    reference = ScenePolicy(16, 2, depth=1)
    path = tmp_path / "scene.safetensors"
    save_scene_policy(
        reference, reference.observation_space, path, player_configs=None, extra=None
    )
    policy, _ = MLXBackend().load_policy(path)
    assert isinstance(policy, scene_policy.MLXScenePolicy)
    run = policy.host_forward(Profiler(enabled=False))
    batches = [
        policy.prepare(
            SceneRows.from_scene(_scene(priority_root((name,), ("Island",))), 64)
        )
        for name in ("Opt", "Unsummon")
    ]
    definitions = [batch.programs.card_definitions for batch in batches]
    assert set(definitions[0]) & set(definitions[1])
    second_misses = tuple(d for d in definitions[1] if d not in definitions[0])
    assert second_misses

    with (
        patch.object(
            scene_policy, "prepare_card_batch", wraps=scene_policy.prepare_card_batch
        ) as prepare_cards,
        patch.object(
            scene_policy.MLXScenePolicy,
            "_values",
            side_effect=AssertionError("actor invoked critic"),
        ),
    ):
        first_logits, critic = run(batches[0], False)
        assert critic is None
        run(batches[1], False)
        warm_logits, _ = run(batches[0], False)
        np.testing.assert_allclose(warm_logits, first_logits, atol=1e-6, rtol=1e-5)
        policy.clear_cache()
        run(batches[0], False)
    assert [call.args[0] for call in prepare_cards.call_args_list] == [
        definitions[0],
        second_misses,
        definitions[0],
    ]


def test_metal_scene_reuses_board_traces_across_graph_shapes(tmp_path: Path) -> None:
    import mlx.core as mx

    from manabot.backends.inference import load_scene_evaluator
    from manabot.backends.mlx.scene_policy import Board, MLXScenePolicy

    torch.manual_seed(609)
    reference = ScenePolicy(30, 5, depth=2)
    enable_messages(reference)
    path = tmp_path / "scene.safetensors"
    save_scene_policy(
        reference, reference.observation_space, path, player_configs=None, extra=None
    )
    cast = reordered_opt_rows().select(slice(0, 2))
    opening = SceneRows.from_scene(
        _scene(
            priority_root(
                ("Opt", "Unsummon", "Consider"), ("Island", "Island", "Hill Giant")
            )
        ),
        64,
    )
    rows = SceneRows.concatenate((cast, opening))

    compile_board = mx.compile
    traces = []

    def count_traces(score_board):
        def trace(board: Board, values: bool):
            traces.append((*board.counts.shape, board.binding.shape[0], values))
            return score_board(board, values)

        return compile_board(trace)

    with patch.object(mx, "compile", side_effect=count_traces):
        evaluator = load_scene_evaluator(path, "float32", device="mlx")
    assert evaluator.execution.compiled
    assert isinstance(evaluator.policy, MLXScenePolicy)
    with patch.object(mx, "compile", side_effect=lambda score: score):
        eager = evaluator.policy.host_forward(Profiler(enabled=False))

    batches = [
        evaluator.policy.prepare(rows.select(selection))
        for selection in ([0, 1], [1, 2], [0, 1, 2], [1, 1], [0, 1], [0, 1] * 4)
    ]
    first, second, *_ = batches
    assert first.graph.node_lengths != second.graph.node_lengths
    assert len(first.graph.edge_source) != len(second.graph.edge_source)
    assert len(first.graph.offer_edges) != len(second.graph.offer_edges)
    assert tuple(map(len, first.graph.value_nodes)) != tuple(
        map(len, second.graph.value_nodes)
    )
    for batch in batches:
        scores, critic = evaluator.run(batch, True)
        expected_scores, expected_critic = eager(batch, True)
        np.testing.assert_allclose(scores, expected_scores, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(critic, expected_critic, atol=1e-4, rtol=1e-4)

    assert traces == [
        (2, 32, 8, True),
        (4, 32, 16, True),
        (2, 16, 8, True),
        (8, 24, 24, True),
    ]


def test_metal_scene_rebinds_words_and_rejects_invalid_weights(tmp_path: Path) -> None:
    from manabot.backends.mlx.arrays import to_numpy
    from manabot.backends.mlx.checkpoint import assemble_scene

    reference = ScenePolicy(16, 2, depth=1, encoder="gru")
    path = tmp_path / "scene.safetensors"
    save_scene_policy(
        reference, reference.observation_space, path, player_configs=None, extra=None
    )
    saved = read_scene_checkpoint(path, read_metadata(path))
    name = "words.weight"
    weights = saved.parameters[name]
    # Reverse the saved word table and omit one row to model a new runtime key.
    vocabulary = saved.vocabulary.model_copy(
        update={"words": saved.vocabulary.words[:0:-1]}
    )
    rebound = assemble_scene(
        replace(
            saved,
            vocabulary=vocabulary,
            parameters={**saved.parameters, name: weights[:0:-1].copy()},
        )
    )
    expected = weights.copy()
    expected[0] = 0
    np.testing.assert_array_equal(to_numpy(rebound.words.weight), expected)

    parameters = dict(saved.parameters)
    weight = parameters.pop("score.0.weight")
    with pytest.raises(KeyError, match=r"score\.layers\.0\.weight"):
        assemble_scene(replace(saved, parameters=parameters))
    parameters["score.0.weight"] = weight[:-1]
    with pytest.raises(ValueError, match=r"score\.layers\.0\.weight: canonical .* MLX"):
        assemble_scene(replace(saved, parameters=parameters))


def test_metal_scene_scores_without_runtime_text_or_printed_rules() -> None:
    from manabot.backends.mlx.scene_policy import MLXScenePolicy

    reference = ScenePolicy(16, 2, depth=1)
    policy = MLXScenePolicy(reference.config, reference.observation_space)
    policy.prepare_inference()
    rows = SceneRows.from_scene(_scene(priority_root(("Opt",), ("Island",))), 64)
    batch = policy.prepare(rows)
    graph = batch.graph
    empty = replace(
        batch,
        programs=ProgramRanges("transformer", policy.vocabulary.catalog).table(
            np.asarray
        ),
        graph=replace(
            graph,
            node_text=graph.node_text[:0],
            text_node=graph.text_node[:0],
            node_card=np.zeros_like(graph.node_card),
            edge_span=np.zeros_like(graph.edge_span),
            edge_label=np.zeros_like(graph.edge_label),
            edge_literal=np.zeros_like(graph.edge_literal),
        ),
    )
    logits, critic = policy.host_forward(Profiler(enabled=False))(empty, True)
    assert np.isfinite(logits[empty.legal]).all()
    assert critic is not None and np.isfinite(critic).all()


@pytest.mark.parametrize(
    "model",
    [
        ModelConfig(
            world=managym.WORLD_SETUP,
            value_aggregation="historical_mean",
            recent_events=True,
            belief_count_buckets=3,
            belief_card_vocab_size=3,
        ),
        ModelConfig(attention_on=False),
        ModelConfig(
            world=managym.WORLD_SETUP,
            decision_memory="gru",
            decision_memory_summaries=4,
            policy_film=True,
            value_aggregation="value_token",
            value_kind="categorical_wdl",
        ),
        ModelConfig(
            world=managym.WORLD_SETUP,
            decision_memory="transformer",
            policy_film=True,
            decision_memory_summaries=4,
            attention_qk_norm=True,
            attention_exclusive=True,
            stream_norm=True,
            focus_film=True,
            definition_names=True,
            value_aggregation="attention_readout",
        ),
    ],
    ids=["catalog-events-belief", "hashed", "gru", "transformer"],
)
def test_metal_logits_and_search_values_match_torch_at_both_precisions(
    tmp_path: Path, model: ModelConfig
) -> None:
    torch.manual_seed(74)
    model = model.model_copy(
        update={
            "hidden_dim": 16,
            "num_attention_heads": 2,
            "attention_layers": 2 if model.attention_on else 1,
        }
    )
    observation = ObservationConfig(policy_history_version=int(model.recent_events))
    if model.decision_memory != "none":
        observation = ObservationConfig(
            max_decision_records=64,
            max_decision_reference_details=2048,
            max_decision_references=64,
            max_decision_members=512,
        )
    space = ObservationSpace(observation)
    agent = ActorCritic(space, model)
    if model.decision_memory != "none":
        # Fresh policies have zero memory gates and would hide a broken fold.
        with torch.no_grad():
            agent.attention.memory_gate.fill_(0.5)
    match = Match()
    path = tmp_path / "policy.safetensors"
    belief_view = schema = None
    if model.belief_count_buckets:
        history = fixture_history()
        world = fixture_space(history)
        schema = fixture_schema(world)
        posterior = CompatibleDealBeliefModel().update(
            previous=None, world_space=world, viewer_history=history
        )
        belief_view = encode_belief(posterior.belief, schema)
    save_checkpoint(
        agent, space, path, player_configs=match.to_rust(), belief_schema=schema
    )
    ref = CheckpointRef(
        address="fixture/metal",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    env = Env(match, space, Reward(RewardConfig()), seed=74)
    try:
        obs, _ = env.reset(seed=74)
        observations = [obs]
        for _ in range(8):
            obs, _, terminated, truncated, _ = env.step(0)
            assert not (terminated or truncated)
        observations.append(obs)
    finally:
        env.close()
    rows = encode_policy_batch(space, observations)

    def prepared(evaluator: PolicyEvaluator) -> V11Prepared:
        if belief_view is None:
            batch = evaluator.prepare(rows)
        else:
            batch = agent.prepare(
                rows,
                inference=True,
                layout=evaluator.execution.layout,
                belief=belief_view.rows(len(observations)),
            )
        assert isinstance(batch, V11Prepared)
        return batch

    reference = load_with_precision(
        ref, "float32", device="cpu", layout=InferenceLayout.PADDED
    )
    assert isinstance(reference, PolicyEvaluator)
    batch = prepared(reference)
    if belief_view is not None:
        assert batch.events is not None and batch.events.validity.any()
        assert batch.belief is not None and batch.belief.validity.any()
    if model.decision_memory != "none":
        assert batch.memory is not None
        assert max(batch.memory.lengths) > 0
    expected, expected_values = reference.forward(batch)
    for precision, atol, rtol in (("float32", 1e-4, 1e-4), ("bf16", 3e-3, 3e-2)):
        score = load_with_precision(ref, precision, device="mlx")
        assert isinstance(score, PolicyEvaluator)
        batch = prepared(score)
        logits = score(batch)
        assert logits.dtype == np.float32 and logits.shape == batch.legal.shape
        assert np.isneginf(logits[~batch.legal]).all()
        np.testing.assert_allclose(
            logits[batch.legal], expected[batch.legal], atol=atol, rtol=rtol
        )
        np.testing.assert_allclose(score(batch), logits, atol=atol, rtol=rtol)
        search_logits, values = score.forward(batch)
        np.testing.assert_allclose(search_logits, logits, atol=atol, rtol=rtol)
        assert values.dtype == np.float32
        np.testing.assert_allclose(values, expected_values, atol=atol, rtol=rtol)


def test_mlx_rejects_incomplete_or_misshaped_weights(tmp_path: Path) -> None:
    from manabot.backends.mlx.checkpoint import assemble

    space = ObservationSpace()
    agent = ActorCritic(space, ModelConfig(hidden_dim=8, world=managym.WORLD_SETUP))
    path = tmp_path / "policy.safetensors"
    save_checkpoint(agent, space, path, player_configs=Match().to_rust())
    checkpoint = read_container(path)
    parameters = dict(checkpoint.parameters)
    name = "value_head.0.bias"
    value = parameters.pop(name)
    with pytest.raises(KeyError, match=r"value_head\.layers\.0\.bias"):
        assemble(replace(checkpoint, parameters=parameters))
    parameters[name] = value[:-1]
    with pytest.raises(ValueError, match=r"value_head\.layers\.0\.bias"):
        assemble(replace(checkpoint, parameters=parameters))
