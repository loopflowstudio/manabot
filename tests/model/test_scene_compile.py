"""Check the Scene compile boundary without renting a CUDA worker."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.compile import eager_forward
from manabot.backends.torch.compile_cache import scene_cache_key
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.scene_policy import SceneInference, ScenePolicy
from manabot.scene.config import Backbone
from manabot.scene.input import JaggedPrograms, PreparedScene
from manabot.training.learning import Precision
from tests.fixtures.scene_nodes import reordered_opt_rows


def _cpu_packed_attention(q, k, v, offsets, _max_length):
    # The CPU jagged fallback cannot run under FakeTensor. Dense attention
    # with the same sequence boundaries exercises the multi-game board trace.
    positions = torch.arange(q.shape[0], device=q.device)
    game = torch.searchsorted(offsets[1:], positions, right=True)
    return (
        torch.nn.functional.scaled_dot_product_attention(
            *(part.transpose(0, 1).unsqueeze(0) for part in (q, k, v)),
            attn_mask=game[:, None] == game[None, :],
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def test_scene_collection_stays_eager_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScenePolicy(16, 2, depth=1)
    session = CollectionSession(device="cpu", seed=609, precision="bf16")
    monkeypatch.setenv("MANABOT_TORCH_COMPILE", "1")
    rows = reordered_opt_rows().select(slice(0, 2))
    with (
        session.scope(model) as collection,
        patch.object(SceneInference, "score_board") as compiled,
    ):
        assert isinstance(collection.inference, SceneInference)
        assert not collection.inference.compiled
        obs = collection._prepare(rows)
        actual = collection.inference.forward_distribution(obs)
        with eager_forward():
            expected = collection.inference.forward_distribution(obs)
        compiled.assert_not_called()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("device_name", ("cuda", "mps"))
def test_scene_board_compile_default_respects_precision_and_overrides(
    monkeypatch: pytest.MonkeyPatch, device_name: str
) -> None:
    monkeypatch.delenv("MANABOT_TORCH_COMPILE", raising=False)
    model = ScenePolicy(16, 2, depth=1)
    device = torch.device(device_name)
    session = CollectionSession(device="cpu", seed=609, precision="bf16")
    # Exercise dispatch without allocating CUDA or MPS buffers.
    session.device = device
    with patch("manabot.backends.torch.collection.device_of", return_value=device):
        with session.scope(model) as collection:
            assert isinstance(collection.inference, SceneInference)
            assert collection.inference.compiled == (device_name == "cuda")
        with eager_forward(), session.scope(model) as collection:
            assert isinstance(collection.inference, SceneInference)
            assert not collection.inference.compiled
        monkeypatch.setenv("MANABOT_TORCH_COMPILE", "0")
        with session.scope(model) as collection:
            assert isinstance(collection.inference, SceneInference)
            assert not collection.inference.compiled
        monkeypatch.delenv("MANABOT_TORCH_COMPILE")
        session.precision = "float32"
        with session.scope(model) as collection:
            assert isinstance(collection.inference, SceneInference)
            assert not collection.inference.compiled


@pytest.mark.parametrize(
    ("device", "precision", "compile_forward", "expected"),
    [
        ("cuda", "bf16", True, True),
        ("cuda", "bf16", False, False),
        ("cuda", "float32", True, False),
        ("mps", "bf16", True, False),
        ("cpu", "float32", True, False),
    ],
)
def test_scene_learner_compile_default(
    device: str, precision: Precision, compile_forward: bool, expected: bool
) -> None:
    model = ScenePolicy(16, 2, depth=1)
    with (
        patch.object(model, "to", return_value=model),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
        learner = Learner(
            model,
            device,
            minibatch_rows=1,
            precision=precision,
            compile_forward=compile_forward,
        )
    assert learner.agent._compile_programs is expected


def test_scene_learner_opt_in_still_runs_eager_on_cpu() -> None:
    model = ScenePolicy(16, 2, depth=1)
    obs = on_device(model.prepare_admitted(reordered_opt_rows()), "cpu")
    assert isinstance(obs, PreparedScene)
    assert isinstance(obs.programs.schedule, JaggedPrograms)
    model._compile_programs = True
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        patch.object(model, "_run_compiled_program_tokens") as compiled,
    ):
        actual = model.encode_program_tokens(obs.programs)
        with eager_forward():
            expected = model.encode_program_tokens(obs.programs)
    compiled.assert_not_called()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("backbone", ["layernorm_relu", "rmsnorm_swiglu"])
def test_compiled_board_traces_without_owning_weights(
    monkeypatch: pytest.MonkeyPatch,
    backbone: Backbone,
) -> None:
    monkeypatch.setenv("MANABOT_COMPILE_CACHE", "1")
    model = ScenePolicy(16, 2, depth=1, backbone=backbone)
    rows = reordered_opt_rows()
    original = deepcopy(model.state_dict())
    parameters = tuple(model.parameters())
    optimizer = torch.optim.Adam(parameters)
    compile = torch.compile
    graphs = []

    def record_graph(graph: torch.fx.GraphModule, _inputs: list[object]):
        graphs.append(graph)
        return graph.forward

    def trace(body, *, backend, dynamic):
        assert backend == "inductor" and dynamic
        return compile(body, backend=record_graph, fullgraph=True, dynamic=dynamic)

    with (
        torch.no_grad(),
        patch("torch.compile", side_effect=trace) as compiled,
        patch("manabot.backends.torch.compile.load_cache", return_value=0) as load,
        patch.object(torch.compiler, "save_cache_artifacts") as save,
        patch(
            "manabot.backends.torch.scene_policy.attend_jagged", _cpu_packed_attention
        ),
    ):
        for size in (1, 2, 3):
            obs = on_device(model.prepare_admitted(rows.select(slice(0, size))), "cpu")
            assert isinstance(obs, PreparedScene)
            inference = SceneInference(model, compiled=True)
            programs = model.encode_programs(obs.programs, inference)
            max_nodes = max(obs.graph.node_lengths)
            # Reassign existing nodes to the otherwise absent kind, without
            # changing the topology, games, or offered-action count.
            assert len(obs.graph.node_values[2]) == 0
            for count in (0, 1, 4, 0):
                destinations = list(obs.graph.value_nodes)
                values = list(obs.graph.node_values)
                destinations[2], destinations[1] = (
                    destinations[1][:count].clone(),
                    destinations[1][count:].clone(),
                )
                values[2], values[1] = (
                    values[2].new_ones((count, values[2].shape[1])),
                    values[1][count:].clone(),
                )
                graph = replace(
                    obs.graph,
                    value_nodes=tuple(destinations),
                    node_values=tuple(values),
                    node_lengths=(),
                )
                torch.testing.assert_close(
                    inference.score_board(graph, programs, max_nodes),
                    model._score_board(graph, programs, max_nodes),
                )
        compiled.assert_called_once()
        load.assert_called_once()
        save.assert_not_called()
        assert len(graphs) == 2
        assert all("scaled_dot_product_attention" in graph.code for graph in graphs)
    assert all(
        prior is current
        for prior, current in zip(
            optimizer.param_groups[0]["params"], model.parameters(), strict=True
        )
    )
    torch.testing.assert_close(model.state_dict(), original)
    ema = deepcopy(model)
    assert ema.load_state_dict(original, strict=True).missing_keys == []
    assert all(
        prior is not copied
        for prior, copied in zip(parameters, ema.parameters(), strict=True)
    )


def test_scene_megacache_keys_bind_architecture_and_mode() -> None:
    shallow = ScenePolicy(16, 2, depth=1)
    deep = ScenePolicy(16, 2, depth=2)
    framed = ScenePolicy(16, 2, depth=1, card_frames=True)
    device = torch.device("cpu")

    def key(policy: ScenePolicy):
        return scene_cache_key(policy, device)

    original = key(shallow)
    with torch.inference_mode():
        inference = key(shallow)
    with torch.no_grad():
        assert original == key(shallow)
    assert original == key(deepcopy(shallow))
    assert (
        len(
            {
                original.digest,
                inference.digest,
                key(deep).digest,
                key(framed).digest,
                key(ScenePolicy(16, 2, depth=1, program_depth=1)).digest,
                key(ScenePolicy(16, 2, depth=1, backbone="rmsnorm_swiglu")).digest,
            }
        )
        == 6
    )


@pytest.mark.parametrize("backbone", ["layernorm_relu", "rmsnorm_swiglu"])
def test_compiled_programs_trace_two_graphs_across_lengths(
    backbone: Backbone,
) -> None:
    """Program encoding captures dense and jagged graphs, whatever `max_length` is."""
    torch._dynamo.reset()
    model = ScenePolicy(16, 2, depth=1, backbone=backbone)
    graphs = []

    def record_graph(graph: torch.fx.GraphModule, _inputs: list[object]):
        graphs.append(graph)
        return graph.forward

    def inputs(lengths: tuple[int, ...]):
        total = sum(lengths)
        offsets = torch.tensor([0, *lengths]).cumsum(0)
        positions = torch.cat([torch.arange(n) for n in lengths])
        words = torch.randint(0, model.words.num_embeddings, (total + 2,))
        return (
            words,
            torch.rand(total + 2),
            torch.arange(total) + 1,
            offsets,
            positions,
            max(lengths),
        )

    body = torch.compile(
        ScenePolicy._encode_jagged_program_tokens,
        backend=record_graph,
        fullgraph=True,
        dynamic=True,
    )
    with (
        patch(
            "manabot.backends.torch.scene_policy.attend_jagged", _cpu_packed_attention
        ),
        torch._dynamo.config.patch(recompile_limit=2, fail_on_recompile_limit_hit=True),
        torch.fx.experimental._config.patch(use_duck_shape=False),
    ):
        for lengths in ((3,), (3, 5), (4, 9, 3), (7, 7), (5, 3, 3, 4)):
            args = inputs(lengths)
            actual = body(model, *args)
            torch.testing.assert_close(
                actual, model._encode_jagged_program_tokens(*args)
            )
            actual.sum().backward()
    assert len(graphs) == 2  # Dense (one program) and jagged (several).
