"""Portable Torch policies score the same native decisions on Apple Metal."""

from dataclasses import replace
from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.belief import CompatibleDealBeliefModel, encode_belief
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval.agent_loader import load_with_precision, mlx_available
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import file_sha256
from manabot.policy.checkpoint import read_container
from manabot.policy.inference import InferenceLayout, PolicyEvaluator
from manabot.policy.prepare import V11Prepared
import managym
from tests.belief.support import fixture_history, fixture_schema, fixture_space


@pytest.fixture(autouse=True)
def metal() -> None:
    if not mlx_available():
        pytest.skip("requires Apple Silicon and the MLX extra")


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
