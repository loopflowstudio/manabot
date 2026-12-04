"""Portable Torch policies score the same native decisions on Apple Metal."""

from dataclasses import replace
from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from manabot.backends.inference import PolicyEvaluator
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval.agent_loader import load_with_precision, mlx_available
from manabot.eval.agents import V11Evaluation, policy_cache, prepare_batch
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import file_sha256
from manabot.policy.checkpoint import read_container
import managym


@pytest.fixture(autouse=True)
def metal() -> None:
    if not mlx_available():
        pytest.skip("requires Apple Silicon and the MLX extra")


@pytest.mark.parametrize(
    "model",
    [
        ModelConfig(world=managym.WORLD_SETUP, value_aggregation="historical_mean"),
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
    ids=["catalog", "hashed", "gru", "transformer"],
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
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=64,
            max_decision_reference_details=2048,
            max_decision_references=64,
            max_decision_members=512,
        )
        if model.decision_memory != "none"
        else ObservationConfig()
    )
    agent = ActorCritic(space, model)
    if model.decision_memory != "none":
        # Fresh policies have zero memory gates and would hide a broken fold.
        with torch.no_grad():
            agent.attention.memory_gate.fill_(0.5)
    match = Match()
    path = tmp_path / "policy.safetensors"
    save_checkpoint(agent, space, path, player_configs=match.to_rust())
    ref = CheckpointRef(
        address="fixture/metal",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    inputs = policy_cache("cpu").read(ref).input
    assert isinstance(inputs, V11Evaluation)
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
    batch = prepare_batch(encode_policy_batch(space, observations), inputs.spec)
    if model.decision_memory != "none":
        assert batch.memory is not None
        assert max(batch.memory.lengths) > 0
    reference = load_with_precision(ref, "float32", device="cpu")
    assert isinstance(reference, PolicyEvaluator)
    expected, expected_values = reference.forward(batch)
    for precision, atol, rtol in (("float32", 1e-4, 1e-4), ("bf16", 3e-3, 3e-2)):
        score = load_with_precision(ref, precision, device="mlx")
        assert isinstance(score, PolicyEvaluator)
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
