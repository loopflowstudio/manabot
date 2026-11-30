"""Object-attention switches preserve weights and work on live and padded rows."""

import pytest
import torch

from manabot.backends.torch.live_tokens import LiveTokens
from manabot.backends.torch.object_attention import (
    attend_objects,
    exclusive_projection,
    qk_rms_norm,
)
from manabot.backends.torch.policy import GameObjectAttention
from manabot.infra.config import ModelConfig


def test_attention_defaults_preserve_serialization_and_forward() -> None:
    default = ModelConfig()
    explicit = ModelConfig(
        attention_qk_norm=False, attention_qk_norm_scale=1.3, attention_exclusive=False
    )
    for spec in (default, explicit):
        assert (
            not {"attention_qk_norm", "attention_qk_norm_scale", "attention_exclusive"}
            & spec.checkpoint_payload().keys()
        )
    enabled = ModelConfig(attention_qk_norm=True)
    assert enabled.model_dump()["attention_qk_norm"] is True
    assert "attention_qk_norm_scale" not in enabled.model_dump()
    assert (
        ModelConfig.from_checkpoint(
            enabled.checkpoint_payload()
        ).attention_qk_norm_scale
        == 1.3
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(34)
        layer = GameObjectAttention(16, 2, ownership=False)
        next_draw = torch.rand(1)
        torch.manual_seed(34)
        switched = GameObjectAttention(
            16, 2, ownership=False, qk_norm_scale=1.3, exclusive=True
        )
        assert torch.equal(torch.rand(1), next_draw)
        assert layer.state_dict().keys() == switched.state_dict().keys()
        for name, param in layer.state_dict().items():
            assert torch.equal(param, switched.state_dict()[name])
        objects = torch.randn(2, 4, 16)
    absent = torch.tensor([[False, True, False, True], [False] * 4])
    attended, _ = layer.mha(
        objects, objects, objects, key_padding_mask=absent, need_weights=False
    )
    residual = layer.norm1(objects + attended)
    expected = layer.norm2(residual + layer.mlp(residual)) * (~absent)[..., None]
    assert torch.equal(layer(objects, ~absent, absent), expected)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"attention_on": False, "attention_qk_norm": True}, "require attention_on"),
        ({"attention_on": False, "attention_exclusive": True}, "require attention_on"),
        ({"attention_qk_norm_scale": 1.5}, "requires attention_qk_norm"),
        ({"attention_qk_norm": True, "attention_qk_norm_scale": 0}, "greater than 0"),
        (
            {"attention_qk_norm": True, "attention_qk_norm_scale": float("inf")},
            "finite",
        ),
    ],
)
def test_attention_rejects_invalid_config(
    fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ModelConfig.model_validate(fields)


@pytest.mark.parametrize(
    ("qk_norm_scale", "exclusive"), [(1.3, False), (None, True), (1.3, True)]
)
def test_switched_padded_matches_jagged(
    qk_norm_scale: float | None, exclusive: bool
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        layer = GameObjectAttention(
            16, 2, ownership=False, qk_norm_scale=qk_norm_scale, exclusive=exclusive
        )
        objects = torch.randn(2, 4, 16, requires_grad=True)
    absent = torch.tensor([[False, True, False, True], [False] * 4])
    tokens = LiveTokens(torch.tensor([0, 2, 4, 5, 6, 7]), torch.tensor([0, 2, 6]), 2, 4)
    padded = tokens.gather(layer(objects, ~absent, absent))
    packed = layer.forward_live(tokens.gather(objects), torch.ones(6), tokens)
    torch.testing.assert_close(packed, padded, atol=1e-6, rtol=1e-5)
    inputs = (objects, *layer.parameters())
    padded_grads = torch.autograd.grad(padded[:, 0].square().sum(), inputs)
    packed_grads = torch.autograd.grad(packed[:, 0].square().sum(), inputs)
    for actual, expected in zip(packed_grads, padded_grads, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_qk_norm_bounds_logits_in_each_head() -> None:
    # Collinear queries and keys reach the bound even when their raw scales differ.
    q = torch.tensor([[[[3.0, 4.0], [0.0, 5.0]]]]) * 100
    k = q * 0.02
    q, k = qk_rms_norm(q, k, 1.3)
    bound = 1.3 * q.shape[-1] ** 0.5
    scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    assert (scores.abs() <= bound + 1e-6).all()
    torch.testing.assert_close(
        scores.diagonal(dim1=-2, dim2=-1), torch.full((1, 1, 2), bound)
    )


def test_exclusive_single_object_leaves_only_output_bias() -> None:
    attention = torch.nn.MultiheadAttention(16, 2, batch_first=True)
    with torch.no_grad():
        attention.out_proj.bias.fill_(0.2)
    objects = torch.randn(2, 1, 16)
    absent = torch.zeros((2, 1), dtype=torch.bool)
    attended = attend_objects(
        attention, objects, absent, qk_norm_scale=None, exclusive=True
    )
    torch.testing.assert_close(
        attended, attention.out_proj.bias.expand_as(attended), atol=1e-6, rtol=0
    )


def test_exclusive_projection_at_zero_value_is_identity_with_finite_gradients() -> None:
    attended = torch.tensor([[1.0, -2.0], [-3.0, 4.0]], requires_grad=True)
    value = torch.zeros_like(attended, requires_grad=True)
    projected = exclusive_projection(attended, value)
    torch.testing.assert_close(projected, attended)
    attended_grad, value_grad = torch.autograd.grad(projected.sum(), (attended, value))
    torch.testing.assert_close(attended_grad, torch.ones_like(attended))
    torch.testing.assert_close(value_grad, torch.zeros_like(value))
