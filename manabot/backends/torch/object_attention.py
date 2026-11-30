"""Per-head object attention using the saved MultiheadAttention projections."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch.live_tokens import LiveTokens


def qk_rms_norm(q: Tensor, k: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    """Normalize features within each head in float32 and scale only queries."""
    q32, k32 = q.float(), k.float()
    q32 = q32 * torch.rsqrt(q32.square().mean(-1, keepdim=True) + 1e-6)
    k32 = k32 * torch.rsqrt(k32.square().mean(-1, keepdim=True) + 1e-6)
    return (q32 * scale).to(q.dtype), k32.to(k.dtype)


def exclusive_projection(attended: Tensor, v: Tensor) -> Tensor:
    """Remove the output component along each query's own value (Zhai, 2026)."""
    y, v32 = attended.float(), v.float()
    direction = F.normalize(v32, dim=-1)
    return (y - (y * direction).sum(-1, keepdim=True) * direction).to(attended.dtype)


def attend_objects(
    attention: nn.MultiheadAttention,
    objects: Tensor,
    layout: Tensor | LiveTokens,
    *,
    qk_norm_scale: float | None = None,
    exclusive: bool = False,
) -> Tensor:
    """Self-attend over padded objects with an absence mask, or packed live objects."""
    if isinstance(layout, Tensor) and qk_norm_scale is None and not exclusive:
        # Preserve the historical padded kernel, including its numerical behavior.
        return attention(
            objects, objects, objects, key_padding_mask=layout, need_weights=False
        )[0]

    projected = F.linear(objects, attention.in_proj_weight, attention.in_proj_bias)
    q, k, v = projected.unflatten(-1, (3, attention.num_heads, -1)).unbind(-3)
    if qk_norm_scale is not None:
        q, k = qk_rms_norm(q, k, qk_norm_scale)
    if isinstance(layout, LiveTokens):
        y = layout.attend_heads(q, k, v)
    else:
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=~layout[:, None, None, :],
        ).transpose(1, 2)
    if exclusive:
        y = exclusive_projection(y, v)
    return attention.out_proj(y.reshape_as(objects))
