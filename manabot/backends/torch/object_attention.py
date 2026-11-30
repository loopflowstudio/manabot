"""Per-head object attention using the saved MultiheadAttention projections."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def project_qkv(
    attention: nn.MultiheadAttention, objects: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Project [...,D] objects to three [...,H,d] tensors."""
    projected = F.linear(objects, attention.in_proj_weight, attention.in_proj_bias)
    q, k, v = projected.unflatten(-1, (3, attention.num_heads, -1)).unbind(-3)
    return q, k, v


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


def attend_padded(
    attention: nn.MultiheadAttention,
    objects: Tensor,
    absent: Tensor,
    *,
    qk_norm_scale: float | None,
    exclusive: bool,
) -> Tensor:
    """Attend over [B,N,D] objects using only present keys."""
    q, k, v = (part.transpose(1, 2) for part in project_qkv(attention, objects))
    if qk_norm_scale is not None:
        q, k = qk_rms_norm(q, k, qk_norm_scale)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=~absent[:, None, None, :])
    if exclusive:
        y = exclusive_projection(y, v)
    return attention.out_proj(y.transpose(1, 2).reshape_as(objects))
