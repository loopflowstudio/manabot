"""Per-head object attention using the saved MultiHeadAttention projections."""

import mlx.core as mx
import mlx.nn as nn


def qk_rms_norm(q: mx.array, k: mx.array, scale: float) -> tuple[mx.array, mx.array]:
    """Normalize features within each head in float32 and scale only queries."""
    q32, k32 = q.astype(mx.float32), k.astype(mx.float32)
    q32 = q32 * mx.rsqrt(mx.square(q32).mean(-1, keepdims=True) + 1e-6)
    k32 = k32 * mx.rsqrt(mx.square(k32).mean(-1, keepdims=True) + 1e-6)
    return (q32 * scale).astype(q.dtype), k32.astype(k.dtype)


def exclusive_projection(attended: mx.array, v: mx.array) -> mx.array:
    """Remove the output component along each query's own value (Zhai, 2026)."""
    y, v32 = attended.astype(mx.float32), v.astype(mx.float32)
    # Clamp the squared norm before sqrt so the zero-vector gradient is finite.
    length = mx.sqrt(mx.maximum(mx.square(v32).sum(-1, keepdims=True), 1e-24))
    direction = v32 / length
    return (y - (y * direction).sum(-1, keepdims=True) * direction).astype(
        attended.dtype
    )


def attend_heads(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    mask: mx.array,
    *,
    qk_norm_scale: float | None,
    exclusive: bool,
) -> mx.array:
    """Attend over [B,H,N,d] projections and return [B,N,H*d] for out_proj."""
    if qk_norm_scale is not None:
        q, k = qk_rms_norm(q, k, qk_norm_scale)
    y = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=q.shape[-1] ** -0.5, mask=mask
    )
    if exclusive:
        y = exclusive_projection(y, v)
    return y.transpose(0, 2, 1, 3).flatten(2)


def attend_padded(
    mha: nn.MultiHeadAttention,
    objects: mx.array,
    mask: mx.array,
    *,
    qk_norm_scale: float | None,
    exclusive: bool,
) -> mx.array:
    """Attend over [B,N,D] objects using only present keys."""
    batch, slots, _ = objects.shape
    q, k, v = (
        project(objects).reshape(batch, slots, mha.num_heads, -1).transpose(0, 2, 1, 3)
        for project in (mha.query_proj, mha.key_proj, mha.value_proj)
    )
    return mha.out_proj(
        attend_heads(q, k, v, mask, qk_norm_scale=qk_norm_scale, exclusive=exclusive)
    )
