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
    # Clamp the length so zero values contribute a zero direction.
    length = mx.sqrt(mx.maximum(mx.square(v32).sum(-1, keepdims=True), 1e-24))
    direction = v32 / length
    return (y - (y * direction).sum(-1, keepdims=True) * direction).astype(
        attended.dtype
    )


def attend_objects(
    mha: nn.MultiHeadAttention,
    objects: mx.array,
    mask: mx.array,
    *,
    qk_norm_scale: float | None,
    exclusive: bool,
) -> mx.array:
    """Self-attend over masked [B,N,D] objects."""
    if qk_norm_scale is None and not exclusive:
        return mha(objects, objects, objects, mask)

    def heads(projected: mx.array) -> mx.array:
        return projected.reshape(*projected.shape[:2], mha.num_heads, -1).transpose(
            0, 2, 1, 3
        )

    q, k, v = (
        heads(project(objects))
        for project in (mha.query_proj, mha.key_proj, mha.value_proj)
    )
    if qk_norm_scale is not None:
        q, k = qk_rms_norm(q, k, qk_norm_scale)
    y = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=q.shape[-1] ** -0.5, mask=mask
    )
    if exclusive:
        y = exclusive_projection(y, v)
    return mha.out_proj(y.transpose(0, 2, 1, 3).flatten(2))
