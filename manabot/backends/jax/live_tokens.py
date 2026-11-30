"""JAX multi-head self-attention over padded `[B, N, D]` or live packed `[L, D]` objects.

Uses canonical packed `qkv_weight` `[3D, D]` and `qkv_bias` `[3D]` in one fused
projection and calls `jax.nn.dot_product_attention` directly in `[B, T, H, d]`
layout without transposing.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from manabot.policy.prepare import CompactAttention


def mha_forward(
    query_in: jax.Array,
    key_in: jax.Array,
    value_in: jax.Array,
    qkv_weight: jax.Array,
    qkv_bias: jax.Array,
    out_weight: jax.Array,
    out_bias: jax.Array,
    *,
    num_heads: int,
    mask: jax.Array,
) -> jax.Array:
    """Multi-head attention over `[B, T, D]` query and `[B, S, D]` key/value.

    `mask` is a boolean array broadcastable to `[B, H, T, S]` (`True` attends).
    Rows with no valid keys would produce NaN in softmax; callers keep at least
    one valid key per active query row or mask out empty rows with `keep`.
    """
    b, t_len, width = query_in.shape
    s_len = key_in.shape[1]
    head_dim = width // num_heads
    if query_in is key_in and key_in is value_in:
        qkv = query_in @ qkv_weight.T + qkv_bias
        qkv = qkv.reshape(b, t_len, 3, num_heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    else:
        wq, wk, wv = jnp.split(qkv_weight, 3, axis=0)
        bq, bk, bv = jnp.split(qkv_bias, 3, axis=0)
        q = (query_in @ wq.T + bq).reshape(b, t_len, num_heads, head_dim)
        k = (key_in @ wk.T + bk).reshape(b, s_len, num_heads, head_dim)
        v = (value_in @ wv.T + bv).reshape(b, s_len, num_heads, head_dim)
    # Guard against all-False rows in padded batches (e.g. padded batch tail).
    any_valid = jnp.any(mask, axis=-1, keepdims=True)
    safe_mask = jnp.where(
        any_valid,
        mask,
        jnp.arange(s_len)[None, None, None, :] == 0,
    )
    attended = jax.nn.dot_product_attention(q, k, v, mask=safe_mask)
    attended = jnp.where(any_valid.transpose(0, 2, 1, 3), attended, 0.0)
    merged = attended.reshape(b, t_len, width)
    return merged @ out_weight.T + out_bias


def attend_live(
    packed: jax.Array,
    qkv_weight: jax.Array,
    qkv_bias: jax.Array,
    out_weight: jax.Array,
    out_bias: jax.Array,
    *,
    num_heads: int,
    live: CompactAttention[jax.Array],
    live_valid: jax.Array | None = None,
) -> jax.Array:
    """Project live tokens `[L, D]` once and compact Q/K/V to `[B, max_live, H, d]`.

    When `L` is padded to a bucket size, `live_valid` `[L]` marks real tokens;
    padded entries scatter into a discarded extra column `longest` so real slots
    are untouched.
    """
    batch, _, _, longest = live.key_mask.shape
    width = packed.shape[-1]
    head_dim = width // num_heads

    qkv = packed @ qkv_weight.T + qkv_bias  # [L, 3D]
    if live_valid is not None:
        qkv = jnp.where(live_valid[:, None], qkv, 0.0)
        slots = jnp.where(live_valid, live.slots, longest)
        batches = jnp.where(live_valid, live.batches, 0)
        padded = jnp.zeros((batch, longest + 1, 3 * width), dtype=qkv.dtype)
        padded = padded.at[batches, slots].set(qkv)
        padded = padded[:, :longest, :]
    else:
        padded = jnp.zeros((batch, longest, 3 * width), dtype=qkv.dtype)
        padded = padded.at[live.batches, live.slots].set(qkv)

    qkv_4d = padded.reshape(batch, longest, 3, num_heads, head_dim)
    q, k, v = qkv_4d[:, :, 0], qkv_4d[:, :, 1], qkv_4d[:, :, 2]

    mask_bool = jnp.isfinite(live.key_mask)
    any_valid = jnp.any(mask_bool, axis=-1, keepdims=True)
    safe_mask = jnp.where(
        any_valid,
        mask_bool,
        jnp.arange(longest)[None, None, None, :] == 0,
    )
    attended = jax.nn.dot_product_attention(q, k, v, mask=safe_mask)
    attended = jnp.where(any_valid.transpose(0, 2, 1, 3), attended, 0.0)
    rows = attended.reshape(batch, longest, width)
    gathered = rows[live.batches, live.slots]
    out = gathered @ out_weight.T + out_bias
    if live_valid is not None:
        out = jnp.where(live_valid[:, None], out, 0.0)
    return out
