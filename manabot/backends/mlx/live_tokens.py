"""MLX attention on packed objects using the prepared compact coordinates."""

import mlx.core as mx
import mlx.nn as nn

from manabot.backends.mlx.object_attention import attend_heads
from manabot.policy.prepare import CompactAttention


def attend_live(
    mha: nn.MultiHeadAttention,
    packed: mx.array,
    live: CompactAttention[mx.array],
    *,
    qk_norm_scale: float | None = None,
    exclusive: bool = False,
) -> mx.array:
    """Project real tokens once and compact Q/K/V to [B,H,max_live,d] for SDPA."""
    batch, _, _, longest = live.key_mask.shape
    width = packed.shape[-1]

    def compact(projected: mx.array) -> mx.array:
        padded = mx.zeros((batch, longest, width), projected.dtype)
        padded[live.batches, live.slots] = projected
        return padded.reshape(batch, longest, mha.num_heads, -1).transpose(0, 2, 1, 3)

    rows = attend_heads(
        compact(mha.query_proj(packed)),
        compact(mha.key_proj(packed)),
        compact(mha.value_proj(packed)),
        live.key_mask,
        qk_norm_scale=qk_norm_scale,
        exclusive=exclusive,
    )
    return mha.out_proj(rows[live.batches, live.slots])
