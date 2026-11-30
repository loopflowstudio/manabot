"""Differentiable packed GRU schedules over JAX using `jax.lax.scan`.

`dense_schedule` converts a host `Packed` schedule (`sizes`, `gather`) into a
dense `[T, S]` token-index grid and `[T, S]` validity mask, optionally padded
to power-of-two `(T, S)` buckets so XLA compiles a bounded set of scan shapes.
`gru_scan` projects all `[T, S]` tokens once outside the scan, runs a single
fused `jax.lax.scan` matching PyTorch's reset/update/new gate order, and
returns all step outputs `[T, S, H]` plus each sequence's final state `[S, H]`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from manabot.policy.prepare import Packed


def bucket_size(n: int, *, minimum: int = 8) -> int:
    """Next power of two at or above `n` (at least `minimum`)."""
    if n <= 0:
        return 0
    return max(minimum, 1 << (n - 1).bit_length())


@dataclass(frozen=True)
class DenseSchedule:
    """Host-built dense `[T, S]` schedule for `jax.lax.scan`."""

    # `[T, S]` indices into the token table (0 for masked padding cells).
    gather_grid: np.ndarray
    # `[T, S]` bool mask: True where step t is live for sequence s.
    valid_grid: np.ndarray
    # Packed-order coordinates into flattened `[T * S]` output states.
    packed_coords: np.ndarray
    # Number of real sorted sequences S_real (before optional S padding).
    real_sequences: int


def dense_schedule(
    rows: np.ndarray,
    sizes: Sequence[int],
    *,
    bucketed: bool = False,
    min_t: int = 8,
    min_s: int = 8,
    s_pad: int | None = None,
) -> DenseSchedule:
    """Convert step-major packed rows and `sizes` to a dense `[T, S]` scan grid.

    `rows` has length `sum(sizes)` where step t owns `sizes[t]` sorted sequences
    `0..sizes[t]-1`. Masked cells read index 0 (never written to outputs or
    gradients because `jnp.where(valid, h_cand, h)` freezes masked states).
    """
    steps = len(sizes)
    if steps == 0:
        return DenseSchedule(
            gather_grid=np.zeros((0, 0), dtype=np.int32),
            valid_grid=np.zeros((0, 0), dtype=bool),
            packed_coords=np.zeros((0,), dtype=np.int32),
            real_sequences=0,
        )
    real_s = int(sizes[0])
    t_dim = bucket_size(steps, minimum=min_t) if bucketed else steps
    if s_pad is not None:
        s_dim = max(s_pad, real_s)
    else:
        s_dim = bucket_size(real_s, minimum=min_s) if bucketed else real_s
    gather_grid = np.zeros((t_dim, s_dim), dtype=np.int32)
    valid_grid = np.zeros((t_dim, s_dim), dtype=bool)
    coords: list[np.ndarray] = []
    offset = 0
    for t, live in enumerate(sizes):
        live_int = int(live)
        gather_grid[t, :live_int] = rows[offset : offset + live_int]
        valid_grid[t, :live_int] = True
        coords.append(t * s_dim + np.arange(live_int, dtype=np.int32))
        offset += live_int
    packed_coords = (
        np.concatenate(coords) if coords else np.zeros((0,), dtype=np.int32)
    )
    return DenseSchedule(
        gather_grid=gather_grid,
        valid_grid=valid_grid,
        packed_coords=packed_coords,
        real_sequences=real_s,
    )


def dense_from_packed(
    schedule: Packed[np.ndarray],
    *,
    bucketed: bool = False,
    min_t: int = 8,
    min_s: int = 8,
    s_pad: int | None = None,
) -> DenseSchedule:
    return dense_schedule(
        schedule.gather,
        schedule.sizes,
        bucketed=bucketed,
        min_t=min_t,
        min_s=min_s,
        s_pad=s_pad,
    )


def gru_cell(
    x_proj: jax.Array,
    previous: jax.Array,
    hidden_weight: jax.Array,
    hidden_bias: jax.Array,
) -> jax.Array:
    """One GRU step matching PyTorch `nn.GRU` (reset, update, new gates).

    `x_proj` is `[S, 3H]` (input projection + input bias), `previous` is `[S, H]`.
    """
    hidden = previous.shape[-1]
    recurrent = previous @ hidden_weight.T + hidden_bias
    rz = jax.nn.sigmoid(x_proj[..., : 2 * hidden] + recurrent[..., : 2 * hidden])
    reset, update = rz[..., :hidden], rz[..., hidden:]
    new = jnp.tanh(x_proj[..., 2 * hidden :] + reset * recurrent[..., 2 * hidden :])
    return (1.0 - update) * new + update * previous


def gru_scan(
    table: jax.Array,
    gather_grid: jax.Array,
    valid_grid: jax.Array,
    input_weight: jax.Array,
    hidden_weight: jax.Array,
    input_bias: jax.Array,
    hidden_bias: jax.Array,
    initial: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run a single-layer GRU over `[T, S]` token indices in `table` `[V, I]`.

    Returns `(all_states [T, S, H], final_states [S, H])`. Recurrence runs in
    `input_weight.dtype` (matching PyTorch's `packed_gru` float32 recurrence
    under autocast when master weights are passed, or compute dtype when cast).
    """
    t_dim, s_dim = gather_grid.shape
    hidden = hidden_weight.shape[1]
    dtype = input_weight.dtype
    if t_dim == 0 or s_dim == 0:
        empty_all = jnp.zeros((t_dim, s_dim, hidden), dtype=dtype)
        empty_final = (
            initial.astype(dtype)
            if initial is not None
            else jnp.zeros((s_dim, hidden), dtype=dtype)
        )
        return empty_all, empty_final

    # Gather [T, S, I] and project all steps once outside the scan.
    tokens = jnp.take(table.astype(dtype), gather_grid, axis=0)
    projected = tokens @ input_weight.T + input_bias

    if initial is None:
        init_h = jnp.zeros((s_dim, hidden), dtype=dtype)
    else:
        init_h = initial.astype(dtype)
        if init_h.shape[0] < s_dim:
            pad = jnp.zeros((s_dim - init_h.shape[0], hidden), dtype=dtype)
            init_h = jnp.concatenate([init_h, pad], axis=0)

    def body(
        state: jax.Array, step_inputs: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        x_t, valid_t = step_inputs
        candidate = gru_cell(x_t, state, hidden_weight, hidden_bias)
        next_state = jnp.where(valid_t[:, None], candidate, state)
        return next_state, next_state

    final_h, all_states = jax.lax.scan(body, init_h, (projected, valid_grid))
    return all_states, final_h
