"""Packed GRU forwards for catalogs, records and decision memory."""

from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _gru_cell(
    x: mx.array, previous: mx.array, recurrent_weight: mx.array, hidden_bias: mx.array
) -> mx.array:
    """One GRU step: `x` [L,3H] (input projection with bias), `previous` [L,H]."""
    hidden = previous.shape[1]
    recurrent = previous @ recurrent_weight.T + hidden_bias
    gates = mx.sigmoid(x[:, : 2 * hidden] + recurrent[:, : 2 * hidden])
    reset, update = gates[:, :hidden], gates[:, hidden:]
    new = mx.tanh(x[:, 2 * hidden :] + reset * recurrent[:, 2 * hidden :])
    return (1 - update) * new + update * previous


# Fuse the cell once per live-row shape and reuse it across schedules.
_compiled_gru_cell = mx.compile(_gru_cell)


class PackedGRU(nn.Module):
    """A one-layer GRU over packed variable-length sequences (`Packed`).

    Gates are reset, update, new, as in PyTorch and `mlx.nn.GRU`:
    r, z = sigmoid(x Wx[:2H]^T + input_bias[:2H] + h Wh[:2H]^T + hidden_bias[:2H]),
    n = tanh(x Wx[2H:]^T + input_bias[2H:] + r * (h Wh[2H:]^T + hidden_bias[2H:])),
    h' = (1 - z) n + z h. An omitted initial state is zero.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        bound = hidden_size**-0.5
        self.Wx = mx.random.uniform(-bound, bound, (3 * hidden_size, input_size))
        self.Wh = mx.random.uniform(-bound, bound, (3 * hidden_size, hidden_size))
        self.input_bias = mx.zeros((3 * hidden_size,))
        self.hidden_bias = mx.zeros((3 * hidden_size,))

    def run(
        self,
        table: mx.array,
        rows: mx.array,
        sizes: Sequence[int],
        state: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Packed row p reads row `rows[p]` of `table` [T,D]; step t holds the
        `sizes[t]` live sequences, in sorted order, starting from `state`
        [sizes[0],H] -> (every step's state [N,H] in packed order, each
        sequence's final state [S,H] in sorted order).
        """
        projected = mx.take(table, rows, axis=0) @ self.Wx.T + self.input_bias
        if state is None:
            state = mx.zeros((sizes[0], self.hidden_size), dtype=projected.dtype)
        state = state.astype(projected.dtype)
        offset = 0
        outputs: list[mx.array] = []
        for live in sizes:
            state = _compiled_gru_cell(
                projected[offset : offset + live],
                state[:live],
                self.Wh,
                self.hidden_bias,
            )
            outputs.append(state)
            offset += live
        states = mx.concatenate(outputs)
        return states, mx.take(states, mx.array(final_rows(sizes)), axis=0)


def final_rows(sizes: Sequence[int]) -> np.ndarray:
    """Packed row of each sorted sequence's last step: sequence s is live in the
    steps whose size exceeds s, a prefix because sizes never increase."""
    counts = np.asarray(sizes)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    sequences = np.arange(counts[0])
    lengths = np.searchsorted(-counts, -sequences, side="left")
    return (offsets[lengths - 1] + sequences).astype(np.int32)
