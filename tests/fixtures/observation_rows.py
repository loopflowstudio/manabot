"""Padded per-field views of one encoded observation, for inspecting the encoder.

The arrays are read from the native batch through `ObservationSelection.project`,
so a test reads exactly the columns a policy is prepared from.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.policy.spans import ObservationSelection, RowSpans, batch_layout
import managym


def observation_arrays(
    space: ObservationSpace, obs: managym.Observation
) -> dict[str, np.ndarray]:
    """Every field of `obs` in `space`, without a batch axis."""
    batch = encode_policy_batch(space, [obs])
    selection = ObservationSelection(space, ((batch, 0),))
    return {key: selection.project(key)[0] for key in selection.fields}


def vector_arrays(
    space: ObservationSpace,
    rows: Sequence[tuple[managym.ObservationBatch, int]],
) -> dict[str, np.ndarray]:
    """Every field of a vector's current rows (`observation_rows()`), batch axis first."""
    selection = ObservationSelection(space, tuple(rows))
    return {key: selection.project(key) for key in selection.fields}


def pack_rows(
    space: ObservationSpace, key: str, rows: np.ndarray, valid: np.ndarray
) -> RowSpans:
    """Pack a padded [B,N,W] projection, rejoining split words."""
    layout = batch_layout(space.layout).records[key]
    live = rows[valid]
    records = np.zeros(len(live), layout.dtype)
    for name, index in layout.fields:
        if index in layout.words:
            word = (live[:, index].astype(np.int64) << 16) | live[:, index + 1].astype(
                np.int64
            )
            records[name] = word.astype(np.uint32).view(records.dtype[name])
        else:
            records[name] = live[:, index]
    offsets = np.concatenate(([0], np.cumsum(valid.sum(1)))).astype(np.int32)
    return RowSpans(records, layout, offsets, (len(rows),))


def packed_batch(
    batch: managym.ObservationBatch,
    rows: Mapping[str, RowSpans],
    *,
    batch_size: int | None = None,
) -> managym.ObservationBatch:
    """Replace packed tables for a fixture, or populate an empty batch.

    Restore checks byte sizes and capacities. The fixture owns the joins.
    """
    restore, (layout, count, raw, first_legal) = batch.__reduce__()
    if batch_size is not None:
        assert count == 0
        count = batch_size
        for key, (seat_axis, _, values) in raw.items():
            raw[key] = seat_axis, bytes(4 * (1 + count * (1 + seat_axis))), values
    for key, row in rows.items():
        raw[key] = raw[key][0], row.offsets.tobytes(), row.records.tobytes()
    return restore(layout, count, raw, first_legal)
