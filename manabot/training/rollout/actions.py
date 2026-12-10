"""Lossless legal-action storage between collection and minibatch learning.

PackedActions stores behavior log probabilities in their original action slots;
the native observation selection owns the legal offers themselves.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from manabot.policy.spans import ObservationSelection
from manabot.scene.rows import SceneRows

__all__ = [
    "PackedActions",
    "ActionRows",
]


class ActionValidator(Protocol):
    """Numerical admission of retained behavior, preserving backend evidence."""

    def packing_mask(
        self, mask: NDArray[np.generic], logs: NDArray[np.generic]
    ) -> NDArray[np.bool_]: ...

    def check_packed(
        self,
        packed: "PackedActions",
        actions: NDArray[np.generic],
        selected_logs: NDArray[np.generic],
        *,
        action_counts: NDArray[np.int32] | None = None,
    ) -> None: ...


@dataclass
class ActionRows:
    # A legal-support mask alone (`{"actions_valid": ...}`) for behavior checks.
    observation: ObservationSelection | SceneRows | Mapping[str, NDArray[np.generic]]
    log_probabilities: NDArray[np.generic]


@dataclass
class PackedActions:
    offsets: NDArray[np.int64]
    slots: NDArray[np.int32]
    capacity: int
    log_probabilities: NDArray[np.generic]

    @classmethod
    def pack(
        cls,
        observation: ObservationSelection | SceneRows,
        log_probabilities: NDArray[np.generic],
        *,
        validator: ActionValidator,
    ) -> "PackedActions":
        """Keep legal log probabilities; reject malformed masks or padding mass.

        Distribution/selected-action checks run before learning on every row.
        Padding must be checked here because it is deliberately not retained.
        """
        counts = observation.action_counts.astype(np.int64, copy=False)
        mask = np.arange(observation.action_capacity) < counts[:, None]
        valid = validator.packing_mask(mask, log_probabilities)
        return cls(
            np.concatenate(([0], counts.cumsum())).astype(np.int64),
            np.nonzero(valid)[1].astype(np.int32),
            valid.shape[1],
            log_probabilities[valid],
        )

    def row(self, index: int) -> "PackedActions":
        """One packed row as views of this block."""
        start, stop = self.offsets[index : index + 2]
        return PackedActions(
            np.array([0, stop - start], dtype=np.int64),
            self.slots[start:stop],
            self.capacity,
            self.log_probabilities[start:stop],
        )

    @classmethod
    def concatenate(cls, rows: Sequence["PackedActions"]) -> "PackedActions":
        if not rows:
            raise ValueError("cannot concatenate empty packed action rows")
        first = rows[0]
        if any(row.capacity != first.capacity for row in rows):
            raise ValueError("incompatible packed action rows")
        counts = np.concatenate([row.legal_counts for row in rows])
        return cls(
            np.concatenate(([0], counts.cumsum())),
            np.concatenate([row.slots for row in rows]),
            first.capacity,
            np.concatenate([row.log_probabilities for row in rows]),
        )

    @classmethod
    def _gather(
        cls,
        steps: Sequence["PackedActions"],
        indexes: NDArray[np.int64],
    ) -> "PackedActions":
        """Copy each retained offer once, from collection blocks to batch order."""
        first = steps[0]
        counts = np.concatenate([step.legal_counts for step in steps])[indexes]
        offsets = np.concatenate(([0], counts.cumsum()))
        total = int(offsets[-1])
        slots = np.empty(total, first.slots.dtype)
        logs = np.empty(total, first.log_probabilities.dtype)
        # Group requests by source step so no legal fields are copied through a
        # temporary joined store. Only the destination rows are allocated.
        order = np.argsort(indexes, kind="stable")
        step_starts = np.cumsum([0, *(len(step.offsets) - 1 for step in steps)])
        boundaries = np.searchsorted(indexes[order], step_starts)
        for step, base, start, stop in zip(
            steps, step_starts[:-1], boundaries[:-1], boundaries[1:], strict=True
        ):
            if start == stop:
                continue
            rows = order[start:stop]
            ends = counts[rows].cumsum()
            local = np.arange(ends[-1]) - np.repeat(ends - counts[rows], counts[rows])
            source = np.repeat(step.offsets[indexes[rows] - base], counts[rows]) + local
            dest = np.repeat(offsets[rows], counts[rows]) + local
            slots[dest] = step.slots[source]
            logs[dest] = step.log_probabilities[source]
        return cls(offsets, slots, first.capacity, logs)

    def select(self, indexes: NDArray[np.int64]) -> "PackedActions":
        """Copy a selection of behavior rows, preserving the original action slots."""
        indexes = np.arange(len(self.offsets) - 1)[indexes]
        return self._gather([self], indexes)

    @property
    def legal_counts(self) -> NDArray[np.int64]:
        """Number of retained legal offers per decision."""
        return np.diff(self.offsets)

    def unpack_logs(self, indexes: NDArray[np.int64]) -> NDArray[np.generic]:
        logs = np.full(
            (len(indexes), self.capacity), -np.inf, dtype=self.log_probabilities.dtype
        )
        for dest, row in enumerate(indexes):
            start, stop = self.offsets[row : row + 2]
            logs[dest, self.slots[start:stop]] = self.log_probabilities[start:stop]
        return logs

    def _behavior(
        self, indexes: NDArray[np.int64], action_counts: NDArray[np.int32] | None = None
    ) -> ActionRows:
        if action_counts is not None:
            mask = np.arange(self.capacity) < action_counts[indexes, None]
        else:
            mask = np.zeros((len(indexes), self.capacity), dtype=bool)
            for dest, row in enumerate(indexes):
                start, stop = self.offsets[row : row + 2]
                mask[dest, self.slots[start:stop]] = True
        return ActionRows({"actions_valid": mask}, self.unpack_logs(indexes))

    def _selected_positions(self, actions: NDArray[np.generic]) -> np.ndarray:
        rows = np.repeat(np.arange(actions.size), self.legal_counts)
        chosen = self.slots == actions.reshape(-1)[rows]
        if not np.array_equal(rows[chosen], np.arange(actions.size)):
            raise ValueError("selected action absent from packed support")
        return np.flatnonzero(chosen)

    def _decision_rows(self, positions: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.offsets, positions, side="right") - 1

    @property
    def nbytes(self) -> int:
        """Owned array bytes. Native offers are counted with their observation batch."""
        return sum(
            value.nbytes for value in (self.offsets, self.slots, self.log_probabilities)
        )
