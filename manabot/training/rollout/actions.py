"""Lossless legal-action storage between collection and minibatch learning.

PackedActions stores behavior log probabilities in their original action slots.
Native spans own the legal offers. For dense inputs this record also keeps the
legal action fields. Explicit exports restore the configured action axis.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from typing_extensions import deprecated

from manabot.policy.spans import ObservationSelection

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


ACTION_FIELDS = frozenset(
    {"actions", "actions_valid", "action_focus", "name_candidates"}
)


@dataclass
class ActionRows:
    observation: Mapping[str, NDArray[np.generic]]
    log_probabilities: NDArray[np.generic]


@dataclass
class PackedActions:
    offsets: NDArray[np.int64]
    slots: NDArray[np.int32]
    capacity: int
    fields: dict[str, NDArray[np.generic]]
    log_probabilities: NDArray[np.generic]

    # 0.3.0 compatibility: use RolloutBatch.observation_selection.
    native: ObservationSelection | None = field(
        default=None, metadata={"deprecated": True}
    )

    @classmethod
    def pack(
        cls,
        observation: Mapping[str, NDArray[np.generic]],
        log_probabilities: NDArray[np.generic],
        *,
        validator: ActionValidator,
    ) -> "PackedActions":
        """Copy legal rows from [B,A,...]; reject malformed masks or padding mass.

        Distribution/selected-action checks run before learning on every row.
        Padding must be checked here because it is deliberately not retained.
        """
        packed = cls._pack(observation, log_probabilities, validator)
        if isinstance(observation, ObservationSelection):
            packed.native = ObservationSelection(
                observation.space, observation.coordinates
            )
        return packed

    @classmethod
    def _pack(
        cls,
        observation: Mapping[str, NDArray[np.generic]],
        log_probabilities: NDArray[np.generic],
        validator: ActionValidator,
    ) -> "PackedActions":
        """Record a step's behavior without retaining its observation owner."""
        if isinstance(observation, ObservationSelection):
            counts = observation.action_counts
            slots = np.arange(observation.space.config.max_actions)
            mask = slots < counts[:, None]
            valid = validator.packing_mask(mask, log_probabilities)
        else:
            # Deprecated dense action-field packing; removed in 0.3.0.
            valid = validator.packing_mask(
                observation["actions_valid"], log_probabilities
            )
            counts = valid.sum(-1)
        # Boolean indexing owns its result; no second copy of legal rows is needed.
        return cls(
            np.concatenate(([0], counts.cumsum())).astype(np.int64),
            np.nonzero(valid)[1].astype(np.int32),
            valid.shape[1],
            {}
            if isinstance(observation, ObservationSelection)
            else {
                key: observation[key][valid]
                for key in ACTION_FIELDS.intersection(observation) - {"actions_valid"}
            },
            log_probabilities[valid],
        )

    def row(self, index: int) -> "PackedActions":
        """One packed row as views of this block."""
        start, stop = self.offsets[index : index + 2]
        native = self.native
        return PackedActions(
            np.array([0, stop - start], dtype=np.int64),
            self.slots[start:stop],
            self.capacity,
            {key: value[start:stop] for key, value in self.fields.items()},
            self.log_probabilities[start:stop],
            native.select(slice(index, index + 1)) if native is not None else None,
        )

    @classmethod
    def concatenate(cls, rows: Sequence["PackedActions"]) -> "PackedActions":
        return cls._concatenate(rows)

    @classmethod
    def _concatenate(
        cls,
        rows: Sequence["PackedActions"],
        native: ObservationSelection | None = None,
    ) -> "PackedActions":
        if not rows:
            raise ValueError("cannot concatenate empty packed action rows")
        first = rows[0]
        sources = [row.native for row in rows]
        if any(
            row.capacity != first.capacity or row.fields.keys() != first.fields.keys()
            for row in rows
        ) or any((source is None) != (sources[0] is None) for source in sources):
            raise ValueError("incompatible packed action rows")
        if native is None and sources[0] is not None:
            native = ObservationSelection.concatenate(
                [source for source in sources if source is not None]
            )
        counts = np.concatenate([row.legal_counts for row in rows])
        return cls(
            np.concatenate(([0], counts.cumsum())),
            np.concatenate([row.slots for row in rows]),
            first.capacity,
            {
                key: np.concatenate([row.fields[key] for row in rows])
                for key in first.fields
            },
            np.concatenate([row.log_probabilities for row in rows]),
            native,
        )

    @classmethod
    def _gather(
        cls,
        steps: Sequence["PackedActions"],
        indexes: NDArray[np.int64],
        native: ObservationSelection | None = None,
    ) -> "PackedActions":
        """Copy each retained offer once, from collection blocks to batch order."""
        first = steps[0]
        counts = np.concatenate([step.legal_counts for step in steps])[indexes]
        offsets = np.concatenate(([0], counts.cumsum()))
        total = int(offsets[-1])
        slots = np.empty(total, first.slots.dtype)
        logs = np.empty(total, first.log_probabilities.dtype)
        fields = {
            key: np.empty((total, *value.shape[1:]), value.dtype)
            for key, value in first.fields.items()
        }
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
            for key, values in fields.items():
                values[dest] = step.fields[key][source]
        return cls(offsets, slots, first.capacity, fields, logs, native)

    def select(self, indexes: NDArray[np.int64]) -> "PackedActions":
        """Copy a selection of behavior rows, preserving the original action slots."""
        indexes = np.arange(len(self.offsets) - 1)[indexes]
        native = self.native
        return self._gather(
            [self], indexes, native.select(indexes) if native is not None else None
        )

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

    @deprecated("removed in 0.3.0; use RolloutBatch.policy_rows")
    def behavior(self, indexes: NDArray[np.int64]) -> ActionRows:
        """The original legal support and log probabilities for numerical checks."""
        return self._behavior(indexes)

    def _behavior(
        self, indexes: NDArray[np.int64], action_counts: NDArray[np.int32] | None = None
    ) -> ActionRows:
        if action_counts is None and self.native is not None:
            action_counts = self.native.action_counts
        if action_counts is not None:
            mask = np.arange(self.capacity) < action_counts[indexes, None]
        else:
            mask = np.zeros((len(indexes), self.capacity), dtype=bool)
            for dest, row in enumerate(indexes):
                start, stop = self.offsets[row : row + 2]
                mask[dest, self.slots[start:stop]] = True
        return ActionRows({"actions_valid": mask}, self.unpack_logs(indexes))

    @deprecated("removed in 0.3.0; use RolloutBatch.observations")
    def unpack(self, indexes: NDArray[np.int64]) -> ActionRows:
        """Restore selected rows at their original coordinates, never renumbering."""
        return self._unpack(indexes)

    def _unpack(self, indexes: NDArray[np.int64]) -> ActionRows:
        native = self.native
        if native is not None:
            selected = native.select(indexes)
            return ActionRows(
                {
                    key: selected.project(key)
                    for key in ACTION_FIELDS
                    if key in selected.space.shapes
                },
                self.unpack_logs(indexes),
            )
        obs = {
            key: np.full(
                (len(indexes), self.capacity, *value.shape[1:]),
                -1 if key == "action_focus" else 0,
                dtype=value.dtype,
            )
            for key, value in self.fields.items()
        }
        obs["actions_valid"] = np.zeros((len(indexes), self.capacity), dtype=np.float32)
        for dest, row in enumerate(indexes):
            start, stop = self.offsets[row : row + 2]
            slots = self.slots[start:stop]
            for key, value in self.fields.items():
                obs[key][dest, slots] = value[start:stop]
            obs["actions_valid"][dest, slots] = 1
        return ActionRows(obs, self.unpack_logs(indexes))

    @deprecated("removed in 0.3.0; use RolloutBatch.check_behavior")
    def check(
        self,
        actions: NDArray[np.generic],
        selected_logs: NDArray[np.generic],
        *,
        validator: ActionValidator,
    ) -> None:
        """Admit behavior evidence before learning through the chosen backend."""
        validator.check_packed(self, actions, selected_logs)

    @deprecated("removed in 0.3.0; use RolloutBatch.selected_action_types")
    def selected_types(
        self, actions: NDArray[np.generic], type_width: int
    ) -> NDArray[np.generic]:
        result = self._action_columns(
            self._selected_positions(actions), range(type_width)
        )
        return result.argmax(-1).reshape(actions.shape)

    def _selected_positions(self, actions: NDArray[np.generic]) -> np.ndarray:
        rows = np.repeat(np.arange(actions.size), self.legal_counts)
        chosen = self.slots == actions.reshape(-1)[rows]
        if not np.array_equal(rows[chosen], np.arange(actions.size)):
            raise ValueError("selected action absent from packed support")
        return np.flatnonzero(chosen)

    def _decision_rows(self, positions: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.offsets, positions, side="right") - 1

    @deprecated("removed in 0.3.0; use RolloutBatch.action_columns")
    def action_columns(
        self, positions: np.ndarray, columns: Sequence[int]
    ) -> np.ndarray:
        """Project only requested legal offers and columns, in packed behavior order."""
        return self._action_columns(positions, columns)

    def _action_columns(
        self, positions: np.ndarray, columns: Sequence[int]
    ) -> np.ndarray:
        native = self.native
        if native is None:
            return self.fields["actions"][np.ix_(positions, columns)]
        rows = self._decision_rows(positions)
        return native.action_columns(rows, self.slots[positions], columns)

    @property
    def nbytes(self) -> int:
        """Owned array bytes. Native offers are counted with their observation batch."""
        return sum(value.nbytes for value in self.fields.values()) + sum(
            value.nbytes for value in (self.offsets, self.slots, self.log_probabilities)
        )
