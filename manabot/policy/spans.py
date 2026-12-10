"""Read the immutable v11 CSR export in the model's original object coordinates.

Each table has one span per batch row, or two viewer-relative seat spans.
Only outputs whose model shape includes padding need to materialize those slots.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np

from manabot.env.memory_store import (
    MEMORY_FIELDS,
    RetainedMemory,
)
from manabot.env.observation import (
    FACT_KIND_INDEX,
    FACT_VALUE_INDEX,
    ObservationSpace,
    column,
)
from manabot.policy.buckets import AXES, BucketSizes, sizes_of
import managym


@dataclass(frozen=True)
class RecordLayout:
    dtype: np.dtype
    # Positions in the checkpoint's logical column order, including full words.
    fields: tuple[tuple[str, int], ...]
    words: tuple[int, ...]
    width: int


@dataclass(frozen=True)
class BatchLayout:
    records: dict[str, RecordLayout]
    fact_divisors: np.ndarray
    shapes: dict[str, tuple[int, ...]]
    axis_buffers: dict[str, list[tuple[str, int]]]
    axis_capacities: dict[str, int]


@lru_cache(maxsize=32)
def batch_layout(layout: managym.ObservationLayout) -> BatchLayout:
    """Bind NumPy views to the immutable producer layout once per layout."""
    arrays = layout.arrays
    records = {}
    for key, fields in layout.csr_fields.items():
        array = arrays[key]
        width = len(array["columns"])
        indexes = {index for _, _, index in fields}
        dtype = (
            np.dtype(fields[0][1])
            if "element" in array
            else np.dtype([(name, dtype) for name, dtype, _ in fields])
        )
        records[key] = RecordLayout(
            dtype,
            tuple((name, index) for name, _, index in fields),
            tuple(i for i in sorted(indexes) if i + 1 < width and i + 1 not in indexes),
            width,
        )
    scales = layout.csr_fact_divisors
    divisors = np.ones(max(scales) + 1, np.float32)
    for kind, divisor in scales.items():
        divisors[kind] = divisor
    shapes, axis_buffers = layout.shapes, layout.axis_buffers
    axis_capacities = {}
    for axis, fields in axis_buffers.items():
        key, dimension = fields[0]
        axis_capacities[axis] = shapes[key][dimension]
    return BatchLayout(records, divisors, shapes, axis_buffers, axis_capacities)


def full_word(rows: np.ndarray, index: int) -> np.ndarray:
    """Unsigned catalog key for an already complete signed int32 field."""
    return rows[..., index].view(np.uint32).astype(np.int64)


@dataclass(frozen=True)
class RowSpans:
    records: np.ndarray
    layout: RecordLayout
    offsets: np.ndarray
    groups: tuple[int, ...]

    @classmethod
    def from_table(
        cls,
        table: tuple[bool, bytes, bytes],
        layout: RecordLayout,
        shape: tuple[int, ...],
        batch_size: int,
    ) -> "RowSpans":
        seat_axis, offsets, values = table
        axis = int(seat_axis)
        records = np.frombuffer(values, layout.dtype)
        if layout.dtype.names is None:
            records = records.reshape(-1, *shape[axis + 1 :])
        return cls(
            records,
            layout,
            np.frombuffer(offsets, np.int32),
            (batch_size, *shape[:axis]),
        )

    @cached_property
    def integers(self) -> np.ndarray:
        """Integer joins, flags and whole words in logical column order."""
        if self.records.dtype.names is None:
            return self.records
        if (
            all(self.records.dtype[name] == np.int32 for name, _ in self.layout.fields)
            and not self.layout.words
        ):
            return self.records.view(np.int32).reshape(
                len(self.records), self.layout.width
            )
        out = np.zeros((len(self.records), self.layout.width), np.int32)
        for name, index in self.layout.fields:
            field = self.records[name]
            if field.dtype.kind != "f":
                out[:, index] = field
        out.flags.writeable = False
        return out

    def features(self) -> np.ndarray:
        """Export physical fields in the dense layout and decode word halves."""
        out = np.zeros((len(self.records), self.layout.width), np.float32)
        for name, index in self.layout.fields:
            field = self.records[name]
            if index in self.layout.words:
                bits = field.view(np.uint32)
                out[:, index] = bits >> 16
                out[:, index + 1] = bits & 65535
            else:
                out[:, index] = field
        return out

    @cached_property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets).reshape(self.groups)

    @cached_property
    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Group and local slot of each packed row, in encoder order."""
        groups = np.repeat(np.arange(self.counts.size), self.counts.ravel())
        return groups, np.arange(len(groups)) - self.offsets[groups]

    def group(self, index: int) -> np.ndarray:
        return self.integers[self.offsets[index] : self.offsets[index + 1]]

    def mask(self, capacity: int) -> np.ndarray:
        return np.arange(capacity) < self.counts[..., None]

    def scatter(self, values: np.ndarray, capacity: int, fill: int = 0) -> np.ndarray:
        shape = (self.counts.size, capacity, *values.shape[1:])
        out = np.full(shape, fill, dtype=values.dtype)
        out[self.coordinates] = values
        return out.reshape(*self.groups, capacity, *values.shape[1:])


type BatchRow = tuple[managym.ObservationBatch, int]


@dataclass(frozen=True, eq=False)
class ObservationSelection:
    """Immutable native coordinates in consumer order, with optional interned memory.

    A policy reads the selected CSR spans. Inspection projects a single logical
    field into configured coordinates.
    """

    space: ObservationSpace
    coordinates: tuple[BatchRow, ...]
    memory: RetainedMemory | None = None
    # An empty batch retains the overflow mode without pinning source rows.
    # Some pickles carry only the layout in this position.
    empty_source: managym.ObservationBatch | managym.ObservationLayout | None = None

    def __post_init__(self) -> None:
        if self.memory is not None and len(self.coordinates) != len(
            self.memory.prefixes
        ):
            raise ValueError("decision-memory prefix batch mismatch")

    def __len__(self) -> int:
        return len(self.coordinates)

    @property
    def seats(self) -> np.ndarray:
        return self.project("agent_player")[:, 0, column("agent_player", "seat")]

    @property
    def action_capacity(self) -> int:
        return self.layout.limits.actions

    def __reduce__(
        self,
    ) -> tuple[
        type,
        tuple[
            ObservationSpace,
            column,
            tuple[BatchRow, ...],
            RetainedMemory | None,
            managym.ObservationBatch | managym.ObservationLayout | None,
        ],
    ]:
        # Cached projections stay behind.
        return ObservationSelection, (
            self.space,
            self.coordinates,
            self.memory,
            self.empty_source,
        )

    @classmethod
    def from_batch(
        cls,
        space: ObservationSpace,
        batch: managym.ObservationBatch,
        memory: RetainedMemory | None = None,
    ) -> "ObservationSelection":
        """Select every row, retaining the layout even for a zero-row batch."""
        return cls(
            space,
            tuple((batch, i) for i in range(batch.batch_size)),
            memory,
            batch if batch.batch_size == 0 else None,
        )

    @classmethod
    def concatenate(
        cls, parts: Sequence["ObservationSelection"]
    ) -> "ObservationSelection":
        """Append native coordinates and retained prefixes without projecting a table."""
        if not parts:
            raise ValueError("cannot concatenate empty observation selections")
        first = parts[0]
        capacities = first.memory.capacities if first.memory is not None else None
        config = first.space.config
        for part in parts[1:]:
            if part.layout != first.layout:
                raise ValueError("native observation layouts differ")
            other = part.space.config
            if (
                other.decision_memory_include_own != config.decision_memory_include_own
                or other.mana_payment != config.mana_payment
                or other.mana_floats != config.mana_floats
            ):
                raise ValueError("native observation configs differ")
            memory = part.memory
            if (memory.capacities if memory is not None else None) != capacities:
                raise ValueError("native observation memory capacities differ")
        if len(parts) == 1:
            return first
        coords = tuple(coord for part in parts for coord in part.coordinates)
        return cls(
            first.space,
            coords,
            RetainedMemory(
                tuple(
                    prefix
                    for part in parts
                    if part.memory is not None
                    for prefix in part.memory.prefixes
                ),
                capacities,
            )
            if capacities is not None
            else None,
            None if coords else first.batch,
        )

    @cached_property
    def layout(self) -> managym.ObservationLayout:
        """The producer layout shared by the selected native rows."""
        source = self.coordinates[0][0] if self.coordinates else self.batch
        return source.layout

    @cached_property
    def batch(self) -> managym.ObservationBatch:
        if not self.coordinates:
            if isinstance(self.empty_source, managym.ObservationBatch):
                return self.empty_source
            return managym.encode_observation_batch(
                [], self.empty_source or self.space.layout
            )
        source = self.coordinates[0][0]
        if source.batch_size == len(self.coordinates) and all(
            batch is source and index == i
            for i, (batch, index) in enumerate(self.coordinates)
        ):
            return source
        return source.gather(self.coordinates)

    @cached_property
    def action_counts(self) -> np.ndarray:
        """Native legal prefix lengths in consumer order, without gathering other tables."""
        sources: dict[managym.ObservationBatch, list[int]] = {}
        counts = np.empty(len(self.coordinates), np.int32)
        for i, (batch, row) in enumerate(self.coordinates):
            if batch not in sources:
                sources[batch] = batch.action_counts
            counts[i] = sources[batch][row]
        counts.flags.writeable = False
        return counts

    @cached_property
    def spans(self) -> "ObservationSpans":
        return observation_spans(self.batch, self.space, bucketed=False, objects=False)

    @cached_property
    def fields(self) -> tuple[str, ...]:
        """Projectable fields. Interned decision memory lives on the selection."""
        return tuple(
            key
            for key in self.layout.shapes
            if self.memory is None or key not in MEMORY_FIELDS
        )

    def project(self, key: str) -> np.ndarray:
        """Editable logical field in configured coordinates, independent of native storage."""
        if key not in self.fields:
            raise KeyError(key)
        if key == "actions_valid":
            return (
                np.arange(self.layout.limits.actions) < self.action_counts[:, None]
            ).astype(np.float32)
        if not self.coordinates:
            return np.empty((0, *self.layout.shapes[key]), self.layout.dtypes[key])
        return self.spans.dense(key)

    def select(self, indexes: np.ndarray | slice) -> "ObservationSelection":
        coords = (
            self.coordinates[indexes]
            if isinstance(indexes, slice)
            else tuple(self.coordinates[i] for i in indexes)
        )
        memory = self.memory.select(indexes) if self.memory is not None else None
        empty = self.empty_source
        if self.coordinates and not coords:
            empty = self.coordinates[0][0].gather([])
        return ObservationSelection(self.space, coords, memory, empty)

    def action_columns(
        self, rows: np.ndarray, slots: np.ndarray, columns: Sequence[int]
    ) -> np.ndarray:
        """Read selected actions in their source batches without gathering other tables."""
        by_batch: dict[managym.ObservationBatch, list[tuple[int, int, int]]] = {}
        for dest, (row, slot) in enumerate(zip(rows, slots, strict=True)):
            batch, index = self.coordinates[row]
            by_batch.setdefault(batch, []).append((dest, index, int(slot)))
        out = np.empty((len(rows), len(columns)), np.float32)
        for batch, selected in by_batch.items():
            _, offsets, values = batch.tables()["actions"]
            layout = batch_layout(batch.layout).records["actions"]
            dest, index, slot = np.asarray(selected, np.intp).T
            records = np.frombuffer(values, layout.dtype)[
                np.frombuffer(offsets, np.int32)[index] + slot
            ]
            names = {i: name for name, i in layout.fields}
            for j, col in enumerate(columns):
                out[dest, j] = records[names[col]]
        return out

    def live_memory(
        self, index: int, starts: tuple[int, ...]
    ) -> tuple[np.ndarray, ...]:
        """Project the changed suffix after the last interned record boundary."""
        result = []
        for key, skip in zip(MEMORY_FIELDS, starts, strict=True):
            spans = self.spans.tables[key]
            start, stop = spans.offsets[index : index + 2]
            result.append(
                replace(spans, records=spans.records[start + skip : stop]).features()
            )
        return tuple(result)


type PolicyObservation = managym.ObservationBatch | ObservationSelection


@dataclass(frozen=True)
class ObservationSpans:
    batch: managym.ObservationBatch
    capacities: dict[str, int]
    buckets: BucketSizes | None
    needs: np.ndarray | None

    memory: RetainedMemory | None = None

    @cached_property
    def tables(self) -> dict[str, RowSpans]:
        schema = batch_layout(self.batch.layout)
        return {
            key: RowSpans.from_table(
                table, schema.records[key], schema.shapes[key], self.batch.batch_size
            )
            for key, table in self.batch.tables().items()
        }

    def fact_payloads(self, rows: np.ndarray) -> np.ndarray:
        values = rows[..., FACT_VALUE_INDEX : FACT_VALUE_INDEX + 2].astype(np.float32)
        divisors = batch_layout(self.batch.layout).fact_divisors
        return values / divisors[rows[..., FACT_KIND_INDEX], None]

    def dense(self, key: str) -> np.ndarray:
        name = key.removesuffix("_valid")
        spans = self.tables[name]
        if name != key:
            return spans.mask(self.capacities[name]).astype(np.float32)
        if spans.records.dtype.names is None:
            values = spans.records
        else:
            values = spans.features()
            if key == "facts":
                values[:, FACT_VALUE_INDEX : FACT_VALUE_INDEX + 2] = self.fact_payloads(
                    spans.integers
                )
        return spans.scatter(
            values, self.capacities[name], -1 if key == "action_focus" else 0
        ).astype(np.int32 if key == "action_focus" else np.float32, copy=False)


def observation_spans(
    batch: managym.ObservationBatch | ObservationSelection,
    space: ObservationSpace,
    *,
    bucketed: bool,
    objects: bool,
    minimum_needs: np.ndarray | None = None,
) -> ObservationSpans:
    """Check the model's coordinates and read capacities from the native batch."""
    memory = None
    if type(batch) is ObservationSelection:
        memory = batch.memory
        batch = batch.batch
    if type(batch) is not managym.ObservationBatch:
        raise ValueError("native observation layout differs from policy")
    layout = batch.layout
    if not space.layout.accepts_layout(layout):
        raise ValueError("native observation layout differs from policy")
    schema = batch_layout(layout)
    tables = batch.tables()
    capacities = {
        key: schema.shapes[key][int(table[0])] for key, table in tables.items()
    }
    needs = buckets = None
    if bucketed:
        needs = np.zeros((batch.batch_size, len(AXES)), dtype=np.int64)
        for axis, fields in schema.axis_buffers.items():
            extent = needs[:, AXES.index(axis)]
            for key, _ in fields:
                table = tables.get(key)
                if table is not None:
                    seat_axis, offsets, _ = table
                    counts = np.diff(np.frombuffer(offsets, np.int32))
                    if seat_axis:
                        counts = counts.reshape(
                            batch.batch_size, schema.shapes[key][0]
                        ).max(1)
                    np.maximum(extent, counts, out=extent)
        if minimum_needs is not None:
            np.maximum(needs, minimum_needs, out=needs)
        buckets = sizes_of(needs, schema.axis_capacities, objects=objects)
        for axis, fields in schema.axis_buffers.items():
            for key, _ in fields:
                if key in tables:
                    capacities[key] = buckets.sizes[axis]
    return ObservationSpans(batch, capacities, buckets, needs, memory)
