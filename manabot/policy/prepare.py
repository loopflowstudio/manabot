"""Host-side index preparation shared by every framework backend.

A policy forward needs integer bookkeeping beside its float arithmetic:
definition-row lookups, record-vocabulary `searchsorted`, legal-action
coordinates, packed GRU schedules and shared-effect CSR routes. That
bookkeeping runs once per batch in Rust (`prepare`), producing a `Prepared`
batch of float features and integer indexes, so a backend's graph
(`manabot.backends.torch.policy`, `manabot.backends.mlx.policy`) holds only
gathers, scatters and arithmetic.

`Tables` holds the checkpoint's lookup buffers (catalog programs, record
vocabulary, naming joins, ownership template) and the observation layout; it is
read from the checkpoint container (`manabot.policy.checkpoint`), never from
the running engine. Preparation has no framework dependency.

The native call binds packed rows to the checkpoint and can admit and project
them together.
"""

from collections.abc import Buffer, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from hashlib import sha256
from typing import Literal, Protocol, TypedDict, get_args

import numpy as np

from manabot.belief.encoding import BeliefRows
from manabot.env.observation import (
    ACTION_TYPE_DIM,
    FACT_ABILITY_RESOLUTION,
    FACT_COMBAT_RESTRICTION,
    FACT_CONTINUATION_PROGRAM,
    FACT_COPY_EXCEPTION,
    FACT_EFFECT,
    FACT_KINDS,
    FACT_TRANSFORMS,
    FACT_TRIGGERING_AMOUNT,
    FACT_USED_ABILITY,
    NAME_ID_KINDS,
)
from manabot.env.shared_effects import (
    NUMBER_TOKEN_KINDS,
    PROGRAM_TOKEN_KIND,
)
from manabot.policy.buckets import (
    MIN_BUCKET,
    object_map,
)
from manabot.policy.decision_memory import MemoryRows, prepare_memory
from manabot.policy.readings import (
    DURATION_FLAGS,
    FACT_COUNT_KINDS,
    PROGRAM_KINDS,
    RANK_SCALE,
    Reading,
    Readings,
    input_width,
    signed_log,
)
from manabot.policy.spans import (
    ObservationSelection,
    ObservationSpans,
    PolicyObservation,
    RowSpans,
    batch_layout,
)
import managym

__all__ = [
    "Prepared",
    "reference_distribution",
]

Array = np.ndarray


class RecordNamespace(IntEnum):
    """Id column families of fact and shared-effect rows (native namespaces)."""

    TOKEN = 1
    NAME = 2
    RESTRICTION = 3


# Fact kinds by how admission and preparation read their id and detail words.
ORDINAL_ID_KINDS = (
    FACT_TRANSFORMS,
    FACT_ABILITY_RESOLUTION,
    FACT_TRIGGERING_AMOUNT,
    FACT_USED_ABILITY,
    FACT_CONTINUATION_PROGRAM,
    FACT_COMBAT_RESTRICTION,
)
NAMED_DETAIL_KINDS = (FACT_EFFECT, FACT_COPY_EXCEPTION)
SEATS = ("agent", "opponent")

_PERMANENT_KEYS = ("agent_permanents", "opponent_permanents")
# All visible object rows in gather order: seats' players, cards, permanents, then stack.
OBJECT_KEYS = (
    "agent_player",
    "opponent_player",
    "agent_cards",
    "opponent_cards",
    *_PERMANENT_KEYS,
    "stack",
)
OBJECT_VALIDITY_KEYS = tuple(f"{key}_valid" for key in OBJECT_KEYS)


# -- checkpoint lookup tables ----------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """How the policy reads its input buffers: one reading per column of each
    buffer's saved prefix (`manabot.policy.readings`). Widths are the lengths."""

    readings: Readings

    def __post_init__(self) -> None:
        for buffer in ("player", "cards", "permanents"):
            agent, opponent = (self.readings.get(f"{seat}_{buffer}") for seat in SEATS)
            if agent != opponent:
                raise ValueError(f"{buffer} readings differ between seats")

    @cached_property
    def widths(self) -> dict[str, int]:
        return {key: len(values) for key, values in self.readings.items()}

    def numeric_width(self, key: str) -> int:
        """How many inputs a buffer's projection receives: the sum of its
        columns' input widths."""
        return sum(map(input_width, self.readings[key]))

    def fact_width(self, *, catalog_ids: bool) -> int:
        """Inputs of the fact projection: the numeric payloads and timestamp,
        the duration flags, and with catalog ids the ordinal id."""
        readings = self.readings["facts"]
        return (
            self.numeric_width("facts")
            + sum(DURATION_FLAGS.get(reading, 0) for reading in readings)
            + int(catalog_ids)
        )

    @cached_property
    def link_columns(self) -> tuple[int, ...]:
        """Permanent columns joining another object (attached to, blocking)."""
        return tuple(
            index
            for index, reading in enumerate(self.readings["agent_permanents"])
            if reading is Reading.GATHER
        )


@dataclass(frozen=True)
class Tables:
    """The checkpoint's integer buffers, under their PyTorch state-dict names."""

    definition_rows: Array | None  # [ids + 1] transport id -> catalog row + 1 (0: none)
    catalog_tokens: Array  # [S, W] token ids of each definition's program
    catalog_lengths: Array  # [S]
    record_name_keys: Array
    record_name_rows: Array
    record_token_keys: Array
    record_token_rows: Array
    record_number_rows: Array  # [6]
    name_definitions: Array  # [names + 1] definition id + 1 per name (0: none)
    name_program_rows: Array  # [names + 1] catalog row + 1 per name
    is_agent: Array  # [N] bool ownership of each object slot
    layout: Layout
    fact_kinds: int = FACT_KINDS
    record_buckets: int = 4096
    slice_keys: Array = field(default_factory=lambda: np.empty((0, 5), dtype=np.int64))
    slice_rows: Array = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    slice_tokens: Array = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.int64)
    )
    slice_lengths: Array = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # Preserve a backend's existing tie order while sorting only host lengths.
    order_lengths: Callable[[Array], Array] | None = None

    def __post_init__(self) -> None:
        # Memory certificates bind exact immutable lookup bytes, never weights
        # or a mutable backend buffer's Python identity.
        for name in self._MEMORY_LOOKUPS:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    np.frombuffer(value.tobytes(), value.dtype).reshape(value.shape),
                )

    _MEMORY_LOOKUPS = (
        "definition_rows",
        "record_name_keys",
        "record_name_rows",
        "record_token_keys",
        "record_token_rows",
        "record_number_rows",
        "name_definitions",
    )

    @cached_property
    def memory_binding(self) -> str:
        from managym.decision_memory import definition_programs

        digest = sha256(str(self.record_buckets).encode())
        digest.update(repr(definition_programs()).encode())
        for name in self._MEMORY_LOOKUPS:
            value = getattr(self, name)
            digest.update(name.encode())
            if value is not None:
                digest.update(str((value.dtype, value.shape)).encode())
                digest.update(value.tobytes())
        return digest.hexdigest()

    @cached_property
    def full_programs(self) -> "CatalogPrograms[Array]":
        return catalog_programs(
            self.catalog_tokens, self.catalog_lengths, order_lengths=self.order_lengths
        )

    def programs(self, rows: Array | None = None) -> "CatalogPrograms[Array]":
        if rows is None:
            return self.full_programs
        return catalog_programs(
            self.catalog_tokens,
            self.catalog_lengths,
            rows,
            order_lengths=self.order_lengths,
        )

    @cached_property
    def full_slices(self) -> "CatalogPrograms[Array]":
        return self.slices()

    def slices(self, rows: Array | None = None) -> "CatalogPrograms[Array]":
        return catalog_programs(
            self.slice_tokens,
            self.slice_lengths,
            rows,
            order_lengths=self.order_lengths,
        )

    # Torch buffer name of each field.
    BUFFERS = {
        "definition_rows": "semantic_cards.definition_rows",
        "catalog_tokens": "semantic_cards.tokens",
        "catalog_lengths": "semantic_cards.lengths",
        "slice_keys": "semantic_cards.slice_keys",
        "slice_rows": "semantic_cards.slice_rows",
        "slice_tokens": "semantic_cards.slice_tokens",
        "slice_lengths": "semantic_cards.slice_lengths",
        "record_name_keys": "semantic_cards.record_name_keys",
        "record_name_rows": "semantic_cards.record_name_rows",
        "record_token_keys": "semantic_cards.record_token_keys",
        "record_token_rows": "semantic_cards.record_token_rows",
        "record_number_rows": "semantic_cards.record_number_rows",
        "name_definitions": "name_candidates.definitions",
        "name_program_rows": "name_candidates.program_rows",
        "is_agent": "_is_agent_template",
    }

    @classmethod
    def from_buffers(
        cls,
        buffers: Mapping[str, Array],
        layout: Layout,
        *,
        fact_kinds: int = FACT_KINDS,
    ) -> "Tables":
        required = {"name_definitions", "is_agent"}
        catalog = {
            "definition_rows",
            "catalog_tokens",
            "catalog_lengths",
            "name_program_rows",
        }
        records = {
            "record_name_keys",
            "record_name_rows",
            "record_token_keys",
            "record_token_rows",
            "record_number_rows",
        }
        slices = {name for name in cls.BUFFERS if name.startswith("slice_")}
        for group in (catalog, records, slices):
            if any(cls.BUFFERS[name] in buffers for name in group):
                required.update(group)
        missing = sorted(
            cls.BUFFERS[name] for name in required if cls.BUFFERS[name] not in buffers
        )
        if missing:
            raise KeyError(f"checkpoint lacks lookup buffers {missing}")
        values = {
            field: np.asarray(buffers[key]) if key in buffers else np.empty(0, np.int64)
            for field, key in cls.BUFFERS.items()
        }
        if cls.BUFFERS["definition_rows"] not in buffers:
            values["definition_rows"] = None
        values["is_agent"] = values["is_agent"].reshape(-1).astype(bool)
        return cls(**values, layout=layout, fact_kinds=fact_kinds)

    def rows(self, ids: Array) -> Array:
        """Catalog rows + 1 of admitted transport ids (`definition_rows`)."""
        return (
            ids.astype(np.int64)
            if self.definition_rows is None
            else self.definition_rows[ids.astype(np.int64)]
        )

    def names(self, namespace: Array | int, words: Array) -> Array:
        """Token-embedding rows of record names (`record_names`)."""
        if not self.catalog_records:
            return words.astype(np.int64) % self.record_buckets
        return _lookup(
            self.record_name_keys, self.record_name_rows, record_key(namespace, words)
        )

    def tokens(self, kinds: Array, words: Array) -> Array:
        """Token-embedding rows of program learning tokens (`record_tokens`)."""
        if not self.catalog_records:
            return words.astype(np.int64) % self.record_buckets
        kinds = kinds.astype(np.int64)
        number = np.isin(kinds, NUMBER_TOKEN_KINDS)
        rows = np.empty_like(kinds)
        rows[number] = self.record_number_rows[kinds[number]]
        if (~number).any():
            rows[~number] = _lookup(
                self.record_token_keys,
                self.record_token_rows,
                record_key(kinds[~number], words[~number]),
            )
        return rows

    @property
    def catalog_records(self) -> bool:
        return self.record_name_keys.size > 0


def record_key(high: Array | int, low: Array) -> Array:
    """One int64 key from a family (namespace or token kind) and a u32 word."""
    return (np.asarray(high, dtype=np.int64) << 32) | (
        low.astype(np.int64) & 0xFFFFFFFF
    )


def _lookup(keys: Array, rows: Array, query: Array) -> Array:
    if query.size == 0:
        return np.zeros(query.shape, dtype=np.int64)
    return rows[np.searchsorted(keys, query).clip(max=len(keys) - 1)]


def record_word(rows: Array, index: int) -> Array:
    """The u32 id at columns `index`, `index + 1` (two 16-bit halves)."""
    return (rows[..., index].astype(np.int64) << 16) | rows[..., index + 1].astype(
        np.int64
    )


# -- packed recurrent schedules ----------------------------------------------------


@dataclass(frozen=True)
class Packed[A]:
    """Variable-length sequences over a flat token table, packed step-major.

    Sequences are sorted by descending length (PyTorch's packing order). Step t
    reads `sizes[t]` live sequences, the prefix of that order. `gather` is the
    flat token of each packed row; `unpack` the packed row of each token;
    `restore` each original sequence's position in the sorted order. `lengths`
    keeps the original sequence boundaries on the host, including after transfer.
    """

    gather: A
    sizes: tuple[int, ...] = field(metadata={"host_only": True})
    unpack: A
    restore: A
    lengths: tuple[int, ...] = field(metadata={"host_only": True})


def pack(
    lengths: Sequence[int] | Array,
    order_lengths: Callable[[Array], Array] | None = None,
) -> Packed[Array]:
    """Schedule sequences of `lengths`; `order_lengths` returns a descending
    order when a backend's tie order differs from the stable default."""
    lengths = np.asarray(lengths, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    order = (
        np.argsort(-lengths, kind="stable")
        if order_lengths is None
        else order_lengths(lengths)
    )
    ordered = lengths[order]
    sizes: list[int] = []
    gather: list[Array] = []
    for step in range(int(lengths.max(initial=0))):
        live = order[: int((ordered > step).sum())]
        sizes.append(len(live))
        gather.append(offsets[live] + step)
    flat = np.concatenate(gather) if gather else np.zeros(0, np.int64)
    unpack = np.empty_like(flat)
    unpack[flat] = np.arange(len(flat))
    restore = np.empty(len(order), dtype=np.int64)
    restore[order] = np.arange(len(order))
    return Packed(flat, tuple(sizes), unpack, restore, tuple(int(n) for n in lengths))


@dataclass(frozen=True)
class CatalogPrograms[A]:
    """Packed definition programs and their one-based output rows."""

    rows: A
    tokens: A
    schedule: Packed[A]


def catalog_programs(
    tokens: Array,
    lengths: Array,
    rows: Array | None = None,
    *,
    order_lengths: Callable[[Array], Array] | None = None,
) -> CatalogPrograms[Array]:
    if rows is None:
        rows = np.arange(1, len(lengths) + 1, dtype=np.int64)
    selected_lengths = lengths[rows - 1]
    schedule = pack(selected_lengths, order_lengths)
    if len(rows):
        flat = np.concatenate(
            [
                tokens[row - 1, :length]
                for row, length in zip(rows, selected_lengths, strict=True)
            ]
        )
    else:
        flat = np.zeros(0, np.int64)
    return CatalogPrograms(rows, flat[schedule.gather], schedule)


# -- prepared batches --------------------------------------------------------------


@dataclass(frozen=True)
class ProgramJoins[A]:
    frame_facts: A  # [P] flat continuation program fact rows
    frames: A  # [P] flat frames
    reference_tokens: A  # [J] program tokens with execution or clause references
    reference_objects: A  # [J] flat object rows
    reference_object_mask: A  # [J] bool, true for live objects and players
    reference_definitions: A  # [J] definition rows (0: none)
    reference_counts: A  # [J] number of targets named by the token


@dataclass(frozen=True)
class FactPrograms[A]:
    """Live program tokens and their occurrence schedule.

    Native preparation uses program roles to distinguish a frame's source
    program and execution under explicit joins.
    """

    rows: A  # [T] flat fact row of each program token
    numbers: A  # [T] signed integers; log1p stays in the backend
    positions: A  # [B*F] token position of each fact row
    mask: A  # [B*F] bool
    schedule: Packed[A]
    joins: ProgramJoins[A] | None = None


@dataclass(frozen=True)
class FactRoutes[A]:
    kinds: A  # [B,F]
    columns: A  # [B,F,6] numeric columns
    id_rows: A  # [B,F] token rows of named ids
    id_mask: A  # [B,F]
    detail_rows: A
    detail_mask: A
    token_rows: A  # program token rows
    token_mask: A
    source_rows: A  # [B,F] catalog row + 1
    targets: A  # [B*F] flat object index
    linked: A  # [B,F] float
    programs: FactPrograms[A] | None
    # Live rows only, as [1,R]; `targets` still name each row's observation.
    compact: bool = False


@dataclass(frozen=True)
class EffectRoutes[A]:
    numeric: A  # [L,8]
    controller: A  # [L] flat object index
    controller_mask: A
    source_object: A
    source_object_mask: A
    modification_rows: A  # [L]
    source_rows: A  # [L] catalog row + 1
    detail_rows: A  # [Dt]
    detail_kinds: A  # [Dt]
    detail_numbers: A  # [Dt] signed integers, before backend log1p
    detail_is_number: A  # [Dt] float
    token_indexes: A  # [sum lengths] rows of the header+detail token table
    schedule: Packed[A]
    routes: A  # [M] flat object index
    member_records: A  # [M]


@dataclass(frozen=True)
class EventRows[A]:
    """Public history joins and integer ages; log1p stays in the backend."""

    kinds: A
    amounts: A
    ages: A
    validity: A
    counts: A
    definitions: A
    owners: A
    zones: A
    focus: A
    focus_mask: A
    status: A


@dataclass(frozen=True)
class CompactAttention[A]:
    """Place packed tokens into [batch, longest live sequence] for batched SDPA."""

    batches: A
    slots: A
    key_mask: A  # [B,1,1,max_live], additive zero for a live key, -inf for padding


@dataclass(frozen=True)
class PackedAttention[A]:
    """Flat object indexes per group (-1 pads), and inverse gather for the heads."""

    groups: tuple[A, ...]
    restore: A  # [B,N] into the concatenated outputs plus a final zero vector


type AttentionLayout = Literal[
    "padded", "used_columns", "bucketed_columns", "packed_groups", "live_tokens"
]
ATTENTION_LAYOUTS: tuple[AttentionLayout, ...] = get_args(AttentionLayout.__value__)
# Fact layout. `used_columns` drops fact columns invalid in every row;
# `live_rows` routes live facts as one `[1,R]` row; `bucketed_live_rows`
# pads that row with unlinked facts to bound distinct device shapes.
type FactLayout = Literal["padded", "used_columns", "live_rows", "bucketed_live_rows"]
FACT_LAYOUTS: tuple[FactLayout, ...] = get_args(FactLayout.__value__)


@dataclass(frozen=True)
class FrameParents[A]:
    """Parent and child slots at one depth in the flattened [B,R] frame table."""

    parents: A
    children: A


@dataclass(frozen=True)
class Prepared[A]:
    """One admitted observation batch, ready for a backend policy."""

    batch: int
    agent_player: A
    opponent_player: A
    agent_cards: A
    opponent_cards: A
    permanents: A  # [B,2,P,numeric]
    validity: A  # [B,N]
    card_rows: A  # [B,2,C]
    known_rows: A  # [B,2,K]
    known_counts: A  # [B,2,K] raw counts; divide after the embedding product
    library_rows: A  # [B,2,L], catalog definitions at known positions
    library_weights: A  # [B,2,L], reciprocal one-based position; zero padding
    deck_rows: A  # [B,2,R]
    deck_counts: A  # [B,2,R,4] already / 60
    permanent_rows: A  # [B,2,P]
    stack: A  # [B,S,numeric]
    stack_rows: A  # [B,S]
    stack_targets: A  # [B*S] flat object index
    stack_mask: A  # [B,S] float
    link_targets: tuple[A, ...]  # per link column [B*2P] flat object index
    link_masks: tuple[A, ...]  # [B,2P] float
    facts: FactRoutes[A]
    effects: EffectRoutes[A] | None
    relation_features: A  # [B,R,44]
    relation_valid: A  # [B,R]
    relation_rows: A  # [B,R,2] catalog rows + 1
    relation_objects: tuple[A, ...]  # per object column [B*R] flat index
    relation_object_masks: tuple[A, ...]
    frame_indexes: A  # [B*R] flat frame slot
    # Legal actions, row-major over [B,A].
    legal: A  # [B,A] bool
    legal_batches: A  # [K]
    legal_slots: A  # [K] original action coordinates
    logit_positions: A  # [B,A] index into K (0 where illegal)
    action_features: A  # [K, numeric action columns]
    action_frames: A  # [K] flat frame slot
    action_frame_mask: A  # [K] float
    name_rows: A  # [K]
    name_mask: A
    group_first: A
    group_last: A
    group_mask: A
    group_counts: A
    candidate_rows: A  # [K] catalog row + 1
    focus: A  # [K,F] flat object index
    focus_mask: A  # [K,F] float
    is_agent: A  # [B,N] includes explicit belief ownership
    action_slices: A | None = None  # [K] printed program or offered mode/clause
    stack_slices: A | None = None  # [B,S] printed program
    relation_slices: A | None = None  # [B,R,2] printed program and clause
    relation_clause_tokens: A | None = None  # [B,R] one-based own-program states
    slice_programs: CatalogPrograms[A] | None = None
    frame_parents: tuple[FrameParents[A], ...] = ()
    decision_frames: A | None = None  # [B], flat frame slots or -1
    # Dense attention can skip columns empty in every observation.
    attention_columns: A | None = None
    # Configuration identity, independent of a particular model instance.
    binding: str = ""
    programs: CatalogPrograms[A] | None = None
    belief: BeliefRows[A] | None = None
    events: EventRows[A] | None = None
    memory: MemoryRows[A] | None = None
    live_index: A | None = None  # flat valid slots, including the optional value token
    live_offsets: A | None = None  # [B+1] cumulative live-token counts
    compact_attention: CompactAttention[Array] | None = field(
        default=None, metadata={"host_only": True}
    )
    legal_support: bool = True  # every observation has a legal action
    # A serving scope may bound this batch's lifetime without changing its rows.
    guard: Callable[[object], None] | None = None
    bucket_needs: np.ndarray | None = field(default=None, metadata={"host_only": True})
    packed_attention: PackedAttention[A] | None = None

    @property
    def slab_type(self) -> type[Buffer] | None:
        """Identify the buffer owners of the packed host projection."""
        owner = getattr(self.legal, "base", None)
        if owner is None:
            return None
        from managym._managym import _PreparedBuffer

        return type(owner) if isinstance(owner, _PreparedBuffer) else None


def object_ownership(cards: int, permanents: int) -> np.ndarray:
    """Ownership of the two players and their card and permanent slots."""
    return np.repeat([True, False] * 3, [1, 1, cards, cards, permanents, permanents])


MIN_LIVE_FACT_ROWS = 64


type PackedBuffers = tuple[
    tuple[Buffer, Buffer, Buffer, Buffer],
    list[tuple[str, int, int, tuple[int, ...]]],
    list[int],
    list[int],
    Buffer | None,
    tuple[tuple[Buffer, Buffer, Buffer], int] | None,
    bool,
]


class NativePackedInput(Protocol):
    def admit(self, batch: managym.ObservationBatch) -> None: ...

    def prepare(
        self, batch: managym.ObservationBatch, options: "PackedOptions", admit: bool
    ) -> PackedBuffers: ...


@dataclass(frozen=True)
class PackedInput:
    """Checkpoint tables bound to the native admission and projection plan."""

    tables: Tables
    native: NativePackedInput


class PackedOptions(TypedDict):
    capacities: dict[str, int]
    remap: list[int] | None
    attention: AttentionLayout
    facts: FactLayout
    value_token: bool
    memory: bool
    select_programs: bool
    belief: tuple[int, list[list[tuple[bool, bool]]]] | None


def bind_packed_input(
    layout: managym.ObservationLayout,
    tables: Tables,
    definition_count: int,
    *,
    include_own: bool,
    explicit_joins: bool = False,
    read_memory: bool = False,
    read_events: bool = False,
) -> PackedInput:
    from managym._managym import _policy_input

    lookup = tables.definition_rows
    native = _policy_input(
        layout,
        definition_rows=None if lookup is None else lookup.tolist(),
        definition_count=definition_count,
        name_definitions=tables.name_definitions.tolist(),
        records={
            "names": tables.record_name_keys.tolist(),
            "tokens": tables.record_token_keys.tolist(),
            "token_namespace": int(RecordNamespace.TOKEN),
            "name_namespace": int(RecordNamespace.NAME),
            "restriction_namespace": int(RecordNamespace.RESTRICTION),
            "ordinal_ids": ORDINAL_ID_KINDS,
            "name_ids": NAME_ID_KINDS,
            "named_details": NAMED_DETAIL_KINDS,
            "restriction": FACT_COMBAT_RESTRICTION,
            "programs": PROGRAM_KINDS,
            "effect_program_tokens": PROGRAM_TOKEN_KIND.tolist(),
        },
        readings={
            "columns": {
                key: [str(reading) for reading in readings]
                for key, readings in tables.layout.readings.items()
            },
            "name_rows": tables.record_name_rows.tolist(),
            "token_rows": tables.record_token_rows.tolist(),
            "number_rows": tables.record_number_rows.tolist(),
            "record_buckets": tables.record_buckets,
            "fact_counts": FACT_COUNT_KINDS,
            "fact_divisors": layout.csr_fact_divisors,
            "fact_kinds": tables.fact_kinds,
            "rank_scale": RANK_SCALE,
            "log_counts": signed_log(np.arange(256)).tolist(),
            "min_bucket": MIN_BUCKET,
            "min_fact_bucket": MIN_LIVE_FACT_ROWS,
        },
        include_own=include_own,
        explicit_joins=explicit_joins,
        slices=list(
            zip(tables.slice_keys.tolist(), tables.slice_rows.tolist(), strict=True)
        )
        if explicit_joins
        else None,
        read_memory=read_memory,
        read_events=read_events,
    )
    return PackedInput(tables, native)


_SLAB_DTYPES = tuple(map(np.dtype, (np.float32, np.int64, np.int32, np.bool_)))


def _slab_schedule(
    lengths: list[int],
    views: dict[str, Array],
    order_lengths: Callable[[Array], Array] | None = None,
) -> Packed[Array]:
    schedule = pack(lengths, order_lengths)
    for name in ("gather", "unpack", "restore"):
        np.copyto(views[name], getattr(schedule, name))
    return Packed(**views, sizes=schedule.sizes, lengths=schedule.lengths)


def prepare(
    obs: ObservationSpans,
    plan: PackedInput,
    *,
    attention: AttentionLayout = "padded",
    facts: FactLayout = "padded",
    value_token: bool = False,
    memory_summaries: int = 0,
    memory_fold: bool = False,
    memory_roots: Mapping[str, int] | None = None,
    binding: str = "",
    select_programs: bool = False,
    program_definitions: Array | None = None,
    belief: BeliefRows[Array] | None = None,
    admit: bool = True,
    include_programs: bool = True,
) -> Prepared[Array]:
    """Admit packed game rows and build the arrays a backend forward reads.

    `attention` and `facts` choose the object-attention and fact layouts
    (`AttentionLayout`, `FactLayout`); a backend picks them from its device
    and purpose. Unknown layouts raise `ValueError`.
    Bucketed observations retain their original action capacity.
    Counts and signed integers stay raw where backend arithmetic determines
    rounding. The input belongs to `binding`, not to a particular model instance.
    """
    if attention not in ATTENTION_LAYOUTS:
        raise ValueError(f"unknown attention layout {attention!r}")
    if facts not in FACT_LAYOUTS:
        raise ValueError(f"unknown fact layout {facts!r}")
    tables = plan.tables
    remap = None if obs.buckets is None else object_map(obs.buckets)
    (
        slabs,
        descriptions,
        fact_lengths,
        effect_lengths,
        definition_rows,
        compact_buffers,
        legal_support,
    ) = plan.native.prepare(
        obs.batch,
        {
            "capacities": obs.capacities if obs.buckets is not None else {},
            "remap": None if remap is None else remap.tolist(),
            "attention": attention,
            "facts": facts,
            "value_token": value_token,
            "memory": bool(memory_summaries),
            "select_programs": include_programs and select_programs,
            "belief": None
            if belief is None
            else (
                belief.validity.shape[1],
                [
                    list(zip(valid, own, strict=True))
                    for valid, own in zip(
                        (belief.validity != 0).tolist(),
                        (belief.owners == 0).tolist(),
                        strict=True,
                    )
                ],
            ),
        },
        admit,
    )
    arrays: dict[str, Array] = {}
    nested: dict[str, dict[str, Array]] = {}
    for name, dtype, start, shape in descriptions:
        kind = _SLAB_DTYPES[dtype]
        value = np.ndarray(
            shape, dtype=kind, buffer=slabs[dtype], offset=start * kind.itemsize
        )
        parent, _, key = name.rpartition("/")
        if parent:
            nested.setdefault(parent, {})[key] = value
        else:
            arrays[key] = value
    programs = nested.get("facts/programs")
    joins = nested.get("facts/programs/joins")
    effects = nested.get("effects")
    events = nested.get("events")
    packed = nested.get("packed_attention")
    memory = (
        prepare_memory(obs, tables, fold=memory_fold, roots=memory_roots)
        if memory_summaries
        else None
    )
    definitions = (
        None if definition_rows is None else np.frombuffer(definition_rows, np.int64)
    )
    if definitions is not None:
        # Callers such as the hand predictor read definitions no row references.
        extra = [] if memory is None else [memory.reference_definitions]
        if program_definitions is not None:
            extra.append(tables.rows(program_definitions.reshape(-1)))
        if extra:
            definitions = np.union1d(definitions, np.concatenate(extra))
            definitions = definitions[definitions > 0]
    links = len(tables.layout.link_columns)
    compact = None
    if compact_buffers is not None:
        (batches, slots, mask), width = compact_buffers
        compact = CompactAttention(
            np.frombuffer(batches, np.int64),
            np.frombuffer(slots, np.int64),
            np.frombuffer(mask, np.float32).reshape(obs.batch.batch_size, 1, 1, width),
        )
    slices = None
    if include_programs and tables.slice_lengths.size:
        if select_programs:
            indexes = np.unique(
                np.concatenate(
                    [
                        arrays[key].reshape(-1)
                        for key in ("action_slices", "stack_slices", "relation_slices")
                    ]
                )
            )
            slices = tables.slices(indexes[indexes > 0])
        else:
            slices = tables.full_slices
    return Prepared(
        **arrays,
        slice_programs=slices,
        batch=obs.batch.batch_size,
        legal_support=legal_support,
        binding=binding,
        bucket_needs=obs.needs,
        link_targets=tuple(nested["link_targets"][str(i)] for i in range(links)),
        link_masks=tuple(nested["link_masks"][str(i)] for i in range(links)),
        relation_objects=tuple(nested["relation_objects"][str(i)] for i in range(2)),
        relation_object_masks=tuple(
            nested["relation_object_masks"][str(i)] for i in range(2)
        ),
        frame_parents=tuple(
            FrameParents(**level)
            for name, level in nested.items()
            if name.startswith("frame_parents/")
        ),
        facts=FactRoutes(
            **nested["facts"],
            programs=FactPrograms(
                **programs,
                joins=ProgramJoins(**joins) if joins is not None else None,
                schedule=_slab_schedule(
                    fact_lengths,
                    nested["facts/programs/schedule"],
                    tables.order_lengths,
                ),
            )
            if programs is not None
            else None,
            compact=facts in ("live_rows", "bucketed_live_rows"),
        ),
        effects=EffectRoutes(
            **effects,
            schedule=_slab_schedule(effect_lengths, nested["effects/schedule"]),
        )
        if effects is not None
        else None,
        events=EventRows(**events) if events is not None else None,
        compact_attention=compact,
        packed_attention=PackedAttention(
            tuple(nested["packed_attention/groups"].values()), **packed
        )
        if packed is not None
        else None,
        memory=memory,
        belief=belief,
        programs=tables.programs(definitions)
        if include_programs and tables.definition_rows is not None
        else None,
    )


def reference_distribution(
    obs: PolicyObservation | ObservationSpans, kind: str
) -> Array:
    """Full-support KL reference [B,A], with zero mass off the legal offers."""
    if kind not in {"uniform", "action_type_uniform"}:
        raise ValueError(f"unknown reference: {kind}")
    if kind == "uniform" and isinstance(
        obs, (ObservationSelection, managym.ObservationBatch)
    ):
        counts = np.asarray(obs.action_counts, dtype=np.int32)
        capacity = obs.layout.limits.actions
        if (counts == 0).any():
            raise ValueError("reference requires at least one legal offer per row")
        return ((np.arange(capacity) < counts[:, None]) / counts[:, None]).astype(
            np.float32
        )
    if isinstance(obs, ObservationSelection):
        obs = obs.spans
    if isinstance(obs, managym.ObservationBatch):
        shape = obs.layout.shapes["actions"]
        actions = RowSpans.from_table(
            obs.tables()["actions"],
            batch_layout(obs.layout).records["actions"],
            shape,
            obs.batch_size,
        )
        capacity = shape[0]
    elif isinstance(obs, ObservationSpans):
        actions = obs.tables["actions"]
        capacity = (
            obs.buckets.capacities["actions"]
            if obs.buckets
            else obs.capacities["actions"]
        )
    else:
        raise TypeError("reference requires an observation batch or selection")

    rows, slots = actions.coordinates
    features = (
        actions.integers[:, :ACTION_TYPE_DIM] if kind == "action_type_uniform" else None
    )
    return offer_probabilities((actions.groups[0], capacity), rows, slots, features)


def offer_probabilities(
    shape: tuple[int, int], rows: Array, slots: Array, types: Array | None
) -> Array:
    weights = np.zeros(shape, np.float32)
    if types is None:
        weights[rows, slots] = 1
    else:
        # Each type gets one unit of mass, shared by the offers of that type.
        groups = rows * types.shape[1] + types.argmax(-1)
        weights[rows, slots] = 1 / np.bincount(groups)[groups]
    total = weights.sum(axis=1, keepdims=True)
    if (total == 0).any():
        raise ValueError("reference requires at least one legal offer per row")
    return weights / total
