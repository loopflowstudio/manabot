"""Bind packed Scene rows to shared runtime programs and printed card text.

Node, offer and edge references select rows in one embedding table. The
printed card bank supplies one row per visible definition. Runtime text and
printed programs with identity dropout share contextual encoding and spans.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from typing import NamedTuple

import numpy as np

from manabot.policy.prepare import Prepared, pack
from manabot.policy.readings import (
    ColumnKind,
    ColumnReading,
    input_width,
    kind_reading,
    read_numeric,
    signed_log,
)
from manabot.scene.config import Encoder
from manabot.scene.rows import PackedScenes, SceneRow, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
import managym
from managym._managym import _Scene

type Word = tuple[int, int]
type Program = tuple[Word, ...]
_NUMBER_KINDS = (TOKEN_KINDS["integer"], TOKEN_KINDS["boolean"])
_DEFINITION = TOKEN_KINDS["definition_ref"]


class BoundProgram(NamedTuple):
    words: tuple[int, ...]
    numbers: tuple[int, ...]
    cards: tuple[int, ...]


@dataclass(frozen=True)
class Vocabulary:
    words: dict[Word, int]
    # Current catalog row -> learned row keyed by definition identity. Zero is absent.
    cards: tuple[int, ...]
    card_keys: tuple[str, ...]
    printed: tuple[tuple[Program, ...], ...]
    column_kinds: dict[Word, tuple[ColumnKind, ...]]
    columns: dict[Word, tuple[ColumnReading, ...]]

    @cached_property
    def card_bank(self) -> tuple[tuple[Program, ...], ...]:
        return tuple(
            tuple(text for text in texts if not uses_identity(text))
            for texts in self.printed
        )

    @cached_property
    def identity_programs(self) -> tuple[tuple[Program, ...], ...]:
        return tuple(
            tuple(text for text in texts if uses_identity(text))
            for texts in self.printed
        )

    @cached_property
    def bound_printed(self) -> dict[Program, BoundProgram]:
        # Cache the static lookup indices, independent of the model weights.
        return {
            text: self.bind(text)
            for text in dict.fromkeys(text for texts in self.printed for text in texts)
        }

    def bind(self, text: Program) -> BoundProgram:
        words, numbers, cards = [], [], []
        for kind, value in text:
            numeric = kind in _NUMBER_KINDS
            key = (kind, 0 if numeric or kind == _DEFINITION else value)
            try:
                words.append(self.words[key])
            except KeyError:
                raise ValueError(f"unadmitted Scene program word {key}") from None
            numbers.append(value if numeric else 0)
            cards.append(self.cards[value] if kind == _DEFINITION else 0)
        return BoundProgram(tuple(words), tuple(numbers), tuple(cards))

    @cached_property
    def viewer_column(self) -> tuple[Word, int]:
        return next(
            (kind, column)
            for kind, fields in self.column_kinds.items()
            for column, field in enumerate(fields)
            if field.name == "is_viewer"
        )


def uses_identity(text: Program) -> bool:
    return any(kind == _DEFINITION for kind, _ in text)


@cache
def program_vocabulary() -> Vocabulary:
    catalog = managym.catalog_tokens()
    tokens = tuple(zip(catalog["token_kind"], catalog["token_value"], strict=True))
    words = set(tokens)
    words.update((kind, value) for kind, _, value in managym.runtime_tokens())
    words.update(_Scene.words())
    categories = {
        word for word in words if word[0] not in (*_NUMBER_KINDS, _DEFINITION)
    }
    categories.update((kind, 0) for kind in (*_NUMBER_KINDS, _DEFINITION))
    identities = [
        key if key is not None else name
        for key, name in zip(catalog["keys"], catalog["registry_names"], strict=True)
    ]
    card_keys = tuple(sorted(set(identities)))
    by_identity = {key: row for row, key in enumerate(card_keys, 1)}

    def spans(offsets: list[int]) -> list[Program]:
        return [tokens[start:end] for start, end in zip(offsets, offsets[1:])]

    characteristics = spans(catalog["definition_offsets"])
    abilities = spans(catalog["program_offsets"])
    offsets = catalog["definition_program_offsets"]
    abilities_by_card = catalog["definition_program_rows"]
    columns = {
        kind: tuple(ColumnKind(*field) for field in fields)
        for kind, fields in _Scene.columns()
    }
    return Vocabulary(
        {word: row for row, word in enumerate(sorted(categories))},
        tuple(by_identity[key] for key in identities),
        card_keys,
        tuple(
            (
                text,
                *(
                    abilities[i]
                    for i in abilities_by_card[offsets[row] : offsets[row + 1]]
                ),
            )
            for row, text in enumerate(characteristics)
        ),
        columns,
        {kind: tuple(map(kind_reading, fields)) for kind, fields in columns.items()},
    )


class ProgramBucket[A](NamedTuple):
    # Padded gather into the flat token table; live destinations in row order.
    gather: A
    padding: A
    live: A
    destination: A


class ProgramTable[A](NamedTuple):
    words: A
    numbers: A
    word_cards: A
    buckets: tuple[ProgramBucket[A], ...]
    gru_gather: A | None
    gru_sizes: tuple[int, ...]
    pool_tokens: A
    pool_rows: A
    divisor: A
    card_definitions: tuple[int, ...]
    card_rows: A
    card_batch: CardBatch[A] | None


class CardBatch[A](NamedTuple):
    programs: ProgramTable[A]
    text: A
    card: A


class ProgramRanges:
    """A reference identifies one range of one content-interned program."""

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.programs: dict[Program, int] = {}
        self.ranges: dict[tuple[int, int, int], int] = {}
        self.cards: dict[int, int] = {}
        self.printing_refs: dict[int, tuple[int, ...]] = {}
        self.native_programs: dict[tuple[int, int], Program] = {}
        self.native_ranges: dict[tuple[int, int, tuple[int, int] | None], int] = {}

    def native_reference(
        self, batch: PackedScenes, index: int, span: tuple[int, int] | None = None
    ) -> int:
        program = (id(batch), index)
        key = (*program, span)
        if key not in self.native_ranges:
            if program not in self.native_programs:
                self.native_programs[program] = batch.program(index)
            self.native_ranges[key] = self.reference(
                self.native_programs[program], span
            )
        return self.native_ranges[key]

    def printing(self, definition: int, vocabulary: Vocabulary) -> tuple[int, ...]:
        if definition < 0:
            return ()
        if definition not in self.printing_refs:
            runtime = tuple(
                self.reference(text)
                for text in vocabulary.identity_programs[definition]
            )
            static = ()
            if vocabulary.card_bank[definition]:
                row = 1 + len(self.ranges) + len(self.cards)
                self.cards[definition] = row
                static = (row,)
            self.printing_refs[definition] = (*runtime, *static)
        return self.printing_refs[definition]

    def reference(self, text: Program, span: tuple[int, int] | None = None) -> int:
        start, end = span if span is not None else (0, len(text))
        if not 0 <= start <= end <= len(text):
            raise ValueError("Scene instruction outside its source text")
        if start == end:
            return 0
        if span is not None and self.encoder == "separate-gru":
            text = text[start:end]
            start, end = 0, len(text)
        program = self.programs.setdefault(text, len(self.programs))
        row = 1 + len(self.ranges) + len(self.cards)
        return self.ranges.setdefault((program, start, end), row)

    def table[A](
        self,
        vocabulary: Vocabulary,
        array: Callable[[np.ndarray], A],
        *,
        prepare_cards: bool = False,
    ) -> ProgramTable[A]:
        words, numbers, cards = [], [], []
        offsets = [0]
        groups: dict[int, list[range]] = {}
        long_tokens: list[int] = []
        lengths: list[int] = []
        printed = vocabulary.bound_printed
        for text in self.programs:
            start = len(words)
            bound = printed.get(text)
            if bound is None:
                bound = vocabulary.bind(text)
            words.extend(bound.words)
            numbers.extend(bound.numbers)
            cards.extend(bound.cards)
            offsets.append(len(words))
            if len(text) > 2:
                tokens = range(start, len(words))
                if self.encoder == "transformer":
                    groups.setdefault((len(text) - 1).bit_length(), []).append(tokens)
                else:
                    lengths.append(len(text))
                    long_tokens.extend(tokens)

        buckets = []
        for group in groups.values():
            width = max(map(len, group))
            gather = np.zeros((len(group), width), np.int64)
            padding = np.ones_like(gather, dtype=bool)
            for i, tokens in enumerate(group):
                gather[i, : len(tokens)] = tokens
                padding[i, : len(tokens)] = False
            live = np.flatnonzero(~padding)
            buckets.append(
                ProgramBucket(
                    array(gather), array(padding), array(live), array(gather.flat[live])
                )
            )
        schedule = pack(lengths) if lengths else None
        pool_tokens, pool_rows = [], []
        divisor = [1] * (1 + len(self.ranges) + len(self.cards))
        for (program, start, end), row in self.ranges.items():
            pool_tokens.extend(range(offsets[program] + start, offsets[program] + end))
            pool_rows.extend([row] * (end - start))
            # Short programs use the embedding sum; long programs and their
            # instruction spans use the mean of contextual token states.
            if offsets[program + 1] - offsets[program] > 2:
                divisor[row] = end - start
        return ProgramTable(
            array(np.asarray(words, np.int64)),
            array(signed_log(np.asarray(numbers))),
            array(np.asarray(cards, np.int64)),
            tuple(buckets),
            array(np.asarray(long_tokens, np.int64)[schedule.gather])
            if schedule is not None
            else None,
            schedule.sizes if schedule is not None else (),
            array(np.asarray(pool_tokens, np.int64)),
            array(np.asarray(pool_rows, np.int64)),
            array(np.asarray(divisor, np.float32)),
            tuple(self.cards),
            array(
                np.fromiter(self.cards.values(), dtype=np.int64, count=len(self.cards))
            ),
            prepare_card_batch(tuple(self.cards), vocabulary, array, self.encoder)
            if prepare_cards and self.cards
            else None,
        )


def prepare_card_batch[A](
    definitions: tuple[int, ...],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    encoder: Encoder,
) -> CardBatch[A]:
    ranges = ProgramRanges(encoder)
    text, card = [], []
    for row, definition in enumerate(definitions):
        for program in vocabulary.card_bank[definition]:
            text.append(ranges.reference(program))
            card.append(row)
    return CardBatch(
        ranges.table(vocabulary, array),
        array(np.asarray(text, dtype=np.int64)),
        array(np.asarray(card, dtype=np.int64)),
    )


@dataclass(frozen=True)
class SceneNodes[A]:
    # Gather each distinct program once per use, then sum at its owning node.
    node_text: A
    text_node: A
    node_kind: A
    node_count: A
    node_cards: A
    # One matrix per native column set, with its destinations in the shared sequence.
    value_nodes: tuple[A, ...]
    node_values: tuple[A, ...]
    edge_source: A
    edge_target: A
    edge_span: A
    edge_label: A
    edge_literal: A
    edge_kind: A
    edge_slot: A
    edge_offered: A
    # Gather the scored edges in action order from the same table used by the trunk.
    offer_edges: A
    viewer_player: int
    turn: int
    actions: tuple[int, ...]


@dataclass(frozen=True)
class SceneInput[A](SceneNodes[A]):
    programs: ProgramTable[A]


@dataclass(frozen=True)
class PreparedScene[A](Prepared[A]):
    batch: int
    legal: A
    nodes: tuple[SceneNodes[A], ...]
    programs: ProgramTable[A]
    legal_support: bool = True
    bucket_needs: None = None


def prepare_nodes[A](
    scene: SceneRow,
    vocabulary: Vocabulary,
    ranges: ProgramRanges,
    array: Callable[[np.ndarray], A],
) -> SceneNodes[A]:
    def indices(values: list[int] | np.ndarray) -> A:
        return array(np.array(values, dtype=np.int64))

    batch = scene.batch
    nodes = scene.nodes
    node_kinds = list(zip(nodes["kind"].tolist(), nodes["value"].tolist(), strict=True))
    by_kind: dict[Word, list[int]] = {kind: [] for kind in vocabulary.columns}
    node_text, text_node, node_cards = [], [], []
    printings = nodes["definition"].tolist()
    starts = nodes["program_start"].tolist()
    ends = nodes["program_end"].tolist()
    for i, (kind, definition, start, end) in enumerate(
        zip(node_kinds, printings, starts, ends, strict=True)
    ):
        refs = (
            [ranges.native_reference(batch, p) for p in batch.node_programs[start:end]]
            if start != end
            else []
        )
        refs.extend(ranges.printing(definition, vocabulary))
        node_text.extend(refs)
        text_node.extend([i] * len(refs))
        by_kind[kind].append(i)
        node_cards.append(0 if definition < 0 else vocabulary.cards[definition])

    edges = scene.edges
    offered = edges["offered"] >= 0
    offer_edges = np.flatnonzero(offered)
    # Native spans address the holder's complete program. Pool the indicated
    # token states after encoding that program, including any surrounding text.
    edge_span = [
        0 if program < 0 else ranges.native_reference(batch, program, (start, end))
        for program, start, end in zip(
            edges["program"], edges["start"], edges["end"], strict=True
        )
    ]
    edge_literal = [ranges.native_reference(batch, row) for row in edges["literal"]]
    values = []
    for kind, readings in vocabulary.columns.items():
        selected = by_kind[kind]
        if selected:
            value_starts = nodes["value_start"][selected, None]
            # Native nodes of each kind have the width declared by its layout.
            raw = batch.values[value_starts + np.arange(len(readings))].astype(
                np.float32
            )
            features = read_numeric(raw, readings)
        else:
            features = np.empty((0, sum(map(input_width, readings))), dtype=np.float32)
        values.append(array(features))
    player_kind, viewer_column = vocabulary.viewer_column
    viewer_player = next(
        row
        for row in by_kind[player_kind]
        if batch.values[nodes["value_start"][row] + viewer_column]
    )
    return SceneNodes(
        node_text=indices(node_text),
        text_node=indices(text_node),
        node_kind=indices([vocabulary.words[kind] for kind in node_kinds]),
        node_count=array(nodes["count"].copy()),
        node_cards=indices(node_cards),
        value_nodes=tuple(indices(selected) for selected in by_kind.values()),
        node_values=tuple(values),
        edge_source=indices(edges["source"]),
        edge_target=indices(edges["target"]),
        edge_span=indices(edge_span),
        edge_label=indices(
            [
                ranges.reference(((kind, value),)) if kind else 0
                for kind, value in zip(
                    edges["label_kind"], edges["label_value"], strict=True
                )
            ]
        ),
        edge_literal=indices(edge_literal),
        edge_kind=indices(
            [
                vocabulary.words[k, v]
                for k, v in zip(edges["kind"], edges["value"], strict=True)
            ]
        ),
        edge_slot=array(edges["slot"].astype(np.float32) / 128),
        edge_offered=array(offered),
        offer_edges=indices(offer_edges),
        viewer_player=viewer_player,
        turn=scene.turn,
        actions=tuple(edges["offered"][offer_edges].tolist()),
    )


def prepare[A](
    scenes: Sequence[_Scene | SceneRow],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    *,
    encoder: Encoder,
    prepare_cards: bool,
) -> list[SceneInput[A]]:
    native = [scene for scene in scenes if isinstance(scene, _Scene)]
    packed: Iterator[SceneRow] = iter(())
    if native:
        batch = PackedScenes.from_scenes(native)
        packed = (batch.row(i) for i in range(len(native)))
    rows = [scene if isinstance(scene, SceneRow) else next(packed) for scene in scenes]
    nodes, table = prepare_batch(
        rows,
        vocabulary,
        array,
        encoder=encoder,
        prepare_cards=prepare_cards,
    )
    return [SceneInput(**vars(node), programs=table) for node in nodes]


def prepare_batch[A](
    scenes: Sequence[SceneRow],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    *,
    encoder: Encoder,
    prepare_cards: bool,
) -> tuple[tuple[SceneNodes[A], ...], ProgramTable[A]]:
    ranges = ProgramRanges(encoder)
    nodes = tuple(prepare_nodes(scene, vocabulary, ranges, array) for scene in scenes)
    return nodes, ranges.table(vocabulary, array, prepare_cards=prepare_cards)


def prepare_rows(
    rows: SceneRows,
    vocabulary: Vocabulary,
    *,
    encoder: Encoder,
    prepare_cards: bool,
) -> PreparedScene[np.ndarray]:
    counts = rows.action_counts
    if ((counts < 1) | (counts > rows.action_capacity)).any():
        raise ValueError("Scene offers exceed the admitted action support")
    nodes, programs = prepare_batch(
        rows.scenes,
        vocabulary,
        np.asarray,
        encoder=encoder,
        prepare_cards=prepare_cards,
    )
    legal = np.arange(rows.action_capacity) < counts[:, None]
    return PreparedScene(len(rows), legal, nodes, programs)
