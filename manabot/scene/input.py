"""Bind packed Scene rows to shared runtime programs and printed card text.

Node, offer and edge references select rows in one embedding table. The
printed card bank supplies one row per visible definition. Runtime text and
printed programs share contextual encoding, including referenced printings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache, cached_property
from itertools import accumulate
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
type SceneColumns = tuple[
    tuple[Word, tuple[tuple[str, str, int | None, int | None], ...]], ...
]
_NUMBER_KINDS = (TOKEN_KINDS["integer"], TOKEN_KINDS["boolean"])
_DEFINITION = TOKEN_KINDS["definition_ref"]


class BoundProgram(NamedTuple):
    words: tuple[int, ...]
    numbers: tuple[int, ...]


@dataclass(frozen=True)
class ProgramCatalog:
    """The installed word rows and printing programs shared by all Scene layouts."""

    words: dict[Word, int]
    printed: tuple[tuple[Program, ...], ...]

    @cached_property
    def card_bank(self) -> tuple[tuple[Program, ...], ...]:
        return tuple(
            tuple(
                tuple(word for token in text for word in self.expand_word(token))
                if any(kind == _DEFINITION for kind, _ in text)
                else text
                for text in texts
            )
            for texts in self.printed
        )

    @cached_property
    def definition_text(self) -> dict[int, Program]:
        """Expand referenced printings, stopping only at an ancestor on this path."""
        marker = (_DEFINITION, 0)

        @cache
        def expand(definition: int, ancestors: frozenset[int]) -> Program:
            if definition in ancestors:
                return (marker,)
            if not 0 <= definition < len(self.printed):
                raise ValueError(f"unadmitted Scene definition reference {definition}")
            path = ancestors | {definition}
            return tuple(
                word
                for program in self.printed[definition]
                for kind, value in program
                for word in (
                    expand(value, path) if kind == _DEFINITION else ((kind, value),)
                )
            )

        references = {
            value
            for printing in self.printed
            for program in printing
            for kind, value in program
            if kind == _DEFINITION
        }
        return {
            definition: expand(definition, frozenset()) for definition in references
        }

    def expand_word(self, word: Word) -> Program:
        kind, definition = word
        if kind != _DEFINITION:
            return (word,)
        if not 0 <= definition < len(self.printed):
            raise ValueError(f"unadmitted Scene definition reference {definition}")
        # A runtime instruction can introduce a reference absent in printed
        # programs. Its descendants are already in the printed closure.
        expanded = self.definition_text.get(definition)
        if expanded is not None:
            return expanded
        return tuple(word for program in self.card_bank[definition] for word in program)

    @cached_property
    def bound_printed(self) -> dict[Program, BoundProgram]:
        # Cache the static lookup indices, independent of the model weights.
        return {
            text: self.bind(text)
            for text in dict.fromkeys(
                text for texts in self.card_bank for text in texts
            )
        }

    def bind(self, text: Program) -> BoundProgram:
        words, numbers = [], []
        for kind, value in text:
            numeric = kind in _NUMBER_KINDS
            key = (kind, 0 if numeric else value)
            try:
                words.append(self.words[key])
            except KeyError:
                raise ValueError(f"unadmitted Scene program word {key}") from None
            numbers.append(value if numeric else 0)
        return BoundProgram(tuple(words), tuple(numbers))


@dataclass(frozen=True)
class Vocabulary:
    catalog: ProgramCatalog
    card_frames: bool

    @cached_property
    def columns(self) -> dict[Word, tuple[ColumnReading, ...]]:
        return {
            kind: tuple(kind_reading(ColumnKind(*field)) for field in fields)
            for kind, fields in scene_columns(self.card_frames)
        }

    @cached_property
    def viewer_column(self) -> tuple[Word, int]:
        return next(
            (kind, column)
            for kind, fields in scene_columns(self.card_frames)
            for column, (name, *_) in enumerate(fields)
            if name == "is_viewer"
        )


@cache
def program_catalog() -> ProgramCatalog:
    catalog = managym.catalog_tokens()
    tokens = tuple(zip(catalog["token_kind"], catalog["token_value"], strict=True))
    words = set(tokens)
    words.update((kind, value) for kind, _, value in managym.runtime_tokens())
    words.update(_Scene.words())
    categories = {
        word for word in words if word[0] not in (*_NUMBER_KINDS, _DEFINITION)
    }
    categories.update((kind, 0) for kind in (*_NUMBER_KINDS, _DEFINITION))

    def spans(offsets: list[int]) -> list[Program]:
        return [tokens[start:end] for start, end in zip(offsets, offsets[1:])]

    characteristics = spans(catalog["definition_offsets"])
    abilities = spans(catalog["program_offsets"])
    offsets = catalog["definition_program_offsets"]
    abilities_by_card = catalog["definition_program_rows"]
    return ProgramCatalog(
        {word: row for row, word in enumerate(sorted(categories))},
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
    )


@cache
def scene_columns(card_frames: bool) -> SceneColumns:
    return tuple((kind, tuple(fields)) for kind, fields in _Scene.columns(card_frames))


@cache
def program_vocabulary(card_frames: bool = False) -> Vocabulary:
    return Vocabulary(program_catalog(), card_frames)


class JaggedPrograms[A](NamedTuple):
    """Long programs packed in program order, with positions restarting at zero."""

    gather: A  # Indices into the flat token table.
    offsets: A  # Cumulative program lengths with a leading zero.
    positions: A
    lengths: tuple[int, ...]  # Host metadata for attention dispatch.


class RecurrentPrograms[A](NamedTuple):
    """Long program tokens in GRU step order and the live batch size per step."""

    gather: A
    sizes: tuple[int, ...]


def program_schedule[A](
    encoder: Encoder,
    tokens: list[int],
    lengths: list[int],
    array: Callable[[np.ndarray], A],
) -> JaggedPrograms[A] | RecurrentPrograms[A] | None:
    if not lengths:
        return None
    gather = np.asarray(tokens, np.int64)
    if encoder != "transformer":
        packed = pack(lengths)
        return RecurrentPrograms(array(gather[packed.gather]), packed.sizes)
    offsets = np.fromiter(accumulate(lengths, initial=0), dtype=np.int64)
    positions = np.arange(len(tokens), dtype=np.int64) - np.repeat(
        offsets[:-1], lengths
    )
    return JaggedPrograms(
        array(gather), array(offsets), array(positions), tuple(lengths)
    )


class ProgramTable[A](NamedTuple):
    words: A
    numbers: A
    schedule: JaggedPrograms[A] | RecurrentPrograms[A] | None
    pool_tokens: A
    pool_offsets: A
    divisor: A
    card_definitions: tuple[int, ...]
    card_rows: A
    card_batch: CardBatch[A] | None = None


class CardBatch[A](NamedTuple):
    programs: ProgramTable[A]
    text: A
    card: A


class ProgramRanges:
    """A reference identifies one range of one content-interned program."""

    def __init__(self, encoder: Encoder, catalog: ProgramCatalog) -> None:
        self.encoder = encoder
        self.catalog = catalog
        self.programs: dict[Program, int] = {}
        self.ranges: dict[tuple[int, int, int], int] = {}
        self.cards: dict[int, int] = {}
        self.expansions: dict[Program, tuple[Program, list[int]]] = {}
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

    def printing(self, definition: int) -> int:
        if definition < 0:
            return 0
        return self.cards.setdefault(definition, 1 + len(self.ranges) + len(self.cards))

    def reference(self, text: Program, span: tuple[int, int] | None = None) -> int:
        start, end = span if span is not None else (0, len(text))
        if not 0 <= start <= end <= len(text):
            raise ValueError("Scene instruction outside its source text")
        # Spans address native tokens. Translate their boundaries after each
        # referenced definition has contributed its full public text.
        if text not in self.expansions and any(kind == _DEFINITION for kind, _ in text):
            expanded: list[Word] = []
            offsets = [0]
            for word in text:
                expanded.extend(self.catalog.expand_word(word))
                offsets.append(len(expanded))
            self.expansions[text] = (tuple(expanded), offsets)
        if text in self.expansions:
            text, offsets = self.expansions[text]
            start, end = offsets[start], offsets[end]
        return self.expanded_reference(text, start, end)

    def expanded_reference(self, text: Program, start: int, end: int) -> int:
        if start == end:
            return 0
        if self.encoder == "separate-gru":
            text = text[start:end]
            start, end = 0, len(text)
        program = self.programs.setdefault(text, len(self.programs))
        row = 1 + len(self.ranges) + len(self.cards)
        return self.ranges.setdefault((program, start, end), row)

    def table[A](
        self, array: Callable[[np.ndarray], A], *, prepare_cards: bool = False
    ) -> ProgramTable[A]:
        words, numbers = [], []
        offsets = [0]
        long_tokens: list[int] = []
        lengths: list[int] = []
        printed = self.catalog.bound_printed
        for text in self.programs:
            start = len(words)
            bound = printed.get(text)
            if bound is None:
                bound = self.catalog.bind(text)
            words.extend(bound.words)
            numbers.extend(bound.numbers)
            offsets.append(len(words))
            if len(text) > 2:
                lengths.append(len(text))
                long_tokens.extend(range(start, len(words)))

        pool_tokens = []
        rows = 1 + len(self.ranges) + len(self.cards)
        pool_lengths = [0] * rows
        divisor = [1] * rows
        for (program, start, end), row in self.ranges.items():
            pool_tokens.extend(range(offsets[program] + start, offsets[program] + end))
            pool_lengths[row] = end - start
            # Short programs use the embedding sum; long programs and their
            # instruction spans use the mean of contextual token states.
            if offsets[program + 1] - offsets[program] > 2:
                divisor[row] = end - start
        definitions = tuple(self.cards)
        card_batch = (
            prepare_card_batch(definitions, self.catalog, array, self.encoder)
            if prepare_cards and definitions
            else None
        )
        return ProgramTable(
            array(np.asarray(words, np.int64)),
            array(signed_log(np.asarray(numbers))),
            program_schedule(self.encoder, long_tokens, lengths, array),
            array(np.asarray(pool_tokens, np.int64)),
            array(np.fromiter(accumulate(pool_lengths, initial=0), np.int64, rows + 1)),
            array(np.asarray(divisor, np.float32)),
            definitions,
            array(
                np.fromiter(self.cards.values(), dtype=np.int64, count=len(self.cards))
            ),
            card_batch,
        )


def prepare_card_batch[A](
    definitions: tuple[int, ...],
    catalog: ProgramCatalog,
    array: Callable[[np.ndarray], A],
    encoder: Encoder,
) -> CardBatch[A]:
    """Pack every distinct printed program across `definitions` into one batch."""
    ranges = ProgramRanges(encoder, catalog)
    text, card = [], []
    for row, definition in enumerate(definitions):
        for program in catalog.card_bank[definition]:
            text.append(ranges.expanded_reference(program, 0, len(program)))
            card.append(row)
    return CardBatch(
        ranges.table(array),
        array(np.asarray(text, dtype=np.int64)),
        array(np.asarray(card, dtype=np.int64)),
    )


@dataclass(frozen=True)
class SceneGraph[A]:
    # Gather each distinct program once per use, then sum at its owning node.
    node_text: A
    text_node: A
    node_kind: A
    node_count: A
    printed_text: A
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


@dataclass(frozen=True)
class SceneNodes[A](SceneGraph[A]):
    viewer_player: int
    turn: int
    actions: tuple[int, ...]


@dataclass(frozen=True)
class SceneInput[A](SceneNodes[A]):
    programs: ProgramTable[A]


@dataclass(frozen=True)
class SceneBatch[A](SceneGraph[A]):
    """One execution chunk in a shared node and edge coordinate space."""

    node_offsets: A
    node_lengths: tuple[int, ...]
    node_games: A
    viewer_players: A
    turns: A


@dataclass(frozen=True)
class PreparedScene[A](Prepared[A]):
    batch: int
    legal: A
    graph: SceneBatch[A]
    programs: ProgramTable[A]
    offer_slots: A
    legal_support: bool = True
    bucket_needs: None = None


def prepare_nodes[A](
    scene: SceneRow,
    vocabulary: Vocabulary,
    ranges: ProgramRanges,
    array: Callable[[np.ndarray], A],
    *,
    node_features: Callable[[np.ndarray, tuple[ColumnReading, ...]], A],
) -> SceneNodes[A]:
    def indices(values: list[int] | np.ndarray) -> A:
        return array(np.array(values, dtype=np.int64))

    batch = scene.batch
    nodes = scene.nodes
    node_kinds = list(zip(nodes["kind"].tolist(), nodes["value"].tolist(), strict=True))
    by_kind: dict[Word, list[int]] = {kind: [] for kind in vocabulary.columns}
    node_text, text_node, printed_text = [], [], []
    printings = nodes["definition"].tolist()
    starts = nodes["program_start"].tolist()
    ends = nodes["program_end"].tolist()
    for i, (kind, definition, start, end) in enumerate(
        zip(node_kinds, printings, starts, ends, strict=True)
    ):
        refs = (
            [
                ranges.native_reference(batch, p)
                for p in batch.node_programs[start:end].tolist()
            ]
            if start != end
            else []
        )
        node_text.extend(refs)
        text_node.extend([i] * len(refs))
        by_kind[kind].append(i)
        printed_text.append(ranges.printing(definition))

    edges = scene.edges
    offered = edges["offered"] >= 0
    offer_edges = np.flatnonzero(offered)
    # Convert native columns in bulk before Python program and word lookups.
    # Native spans address the holder's complete program. Pool the indicated
    # token states after encoding that program, including any surrounding text.
    edge_span = [
        0 if program < 0 else ranges.native_reference(batch, program, (start, end))
        for program, start, end in zip(
            edges["program"].tolist(),
            edges["start"].tolist(),
            edges["end"].tolist(),
            strict=True,
        )
    ]
    edge_literal = [
        ranges.native_reference(batch, row) for row in edges["literal"].tolist()
    ]
    values = []
    for kind, readings in vocabulary.columns.items():
        selected = by_kind[kind]
        if selected:
            value_starts = nodes["value_start"][selected, None]
            # Native nodes of each kind have the width declared by its layout.
            raw = batch.values[value_starts + np.arange(len(readings))].astype(
                np.float32
            )
        else:
            raw = np.empty((0, len(readings)), dtype=np.float32)
        values.append(node_features(raw, readings))
    player_kind, viewer_column = vocabulary.viewer_column
    words = vocabulary.catalog.words
    viewer_player = next(
        row
        for row in by_kind[player_kind]
        if batch.values[nodes["value_start"][row] + viewer_column]
    )
    return SceneNodes(
        node_text=indices(node_text),
        text_node=indices(text_node),
        node_kind=indices([words[kind] for kind in node_kinds]),
        node_count=array(nodes["count"].copy()),
        printed_text=indices(printed_text),
        value_nodes=tuple(indices(selected) for selected in by_kind.values()),
        node_values=tuple(values),
        edge_source=indices(edges["source"]),
        edge_target=indices(edges["target"]),
        edge_span=indices(edge_span),
        edge_label=indices(
            [
                ranges.reference(((kind, value),)) if kind else 0
                for kind, value in zip(
                    edges["label_kind"].tolist(),
                    edges["label_value"].tolist(),
                    strict=True,
                )
            ]
        ),
        edge_literal=indices(edge_literal),
        edge_kind=indices(
            [
                words[k, v]
                for k, v in zip(
                    edges["kind"].tolist(), edges["value"].tolist(), strict=True
                )
            ]
        ),
        edge_slot=array(edges["slot"].astype(np.float32) / 128),
        edge_offered=array(offered),
        offer_edges=indices(offer_edges),
        viewer_player=viewer_player,
        turn=scene.turn,
        actions=tuple(edges["offered"][offer_edges].tolist()),
    )


def pack_nodes[A](
    scenes: Sequence[SceneNodes[A]],
    concatenate: Callable[[tuple[A, ...]], A],
    indices: Callable[[np.ndarray], A],
) -> SceneBatch[A]:
    """Rebase joins after selection, which can reorder or repeat native rows."""
    lengths = tuple(len(scene.node_kind) for scene in scenes)
    offsets = tuple(accumulate(lengths, initial=0))
    positions = offsets[:-1]
    edges = tuple(accumulate((len(scene.edge_source) for scene in scenes), initial=0))[
        :-1
    ]
    return SceneBatch(
        node_text=concatenate(tuple(s.node_text for s in scenes)),
        text_node=concatenate(
            tuple(s.text_node + i for s, i in zip(scenes, positions, strict=True))
        ),
        node_kind=concatenate(tuple(s.node_kind for s in scenes)),
        node_count=concatenate(tuple(s.node_count for s in scenes)),
        printed_text=concatenate(tuple(s.printed_text for s in scenes)),
        value_nodes=tuple(
            concatenate(
                tuple(group + i for group, i in zip(groups, positions, strict=True))
            )
            for groups in zip(*(s.value_nodes for s in scenes), strict=True)
        ),
        node_values=tuple(
            concatenate(groups)
            for groups in zip(*(s.node_values for s in scenes), strict=True)
        ),
        edge_source=concatenate(
            tuple(s.edge_source + i for s, i in zip(scenes, positions, strict=True))
        ),
        edge_target=concatenate(
            tuple(s.edge_target + i for s, i in zip(scenes, positions, strict=True))
        ),
        edge_span=concatenate(tuple(s.edge_span for s in scenes)),
        edge_label=concatenate(tuple(s.edge_label for s in scenes)),
        edge_literal=concatenate(tuple(s.edge_literal for s in scenes)),
        edge_kind=concatenate(tuple(s.edge_kind for s in scenes)),
        edge_slot=concatenate(tuple(s.edge_slot for s in scenes)),
        edge_offered=concatenate(tuple(s.edge_offered for s in scenes)),
        offer_edges=concatenate(
            tuple(s.offer_edges + i for s, i in zip(scenes, edges, strict=True))
        ),
        node_offsets=indices(np.asarray(offsets, dtype=np.int64)),
        node_lengths=lengths,
        node_games=indices(np.repeat(np.arange(len(scenes), dtype=np.int64), lengths)),
        viewer_players=indices(
            np.asarray(
                [s.viewer_player + i for s, i in zip(scenes, positions, strict=True)],
                dtype=np.int64,
            )
        ),
        turns=indices(
            np.asarray(
                [s.turn + i for s, i in zip(scenes, positions, strict=True)],
                dtype=np.int64,
            )
        ),
    )


def prepare[A](
    scenes: Sequence[_Scene | SceneRow],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    *,
    encoder: Encoder,
    prepare_cards: bool = True,
) -> list[SceneInput[A]]:
    native = [scene for scene in scenes if isinstance(scene, _Scene)]
    packed: Iterator[SceneRow] = iter(())
    if native:
        batch = PackedScenes.from_scenes(native)
        packed = (batch.row(i) for i in range(len(native)))
    rows = [scene if isinstance(scene, SceneRow) else next(packed) for scene in scenes]
    nodes, table = bind_rows(
        rows,
        vocabulary,
        array,
        encoder=encoder,
        node_features=lambda values, readings: array(
            read_node_values(values, readings)
        ),
        prepare_cards=prepare_cards,
    )
    return [SceneInput(**vars(node), programs=table) for node in nodes]


def bind_rows[A](
    scenes: Sequence[SceneRow],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    *,
    encoder: Encoder,
    node_features: Callable[[np.ndarray, tuple[ColumnReading, ...]], A],
    prepare_cards: bool = True,
) -> tuple[tuple[SceneNodes[A], ...], ProgramTable[A]]:
    if any(scene.card_frames != vocabulary.card_frames for scene in scenes):
        raise ValueError("Scene rows and vocabulary have different card frame layouts")
    ranges = ProgramRanges(encoder, vocabulary.catalog)
    nodes = tuple(
        prepare_nodes(scene, vocabulary, ranges, array, node_features=node_features)
        for scene in scenes
    )
    return nodes, ranges.table(array, prepare_cards=prepare_cards)


def read_node_values(
    values: np.ndarray, readings: tuple[ColumnReading, ...]
) -> np.ndarray:
    if len(values):
        return read_numeric(values, readings)
    return np.empty((0, sum(map(input_width, readings))), dtype=np.float32)


def prepare_rows(
    rows: SceneRows,
    vocabulary: Vocabulary,
    *,
    encoder: Encoder,
    prepare_cards: bool = True,
) -> PreparedScene[np.ndarray]:
    rows.check_action_support()
    counts = rows.action_counts
    nodes, programs = bind_rows(
        rows.scenes,
        vocabulary,
        np.asarray,
        encoder=encoder,
        node_features=lambda values, _readings: values,
        prepare_cards=prepare_cards,
    )
    legal = np.arange(rows.action_capacity) < counts[:, None]
    offer_slots = np.fromiter(
        (
            i * rows.action_capacity + slot
            for i, scene in enumerate(nodes)
            for slot in scene.actions
        ),
        dtype=np.int64,
        count=int(counts.sum()),
    )
    graph = pack_nodes(nodes, np.concatenate, np.asarray)
    # Packing preserves selection order for both the stored values and their
    # joins. Apply the readings once per live kind across the execution chunk.
    graph = replace(
        graph,
        node_values=tuple(
            read_node_values(values, readings)
            for values, readings in zip(
                graph.node_values, vocabulary.columns.values(), strict=True
            )
        ),
    )
    return PreparedScene(
        len(rows),
        legal,
        graph,
        programs,
        offer_slots,
    )
