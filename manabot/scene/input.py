"""Bind packed Scene rows to shared runtime programs and printed card text.

Node, offer and edge references select rows in one embedding table. The
printed card bank supplies one row per visible definition. Runtime text and
printed programs share contextual encoding, including referenced printings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from functools import cache, cached_property, lru_cache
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

    @cached_property
    def bind_runtime(self) -> Callable[[Program], BoundProgram]:
        # Live programs can contain decision-specific numbers. Bound the cache
        # to recent text, and never cache an embedding or a chunk-local row.
        return lru_cache(maxsize=2048)(self.bind)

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
        bind = self.catalog.bind_runtime
        for text in self.programs:
            start = len(words)
            bound = printed.get(text)
            if bound is None:
                bound = bind(text)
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
class SceneInput[A](SceneGraph[A]):
    viewer_player: int
    turn: int
    actions: tuple[int, ...]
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


def prepare_graph(
    scenes: Sequence[SceneRow], vocabulary: Vocabulary, ranges: ProgramRanges
) -> tuple[SceneBatch[np.ndarray], np.ndarray]:
    """Assemble selected scenes in order, including repeated rows and mixed owners."""
    owner = scenes[0].batch
    if any(scene.card_frames != vocabulary.card_frames for scene in scenes):
        raise ValueError("Scene rows and vocabulary have different card frame layouts")
    node_rows = [scene.nodes for scene in scenes]
    edge_rows = [scene.edges for scene in scenes]
    node_lengths = tuple(map(len, node_rows))
    node_offsets = np.fromiter(accumulate(node_lengths, initial=0), dtype=np.int64)
    games = np.arange(len(scenes), dtype=np.int64)
    node_games = np.repeat(games, node_lengths)
    edge_games = np.repeat(games, list(map(len, edge_rows)))
    if all(
        after.batch is owner and before.bounds["node_end"] == after.bounds["node_start"]
        for before, after in zip(scenes, scenes[1:])
    ):
        first, last = scenes[0].bounds, scenes[-1].bounds
        nodes = owner.nodes[first["node_start"] : last["node_end"]]
        edges = owner.edges[first["edge_start"] : last["edge_end"]]
        value_starts = nodes["value_start"]
        raw_values = owner.values
    else:
        nodes = np.concatenate(node_rows)
        edges = np.concatenate(edge_rows)
        # Copy only selected slices, never the rest of an owner retained by
        # a learner row that may appear out of order or more than once.
        starts = [int(row["value_start"][0]) for row in node_rows]
        values = [
            scene.batch.values[start : row["value_end"][-1]]
            for scene, row, start in zip(scenes, node_rows, starts, strict=True)
        ]
        bases = np.fromiter(accumulate(map(len, values), initial=0), np.int64)[:-1]
        value_starts = nodes["value_start"] + (bases - starts)[node_games]
        raw_values = np.concatenate(values)

    node_kind = np.empty(len(nodes), dtype=np.int64)
    value_nodes, node_values = [], []
    words = vocabulary.catalog.words
    player_kind, viewer_column = vocabulary.viewer_column
    for kind, readings in vocabulary.columns.items():
        code, value = kind
        selected = np.flatnonzero((nodes["kind"] == code) & (nodes["value"] == value))
        node_kind[selected] = words[kind]
        value_nodes.append(selected)
        raw = raw_values[value_starts[selected, None] + np.arange(len(readings))]
        node_values.append(read_node_values(raw.astype(np.float32), readings))
        if kind == player_kind:
            viewers = selected[raw[:, viewer_column] != 0]
    if sum(map(len, value_nodes)) != len(nodes):
        raise ValueError("Scene node kind is absent from the vocabulary layout")

    # Intern text in scene order. A node's printing follows its runtime
    # programs, then edges contribute spans, literals and labels in that order.
    node_text, printed_text = [], []
    edge_span, edge_literal, edge_label = [], [], []
    full_by_owner: dict[int, dict[int, int]] = {}
    spans_by_owner: dict[int, dict[tuple[int, int, int], int]] = {}
    labels: dict[Word, int] = {}
    cards = ranges.cards
    reference = ranges.reference
    for scene, ns, es in zip(scenes, node_rows, edge_rows, strict=True):
        batch = scene.batch
        full = full_by_owner.setdefault(id(batch), {})
        spans = spans_by_owner.setdefault(id(batch), {})

        def full_reference(index: int) -> int:
            row = full.get(index)
            if row is None:
                row = full[index] = reference(batch.program(index))
            return row

        first = ns["program_start"][0]
        refs = batch.node_programs[first : ns["program_end"][-1]].tolist()
        start = 0
        for end, definition in zip(
            (ns["program_end"] - first).tolist(), ns["definition"].tolist(), strict=True
        ):
            if start != end:
                node_text.extend(map(full_reference, refs[start:end]))
                start = end
            row = cards.get(definition, 0)
            printed_text.append(
                row or (ranges.printing(definition) if definition >= 0 else 0)
            )
        for key in zip(
            es["program"].tolist(),
            es["start"].tolist(),
            es["end"].tolist(),
            strict=True,
        ):
            index, start, end = key
            row = 0
            if index >= 0:
                row = spans.get(key)
                if row is None:
                    row = spans[key] = reference(batch.program(index), (start, end))
            edge_span.append(row)
        edge_literal.extend(map(full_reference, es["literal"].tolist()))
        for key in zip(
            es["label_kind"].tolist(), es["label_value"].tolist(), strict=True
        ):
            row = 0
            if key[0]:
                row = labels.get(key)
                if row is None:
                    row = labels[key] = reference((key,))
            edge_label.append(row)

    origins = node_offsets[edge_games]
    offered = edges["offered"] >= 0
    offer_edges = np.flatnonzero(offered)
    graph = SceneBatch(
        node_text=np.asarray(node_text, dtype=np.int64),
        text_node=np.repeat(
            np.arange(len(nodes), dtype=np.int64),
            nodes["program_end"] - nodes["program_start"],
        ),
        node_kind=node_kind,
        node_count=nodes["count"].copy(),
        printed_text=np.asarray(printed_text, dtype=np.int64),
        value_nodes=tuple(value_nodes),
        node_values=tuple(node_values),
        edge_source=edges["source"] + origins,
        edge_target=edges["target"] + origins,
        edge_span=np.asarray(edge_span, dtype=np.int64),
        edge_label=np.asarray(edge_label, dtype=np.int64),
        edge_literal=np.asarray(edge_literal, dtype=np.int64),
        edge_kind=np.asarray(
            [
                words[k, v]
                for k, v in zip(
                    edges["kind"].tolist(), edges["value"].tolist(), strict=True
                )
            ],
            dtype=np.int64,
        ),
        edge_slot=edges["slot"].astype(np.float32) / 128,
        edge_offered=offered,
        offer_edges=offer_edges,
        node_offsets=node_offsets,
        node_lengths=node_lengths,
        node_games=node_games,
        viewer_players=viewers,
        turns=node_offsets[:-1] + [scene.turn for scene in scenes],
    )
    return graph, edges["offered"][offer_edges]


def pack_nodes[A](
    scenes: Sequence[SceneInput[A]],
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
    ranges = ProgramRanges(encoder, vocabulary.catalog)
    graphs = [prepare_graph((row,), vocabulary, ranges) for row in rows]
    table = ranges.table(array, prepare_cards=prepare_cards)
    graph_fields = fields(SceneGraph)

    def move(value: np.ndarray | tuple[np.ndarray, ...]) -> A | tuple[A, ...]:
        return tuple(map(array, value)) if isinstance(value, tuple) else array(value)

    return [
        SceneInput(
            **{field.name: move(getattr(graph, field.name)) for field in graph_fields},
            viewer_player=int(graph.viewer_players[0]),
            turn=int(graph.turns[0]),
            actions=tuple(slots.tolist()),
            programs=table,
        )
        for graph, slots in graphs
    ]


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
    ranges = ProgramRanges(encoder, vocabulary.catalog)
    graph, slots = prepare_graph(rows.scenes, vocabulary, ranges)
    offer_slots = (
        graph.node_games[graph.edge_source[graph.offer_edges]] * rows.action_capacity
        + slots
    )
    return PreparedScene(
        len(rows),
        np.arange(rows.action_capacity) < counts[:, None],
        graph,
        ranges.table(np.asarray, prepare_cards=prepare_cards),
        offer_slots,
    )
