"""NumPy reference for Scene host preparation and synthetic program fixtures."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from functools import cache, cached_property, lru_cache, partial
from itertools import accumulate
from typing import NamedTuple

import numpy as np

from manabot.policy.prepare import pack
from manabot.policy.readings import ColumnReading, input_width, read_numeric, signed_log
from manabot.scene.config import Encoder
from manabot.scene.input import (
    CardBatch,
    JaggedPrograms,
    PreparedScene,
    Program,
    ProgramCatalog,
    ProgramTable,
    RecurrentPrograms,
    SceneBatch,
    SceneGraph,
    SceneInput,
    Vocabulary,
    Word,
    program_catalog,
)
from manabot.scene.rows import PackedScenes, SceneRow, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
from managym._managym import _Scene

_NUMBER_KINDS = (TOKEN_KINDS["integer"], TOKEN_KINDS["boolean"])
_DEFINITION = TOKEN_KINDS["definition_ref"]


class BoundProgram(NamedTuple):
    words: tuple[int, ...]
    numbers: tuple[int, ...]


@dataclass(frozen=True)
class ReferenceCatalog(ProgramCatalog):
    """Installed word rows and card rules shared by all Scene layouts."""

    @cached_property
    def card_bank(self) -> tuple[tuple[Program, ...], ...]:
        return tuple(
            tuple(
                tuple(word for token in text for word in self.expand_word(token))
                if any(kind == _DEFINITION for kind, _ in text)
                else text
                for text in texts
            )
            for texts in self.card_rules
        )

    @cached_property
    def definition_text(self) -> dict[int, Program]:
        """Expand referenced card rules, stopping only at an ancestor on this path."""
        marker = (_DEFINITION, 0)

        @cache
        def expand(definition: int, ancestors: frozenset[int]) -> Program:
            if definition in ancestors:
                return (marker,)
            if not 0 <= definition < len(self.card_rules):
                raise ValueError(f"unadmitted Scene definition reference {definition}")
            path = ancestors | {definition}
            return tuple(
                word
                for program in self.card_rules[definition]
                for kind, value in program
                for word in (
                    expand(value, path) if kind == _DEFINITION else ((kind, value),)
                )
            )

        references = {
            value
            for rules in self.card_rules
            for program in rules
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
        if not 0 <= definition < len(self.card_rules):
            raise ValueError(f"unadmitted Scene definition reference {definition}")
        # A runtime instruction can introduce a card reference absent from the
        # catalog's rules. Read its descendants from the expanded card bank.
        expanded = self.definition_text.get(definition)
        if expanded is not None:
            return expanded
        return tuple(word for program in self.card_bank[definition] for word in program)

    @cached_property
    def bound_card_rules(self) -> dict[Program, BoundProgram]:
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


@cache
def default_catalog() -> ReferenceCatalog:
    catalog = program_catalog()
    return ReferenceCatalog(catalog.words, catalog.card_rules)


def reference_catalog(catalog: ProgramCatalog) -> ReferenceCatalog:
    if isinstance(catalog, ReferenceCatalog):
        return catalog
    if catalog is program_catalog():
        return default_catalog()
    return ReferenceCatalog(catalog.words, catalog.card_rules)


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


class ProgramRanges:
    """A reference identifies one range of one content-interned program."""

    def __init__(self, encoder: Encoder, catalog: ProgramCatalog) -> None:
        self.encoder = encoder
        self.catalog = reference_catalog(catalog)
        self.programs: dict[Program, int] = {}
        self.ranges: dict[tuple[int, int, int], int] = {}
        self.cards: dict[int, int] = {}
        self.expansions: dict[Program, tuple[Program, list[int]]] = {}

    def card_row(self, definition: int) -> int:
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
        bound_rules = self.catalog.bound_card_rules
        bind = self.catalog.bind_runtime
        for text in self.programs:
            start = len(words)
            bound = bound_rules.get(text)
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
    """Pack every distinct card-rules program across `definitions` into one batch."""
    ranges = ProgramRanges(encoder, catalog)
    program_rows, card_slots = [], []
    for slot, definition in enumerate(definitions):
        for program in ranges.catalog.card_bank[definition]:
            program_rows.append(ranges.expanded_reference(program, 0, len(program)))
            card_slots.append(slot)
    return CardBatch(
        ranges.table(array),
        array(np.asarray(program_rows, dtype=np.int64)),
        array(np.asarray(card_slots, dtype=np.int64)),
    )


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
        starts = [int(row["value_start"].min()) for row in node_rows]
        values = [
            scene.batch.values[start : int(row["value_end"].max())]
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

    # Intern text in scene order. A node's card rules follow its runtime
    # programs, then edges contribute spans, literals and labels in that order.
    node_text, node_card = [], []
    edge_span, edge_literal, edge_label = [], [], []
    owners = {id(scene.batch): scene.batch for scene in scenes}
    card_row = cache(ranges.card_row)

    @cache
    def native(owner: int, index: int, span: tuple[int, int] | None = None) -> int:
        packed = owners[owner]
        start, end = packed.program_offsets[index : index + 2]
        return ranges.reference(
            tuple(map(tuple, packed.tokens[start:end].tolist())), span
        )

    @cache
    def label(kind: int, value: int) -> int:
        return ranges.reference(((kind, value),)) if kind else 0

    for scene, node_row, edge_row in zip(scenes, node_rows, edge_rows, strict=True):
        reference = partial(native, id(scene.batch))
        first = int(node_row["program_start"].min())
        refs = scene.batch.node_programs[
            first : int(node_row["program_end"].max())
        ].tolist()
        for start, end, definition in zip(
            (node_row["program_start"] - first).tolist(),
            (node_row["program_end"] - first).tolist(),
            node_row["definition"].tolist(),
            strict=True,
        ):
            if start != end:
                node_text.extend(map(reference, refs[start:end]))
            node_card.append(card_row(definition))
        edge_span.extend(
            reference(index, (start, end)) if index >= 0 else 0
            for index, start, end in zip(
                edge_row["program"].tolist(),
                edge_row["start"].tolist(),
                edge_row["end"].tolist(),
                strict=True,
            )
        )
        edge_literal.extend(map(reference, edge_row["literal"].tolist()))
        edge_label.extend(
            map(
                label, edge_row["label_kind"].tolist(), edge_row["label_value"].tolist()
            )
        )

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
        node_card=np.asarray(node_card, dtype=np.int64),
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
