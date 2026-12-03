"""Bind one native Scene to shared program and definition rows.

A minibatch interns visible printed and runtime text together. Node, offer and
edge references select ranges in this table. Zero always denotes absent text.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from manabot.semantic.learning import TOKEN_KINDS
import managym
from managym._managym import _Scene

type Word = tuple[int, int]
type Program = tuple[Word, ...]
_NUMBER_KINDS = (TOKEN_KINDS["integer"], TOKEN_KINDS["boolean"])
_DEFINITION = TOKEN_KINDS["definition_ref"]


@dataclass(frozen=True)
class Vocabulary:
    words: dict[Word, int]
    # Current catalog row -> learned row keyed by definition identity. Zero is absent.
    cards: tuple[int, ...]
    card_keys: tuple[str, ...]
    printed: tuple[tuple[Program, ...], ...]
    column_kinds: dict[Word, tuple[ColumnKind, ...]]
    columns: dict[Word, tuple[ColumnReading, ...]]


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
    gru_gather: A
    gru_sizes: tuple[int, ...]
    pool_tokens: A
    pool_rows: A
    divisor: A


class ProgramRanges:
    """A reference identifies one range of one content-interned program."""

    def __init__(self, separate_spans: bool) -> None:
        self.separate_spans = separate_spans
        self.programs: dict[Program, int] = {}
        self.ranges: dict[tuple[int, int, int], int] = {}

    def reference(self, text: Program, span: tuple[int, int] | None = None) -> int:
        start, end = span if span is not None else (0, len(text))
        if not 0 <= start <= end <= len(text):
            raise ValueError("Scene instruction outside its source text")
        if start == end:
            return 0
        if span is not None and self.separate_spans:
            text = text[start:end]
            start, end = 0, len(text)
        program = self.programs.setdefault(text, len(self.programs))
        return self.ranges.setdefault((program, start, end), len(self.ranges) + 1)

    def table[A](
        self, vocabulary: Vocabulary, array: Callable[[np.ndarray], A]
    ) -> ProgramTable[A]:
        words, numbers, cards = [], [], []
        offsets = [0]
        groups: dict[int, list[range]] = {}
        long_tokens: list[int] = []
        lengths: list[int] = []
        for text in self.programs:
            start = len(words)
            for kind, value in text:
                numeric = kind in _NUMBER_KINDS
                key = (kind, 0 if numeric or kind == _DEFINITION else value)
                if key not in vocabulary.words:
                    raise ValueError(f"unadmitted Scene program word {key}")
                words.append(vocabulary.words[key])
                numbers.append(value if numeric else 0)
                cards.append(vocabulary.cards[value] if kind == _DEFINITION else 0)
            offsets.append(len(words))
            if len(text) > 2:
                tokens = range(start, len(words))
                groups.setdefault((len(text) - 1).bit_length(), []).append(tokens)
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
        schedule = pack(lengths)
        pool_tokens, pool_rows = [], []
        divisor = [1]
        for (program, start, end), row in self.ranges.items():
            pool_tokens.extend(range(offsets[program] + start, offsets[program] + end))
            pool_rows.extend([row] * (end - start))
            # Short programs use the embedding sum; long programs and their
            # instruction spans use the mean of contextual token states.
            divisor.append(
                1 if offsets[program + 1] - offsets[program] <= 2 else end - start
            )
        return ProgramTable(
            array(np.asarray(words, np.int64)),
            array(signed_log(np.asarray(numbers))),
            array(np.asarray(cards, np.int64)),
            tuple(buckets),
            array(np.asarray(long_tokens, np.int64)[schedule.gather]),
            schedule.sizes,
            array(np.asarray(pool_tokens, np.int64)),
            array(np.asarray(pool_rows, np.int64)),
            array(np.asarray(divisor, np.float32)),
        )


@dataclass(frozen=True)
class SceneNodes[A]:
    # Gather each distinct program once per use, then sum at its owning node.
    node_text: A
    text_node: A
    node_kind: A
    prompt_kind: A
    node_count: A
    node_cards: A
    # One matrix per native column set, with its destinations in the shared sequence.
    value_nodes: tuple[A, ...]
    node_values: tuple[A, ...]
    edge_source: A
    edge_target: A
    edge_text: A
    edge_amount: A
    edge_role: A
    edge_operand: A
    offer_text: A
    operand_role: A
    operand_offer: A
    focus_node: A
    focus_offer: A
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
    scene: _Scene,
    vocabulary: Vocabulary,
    ranges: ProgramRanges,
    array: Callable[[np.ndarray], A],
) -> SceneNodes[A]:
    def indices(values: list[int]) -> A:
        return array(np.asarray(values, dtype=np.int64))

    nodes, edges, offers = scene.nodes, scene.edges, scene.offers
    node_text, text_node = [], []
    for i, node in enumerate(nodes):
        texts = [tuple(text) for text in node.programs]
        if node.definition is not None:
            texts.extend(vocabulary.printed[node.definition])
        for text in texts:
            node_text.append(ranges.reference(text))
            text_node.append(i)
    node_kinds = [node.kind for node in nodes]
    by_kind: dict[Word, list[int]] = {kind: [] for kind in vocabulary.columns}
    for i, kind in enumerate(node_kinds):
        by_kind[kind].append(i)
    edge_text = []
    edge_amount = []
    for edge in edges:
        if edge.span is not None:
            text = tuple(nodes[edge.source].programs[0])
            edge_text.append(ranges.reference(text, edge.span))
        else:
            edge_text.append(0)
        edge_amount.append(
            0
            if edge.amount is None
            else ranges.reference(((TOKEN_KINDS["integer"], edge.amount),))
        )
    offer_text: list[int] = []
    operand_role: list[int] = []
    operand_offer: list[int] = []
    focus_node: list[int] = []
    focus_offer: list[int] = []
    for i, offer in enumerate(offers):
        for operand in offer.operands:
            offer_text.append(ranges.reference(tuple(operand.program)))
            operand_role.append(vocabulary.words[operand.role])
            operand_offer.append(i)
        for node in offer.focus:
            focus_node.append(node)
            focus_offer.append(i)

    values = []
    for kind, readings in vocabulary.columns.items():
        selected = by_kind[kind]
        if selected:
            raw = np.asarray([nodes[i].values for i in selected], dtype=np.float32)
            features = read_numeric(raw, readings)
        else:
            features = np.empty((0, sum(map(input_width, readings))), dtype=np.float32)
        values.append(array(features))
    return SceneNodes(
        node_text=indices(node_text),
        text_node=indices(text_node),
        node_kind=indices([vocabulary.words[kind] for kind in node_kinds]),
        prompt_kind=indices([vocabulary.words[scene.prompt_kind]]),
        # Each native node currently denotes one occurrence.
        node_count=array(np.ones(len(nodes), dtype=np.float32)),
        node_cards=indices(
            [
                0 if node.definition is None else vocabulary.cards[node.definition]
                for node in nodes
            ]
        ),
        value_nodes=tuple(indices(selected) for selected in by_kind.values()),
        node_values=tuple(values),
        edge_source=indices([a.source for a in edges]),
        edge_target=indices([a.target for a in edges]),
        edge_text=indices(edge_text),
        edge_amount=indices(edge_amount),
        edge_role=indices([vocabulary.words[a.role] for a in edges]),
        edge_operand=array(
            np.asarray([a.operand for a in edges], dtype=np.float32) / 128
        ),
        offer_text=indices(offer_text),
        operand_role=indices(operand_role),
        operand_offer=indices(operand_offer),
        focus_node=indices(focus_node),
        focus_offer=indices(focus_offer),
        actions=tuple(offer.action for offer in offers),
    )


def prepare[A](
    scenes: Sequence[_Scene],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    *,
    separate_spans: bool,
) -> list[SceneInput[A]]:
    nodes, table = prepare_batch(
        scenes, vocabulary, array, separate_spans=separate_spans
    )
    return [SceneInput(**vars(node), programs=table) for node in nodes]


def prepare_batch[A](
    scenes: Sequence[_Scene],
    vocabulary: Vocabulary,
    array: Callable[[np.ndarray], A],
    *,
    separate_spans: bool,
) -> tuple[tuple[SceneNodes[A], ...], ProgramTable[A]]:
    ranges = ProgramRanges(separate_spans)
    nodes = tuple(prepare_nodes(scene, vocabulary, ranges, array) for scene in scenes)
    return nodes, ranges.table(vocabulary, array)
