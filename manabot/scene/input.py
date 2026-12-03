"""Bind one native Scene to shared program and definition rows.

A minibatch interns visible printed and runtime text together. Row, offer and
arrow references select ranges in this table. Zero always denotes absent text.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from manabot.policy.prepare import pack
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
    printed: tuple[tuple[Program, ...], ...]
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
    by_identity = {key: row for row, key in enumerate(sorted(identities), 1)}

    def spans(offsets: list[int]) -> list[Program]:
        return [tokens[start:end] for start, end in zip(offsets, offsets[1:])]

    characteristics = spans(catalog["definition_offsets"])
    abilities = spans(catalog["program_offsets"])
    offsets = catalog["definition_program_offsets"]
    abilities_by_card = catalog["definition_program_rows"]
    return Vocabulary(
        {word: row for row, word in enumerate(sorted(categories))},
        tuple(by_identity[key] for key in identities),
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
        {
            kind: tuple(kind_reading(ColumnKind(*field)) for field in fields)
            for kind, fields in _Scene.columns()
        },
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
class SceneRows[A]:
    # Gather each distinct program once per use, then sum at its owning row.
    row_text: A
    text_row: A
    row_kind: A
    prompt_kind: A
    row_cards: A
    # One matrix per native column set, with its destinations in the shared sequence.
    value_rows: tuple[A, ...]
    row_values: tuple[A, ...]
    about: int | None
    arrow_source: A
    arrow_target: A
    arrow_text: A
    arrow_role: A
    arrow_operand: A
    offer_text: A
    operand_role: A
    operand_offer: A
    focus_row: A
    focus_offer: A
    actions: tuple[int, ...]


@dataclass(frozen=True)
class SceneInput[A](SceneRows[A]):
    programs: ProgramTable[A]


def prepare_rows[A](
    scene: _Scene,
    vocabulary: Vocabulary,
    ranges: ProgramRanges,
    array: Callable[[np.ndarray], A],
) -> SceneRows[A]:
    def indices(values: list[int]) -> A:
        return array(np.asarray(values, dtype=np.int64))

    rows, arrows, offers = scene.rows, scene.arrows, scene.offers
    row_text, text_row = [], []
    for i, row in enumerate(rows):
        texts = [tuple(text) for text in row.programs]
        if row.definition is not None:
            texts.extend(vocabulary.printed[row.definition])
        for text in texts:
            row_text.append(ranges.reference(text))
            text_row.append(i)
    row_kinds = [row.kind for row in rows]
    by_kind: dict[Word, list[int]] = {kind: [] for kind in vocabulary.columns}
    for i, kind in enumerate(row_kinds):
        by_kind[kind].append(i)
    arrow_text = []
    for arrow in arrows:
        if arrow.span is not None:
            text = tuple(rows[arrow.source].programs[0])
            arrow_text.append(ranges.reference(text, arrow.span))
        elif arrow.amount is not None:
            arrow_text.append(
                ranges.reference(((TOKEN_KINDS["integer"], arrow.amount),))
            )
        else:
            arrow_text.append(0)
    offer_text: list[int] = []
    operand_role: list[int] = []
    operand_offer: list[int] = []
    focus_row: list[int] = []
    focus_offer: list[int] = []
    for i, offer in enumerate(offers):
        for operand in offer.operands:
            offer_text.append(ranges.reference(tuple(operand.program)))
            operand_role.append(vocabulary.words[operand.role])
            operand_offer.append(i)
        for row in offer.focus:
            focus_row.append(row)
            focus_offer.append(i)

    values = []
    for kind, readings in vocabulary.columns.items():
        selected = by_kind[kind]
        if selected:
            raw = np.asarray([rows[i].values for i in selected], dtype=np.float32)
            features = read_numeric(raw, readings)
        else:
            features = np.empty((0, sum(map(input_width, readings))), dtype=np.float32)
        values.append(array(features))
    return SceneRows(
        row_text=indices(row_text),
        text_row=indices(text_row),
        row_kind=indices([vocabulary.words[kind] for kind in row_kinds]),
        prompt_kind=indices([vocabulary.words[scene.prompt_kind]]),
        row_cards=indices(
            [
                0 if row.definition is None else vocabulary.cards[row.definition]
                for row in rows
            ]
        ),
        value_rows=tuple(indices(selected) for selected in by_kind.values()),
        row_values=tuple(values),
        about=scene.about,
        arrow_source=indices([a.source for a in arrows]),
        arrow_target=indices([a.target for a in arrows]),
        arrow_text=indices(arrow_text),
        arrow_role=indices([vocabulary.words[a.role] for a in arrows]),
        arrow_operand=array(
            np.asarray([a.operand for a in arrows], dtype=np.float32) / 128
        ),
        offer_text=indices(offer_text),
        operand_role=indices(operand_role),
        operand_offer=indices(operand_offer),
        focus_row=indices(focus_row),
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
    ranges = ProgramRanges(separate_spans)
    rows = [prepare_rows(scene, vocabulary, ranges, array) for scene in scenes]
    table = ranges.table(vocabulary, array)
    return [SceneInput(**vars(row), programs=table) for row in rows]
