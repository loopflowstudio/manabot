"""Bind one native Scene to shared program and definition rows.

Only gathers carry storage coordinates. Identical public programs run once in
the packed GRU, whether a bullet is offered, asks for a target or labels an arrow.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from manabot.policy.prepare import pack
from manabot.policy.readings import signed_log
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


def program_vocabulary() -> Vocabulary:
    catalog = managym.catalog_tokens()
    words = set(zip(catalog["token_kind"], catalog["token_value"], strict=True))
    words.update((kind, value) for kind, _, value in managym.runtime_tokens())
    words.update(_Scene.role_words())
    categories = {
        word for word in words if word[0] not in (*_NUMBER_KINDS, _DEFINITION)
    }
    categories.update((kind, 0) for kind in (*_NUMBER_KINDS, _DEFINITION))
    identities = [
        key if key is not None else name
        for key, name in zip(catalog["keys"], catalog["registry_names"], strict=True)
    ]
    by_identity = {key: row for row, key in enumerate(sorted(identities), 1)}
    return Vocabulary(
        {word: row for row, word in enumerate(sorted(categories))},
        tuple(by_identity[key] for key in identities),
    )


@dataclass(frozen=True)
class SceneInput[A]:
    words: A
    numbers: A
    word_cards: A
    sizes: tuple[int, ...]
    row_text: A
    row_role: A
    row_cards: A
    row_values: A
    about: int | None
    arrow_source: A
    arrow_target: A
    arrow_text: A
    arrow_operand: A
    offer_text: A
    operand_role: A
    operand_offer: A
    focus_row: A
    focus_offer: A
    actions: tuple[int, ...]


def prepare[A](
    scene: _Scene, vocabulary: Vocabulary, array: Callable[[np.ndarray], A]
) -> SceneInput[A]:
    programs: dict[Program, int] = {}

    def intern(text: list[Word]) -> int:
        return programs.setdefault(tuple(text), len(programs))

    def indices(values: list[int]) -> A:
        return array(np.asarray(values, dtype=np.int64))

    rows, arrows, offers = scene.rows, scene.arrows, scene.offers
    row_operands = [row.text for row in rows] + [scene.prompt]
    row_text = [intern(operand.program) for operand in row_operands]
    arrow_text = [intern(arrow.instruction) for arrow in arrows]
    offer_text: list[int] = []
    operand_role: list[int] = []
    operand_offer: list[int] = []
    focus_row: list[int] = []
    focus_offer: list[int] = []
    for i, offer in enumerate(offers):
        for operand in offer.operands:
            offer_text.append(intern(operand.program))
            operand_role.append(vocabulary.words[operand.role])
            operand_offer.append(i)
        for row in offer.focus:
            focus_row.append(row)
            focus_offer.append(i)

    schedule = pack([len(text) for text in programs])
    words, numbers, cards = [], [], []
    for text in programs:
        for kind, value in text:
            numeric = kind in _NUMBER_KINDS
            key = (kind, 0 if numeric or kind == _DEFINITION else value)
            if key not in vocabulary.words:
                raise ValueError(f"unadmitted Scene program word {key}")
            words.append(vocabulary.words[key])
            numbers.append(value if numeric else 0)
            cards.append(vocabulary.cards[value] if kind == _DEFINITION else 0)

    values = np.asarray([row.values for row in rows], dtype=np.float32)
    values[:, :4] = signed_log(values[:, :4])
    values[:, 9] /= 128  # stack depth from the top
    values = np.pad(values, ((0, 1), (0, 1)))
    values[-1, -1] = scene.prompt_operand / 128
    # The prompt is the final row. Its text is the decision's own program.
    return SceneInput(
        words=array(np.asarray(words, dtype=np.int64)[schedule.gather]),
        numbers=array(signed_log(np.asarray(numbers))[schedule.gather]),
        word_cards=array(np.asarray(cards, dtype=np.int64)[schedule.gather]),
        sizes=schedule.sizes,
        row_text=array(schedule.restore[row_text]),
        row_role=indices([vocabulary.words[operand.role] for operand in row_operands]),
        row_cards=indices(
            [
                0 if row.definition is None else vocabulary.cards[row.definition]
                for row in rows
            ]
            + [0]
        ),
        row_values=array(values),
        about=scene.about,
        arrow_source=indices([a.source for a in arrows]),
        arrow_target=indices([a.target for a in arrows]),
        arrow_text=array(schedule.restore[arrow_text]),
        arrow_operand=array(
            np.asarray([a.operand for a in arrows], dtype=np.float32) / 128
        ),
        offer_text=array(schedule.restore[offer_text]),
        operand_role=indices(operand_role),
        operand_offer=indices(operand_offer),
        focus_row=indices(focus_row),
        focus_offer=indices(focus_offer),
        actions=tuple(offer.action for offer in offers),
    )
