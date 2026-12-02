"""Read one live Scene and bind its public programs to the model's vocabulary."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from manabot.policy.prepare import pack
from manabot.policy.readings import signed_log
from manabot.semantic.learning import TOKEN_KINDS
import managym
from managym._managym import _scene

type Word = tuple[int, int]
type Program = tuple[Word, ...]
_NUMBER_KINDS = (TOKEN_KINDS["integer"], TOKEN_KINDS["boolean"])


class _NativeScene(Protocol):
    players: list[list[int]]
    pools: list[list[Word]]
    cost: list[Word]
    spends: list[tuple[list[Word], list[Word]]]


@dataclass(frozen=True)
class Spend:
    action: int
    unit: Program
    remaining: Program


@dataclass(frozen=True)
class Scene:
    players: np.ndarray
    pools: tuple[Program, ...]
    cost: Program
    offers: tuple[Spend, ...]


def observe(env: managym.Env) -> Scene:
    native: _NativeScene = _scene(env)
    return Scene(
        np.asarray(native.players, dtype=np.float32),
        tuple(tuple(pool) for pool in native.pools),
        tuple(native.cost),
        tuple(
            Spend(index, tuple(unit), tuple(remaining))
            for index, (unit, remaining) in enumerate(native.spends)
        ),
    )


def program_vocabulary() -> dict[Word, int]:
    """Categorical words share rows with print. Numbers share a row per kind."""
    catalog = managym.catalog_tokens()
    words = set(zip(catalog["token_kind"], catalog["token_value"], strict=True))
    words.update((kind, value) for kind, _, value in managym.runtime_tokens())
    categories = {
        word
        for word in words
        if word[0] not in (*_NUMBER_KINDS, TOKEN_KINDS["definition_ref"])
    }
    categories.update((kind, 0) for kind in _NUMBER_KINDS)
    return {word: row for row, word in enumerate(sorted(categories))}


@dataclass(frozen=True)
class SceneInput[A]:
    players: A
    words: A
    numbers: A
    sizes: tuple[int, ...]
    pool_rows: A
    cost_row: int
    spend_rows: A
    actions: tuple[int, ...]


def prepare[A](
    scene: Scene, vocabulary: dict[Word, int], array: Callable[[np.ndarray], A]
) -> SceneInput[A]:
    """Intern equal program contents once, then pack them in GRU step order."""
    programs: dict[Program, int] = {}

    def intern(program: Program) -> int:
        return programs.setdefault(program, len(programs))

    pools = [intern(pool) for pool in scene.pools]
    cost = intern(scene.cost)
    spends = [(intern(offer.unit), intern(offer.remaining)) for offer in scene.offers]
    schedule = pack([len(program) for program in programs])
    words = []
    numbers = []
    for program in programs:
        for kind, value in program:
            numeric = kind in _NUMBER_KINDS
            key = (kind, 0 if numeric else value)
            if key not in vocabulary:
                raise ValueError(f"unadmitted Scene program word {key}")
            words.append(vocabulary[key])
            numbers.append(value if numeric else 0)
    players = scene.players.copy()
    players[:, 0] = signed_log(players[:, 0])
    return SceneInput(
        players=array(players),
        words=array(np.asarray(words, dtype=np.int64)[schedule.gather]),
        numbers=array(signed_log(np.asarray(numbers))[schedule.gather]),
        sizes=schedule.sizes,
        pool_rows=array(schedule.restore[pools]),
        cost_row=int(schedule.restore[cost]),
        spend_rows=array(schedule.restore[spends]),
        actions=tuple(offer.action for offer in scene.offers),
    )
