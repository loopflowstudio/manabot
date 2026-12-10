"""The 17Lands trophy pool corpus and Limited format of each complete set.

`read_population_pools` returns a whole frozen split with stable positions.
`playable_population_pools` keeps the pools the installed engine supports, so
its positions move when cards are authored: only a pool's `id` names the same
pool across worlds. Deal seeds belong to the experiment that schedules deals.
"""

from functools import cache
import os
from pathlib import Path
from typing import Literal, get_args

from etude.spec import Input

from manabot.data import load_manifest
from manabot.pools import Pool, PoolSplit
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    ROOT,
    deck,
    read_playable_pools,
    read_pools,
    unsupported_pool_cards,
)
import managym

__all__ = [
    "POPULATIONS",
    "Population",
    "corpus_input",
    "corpus_path",
    "deck",
    "limited_format",
    "playable_population_pools",
    "read_population_pools",
    "unsupported_pool_cards",
]

Population = Literal["FDN", "VOW", "FRA", "TLA", "FIN", "TMT", "MSH", "HOB", "SPM"]
POPULATIONS: tuple[Population, ...] = get_args(Population)


# Corpora outside experiments/data/<set>/pools-v1.
_OTHER_PATHS: dict[Population, str] = {
    "FDN": "experiments/data/mtg540/pools-v1/corpus.json",
    "TLA": TLA_POOLS,
}
# MSH and SPM have no booster collation yet; their trophy decks also play MAR
# bonus cards.
_UNCOLLATED: dict[Population, tuple[str, ...]] = {
    "MSH": ("msh", "mar"),
    "SPM": ("spm", "mar"),
}


def _pools(population: Population) -> str:
    if population not in POPULATIONS:
        raise KeyError(population)
    return _OTHER_PATHS.get(
        population, f"experiments/data/{population.lower()}/pools-v1/corpus.json"
    )


def _input_name(population: Population) -> str:
    return "pools.json" if population == "TLA" else f"{population.lower()}_pools.json"


@cache
def corpus_input(population: Population) -> Input:
    path = _pools(population)
    entry = load_manifest().files[path]
    return Input(
        name=_input_name(population),
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / path).as_uri(),
    )


def corpus_path(population: Population) -> Path:
    path = _pools(population)
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    if directory:
        return Path(directory) / _input_name(population)
    return ROOT / path


def limited_format(population: Population) -> managym.format.Limited:
    if population not in POPULATIONS:
        raise KeyError(population)
    card_sets = _UNCOLLATED.get(population)
    if card_sets is None:
        return managym.format.Limited.of_boosters([population.lower()])
    return managym.format.Limited(
        [
            card["registry_name"]
            for card in managym.set_cards(card_sets)
            if card["kind"] == "card" and card["eligibility"] == "eligible"
        ]
    )


def read_population_pools(population: Population, split: PoolSplit) -> tuple[Pool, ...]:
    return read_pools(corpus_path(population), corpus_input(population).sha256, split)


def playable_population_pools(
    population: Population, split: PoolSplit
) -> tuple[Pool, ...]:
    return read_playable_pools(
        corpus_path(population), corpus_input(population).sha256, split
    )
