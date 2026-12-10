"""The 17Lands trophy pool corpus and Limited format of each complete set.

`read_population_pools` returns a whole frozen split with stable positions.
`playable_population_pools` keeps the pools the installed engine supports, so
its positions move when cards are authored: only a pool's `id` names the same
pool across worlds. Deal seeds belong to the experiment that schedules deals.
"""

import os
from pathlib import Path
from typing import Literal, NamedTuple, get_args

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
    "PopulationSpec",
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


class PopulationSpec(NamedTuple):
    pools: str
    input_name: str
    # Sets whose cards form the format; None means the set's booster collation.
    card_sets: tuple[str, ...] | None = None


SPECS: dict[Population, PopulationSpec] = {
    "FDN": PopulationSpec(
        "experiments/data/mtg540/pools-v1/corpus.json", "fdn_pools.json"
    ),
    "VOW": PopulationSpec(
        "experiments/data/vow/pools-v1/corpus.json", "vow_pools.json"
    ),
    "FRA": PopulationSpec(
        "experiments/data/fra/pools-v1/corpus.json", "fra_pools.json"
    ),
    "TLA": PopulationSpec(TLA_POOLS, "pools.json"),
    "FIN": PopulationSpec(
        "experiments/data/fin/pools-v1/corpus.json", "fin_pools.json"
    ),
    "TMT": PopulationSpec(
        "experiments/data/tmt/pools-v1/corpus.json", "tmt_pools.json"
    ),
    # MSH and SPM have no collation yet; trophy decks also play MAR bonus cards.
    "MSH": PopulationSpec(
        "experiments/data/msh/pools-v1/corpus.json", "msh_pools.json", ("msh", "mar")
    ),
    "HOB": PopulationSpec(
        "experiments/data/hob/pools-v1/corpus.json", "hob_pools.json"
    ),
    "SPM": PopulationSpec(
        "experiments/data/spm/pools-v1/corpus.json", "spm_pools.json", ("spm", "mar")
    ),
}


def corpus_input(population: Population) -> Input:
    spec = SPECS[population]
    entry = load_manifest().files[spec.pools]
    return Input(
        name=spec.input_name,
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / spec.pools).as_uri(),
    )


def corpus_path(population: Population) -> Path:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    if directory:
        return Path(directory) / SPECS[population].input_name
    return ROOT / SPECS[population].pools


def limited_format(population: Population) -> managym.format.Limited:
    card_sets = SPECS[population].card_sets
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
