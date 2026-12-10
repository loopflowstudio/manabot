"""Shared multi-set Limited pool registry across real 17Lands and synthetic corpora.

Provides uniform `corpus_input()`, `corpus_path()`, and `limited_format()`
access for all nine complete Limited sets (FDN, VOW, FRA, TLA + FIN, MSH,
SPM, TMT, HOB) without modifying frozen E1/E3 scoring sources.
"""

from functools import cache
import os
from pathlib import Path
from typing import Literal

from etude.spec import Input

from manabot.data import load_manifest
from manabot.pools import Pool, PoolSplit
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    ROOT,
    corpus_input as tla_corpus_input,
    read_playable_pools,
    read_pools,
)
import managym

type RealPopulation = Literal["FDN", "VOW", "FRA", "TLA"]
type SyntheticPopulation = Literal["FIN", "MSH", "SPM", "TMT", "HOB"]
type Population = RealPopulation | SyntheticPopulation

REAL_POPULATIONS: tuple[RealPopulation, ...] = ("FDN", "VOW", "FRA", "TLA")
SYNTHETIC_POPULATIONS: tuple[SyntheticPopulation, ...] = (
    "FIN",
    "MSH",
    "SPM",
    "TMT",
    "HOB",
)
ALL_POPULATIONS: tuple[Population, ...] = (*REAL_POPULATIONS, *SYNTHETIC_POPULATIONS)

CORPORA: dict[Population, str] = {
    "FDN": "experiments/data/mtg540/pools-v1/corpus.json",
    "VOW": "experiments/data/vow/pools-v1/corpus.json",
    "FRA": "experiments/data/fra/pools-v1/corpus.json",
    "TLA": TLA_POOLS,
    "FIN": "experiments/data/fin/pools-v1/corpus.json",
    "MSH": "experiments/data/msh/pools-v1/corpus.json",
    "SPM": "experiments/data/spm/pools-v1/corpus.json",
    "TMT": "experiments/data/tmt/pools-v1/corpus.json",
    "HOB": "experiments/data/hob/pools-v1/corpus.json",
}

DEAL_SEEDS: dict[Population, int] = {
    "FDN": 54000,
    "VOW": 58200,
    "FRA": 71600,
    "TLA": 40900,
    "FIN": 79100,
    "MSH": 79200,
    "SPM": 79300,
    "TMT": 79400,
    "HOB": 79500,
}


@cache
def corpus_input(population: Population) -> Input:
    """Resolve a set's frozen corpus entry from `experiments/data.manifest.json`."""
    if population == "TLA":
        return tla_corpus_input()
    path = CORPORA[population]
    entry = load_manifest().files[path]
    return Input(
        name=f"{population.lower()}_pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / path).as_uri(),
    )


def corpus_path(population: Population) -> Path:
    """Return the staged or workspace-local path for a set's frozen corpus."""
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    if directory:
        return Path(directory) / corpus_input(population).name
    return ROOT / CORPORA[population]


def limited_format(set_code: str) -> managym.format.Limited:
    """Construct set-level Limited rules, falling back to `set_cards` when uncollated."""
    code = set_code.lower()
    try:
        return managym.format.Limited.of_boosters([code])
    except ValueError:
        rows = managym.set_cards([code])
        eligible = [
            row["registry_name"] for row in rows if row["eligibility"] == "eligible"
        ]
        if not eligible:
            raise ValueError(f"no eligible cards found for set {set_code!r}") from None
        return managym.format.Limited(eligible)


def read_population_pools(
    population: Population, split: PoolSplit, *, playable_only: bool = True
) -> tuple[Pool, ...]:
    """Read a set's digest-verified corpus split."""
    path = corpus_path(population)
    expected_sha256 = corpus_input(population).sha256
    reader = read_playable_pools if playable_only else read_pools
    return reader(path, expected_sha256, split)
