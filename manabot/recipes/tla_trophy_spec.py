"""Version, launch presets and pool data shared by TLA training and evaluation.

The presets share one learning rate schedule. Their update limits select
prefixes of that schedule. Evaluation workers can read the pools here
without importing the training stack.
"""

from dataclasses import dataclass
from decimal import Decimal
from functools import cache
import os
from pathlib import Path
from typing import Literal

from etude.spec import Input

from manabot.data import load_manifest
from manabot.pools import Pool, PoolCorpus, PoolSplit
import managym

RECIPE_VERSION = "tla-v1"
ROOT = Path(__file__).resolve().parents[2]
POOLS = "experiments/data/mtg409/pools-v2/corpus.json"


def corpus_input() -> Input:
    entry = load_manifest().files[POOLS]
    return Input(
        name="pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / POOLS).as_uri(),
    )


def corpus_path() -> Path:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    return Path(directory) / "pools.json" if directory else ROOT / POOLS


@cache
def playable(split: PoolSplit) -> tuple[Pool, ...]:
    return tuple(
        p
        for p in PoolCorpus.read(corpus_path()).pools
        if p.split == split
        and not managym.unsupported_cards([*p.cards, *p.human_build])
    )


def deck(pool: Pool) -> managym.Deck:
    side = {
        name: n - pool.human_build.get(name, 0)
        for name, n in pool.cards.items()
        if n > pool.human_build.get(name, 0)
    }
    return managym.Deck(pool.human_build, side)


@dataclass(frozen=True)
class Preset:
    name: Literal["small", "medium", "large"]
    updates: int
    checkpoint_every: int
    seeds: tuple[int, ...]
    max_hours: float
    max_usd: Decimal
    max_attempts: int


SMALL = Preset("small", 10, 10, (40902,), 1, Decimal("0.50"), 1)
MEDIUM = Preset("medium", 400, 50, (40901, 40902), 22, Decimal("3.00"), 4)
LARGE = Preset("large", 2000, 100, (40902,), 80, Decimal("10.00"), 12)
