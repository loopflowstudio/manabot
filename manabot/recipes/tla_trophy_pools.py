"""TLA trophy pool snapshot and deck construction shared by training and play."""

from functools import cache
import os
from pathlib import Path

from etude.spec import Input

from manabot.data import load_manifest
from manabot.pools import Pool, PoolCorpus, PoolSplit
import managym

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
