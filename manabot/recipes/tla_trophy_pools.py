"""TLA trophy pool snapshot and deck construction shared by training and play."""

from functools import cache
from hashlib import sha256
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


def playable(split: PoolSplit) -> tuple[Pool, ...]:
    return read_playable_pools(corpus_path(), corpus_input().sha256, split)


@cache
def read_pools(path: Path, expected_sha256: str, split: PoolSplit) -> tuple[Pool, ...]:
    """Read a split in its digest-verified corpus order."""
    data = path.read_bytes()
    actual_sha256 = sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"TLA trophy corpus SHA-256 mismatch for {path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return tuple(
        pool
        for pool in PoolCorpus.model_validate_json(data).pools
        if pool.split == split
    )


def unsupported_pool_cards(pool: Pool) -> list[str]:
    return managym.unsupported_cards([*pool.cards, *pool.human_build])


@cache
def read_playable_pools(
    path: Path, expected_sha256: str, split: PoolSplit
) -> tuple[Pool, ...]:
    return tuple(
        pool
        for pool in read_pools(path, expected_sha256, split)
        if not unsupported_pool_cards(pool)
    )


def deck(pool: Pool) -> managym.Deck:
    side = {
        name: n - pool.human_build.get(name, 0)
        for name, n in pool.cards.items()
        if n > pool.human_build.get(name, 0)
    }
    return managym.Deck(pool.human_build, side)
