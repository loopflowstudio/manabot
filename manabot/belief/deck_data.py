"""Build deck examples from draft splits, physical reveals and closed games."""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import gzip
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import MappingProxyType
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from manabot.belief.deck_belief import hidden_opponent_exile
from manabot.infra.identity import StrictModel
from manabot.pools import Count, PoolCorpus, PoolSplit, salted_pool_ids
import managym
from managym.bots import DEFAULT_MAX_PLAYOUT_STEPS

type DeckSnapshotPlayer = Callable[[managym.Env, managym.Observation], int]
type SnapshotSeat = Literal[0, 1]


class DeckSnapshot(StrictModel):
    """First acting decision for a viewer's distinct evidence about a target."""

    target_pool_id: str
    viewer_pool_id: str
    seed: Annotated[int, Field(ge=0)]
    viewer_seat: SnapshotSeat
    turn: Annotated[int, Field(ge=0)]
    known_main: dict[str, Count]
    known_sideboard: dict[str, Count]
    hidden_exile: Annotated[int, Field(ge=0)]


@dataclass(frozen=True, slots=True)
class DeckSnapshotPair:
    pool_ids: tuple[str, str]
    players: tuple[managym.PlayerConfig, managym.PlayerConfig]
    target_seats: tuple[SnapshotSeat, ...] = (0, 1)


@dataclass(frozen=True, slots=True)
class DeckSnapshotCollection:
    snapshots: tuple[DeckSnapshot, ...]
    seconds: float
    games: int
    errors: int
    capped: int


def collect_deck_snapshots(
    pairs: Sequence[DeckSnapshotPair],
    players: Callable[[], tuple[DeckSnapshotPlayer, DeckSnapshotPlayer]],
    *,
    seed: int,
    check: Callable[[int], None] | None = None,
    max_steps: int = DEFAULT_MAX_PLAYOUT_STEPS,
) -> DeckSnapshotCollection:
    """Read native evidence on every acting decision and keep complete games."""
    if max_steps < 1:
        raise ValueError("snapshot collection requires a positive step limit")
    started = perf_counter()
    snapshots: list[DeckSnapshot] = []
    errors = capped = 0
    for index, pair in enumerate(pairs):
        if check is not None:
            check(index)
        try:
            rows = game_deck_snapshots(pair, players(), seed + index, max_steps)
        except managym.AgentError:
            errors += 1
            continue
        if rows is None:
            capped += 1
        else:
            snapshots.extend(rows)
    return DeckSnapshotCollection(
        tuple(snapshots), perf_counter() - started, len(pairs), errors, capped
    )


def game_deck_snapshots(
    pair: DeckSnapshotPair,
    players: tuple[DeckSnapshotPlayer, DeckSnapshotPlayer],
    seed: int,
    max_steps: int,
) -> list[DeckSnapshot] | None:
    env = managym.Env(seed=seed)
    obs, _ = env.reset(
        managym.GameSetup(
            pair.players, decklists="closed", mana_payment=("auto", "auto")
        )
    )
    snapshots: list[DeckSnapshot] = []
    seen = (set(), set())
    for _ in range(max_steps):
        viewer: SnapshotSeat = 0 if obs.agent.player_index == 0 else 1
        target = 1 - viewer
        known = env.known_decklist(viewer)
        if target in pair.target_seats:
            main, sideboard = known.known_main, known.known_sideboard
            exile = hidden_opponent_exile(obs)
            state = (frozenset(main.items()), frozenset(sideboard.items()), exile)
            if state not in seen[viewer]:
                seen[viewer].add(state)
                snapshots.append(
                    DeckSnapshot(
                        target_pool_id=pair.pool_ids[target],
                        viewer_pool_id=pair.pool_ids[viewer],
                        seed=seed,
                        viewer_seat=viewer,
                        turn=obs.turn.turn_number,
                        known_main=dict(sorted(main.items())),
                        known_sideboard=dict(sorted(sideboard.items())),
                        hidden_exile=exile,
                    )
                )
        obs, _, done, truncated, _ = env.step(players[viewer](env, obs))
        if done:
            return snapshots
        if truncated:
            return None
    return None


def write_deck_snapshots(path: Path, snapshots: Sequence[DeckSnapshot]) -> None:
    """Write deterministic gzip bytes and atomically replace a complete file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, suffix=".partial", delete=False
    ) as partial:
        staging = Path(partial.name)
        try:
            with gzip.GzipFile(
                filename="", fileobj=partial, mode="wb", compresslevel=1, mtime=0
            ) as stream:
                for row in snapshots:
                    stream.write(row.model_dump_json().encode() + b"\n")
            partial.flush()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def read_deck_snapshots(path: Path) -> Iterator[DeckSnapshot]:
    with gzip.open(path, "rb") as stream:
        for line in stream:
            yield DeckSnapshot.model_validate_json(line)


@dataclass(frozen=True, slots=True)
class DeckExample:
    pool_id: str
    main: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class DeckReveal:
    known_main: Mapping[str, int]
    residual: Mapping[str, int]


def corpus_decks(corpus: PoolCorpus, split: PoolSplit) -> tuple[DeckExample, ...]:
    """Use each pool's human main deck on its original split."""
    return tuple(
        DeckExample(pool.id, MappingProxyType(dict(pool.human_build)))
        for pool in corpus.pools
        if pool.split == split
    )


def validation_ids(pool_ids: Sequence[str], fraction: float = 0.1) -> frozenset[str]:
    """Reserve validation separately within the original train split."""
    return salted_pool_ids(
        pool_ids,
        round(fraction * len(pool_ids)),
        salt="mtg-525-deck-completer-validation-v1",
    )


def reveal(deck: Mapping[str, int], rng: np.random.Generator) -> tuple[str, ...]:
    """Shuffle physical copies so every prefix is a uniform reveal."""
    cards = [name for name, count in sorted(deck.items()) for _ in range(count)]
    rng.shuffle(cards)
    return tuple(cards)


def reveal_at(cards: Sequence[str], known: int) -> DeckReveal:
    """Split a single shuffle into a fixed-size reveal and its held-out counts."""
    if not 0 <= known <= len(cards):
        raise ValueError("known card count must fit the deck")
    return DeckReveal(
        MappingProxyType(dict(Counter(cards[:known]))),
        MappingProxyType(dict(Counter(cards[known:]))),
    )
