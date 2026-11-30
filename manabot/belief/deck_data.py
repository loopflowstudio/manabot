"""Build deck examples from draft splits, physical reveals and closed games."""

from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import gzip
from itertools import batched, pairwise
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


type DeckSnapshotBatchPolicy = Callable[[Sequence[managym.Observation]], Sequence[int]]
type DeckSnapshotRoot = tuple[DeckSnapshot, managym.GameSnapshot]
type SnapshotContents = tuple[
    frozenset[tuple[str, int]], frozenset[tuple[str, int]], int
]


@dataclass(slots=True)
class DeckSnapshotGame:
    pair: DeckSnapshotPair
    seed: int
    env: managym.Env
    obs: managym.Observation
    rows: list[DeckSnapshot] = field(default_factory=list)
    seen: tuple[set[SnapshotContents], set[SnapshotContents]] = field(
        default_factory=lambda: (set(), set())
    )
    roots: dict[int, DeckSnapshotRoot] = field(default_factory=dict)

    @property
    def viewer(self) -> SnapshotSeat:
        return 0 if self.obs.agent.player_index == 0 else 1


def collect_deck_snapshots(
    pairs: Sequence[DeckSnapshotPair],
    policy: DeckSnapshotBatchPolicy,
    *,
    seed: int,
    check: Callable[[int], None] | None = None,
    max_steps: int = DEFAULT_MAX_PLAYOUT_STEPS,
    batch_size: int = 1,
    root_bands: tuple[int, ...] = (),
    inspect: Callable[[DeckSnapshotRoot], None] | None = None,
) -> DeckSnapshotCollection:
    """Read native evidence at each decision, retaining only complete games.

    The policy receives one viewer observation per active game in a batch.
    The check callback runs with each pair's index before opening its game.
    Root bands are increasing lower bounds. Across both viewers, retain
    one root per band, preferring the first hidden-exile root. Inspection
    callbacks run only for completed games and are excluded from seconds.
    """
    if max_steps < 1 or batch_size < 1:
        raise ValueError("snapshot collection requires positive step and batch limits")
    if any(left >= right for left, right in pairwise(root_bands)):
        raise ValueError("snapshot root bands must be strictly increasing")
    started = perf_counter()
    inspection_seconds = 0.0
    snapshots: list[DeckSnapshot] = []
    errors = capped = 0
    for group in batched(enumerate(pairs), batch_size):
        active: list[DeckSnapshotGame] = []
        finished: list[DeckSnapshotGame] = []
        for index, pair in group:
            if check is not None:
                check(index)
            try:
                env = managym.Env(seed=seed + index)
                obs, _ = env.reset(
                    managym.GameSetup(
                        pair.players, decklists="closed", mana_payment=("auto", "auto")
                    )
                )
                active.append(DeckSnapshotGame(pair, seed + index, env, obs))
            except managym.AgentError:
                errors += 1
        for _ in range(max_steps):
            if not active:
                break
            # A failing native read drops only its game, as does a failed step.
            admitted = []
            for game in active:
                try:
                    record_deck_snapshot(game, root_bands)
                    admitted.append(game)
                except managym.AgentError:
                    errors += 1
            if not admitted:
                active = []
                break
            active = []
            try:
                actions = policy([game.obs for game in admitted])
            except managym.AgentError:
                if len(admitted) != 1:
                    raise
                errors += 1
                break
            for game, action in zip(admitted, actions, strict=True):
                try:
                    game.obs, _, done, truncated, _ = game.env.step(action)
                except managym.AgentError:
                    errors += 1
                    continue
                if done:
                    finished.append(game)
                elif truncated:
                    capped += 1
                else:
                    active.append(game)
        capped += len(active)
        for game in sorted(finished, key=lambda row: row.seed):
            snapshots.extend(game.rows)
            if inspect is not None and game.roots:
                before_inspection = perf_counter()
                for root in game.roots.values():
                    inspect(root)
                inspection_seconds += perf_counter() - before_inspection
    return DeckSnapshotCollection(
        tuple(snapshots),
        perf_counter() - started - inspection_seconds,
        len(pairs),
        errors,
        capped,
    )


def record_deck_snapshot(game: DeckSnapshotGame, root_bands: tuple[int, ...]) -> None:
    viewer = game.viewer
    target = 1 - viewer
    if target not in game.pair.target_seats:
        return
    known = game.env.known_decklist(viewer)
    main, sideboard = known.known_main, known.known_sideboard
    exile = hidden_opponent_exile(game.obs)
    state = (frozenset(main.items()), frozenset(sideboard.items()), exile)
    if state in game.seen[viewer]:
        return
    game.seen[viewer].add(state)
    row = DeckSnapshot(
        target_pool_id=game.pair.pool_ids[target],
        viewer_pool_id=game.pair.pool_ids[viewer],
        seed=game.seed,
        viewer_seat=viewer,
        turn=game.obs.turn.turn_number,
        known_main=dict(sorted(main.items())),
        known_sideboard=dict(sorted(sideboard.items())),
        hidden_exile=exile,
    )
    game.rows.append(row)
    if not root_bands:
        return
    band = bisect_right(root_bands, sum(main.values())) - 1
    if band < 0:
        return
    current = game.roots.get(band)
    if current is None or (row.hidden_exile and not current[0].hidden_exile):
        game.roots[band] = (row, game.env.snapshot())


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
