"""Turn complete-deck profiles into matched-set rosters and a factorial schedule."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from manabot.belief.deck_stats import COLOR_DIM, MACRO_SCALES, MACRO_START
from manabot.training.deck_schedule import DeckSchedule, DeckStage

type Arm = Literal["flat-all", "expand-set", "expand-archetype", "expand-piecewise"]
ARMS: tuple[Arm, ...] = (
    "flat-all",
    "expand-set",
    "expand-archetype",
    "expand-piecewise",
)
_COLORS = "WUBRG"
_GUILDS = {
    frozenset(guild): guild
    for guild in ("UW", "BU", "BR", "GR", "GW", "WB", "UR", "BG", "RW", "GU")
}
_DEPTHS = (1, 3, 6, 10)
_BLEND = 10


def guild_labels(profiles: np.ndarray) -> tuple[str, ...]:
    """Take the two largest positive WUBRG pips, folding mono/colorless decks."""
    pips = profiles[:, :COLOR_DIM]
    top = np.argsort(-pips, axis=1, kind="stable")[:, :2]
    pairs = [
        frozenset(_COLORS[i] for i in row if pips[j, i] > 0)
        for j, row in enumerate(top)
    ]
    counts = Counter(_GUILDS[pair] for pair in pairs if len(pair) == 2)
    folded = {
        pair: min(
            (guild for colors, guild in _GUILDS.items() if pair <= colors),
            key=lambda guild: (-counts[guild], guild),
        )
        for pair in set(pairs)
        if len(pair) < 2
    }
    return tuple(_GUILDS[pair] if len(pair) == 2 else folded[pair] for pair in pairs)


def order_guilds(
    profiles_by_set: Mapping[str, np.ndarray],
    labels_by_set: Mapping[str, Sequence[str]],
) -> tuple[str, ...]:
    """Start with the largest mean share, then follow single-link centroid distance."""
    shares: Counter[str] = Counter()
    centroids: dict[str, list[np.ndarray]] = {}
    for population, profiles in profiles_by_set.items():
        labels = np.asarray(labels_by_set[population])
        scaled = np.concatenate(
            (profiles[:, :COLOR_DIM] / 0.2, profiles[:, MACRO_START:] / MACRO_SCALES),
            axis=1,
        )
        for guild, count in Counter(labels_by_set[population]).items():
            shares[guild] += count / len(profiles)
            centroids.setdefault(guild, []).append(scaled[labels == guild].mean(axis=0))
    centers = {guild: np.mean(rows, axis=0) for guild, rows in centroids.items()}
    remaining = set(centers)
    order: list[str] = []
    while remaining:
        nearest = min(
            remaining,
            key=lambda guild: (
                min(
                    (
                        np.linalg.norm(centers[guild] - centers[active])
                        for active in order
                    ),
                    default=0.0,
                ),
                -shares[guild],
                guild,
            ),
        )
        order.append(nearest)
        remaining.remove(nearest)
    return tuple(order)


@dataclass(frozen=True, slots=True)
class GuildGroup:
    population: str
    depth: int
    members: tuple[int, ...]

    @property
    def name(self) -> str:
        suffix = "all" if self.depth == _DEPTHS[-1] else f"k{self.depth}"
        return f"{self.population}-{suffix}"


@dataclass(frozen=True, slots=True)
class GuildCurriculum:
    guild_order: tuple[str, ...]
    cell_counts: dict[str, dict[str, int]]
    groups: tuple[GuildGroup, ...]
    schedule: DeckSchedule


def build_2x2_curriculum(
    arm: Arm, profiles_by_set: Mapping[str, np.ndarray], updates: int
) -> GuildCurriculum:
    populations = tuple(profiles_by_set)
    if len(populations) != 4:
        raise ValueError("the 2x2 curriculum requires four sets in expansion order")
    labels = {
        population: guild_labels(rows) for population, rows in profiles_by_set.items()
    }
    order = order_guilds(profiles_by_set, labels)
    set_ramp = arm in ("expand-set", "expand-piecewise")
    guild_ramp = arm in ("expand-archetype", "expand-piecewise")

    stages: list[DeckStage] = []
    # A group key is exactly one set and one allowed prefix of the guild order.
    type GroupKey = tuple[str, int]

    def target(
        set_stage: int, guild_stage: int, fraction: float = 1.0
    ) -> dict[GroupKey, float]:
        active = populations[: set_stage + 1] if set_ramp else populations
        depth = _DEPTHS[guild_stage if guild_ramp else -1]
        return {(population, depth): fraction / len(active) for population in active}

    entries: list[tuple[str, int | None, int, dict[GroupKey, float]]] = []
    if set_ramp or guild_ramp:
        edges = [i * max(updates, 400) // 6 for i in range(4)]
        for stage, (start, end) in enumerate(zip(edges, edges[1:])):
            entries.append((f"s{stage + 1}", end - start, _BLEND, target(stage, stage)))
    entries.append(("joint", None, _BLEND, target(3, 3)))

    if set_ramp and guild_ramp:
        # Interpolating joint targets would correlate the two axes. Expand the
        # product of their marginal ramps into native one-update blend stages.
        product = [entries[0]]
        for stage, (name, length, _, settled) in enumerate(entries[1:], start=1):
            for step in range(1, _BLEND):
                alpha = step / _BLEND
                blended: Counter[GroupKey] = Counter()
                for s, set_weight in ((stage - 1, 1 - alpha), (stage, alpha)):
                    for g, guild_weight in ((stage - 1, 1 - alpha), (stage, alpha)):
                        blended.update(target(s, g, set_weight * guild_weight))
                product.append((f"{name}-blend-{step}", 1, 0, dict(blended)))
            product.append(
                (name, None if length is None else length - _BLEND + 1, 0, settled)
            )
        entries = product

    keys = tuple(dict.fromkeys(key for *_, weights in entries for key in weights))
    ranks = {guild: i for i, guild in enumerate(order)}
    groups = tuple(
        GuildGroup(
            population,
            depth,
            tuple(
                i for i, guild in enumerate(labels[population]) if ranks[guild] < depth
            ),
        )
        for population, depth in keys
    )
    for group in groups:
        if not group.members:
            raise ValueError(f"empty curriculum group {group.name}")
    for name, length, blend, weights in entries:
        stages.append(
            DeckStage(
                name=name,
                weights=tuple(weights.get(key, 0.0) for key in keys),
                updates=length,
                blend_updates=blend,
            )
        )
    return GuildCurriculum(
        guild_order=order,
        cell_counts={
            population: dict(Counter(rows)) for population, rows in labels.items()
        },
        groups=groups,
        schedule=DeckSchedule(
            groups=tuple(group.name for group in groups), stages=tuple(stages)
        ),
    )
