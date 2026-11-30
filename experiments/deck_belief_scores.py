"""Held-out density, sample calibration and world feasibility for TLA decks."""

from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import batched
import json
import math

import numpy as np

from manabot.belief.calibration import InclusionCalibration, calibration_error
from manabot.belief.deck_belief import (
    DeckAxis,
    DeckBelief,
    DeckEvidence,
    deck_evidence,
    log_residual_orders,
    pooling_weights,
)
from manabot.belief.deck_completion import LearnedDeckBelief
from manabot.belief.deck_data import DeckSnapshotRoot, reveal, reveal_at
from manabot.belief.deck_fit import ScorableDeckBelief
from manabot.belief.state import ViewerHistory
from manabot.sim.search.deck_worlds import EmptyDeckSupport, hypothesized_worlds
import managym
from managym.academy.card_faces import colors
from managym.decision import Observation

REVEAL_COUNTS = (0, 4, 8, 12, 16, 20, 28)
SAMPLE_COUNTS = (0, 12)
ROOT_BANDS = (0, 4, 12, 20)
WORLD_SAMPLES = 16
CALIBRATION_SAMPLES = 128
BASELINE = "EM (64)"
# Fixed before scoring. A mix of commonly played interaction and draft bombs.
NAMED_CARDS = (
    "Airbending Lesson",
    "Avatar's Wrath",
    "Azula, Cunning Usurper",
    "Badgermole Cub",
    "Boomerang Basics",
    "Combustion Technique",
    "Day of Black Sun",
    "Earthbending Lesson",
    "Firebending Lesson",
    "Lightning Strike",
    "Ozai, the Phoenix King",
    "Sokka's Haiku",
    "Sozin's Comet",
    "The Lion-Turtle",
    "Toph, the Blind Bandit",
    "Uncle Iroh",
    "Waterbending Lesson",
    "Yuyan Archers",
    "The Fire Nation Drill",
    "Black Sun's Zenith",
)


@dataclass(frozen=True, slots=True)
class HeldOutDeck:
    pool_id: str
    known: int
    evidence: DeckEvidence
    residual: Mapping[str, int]


def uniform_rows(
    decks: Mapping[str, managym.Deck], axis: DeckAxis
) -> list[HeldOutDeck]:
    rng = np.random.default_rng(0)
    rows = []
    for pool_id, deck in decks.items():
        cards = reveal(deck.main, rng)
        for known in REVEAL_COUNTS:
            row = reveal_at(cards, known)
            evidence = DeckEvidence(
                axis.format_identity, len(cards), 0, row.known_main, {}
            )
            rows.append(HeldOutDeck(pool_id, known, evidence, row.residual))
    return rows


def deck_losses(belief: ScorableDeckBelief, rows: Sequence[HeldOutDeck]) -> np.ndarray:
    pairs = [(row.evidence, row.residual) for row in rows]
    if isinstance(belief, LearnedDeckBelief):
        return -np.concatenate(
            [belief.log_probabilities(batch) for batch in batched(pairs, 128)]
        )
    return -np.fromiter((belief.log_probability(*pair) for pair in pairs), dtype=float)


def density_tables(
    arms: Mapping[str, Sequence[ScorableDeckBelief]],
    rows: Sequence[HeldOutDeck],
) -> tuple[dict[int, object], dict[str, object]]:
    """Keep rows paired by pool, including every distinct state within a pool."""
    if not rows:
        return {}, {}
    pools, pool_indexes = np.unique([row.pool_id for row in rows], return_inverse=True)
    sizes = np.array([row.evidence.remaining_main for row in rows])
    log_orders = np.array(
        [log_residual_orders(tuple(row.residual.values())) for row in rows]
    )
    cells = np.array([row.known for row in rows])
    losses = {}
    for arm, beliefs in arms.items():
        print(
            f"  Density {arm}: {len(rows):,} states × {len(beliefs)} fit(s)", flush=True
        )
        losses[arm] = np.stack([deck_losses(belief, rows) for belief in beliefs])
    return (
        {
            k: density_cell(
                losses, cells == k, sizes, log_orders, pool_indexes, len(pools)
            )
            for k in REVEAL_COUNTS
        },
        density_cell(
            losses,
            np.ones(len(rows), dtype=bool),
            sizes,
            log_orders,
            pool_indexes,
            len(pools),
        ),
    )


def density_cell(
    losses: Mapping[str, np.ndarray],
    include: np.ndarray,
    sizes: np.ndarray,
    log_orders: np.ndarray,
    pool_indexes: np.ndarray,
    pool_count: int,
) -> dict[str, object]:
    remaining = sizes[include]
    indexes = pool_indexes[include]
    pool_cards = np.bincount(indexes, weights=remaining, minlength=pool_count)
    count = int(remaining.sum())
    # Reuse the same paired draws for every arm in the cell. Sample from the
    # full surface's pool population, retaining zeros for pools missing a bin.
    draws = np.random.default_rng(0).integers(pool_count, size=(2000, pool_count))
    denominators = pool_cards[draws].sum(axis=1)
    results = {}
    for name, loss in losses.items():
        ordered = loss[:, include]
        total = ordered.sum(axis=1)
        multiset = (ordered - log_orders[include]).sum(axis=1)
        finite = np.isfinite(total).all()
        delta = None
        if count and finite and np.isfinite(losses[BASELINE][:, include]).all():
            differences = ordered.mean(axis=0) - losses[BASELINE][:, include].mean(
                axis=0
            )
            pool_delta = np.bincount(indexes, weights=differences, minlength=pool_count)
            supported = denominators > 0
            draws_delta = (
                pool_delta[draws[supported]].sum(axis=1) / denominators[supported]
            )
            delta = {
                "nats_per_draw": float(differences.sum() / count),
                "ci95": np.quantile(draws_delta, (0.025, 0.975)).tolist(),
            }
        results[name] = {
            "nats_per_draw": float(total.mean() / count) if count and finite else None,
            "multiset_nll": float(multiset.mean()) if finite else None,
            "by_seed": [
                {
                    "nats_per_draw": float(nll / count)
                    if count and math.isfinite(nll)
                    else None,
                    "multiset_nll": float(mass) if math.isfinite(mass) else None,
                    "zero_support": int((~np.isfinite(state_losses)).sum()),
                }
                for nll, mass, state_losses in zip(
                    total, multiset, ordered, strict=True
                )
            ],
            "vs_em": delta,
        }
    return {
        "states": int(include.sum()),
        "pools": int(np.unique(indexes).size),
        "residual_cards": count,
        "arms": results,
    }


@dataclass(frozen=True, slots=True)
class DeckStatistics:
    basics: np.ndarray
    mana: np.ndarray
    creatures: np.ndarray
    colors: np.ndarray

    @classmethod
    def from_format(cls, axis: DeckAxis) -> "DeckStatistics":
        definitions = json.loads(managym.card_definitions_json())
        cards = [definitions[column] for column in axis.columns]
        land = np.asarray(["Land" in c["types"]["types"] for c in cards])
        return cls(
            axis.format.basics[axis.columns],
            np.asarray(
                [(c.get("mana_cost") or {}).get("mana_value", 0) for c in cards]
            ),
            np.asarray(["Creature" in c["types"]["types"] for c in cards]),
            np.asarray([[symbol in colors(c) for symbol in "WUBRG"] for c in cards])
            & ~land[:, None],
        )

    def read(self, counts: np.ndarray) -> dict[str, np.ndarray]:
        color_counts = counts @ self.colors
        ranked = np.argsort(-color_counts, axis=1, kind="stable")[:, :2]
        # Zero is an absent colour. Sort the pair itself so WU and UW agree.
        top = np.where(np.take_along_axis(color_counts, ranked, axis=1), ranked + 1, 0)
        pair = np.sort(top, axis=1)
        return {
            "basics": counts @ self.basics,
            "color_pair": pair[:, 0] * 6 + pair[:, 1],
            "mean_mana_value": (counts @ self.mana) / counts.sum(axis=1),
            "creatures": counts @ self.creatures,
        }


def statistic_forecast(
    values: np.ndarray, *, categorical: bool, rng: np.random.Generator
) -> tuple[bool, int]:
    """Use a central interval or a smallest modal set, and randomize rank ties."""
    truth, proposals = values[0], values[1:]
    if categorical:
        frequencies = np.bincount(proposals, minlength=36) / len(proposals)
        order = np.argsort(-frequencies, kind="stable")
        cutoff = int(np.searchsorted(frequencies[order].cumsum(), 0.8))
        covered = frequencies[truth] >= frequencies[order[cutoff]]
        proposals, truth = frequencies[proposals], frequencies[truth]
    else:
        low, high = np.quantile(proposals, (0.1, 0.9), method="inverted_cdf")
        covered = low <= truth <= high
    rank = int((proposals < truth).sum()) + int(
        rng.integers((proposals == truth).sum() + 1)
    )
    return bool(covered), min(9, rank * 10 // len(values))


def calibration_scores(
    belief: DeckBelief,
    rows: Sequence[HeldOutDeck],
    axis: DeckAxis,
    statistics: DeckStatistics,
    *,
    samples: int = CALIBRATION_SAMPLES,
) -> dict[str, object]:
    indexes = {name: i for i, name in enumerate(axis.names)}
    named = np.asarray([indexes[name] for name in NAMED_CARDS])
    overall, shortlist = InclusionCalibration(), InclusionCalibration()
    histograms: dict[str, list[int]] = {}
    coverage: Counter[str] = Counter()
    seeds, ties = np.random.default_rng(0), np.random.default_rng(1)
    for row in rows:
        batch = belief.sample(
            row.evidence, count=samples, seed=int(seeds.integers(2**63))
        )
        counts = np.zeros((samples + 1, len(indexes)), dtype=np.int32)
        main = Counter(row.evidence.known_main)
        main.update(row.residual)
        for dest, cards in zip(
            counts, (main, *(s.deck.main for s in batch.samples)), strict=True
        ):
            for name, count in cards.items():
                if name in indexes:
                    dest[indexes[name]] = count
        known = np.array([row.evidence.known_main.get(name, 0) for name in axis.names])
        presence = counts > known
        weights = pooling_weights([s.weight for s in batch.samples])
        probabilities = weights @ presence[1:]
        overall.add(probabilities, presence[0])
        shortlist.add(probabilities[named], presence[0, named])
        for name, values in statistics.read(counts).items():
            covered, rank = statistic_forecast(
                values, categorical=name == "color_pair", rng=ties
            )
            coverage[name] += covered
            histograms.setdefault(name, [0] * 10)[rank] += 1

    def inclusion(calibration: InclusionCalibration) -> dict[str, object]:
        return {
            "brier": calibration.brier,
            "ece": calibration_error(calibration.bins),
            "bins": [asdict(bin) for bin in calibration.bins],
        }

    return {
        "roots": len(rows),
        "samples_per_root": samples,
        "overall": inclusion(overall),
        "named": inclusion(shortlist),
        "deck_statistics": {
            name: {"coverage": coverage[name] / len(rows), "rank_histogram": counts}
            for name, counts in histograms.items()
        },
    }


def feasibility_at_root(
    root: DeckSnapshotRoot,
    beliefs: Mapping[str, DeckBelief],
    totals: dict[str, Counter[str]],
) -> None:
    row, saved = root
    env = saved.restore()
    observation = Observation.from_json(env.semantic_observation_json(row.viewer_seat))
    history = ViewerHistory.from_observation(observation)
    evidence = deck_evidence(env, history, next(iter(beliefs.values())).format)
    seed = 2 * row.seed + row.viewer_seat
    for name, belief in beliefs.items():
        batch = belief.sample(evidence, count=WORLD_SAMPLES, seed=seed)
        try:
            worlds = hypothesized_worlds(env, batch, belief.format, seed=seed)
            infeasible, exhausted = worlds.infeasible, worlds.exhausted
        except EmptyDeckSupport as error:
            infeasible, exhausted = error.infeasible, error.exhausted
        totals[name].update(
            roots=1,
            hidden_exile_roots=row.hidden_exile > 0,
            proposals=WORLD_SAMPLES,
            infeasible=infeasible,
            exhausted=exhausted,
        )


def known_bucket(known: int) -> int:
    return REVEAL_COUNTS[bisect_right(REVEAL_COUNTS, known) - 1]
