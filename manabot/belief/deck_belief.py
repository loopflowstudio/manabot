"""Viewer-bound opponent deck evidence and format-constrained proposals.

A DeckBelief samples complete decks from the evidence alone. DeckBinding lets
search hand the same evidence back to the engine when it opens a branch.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache
import json
import math
from types import MappingProxyType
from typing import Literal, Protocol

import numpy as np

from manabot.belief.sampling_types import sampling_digest
from manabot.belief.state import ViewerHistory
import managym


class DeckFormat(Protocol):
    """A scoped managym format with a mask over the native card axis."""

    @property
    def cards(self) -> np.ndarray: ...

    @property
    def unlimited(self) -> np.ndarray: ...

    @property
    def basics(self) -> np.ndarray: ...

    @property
    def min_cards(self) -> int: ...

    @property
    def max_copies(self) -> int | None: ...

    @property
    def max_sideboard(self) -> int | None: ...

    def available(
        self, decks: np.ndarray, max_cards: int | None = None, /
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def issues(self, deck: managym.Deck, /) -> list[managym.DeckIssue]: ...


@dataclass(frozen=True, slots=True, eq=False)
class DeckAxis:
    """Definition keys and names in a format's native card order."""

    format: DeckFormat
    columns: np.ndarray
    width: int
    names: tuple[str, ...]
    keys: tuple[str, ...]
    unlimited: np.ndarray
    basics: np.ndarray
    padding_basics: tuple[str, ...]
    format_identity: str

    def counts(self, cards: Mapping[str, int]) -> np.ndarray:
        return np.array([cards.get(name, 0) for name in self.names])


@dataclass(frozen=True, slots=True)
class ClassSighting:
    """Unidentified slots that require additional copies of a card class."""

    kind: Literal["foretold"]
    cards: tuple[str, ...]
    count: int

    def __post_init__(self) -> None:
        if self.kind != "foretold":
            raise ValueError("unsupported class sighting kind")
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("class sighting count must be a positive integer")
        if any(not isinstance(name, str) for name in self.cards):
            raise ValueError("class sighting cards must be names")
        if len(set(self.cards)) != len(self.cards):
            raise ValueError("class sighting cards must be unique names")
        object.__setattr__(self, "cards", tuple(sorted(self.cards)))


@dataclass(frozen=True, slots=True)
class DeckBinding:
    viewer: int
    history_identity: str
    known_json: str


@dataclass(frozen=True, slots=True)
class DeckEvidence:
    format_identity: str
    main_size: int
    sideboard_size: int
    known_main: Mapping[str, int]
    known_sideboard: Mapping[str, int]
    class_sightings: tuple[ClassSighting, ...] = ()
    binding: DeckBinding | None = None

    def __post_init__(self) -> None:
        for name, counts, size in (
            ("known_main", self.known_main, self.main_size),
            ("known_sideboard", self.known_sideboard, self.sideboard_size),
        ):
            if (
                type(size) is not int
                or size < 0
                or any(type(n) is not int or n <= 0 for n in counts.values())
                or sum(counts.values()) > size
            ):
                raise ValueError(f"{name} must fit its deck section")
            object.__setattr__(self, name, MappingProxyType(dict(counts)))

    @property
    def remaining_main(self) -> int:
        return self.main_size - sum(self.known_main.values())

    @property
    def digest(self) -> str:
        return sampling_digest(
            {
                "format": self.format_identity,
                "main_size": self.main_size,
                "sideboard_size": self.sideboard_size,
                "known_main": dict(self.known_main),
                "known_sideboard": dict(self.known_sideboard),
                "class_sightings": [
                    asdict(sighting) for sighting in self.class_sightings
                ],
                "binding": asdict(self.binding) if self.binding is not None else None,
            }
        )


@dataclass(frozen=True, slots=True)
class DeckSample:
    """A complete deck with ordered-draw log density and positive pooling weight."""

    deck: managym.Deck
    log_probability: float
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class DeckBatch:
    distribution_identity: str
    evidence: DeckEvidence
    seed: int
    samples: tuple[DeckSample, ...]


def pooling_weights(weights: Sequence[float]) -> np.ndarray:
    """Normalize positive deck weights, scaling first to avoid overflowing the sum."""
    scaled = np.asarray(weights, dtype=float) / max(weights)
    return scaled / scaled.sum()


class DeckBelief(Protocol):
    @property
    def kind(self) -> str: ...

    @property
    def identity(self) -> str: ...

    @property
    def format(self) -> DeckFormat: ...

    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> DeckBatch: ...


class SideboardFill(Protocol):
    @property
    def identity(self) -> str: ...

    def __call__(
        self,
        axis: DeckAxis,
        evidence: DeckEvidence,
        main_counts: Sequence[Mapping[str, int]],
        rng: np.random.Generator,
        /,
    ) -> tuple[Sequence[Mapping[str, int]], np.ndarray]: ...


@cache
def catalog_card_axis() -> tuple[tuple[str, ...], tuple[str | None, ...]]:
    catalog = managym.catalog_tokens()
    return tuple(catalog["registry_names"]), tuple(catalog["keys"])


@cache
def foretell_bearers() -> frozenset[int]:
    definitions = json.loads(managym.card_definitions_json())
    return frozenset(
        column
        for column, definition in enumerate(definitions)
        if any("Foretell" in static for static in definition.get("statics", ()))
    )


def deck_axis(fmt: DeckFormat) -> DeckAxis:
    mask = fmt.cards
    columns = np.flatnonzero(mask)
    fmt.available(np.zeros((1, len(mask)), dtype=np.int32), fmt.min_cards)
    catalog_names, catalog_keys = catalog_card_axis()
    names = tuple(catalog_names[column] for column in columns)
    keys = tuple(catalog_keys[column] for column in columns)
    if (
        not names
        or any(key is None for key in keys)
        or len(set(keys)) != len(keys)
        or len(set(names)) != len(names)
    ):
        raise ValueError("deck format requires unique names and definition keys")
    definition_keys = tuple(key for key in keys if key is not None)
    unlimited = fmt.unlimited[columns]
    basics = fmt.basics[columns]
    columns.flags.writeable = False
    unlimited.flags.writeable = False
    basics.flags.writeable = False
    identity = sampling_digest(
        {
            "keys": definition_keys,
            "unlimited": unlimited.tolist(),
            "basics": basics.tolist(),
            "min_cards": fmt.min_cards,
            "max_copies": fmt.max_copies,
            "max_sideboard": fmt.max_sideboard,
        }
    )
    return DeckAxis(
        fmt,
        columns,
        len(mask),
        names,
        definition_keys,
        unlimited,
        basics,
        tuple(
            sorted(
                name for name, pad in zip(names, unlimited & basics, strict=True) if pad
            )
        ),
        identity,
    )


def deck_counts(
    decks: Sequence[Mapping[str, int]], fmt: DeckFormat
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Project named counts onto the scoped format's columns."""
    axis = deck_axis(fmt)
    counts = np.array([axis.counts(deck) for deck in decks], dtype=np.int32).reshape(
        len(decks), len(axis.names)
    )
    return counts, axis.keys


def hidden_opponent_exile(obs: managym.Observation) -> int:
    """Count opponent exile slots with no card visible to the viewer."""
    exile = managym.ZoneEnum.EXILE
    return obs.opponent.zone_counts[int(exile)] - sum(
        card.zone == exile for card in obs.opponent_cards
    )


def deck_evidence(
    engine: managym.Env, history: ViewerHistory, fmt: DeckFormat
) -> DeckEvidence:
    known = engine.known_decklist(history.viewer)
    payload = known.to_dict()
    if payload["source_observation"] != {
        "schema_version": history.schema_version,
        "revision": history.current_revision,
        "viewer": history.viewer,
        "viewer_state_hash": history.current_viewer_state_hash,
    }:
        raise ValueError("viewer history does not match current deck evidence")
    if known.complete:
        raise ValueError("open decklists use open search")

    axis = deck_axis(fmt)
    hidden_exile = hidden_opponent_exile(engine.observation_for_player(history.viewer))
    sightings = ()
    if hidden_exile > 0:
        # In TLA every hidden exile slot is foretold. Other sets can also exile
        # cards face down without foretelling them.
        bearer_columns = foretell_bearers()
        bearers = tuple(
            name
            for name, column in zip(axis.names, axis.columns, strict=True)
            if column in bearer_columns
        )
        sightings = (ClassSighting("foretold", bearers, hidden_exile),)

    return DeckEvidence(
        axis.format_identity,
        known.main_size,
        known.sideboard_size,
        known.known_main,
        known.known_sideboard,
        class_sightings=sightings,
        binding=DeckBinding(
            history.viewer,
            history.identity,
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        ),
    )


def validate_deck(sample: DeckSample, evidence: DeckEvidence, fmt: DeckFormat) -> None:
    """Admit a proposal, retaining any format violations already proven by play."""
    main, sideboard = sample.deck.main, sample.deck.sideboard
    if (
        sum(main.values()) != evidence.main_size
        or sum(sideboard.values()) != evidence.sideboard_size
        or any(n <= 0 for counts in (main, sideboard) for n in counts.values())
        or any(main.get(name, 0) < n for name, n in evidence.known_main.items())
        or any(
            sideboard.get(name, 0) < n for name, n in evidence.known_sideboard.items()
        )
        or not math.isfinite(sample.log_probability)
        or sample.log_probability > 1e-8
        or not math.isfinite(sample.weight)
        or sample.weight <= 0
    ):
        raise ValueError("sampled deck violates public constraints")
    for issue in fmt.issues(sample.deck):
        name = issue.card_name
        if (
            issue.code in ("format_card", "copy_limit")
            and name is not None
            and main.get(name, 0) + sideboard.get(name, 0)
            == evidence.known_main.get(name, 0) + evidence.known_sideboard.get(name, 0)
        ):
            continue
        # Custom rosters can have public section sizes outside format limits.
        if issue.code == "format":
            if issue.section == "main" and evidence.main_size < fmt.min_cards:
                continue
            if (
                issue.section == "sideboard"
                and fmt.max_sideboard is not None
                and evidence.sideboard_size > fmt.max_sideboard
            ):
                continue
        raise ValueError(f"sampled deck violates format: {issue.message}")


class PadSideboard:
    """Keep known sideboard cards and fill missing slots with one legal basic."""

    __slots__ = ()
    identity = "pad-sideboard/first-basic/v1"

    def __call__(
        self,
        axis: DeckAxis,
        evidence: DeckEvidence,
        main_counts: Sequence[Mapping[str, int]],
        rng: np.random.Generator,
    ) -> tuple[Sequence[Mapping[str, int]], np.ndarray]:
        sideboard = dict(evidence.known_sideboard)
        missing = evidence.sideboard_size - sum(sideboard.values())
        if missing:
            if not axis.padding_basics:
                raise ValueError("pad_sideboard requires an unlimited basic")
            basic = axis.padding_basics[0]
            sideboard[basic] = sideboard.get(basic, 0) + missing
        return (sideboard,) * len(main_counts), np.zeros(len(main_counts))


pad_sideboard = PadSideboard()


def available_copies(
    axis: DeckAxis, taken: np.ndarray, remaining: np.ndarray
) -> np.ndarray:
    """Read native capacities for a batch of format-axis main and sideboard counts."""
    native = np.zeros((len(taken), axis.width), dtype=np.int32)
    native[:, axis.columns] = taken
    # The engine counts both sections against its build size. Reserve room
    # for every remaining main-deck slot, including when the sideboard is known.
    cap = max(axis.format.min_cards, int((taken.sum(axis=1) + remaining).max()))
    available, _ = axis.format.available(native, cap)
    return available[:, axis.columns]


def completion_capacities(
    axis: DeckAxis, taken: np.ndarray, remaining: np.ndarray
) -> np.ndarray:
    return np.minimum(available_copies(axis, taken, remaining), remaining[:, None])


def draw_cards(
    weights: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one card from each row of nonnegative weights with positive mass."""
    cumulative = weights.cumsum(axis=1)
    total = cumulative[:, -1]
    threshold = np.minimum(rng.random(len(weights)) * total, np.nextafter(total, 0))
    cards = np.sum(cumulative <= threshold[:, None], axis=1)
    return cards, np.log(weights[np.arange(len(weights)), cards]) - np.log(total)


def known_format_counts(axis: DeckAxis, evidence: DeckEvidence) -> np.ndarray:
    """Clip only the input to the native mask; retain all evidence in the deck."""
    if evidence.format_identity != axis.format_identity:
        raise ValueError("deck evidence belongs to another format")
    taken = axis.counts(evidence.known_main) + axis.counts(evidence.known_sideboard)
    if (limit := axis.format.max_copies) is not None:
        np.minimum(taken, limit, out=taken, where=~axis.unlimited)
    return taken


def project_residual(
    axis: DeckAxis, evidence: DeckEvidence, residual: Mapping[str, int]
) -> np.ndarray | None:
    """Project a valid main-deck residual, or return None for zero format support."""
    if evidence.format_identity != axis.format_identity:
        raise ValueError("deck evidence belongs to another format")
    if any(type(n) is not int or n < 0 for n in residual.values()):
        raise ValueError("residual counts must be nonnegative integers")
    remaining = evidence.remaining_main
    if sum(residual.values()) != remaining:
        raise ValueError("residual size does not match remaining main-deck slots")
    counts = axis.counts(residual)
    return counts if counts.sum() == remaining else None


def residual_counts(
    axis: DeckAxis, evidence: DeckEvidence, residual: Mapping[str, int]
) -> np.ndarray | None:
    counts = project_residual(axis, evidence, residual)
    if evidence.remaining_main and (
        evidence.class_sightings or not axis.unlimited.all()
    ):
        raise ValueError("deck likelihood requires uncapped draws without sightings")
    return counts


def log_residual_orders(counts: Sequence[int] | np.ndarray) -> float:
    """Log of the number of distinct physical draw orders of a multiset."""
    values = np.asarray(counts)
    return math.lgamma(int(values.sum()) + 1) - math.fsum(
        math.lgamma(int(count) + 1) for count in values[values > 1]
    )


@dataclass(slots=True)
class DeckDraws:
    counts: np.ndarray
    remaining: np.ndarray
    capacities: np.ndarray
    log_probability: np.ndarray


def deck_sampling_rng(
    identity: str, evidence: DeckEvidence, seed: int, count: int
) -> np.random.Generator:
    if count < 1:
        raise ValueError("deck sample count must be positive")
    return np.random.default_rng(
        int(sampling_digest([identity, evidence.digest, seed, count]), 16)
    )


def draw_sightings(
    axis: DeckAxis,
    evidence: DeckEvidence,
    count: int,
    rng: np.random.Generator,
    predictive: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    check: Callable[[], None] | None,
    observe: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> DeckDraws:
    """Return sighted cards and the native copy budget for the remaining draws."""
    initial = known_format_counts(axis, evidence)
    picks = np.zeros((count, len(initial)), dtype=np.int32)
    slots = np.full(count, evidence.remaining_main)
    logs = np.zeros(count)
    for sighting in evidence.class_sightings:
        bearers = np.isin(axis.names, sighting.cards)
        for _ in range(sighting.count):
            if check is not None:
                check()
            capacities = available_copies(axis, initial + picks, slots)
            mask = (capacities > 0) & bearers
            rows = np.flatnonzero((slots > 0) & mask.any(axis=1))
            if not len(rows):
                break
            cards, logp = draw_cards(
                predictive(rows, picks[rows], capacities[rows]) * mask[rows], rng
            )
            if observe is not None:
                observe(rows, cards)
            picks[rows, cards] += 1
            logs[rows] += logp
            slots[rows] -= 1
    capacities = (
        completion_capacities(axis, initial + picks, slots)
        if slots.any()
        else np.zeros_like(picks)
    )
    return DeckDraws(picks, slots, capacities, logs)


def finish_deck_batch(
    axis: DeckAxis,
    evidence: DeckEvidence,
    identity: str,
    seed: int,
    picks: np.ndarray,
    log_probabilities: np.ndarray,
    sideboard: SideboardFill,
    rng: np.random.Generator,
) -> DeckBatch:
    mains = []
    for row in picks:
        main = dict(evidence.known_main)
        for i in np.flatnonzero(row):
            name = axis.names[i]
            main[name] = main.get(name, 0) + int(row[i])
        mains.append(main)

    sideboards, sideboard_logs = sideboard(axis, evidence, mains, rng)
    samples = tuple(
        DeckSample(managym.Deck(main, dict(side)), float(logp + side_logp))
        for main, side, logp, side_logp in zip(
            mains, sideboards, log_probabilities, sideboard_logs, strict=True
        )
    )
    for sample in samples:
        validate_deck(sample, evidence, axis.format)
    return DeckBatch(identity, evidence, seed, samples)


def normalise_log_weights(log_weights: np.ndarray) -> np.ndarray:
    return log_weights - np.logaddexp.reduce(log_weights, axis=-1, keepdims=True)


def sample_decks(
    axis: DeckAxis,
    evidence: DeckEvidence,
    *,
    identity: str,
    count: int,
    seed: int,
    probabilities: np.ndarray,
    log_posterior: np.ndarray,
    sideboard: SideboardFill,
    check: Callable[[], None] | None,
) -> DeckBatch:
    """Draw sightings, then a format-masked residual from one component per row.

    The sighting density uses the predictive restricted to the seen class.
    The residual density marginalises the latent component over the actual
    sequence of format masks and cards drawn.
    """
    rng = deck_sampling_rng(identity, evidence, seed, count)
    log_cards = np.log(probabilities.T)
    log_components = np.broadcast_to(log_posterior, (count, len(probabilities))).copy()

    def predictive(
        rows: np.ndarray, picks: np.ndarray, capacities: np.ndarray
    ) -> np.ndarray:
        return np.exp(log_components[rows]) @ probabilities

    def observe(rows: np.ndarray, cards: np.ndarray) -> None:
        log_components[rows] = normalise_log_weights(
            log_components[rows] + log_cards[cards]
        )

    draws = draw_sightings(axis, evidence, count, rng, predictive, check, observe)

    # A class draw may consume the final slot of some rows but not others.
    residual_rows = active = np.flatnonzero(draws.remaining > 0)
    components = np.zeros(count, dtype=np.intp)
    if len(probabilities) > 1:
        components[active], _ = draw_cards(np.exp(log_components[active]), rng)

    while len(active):
        if check is not None:
            check()
        # The native budget already includes known main, sideboard and sightings.
        # A draw spends one copy of its card and one main-deck slot.
        mask = draws.capacities[active] > 0
        if not mask.any(axis=1).all():
            raise ValueError("deck format cannot complete the main deck")
        cards, logp = draw_cards(probabilities[components[active]] * mask, rng)
        if len(probabilities) == 1:
            draws.log_probability[active] += logp
        else:
            # The same legality mask applies to every component for this prefix.
            log_components[active] += log_cards[cards] - np.log(mask @ probabilities.T)
        draws.capacities[active, cards] -= 1
        draws.counts[active, cards] += 1
        draws.remaining[active] -= 1
        active = active[draws.remaining[active] > 0]
    if len(probabilities) > 1:
        draws.log_probability[residual_rows] += np.logaddexp.reduce(
            log_components[residual_rows], axis=1
        )

    return finish_deck_batch(
        axis,
        evidence,
        identity,
        seed,
        draws.counts,
        draws.log_probability,
        sideboard,
        rng,
    )


class FormatDeckBelief:
    """Use uniform next-card weights over the format's available printings."""

    kind = "format"

    def __init__(
        self, fmt: DeckFormat, sideboard: SideboardFill = pad_sideboard
    ) -> None:
        self.format = fmt
        self.axis = deck_axis(fmt)
        self.sideboard = sideboard
        self.identity = sampling_digest(
            [
                "format-sequential-uniform/v1",
                self.axis.format_identity,
                sideboard.identity,
            ]
        )

    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        """Score an ordered main-deck residual with an unchanged format mask."""
        counts = residual_counts(self.axis, evidence, residual)
        if counts is None:
            return -math.inf
        return -int(counts.sum()) * math.log(len(self.axis.names))

    def log_probabilities(
        self, rows: Sequence[tuple[DeckEvidence, Mapping[str, int]]]
    ) -> np.ndarray:
        return np.fromiter((self.log_probability(*row) for row in rows), dtype=float)

    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> DeckBatch:
        width = len(self.axis.names)
        return sample_decks(
            self.axis,
            evidence,
            identity=self.identity,
            count=count,
            seed=seed,
            probabilities=np.full((1, width), 1 / width),
            log_posterior=np.zeros(1),
            sideboard=self.sideboard,
            check=check,
        )
