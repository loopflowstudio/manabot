"""Viewer-bound opponent deck evidence and format-constrained proposals.

A DeckBelief samples complete opponent decks from viewer evidence alone.
Exact-density baselines additionally implement ExactDeckDensity. When built
from a live game, DeckEvidence carries the native KnownDecklist so search
can hand the same evidence back to the engine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from manabot.belief.sampling_types import sampling_digest
from manabot.belief.state import ViewerHistory
import managym

if TYPE_CHECKING:
    from manabot.belief.deck_gameplay import DeckGameplayContext


class Format(Protocol):
    """A scoped managym format with a mask over the native card catalog."""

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
class FormatCards:
    """Card names, definition keys, and format rules in a format's catalog order."""

    format: Format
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
class HiddenSlot:
    """Unidentified hidden slots that require additional copies of a card class."""

    kind: Literal["foretold"]
    candidates: tuple[str, ...]
    count: int

    def __post_init__(self) -> None:
        if self.kind != "foretold":
            raise ValueError("unsupported hidden slot kind")
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("hidden slot count must be a positive integer")
        if any(not isinstance(name, str) for name in self.candidates):
            raise ValueError("hidden slot candidates must be names")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("hidden slot candidates must be unique names")
        object.__setattr__(self, "candidates", tuple(sorted(self.candidates)))


@dataclass(frozen=True, slots=True)
class DeckEvidence:
    format_identity: str
    main_size: int
    sideboard_size: int
    known_main: Mapping[str, int]
    known_sideboard: Mapping[str, int]
    hidden_slots: tuple[HiddenSlot, ...] = ()
    known: managym.KnownDecklist | None = None
    gameplay: DeckGameplayContext | None = None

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
        payload: dict[str, object] = {
            "format": self.format_identity,
            "main_size": self.main_size,
            "sideboard_size": self.sideboard_size,
            "known_main": dict(self.known_main),
            "known_sideboard": dict(self.known_sideboard),
            "hidden_slots": [asdict(slot) for slot in self.hidden_slots],
            "known": self.known.to_dict() if self.known is not None else None,
        }
        if self.gameplay is not None:
            payload["gameplay"] = self.gameplay.digest
        return sampling_digest(payload)


@dataclass(frozen=True, slots=True)
class DeckSample:
    """A complete proposed deck with its positive pooling weight."""

    deck: managym.Deck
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
    """Samples complete opponent decks conditioned on viewer-safe evidence."""

    @property
    def kind(self) -> str: ...

    @property
    def identity(self) -> str: ...

    @property
    def format(self) -> Format: ...

    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> DeckBatch: ...


class ExactDeckDensity(DeckBelief, Protocol):
    """A DeckBelief that also provides exact closed-form multiset likelihoods."""

    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        """Return multiset log P(residual | evidence) for the remaining main deck."""
        ...

    def log_probabilities(
        self, rows: Sequence[tuple[DeckEvidence, Mapping[str, int]]]
    ) -> np.ndarray:
        """Score multiset log probabilities in input row order."""
        ...


@cache
def _catalog_cards() -> tuple[tuple[str, ...], tuple[str | None, ...]]:
    catalog = managym.catalog_tokens()
    return tuple(catalog["registry_names"]), tuple(catalog["keys"])


def format_cards(fmt: Format) -> FormatCards:
    mask = fmt.cards
    columns = np.flatnonzero(mask)
    fmt.available(np.zeros((1, len(mask)), dtype=np.int32), fmt.min_cards)
    catalog_names, catalog_keys = _catalog_cards()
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
    return FormatCards(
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


def format_identity(fmt: Format) -> str:
    """Canonical content digest for a scoped managym format."""
    return format_cards(fmt).format_identity


def format_names(fmt: Format) -> tuple[str, ...]:
    """Card names in a scoped format's catalog order."""
    return format_cards(fmt).names


def format_keys(fmt: Format) -> tuple[str, ...]:
    """Definition keys in a scoped format's catalog order."""
    return format_cards(fmt).keys


def deck_counts(
    decks: Sequence[Mapping[str, int]], fmt: Format
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Project named counts onto the scoped format's columns."""
    cards = format_cards(fmt)
    counts = np.array([cards.counts(deck) for deck in decks], dtype=np.int32).reshape(
        len(decks), len(cards.names)
    )
    return counts, cards.keys


def deck_evidence(
    engine: managym.Env, history: ViewerHistory, fmt: Format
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

    cards = format_cards(fmt)
    names = frozenset(cards.names)
    hidden_slots: list[HiddenSlot] = []
    for slot_class in engine.hidden_slot_classes(history.viewer):
        if slot_class.kind != "foretold":
            raise ValueError(f"unsupported hidden slot kind: {slot_class.kind}")
        candidates = tuple(name for name in slot_class.candidates if name in names)
        hidden_slots.append(HiddenSlot("foretold", candidates, slot_class.count))

    return DeckEvidence(
        cards.format_identity,
        known.main_size,
        known.sideboard_size,
        known.known_main,
        known.known_sideboard,
        hidden_slots=tuple(hidden_slots),
        known=known,
    )


def validate_deck(sample: DeckSample, evidence: DeckEvidence, fmt: Format) -> None:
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


def _pad_sideboard(cards: FormatCards, evidence: DeckEvidence) -> dict[str, int]:
    """Keep known sideboard cards and fill missing slots with the first legal basic."""
    sideboard = dict(evidence.known_sideboard)
    missing = evidence.sideboard_size - sum(sideboard.values())
    if missing:
        if not cards.padding_basics:
            raise ValueError(
                "filling missing sideboard slots requires an unlimited basic"
            )
        basic = cards.padding_basics[0]
        sideboard[basic] = sideboard.get(basic, 0) + missing
    return sideboard


def available_copies(
    cards: FormatCards, taken: np.ndarray, remaining: np.ndarray
) -> np.ndarray:
    """Read native capacities for a batch of format-column main and sideboard counts."""
    native = np.zeros((len(taken), cards.width), dtype=np.int32)
    native[:, cards.columns] = taken
    # The engine counts both sections against its build size. Reserve room
    # for every remaining main-deck slot, including when the sideboard is known.
    cap = max(cards.format.min_cards, int((taken.sum(axis=1) + remaining).max()))
    available, _ = cards.format.available(native, cap)
    return available[:, cards.columns]


def completion_capacities(
    cards: FormatCards, taken: np.ndarray, remaining: np.ndarray
) -> np.ndarray:
    return np.minimum(available_copies(cards, taken, remaining), remaining[:, None])


def draw_cards(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one card from each row of nonnegative weights with positive mass."""
    cumulative = weights.cumsum(axis=1)
    total = cumulative[:, -1]
    threshold = np.minimum(rng.random(len(weights)) * total, np.nextafter(total, 0))
    return np.sum(cumulative <= threshold[:, None], axis=1)


def known_format_counts(cards: FormatCards, evidence: DeckEvidence) -> np.ndarray:
    """Clip only the input to the native mask; retain all evidence in the deck."""
    if evidence.format_identity != cards.format_identity:
        raise ValueError("deck evidence belongs to another format")
    taken = cards.counts(evidence.known_main) + cards.counts(evidence.known_sideboard)
    if (limit := cards.format.max_copies) is not None:
        np.minimum(taken, limit, out=taken, where=~cards.unlimited)
    return taken


def project_residual(
    cards: FormatCards, evidence: DeckEvidence, residual: Mapping[str, int]
) -> np.ndarray | None:
    """Project a valid main-deck residual, or return None for zero format support."""
    if evidence.format_identity != cards.format_identity:
        raise ValueError("deck evidence belongs to another format")
    if any(type(n) is not int or n < 0 for n in residual.values()):
        raise ValueError("residual counts must be nonnegative integers")
    remaining = evidence.remaining_main
    if sum(residual.values()) != remaining:
        raise ValueError("residual size does not match remaining main-deck slots")
    counts = cards.counts(residual)
    return counts if counts.sum() == remaining else None


def residual_counts(
    cards: FormatCards, evidence: DeckEvidence, residual: Mapping[str, int]
) -> np.ndarray | None:
    counts = project_residual(cards, evidence, residual)
    if evidence.remaining_main and (evidence.hidden_slots or not cards.unlimited.all()):
        raise ValueError("deck likelihood requires uncapped draws without hidden slots")
    return counts


def log_multinomial_orders(counts: Sequence[int] | np.ndarray) -> float:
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


def deck_sampling_rng(
    identity: str, evidence: DeckEvidence, seed: int, count: int
) -> np.random.Generator:
    if count < 1:
        raise ValueError("deck sample count must be positive")
    return np.random.default_rng(
        int(sampling_digest([identity, evidence.digest, seed, count]), 16)
    )


def draw_hidden_slots(
    cards: FormatCards,
    evidence: DeckEvidence,
    count: int,
    rng: np.random.Generator,
    predictive: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    check: Callable[[], None] | None,
    observe: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> DeckDraws:
    """Return hidden-slot draws and the native copy budget for the remaining draws."""
    initial = known_format_counts(cards, evidence)
    picks = np.zeros((count, len(initial)), dtype=np.int32)
    slots = np.full(count, evidence.remaining_main)
    for hidden_slot in evidence.hidden_slots:
        bearers = np.isin(cards.names, hidden_slot.candidates)
        for _ in range(hidden_slot.count):
            if check is not None:
                check()
            capacities = available_copies(cards, initial + picks, slots)
            mask = (capacities > 0) & bearers
            rows = np.flatnonzero((slots > 0) & mask.any(axis=1))
            if not len(rows):
                break
            drawn = draw_cards(
                predictive(rows, picks[rows], capacities[rows]) * mask[rows], rng
            )
            if observe is not None:
                observe(rows, drawn)
            picks[rows, drawn] += 1
            slots[rows] -= 1
    capacities = (
        completion_capacities(cards, initial + picks, slots)
        if slots.any()
        else np.zeros_like(picks)
    )
    return DeckDraws(picks, slots, capacities)


def finish_deck_batch(
    cards: FormatCards,
    evidence: DeckEvidence,
    identity: str,
    seed: int,
    picks: np.ndarray,
) -> DeckBatch:
    mains = []
    for row in picks:
        main = dict(evidence.known_main)
        for i in np.flatnonzero(row):
            name = cards.names[i]
            main[name] = main.get(name, 0) + int(row[i])
        mains.append(main)

    sideboard = _pad_sideboard(cards, evidence)
    samples = tuple(DeckSample(managym.Deck(main, dict(sideboard))) for main in mains)
    for sample in samples:
        validate_deck(sample, evidence, cards.format)
    return DeckBatch(identity, evidence, seed, samples)


def normalise_log_weights(log_weights: np.ndarray) -> np.ndarray:
    return log_weights - np.logaddexp.reduce(log_weights, axis=-1, keepdims=True)


def sample_decks(
    cards: FormatCards,
    evidence: DeckEvidence,
    *,
    identity: str,
    count: int,
    seed: int,
    probabilities: np.ndarray,
    log_posterior: np.ndarray,
    check: Callable[[], None] | None,
) -> DeckBatch:
    """Draw hidden slots, then a format-masked residual from one component per row."""
    rng = deck_sampling_rng(identity, evidence, seed, count)
    log_cards = np.log(probabilities.T)
    log_components = np.broadcast_to(log_posterior, (count, len(probabilities))).copy()

    def predictive(
        rows: np.ndarray, picks: np.ndarray, capacities: np.ndarray
    ) -> np.ndarray:
        return np.exp(log_components[rows]) @ probabilities

    def observe(rows: np.ndarray, drawn: np.ndarray) -> None:
        log_components[rows] = normalise_log_weights(
            log_components[rows] + log_cards[drawn]
        )

    draws = draw_hidden_slots(cards, evidence, count, rng, predictive, check, observe)

    # A class draw may consume the final slot of some rows but not others.
    active = np.flatnonzero(draws.remaining > 0)
    components = np.zeros(count, dtype=np.intp)
    if len(probabilities) > 1 and len(active):
        components[active] = draw_cards(np.exp(log_components[active]), rng)

    while len(active):
        if check is not None:
            check()
        # The native budget already includes known main, sideboard and sightings.
        # A draw spends one copy of its card and one main-deck slot.
        mask = draws.capacities[active] > 0
        if not mask.any(axis=1).all():
            raise ValueError("deck format cannot complete the main deck")
        drawn = draw_cards(probabilities[components[active]] * mask, rng)
        draws.capacities[active, drawn] -= 1
        draws.counts[active, drawn] += 1
        draws.remaining[active] -= 1
        active = active[draws.remaining[active] > 0]
    return finish_deck_batch(cards, evidence, identity, seed, draws.counts)


class UniformDeckBelief:
    """Use uniform next-card weights over the format's available printings."""

    kind = "uniform"

    def __init__(self, fmt: Format) -> None:
        self.format = fmt
        self._cards = format_cards(fmt)
        self.identity = sampling_digest(
            ["uniform-sequential/v1", self._cards.format_identity]
        )

    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        """Score multiset log P(residual | evidence) under uncapped uniform draws."""
        counts = residual_counts(self._cards, evidence, residual)
        if counts is None:
            return -math.inf
        return log_multinomial_orders(counts) - int(counts.sum()) * math.log(
            len(self._cards.names)
        )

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
        width = len(self._cards.names)
        return sample_decks(
            self._cards,
            evidence,
            identity=self.identity,
            count=count,
            seed=seed,
            probabilities=np.full((1, width), 1 / width),
            log_posterior=np.zeros(1),
            check=check,
        )
