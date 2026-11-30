"""Fit-independent deck completion, evidence admission and checkpoint metadata."""

from collections.abc import Callable, Mapping, Sequence
from functools import cache
import json
import math
from pathlib import Path
from typing import Protocol, Self

import numpy as np
from pydantic import model_validator

from manabot.belief.deck_belief import (
    DeckBatch,
    DeckEvidence,
    Format,
    FormatCards,
    completion_capacities,
    deck_sampling_rng,
    draw_hidden_slots,
    finish_deck_batch,
    format_cards,
    known_format_counts,
    project_residual,
)
from manabot.belief.sampling_types import sampling_digest
from manabot.infra.identity import StrictModel
from manabot.policy.checkpoint import read_safetensor_metadata
import managym

FORMAT = "deck-completer/v1"


class DeckCompletion(Protocol):
    """A fitted completer on a format's card axis.

    Counts and capacities use [batch, cards]. The mass returned by scoring and
    sampling is for a multiset. Capacities include the sideboard's copy use.
    """

    @property
    def identity(self) -> str: ...

    @property
    def keys(self) -> tuple[str, ...]: ...

    @property
    def basics(self) -> np.ndarray: ...

    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def log_probability(
        self, known: np.ndarray, residual: np.ndarray, capacities: np.ndarray
    ) -> np.ndarray: ...

    def next_card(self, known: np.ndarray, capacities: np.ndarray) -> np.ndarray: ...


class DeckCompleterMetadata(StrictModel):
    keys: tuple[str, ...]
    basics: tuple[bool, ...]
    sort_keys: tuple[tuple[int, int], ...]
    format_identity: str
    corpus_digest: str
    hidden_dim: int
    max_basics: int
    encoder_arm: str
    data_path: str
    seed: int
    fit_metrics: dict[str, float]
    definition_keys: tuple[str, ...]

    @model_validator(mode="after")
    def validate_axes(self) -> Self:
        if (
            not self.keys
            or len(self.keys) != len(set(self.keys))
            or len(self.keys) != len(self.basics)
            or len(self.keys) != len(self.sort_keys)
            or len(self.definition_keys) != len(set(self.definition_keys))
            or not set(self.keys).issubset(self.definition_keys)
            or self.hidden_dim < 1
            or self.max_basics < 0
        ):
            raise ValueError("invalid deck completer axes or dimensions")
        return self


def read_deck_completer_metadata(path: Path) -> DeckCompleterMetadata:
    """Read and validate the header without loading any tensor data."""
    return parse_deck_completer_metadata(read_safetensor_metadata(path))


def parse_deck_completer_metadata(
    metadata: Mapping[str, str],
) -> DeckCompleterMetadata:
    if metadata.get("format") != FORMAT or "completion" not in metadata:
        raise ValueError("unknown deck completer format")
    return DeckCompleterMetadata.model_validate_json(metadata["completion"])


@cache
def printed_sort_keys() -> tuple[tuple[int, int], ...]:
    colors = ("White", "Blue", "Black", "Red", "Green")
    result = []
    for card in json.loads(managym.card_definitions_json()):
        cost = card.get("mana_cost") or {}
        override = card.get("color_override")
        if override is None:
            indexes = {i for i, n in enumerate(cost.get("cost", ())[:5]) if n}
            indexes.update(
                colors.index(color) for pair in cost.get("hybrid", ()) for color in pair
            )
        else:
            indexes = {colors.index(color) for color in override}
        result.append((sum(1 << i for i in indexes), cost.get("mana_value", 0)))
    return tuple(result)


def completion_sort_keys(
    cards: FormatCards, stored: Mapping[str, tuple[int, int]] | None = None
) -> tuple[tuple[int, int], ...]:
    """Read stored sort keys for known cards and printed keys for new cards."""
    printed = printed_sort_keys()
    stored = {} if stored is None else stored
    return tuple(
        (0, 0) if basic else stored.get(key, printed[column])
        for basic, key, column in zip(
            cards.basics, cards.keys, cards.columns, strict=True
        )
    )


def completion_order(
    cards: FormatCards, sort_keys: tuple[tuple[int, int], ...]
) -> np.ndarray:
    """Nonbasics in printed colour, mana value and key order, then basics by key."""
    return np.asarray(
        sorted(
            range(len(cards.keys)),
            key=lambda i: (
                bool(cards.basics[i]),
                sort_keys[i],
                cards.keys[i],
            ),
        ),
        dtype=np.int64,
    )


class LearnedDeckBelief:
    """Complete the unknown main deck after reserving the sighted copies."""

    kind = "learned"

    def __init__(
        self,
        completion: DeckCompletion,
        fmt: Format,
    ) -> None:
        self.completion = completion
        self.format = fmt
        self._cards = format_cards(fmt)
        if completion.keys != self._cards.keys or not np.array_equal(
            completion.basics, self._cards.basics
        ):
            raise ValueError("deck completion must be bound to the current format")

    @property
    def identity(self) -> str:
        return sampling_digest(
            [
                FORMAT,
                self.completion.identity,
                self._cards.format_identity,
            ]
        )

    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> DeckBatch:
        known = self._cards.counts(evidence.known_main)
        identity = self.identity
        rng = deck_sampling_rng(identity, evidence, seed, count)

        def predictive(
            rows: np.ndarray, picks: np.ndarray, capacities: np.ndarray
        ) -> np.ndarray:
            return self.completion.next_card(known + picks, capacities)

        sightings = draw_hidden_slots(
            self._cards, evidence, count, rng, predictive, check
        )
        if check is not None:
            check()
        draws, _ = self.completion.sample(
            known + sightings.counts,
            sightings.remaining,
            sightings.capacities,
            seed=int(rng.integers(2**63)),
        )
        return finish_deck_batch(
            self._cards, evidence, identity, seed, draws + sightings.counts
        )

    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        return float(self.log_probabilities([(evidence, residual)])[0])

    def log_probabilities(
        self, rows: Sequence[tuple[DeckEvidence, Mapping[str, int]]]
    ) -> np.ndarray:
        """Score a batch of residual multisets using the current format's copy budgets."""
        scores = np.full(len(rows), -math.inf)
        indices: list[int] = []
        known_rows: list[np.ndarray] = []
        draws: list[np.ndarray] = []
        taken: list[np.ndarray] = []
        for index, (evidence, residual) in enumerate(rows):
            counts = project_residual(self._cards, evidence, residual)
            if evidence.remaining_main == 0:
                scores[index] = 0.0
                continue
            if evidence.hidden_slots:
                raise ValueError("deck likelihood requires draws without hidden slots")
            if counts is None:
                continue
            indices.append(index)
            known_rows.append(self._cards.counts(evidence.known_main))
            draws.append(counts)
            taken.append(known_format_counts(self._cards, evidence))
        if indices:
            residuals = np.stack(draws)
            capacities = completion_capacities(
                self._cards, np.stack(taken), residuals.sum(axis=1)
            )
            supported = (residuals <= capacities).all(axis=1)
            if supported.any():
                scores[np.asarray(indices)[supported]] = (
                    self.completion.log_probability(
                        np.stack(known_rows)[supported],
                        residuals[supported],
                        capacities[supported],
                    )
                )
        return scores
