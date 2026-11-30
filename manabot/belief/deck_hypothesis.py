"""Torch-free opponent deck hypothesis protocol, metadata, config, and belief wrapper.

`LearnedDeckBelief` wraps any `DeckHypothesisModel` into the `DeckBelief` sampling
contract used by closed-decklist search (`hypothesized_worlds`) and evaluation.
Unlike exact-density parametric baselines, sequential learned hypothesizers make no
distributional assumptions and are evaluated via provably conservative multi-order
upper bounds (`order_bound_nll`) plus sample-based calibration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol, Self

import numpy as np
from pydantic import Field, model_validator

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
from manabot.belief.deck_gameplay import DeckGameplayContext
from manabot.belief.sampling_types import sampling_digest
from manabot.infra.identity import StrictModel
from manabot.policy.checkpoint import read_safetensor_metadata
import managym

FORMAT = "opponent-deck-hypothesizer/v1"


class DeckHypothesisModel(Protocol):
    """Framework-backed sequential opponent deck hypothesizer on a format's card axis."""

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
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        seed: int,
    ) -> np.ndarray:
        """Draw residual main-deck counts `[batch, cards]` respecting capacities."""
        ...

    def next_card(
        self,
        known: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
    ) -> np.ndarray:
        """Return next-card probabilities `[batch, cards]` for virtual slot sightings."""
        ...

    def order_bound_losses(
        self,
        known: np.ndarray,
        residual: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        perms: int = 8,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(rb_ordered_nll, iwae_ordered_nll)` per row.

        Both values (divided by residual size `R`) are provably conservative upper
        bounds on exact multiset `(-log P_multiset(r) + log(R! / prod r_c!)) / R`.
        """
        ...


class OpponentDeckHypothesizerMetadata(StrictModel):
    """Header metadata binding a saved hypothesizer to definition keys and format."""

    keys: tuple[str, ...]
    basics: tuple[bool, ...]
    format_identity: str
    sem_dim: int = Field(ge=1)
    card_dim: int = Field(ge=1)
    hidden_dim: int = Field(ge=1)
    context_dim: int = Field(ge=1)
    seen_games: int = Field(default=0, ge=0)
    seen_decks: int = Field(default=0, ge=0)
    seed: int = 0
    fit_metrics: dict[str, float] = Field(default_factory=dict)
    definition_keys: tuple[str, ...]

    @model_validator(mode="after")
    def validate_axes(self) -> Self:
        if (
            not self.keys
            or len(self.keys) != len(set(self.keys))
            or len(self.keys) != len(self.basics)
            or len(self.definition_keys) != len(set(self.definition_keys))
            or not set(self.keys).issubset(self.definition_keys)
        ):
            raise ValueError("invalid opponent deck hypothesizer axes or dimensions")
        return self


class DeckBeliefTraining(StrictModel):
    """Settings for co-training an OpponentDeckHypothesizer inside self-play.

    Runs decoupled from the gameplay optimizer by default: policy weights, EMA,
    and RL RNG streams remain bit-identical whether enabled or not.
    """

    format_kind: Literal["limited_boosters", "constructed_sets"] = "limited_boosters"
    format_sets: tuple[str, ...] = ("tla",)
    sem_dim: int = Field(default=64, ge=8)
    card_dim: int = Field(default=128, ge=16)
    hidden_dim: int = Field(default=512, ge=32)
    context_dim: int = Field(default=64, ge=8)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    card_dropout: float = Field(default=0.15, ge=0.0, lt=1.0)
    context_dropout: float = Field(default=0.25, ge=0.0, lt=1.0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    max_games_buffer: int = Field(default=4096, ge=16)
    max_games_per_update: int = Field(default=16, ge=1)
    roots_per_seat: int = Field(default=8, ge=1)
    warmup_games: int = Field(default=16, ge=1)
    steps_per_update: int = Field(default=2, ge=1)
    batch_size: int = Field(default=64, ge=2)
    prefixes_per_row: int = Field(default=2, ge=1)
    trajectory_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    seed_offset: int = 30_000

    def build_format(self) -> Format:
        if self.format_kind == "limited_boosters":
            return managym.format.Limited.of_boosters(list(self.format_sets))
        return managym.format.Constructed.of_sets(list(self.format_sets))


def read_deck_hypothesizer_metadata(path: Path) -> OpponentDeckHypothesizerMetadata:
    """Read and validate the header without loading any tensor data."""
    return parse_deck_hypothesizer_metadata(read_safetensor_metadata(path))


def parse_deck_hypothesizer_metadata(
    metadata: Mapping[str, str],
) -> OpponentDeckHypothesizerMetadata:
    if metadata.get("format") != FORMAT or "hypothesizer" not in metadata:
        raise ValueError("unknown opponent deck hypothesizer format")
    return OpponentDeckHypothesizerMetadata.model_validate_json(
        metadata["hypothesizer"]
    )


class LearnedDeckBelief:
    """`DeckBelief` backed by an `OpponentDeckHypothesizer`."""

    kind = "learned"

    def __init__(
        self,
        model: DeckHypothesisModel,
        fmt: Format,
        *,
        use_gameplay: bool = True,
    ) -> None:
        self.model = model
        self.format = fmt
        self.use_gameplay = use_gameplay
        self._cards: FormatCards = format_cards(fmt)
        if model.keys != self._cards.keys or not np.array_equal(
            model.basics, self._cards.basics
        ):
            raise ValueError(
                "opponent deck hypothesizer must be bound to the current format"
            )

    @property
    def identity(self) -> str:
        return sampling_digest(
            [
                FORMAT,
                self.model.identity,
                self._cards.format_identity,
                self.use_gameplay,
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
        gameplay_ctx = evidence.gameplay if self.use_gameplay else None

        def predictive(
            rows: np.ndarray, picks: np.ndarray, capacities: np.ndarray
        ) -> np.ndarray:
            ctx_batch = [gameplay_ctx] * len(rows) if gameplay_ctx is not None else None
            return self.model.next_card(known + picks, capacities, gameplay=ctx_batch)

        sightings = draw_hidden_slots(
            self._cards, evidence, count, rng, predictive, check
        )
        if check is not None:
            check()
        ctx_list = [gameplay_ctx] * count if gameplay_ctx is not None else None
        draws = self.model.sample(
            known + sightings.counts,
            sightings.remaining,
            sightings.capacities,
            gameplay=ctx_list,
            seed=int(rng.integers(2**63)),
        )
        return finish_deck_batch(
            self._cards, evidence, identity, seed, draws + sightings.counts
        )

    def order_bound_nll(
        self,
        rows: Sequence[tuple[DeckEvidence, Mapping[str, int]]],
        *,
        perms: int = 8,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(rb_ordered_nll, iwae_ordered_nll)` per row.

        Rows with zero remaining main cards score `0.0`; unsupported residuals
        score `+inf`. Raises `ValueError` on nonempty hidden-slot rows.
        """
        rb_scores = np.full(len(rows), np.inf, dtype=np.float64)
        iwae_scores = np.full(len(rows), np.inf, dtype=np.float64)
        indices: list[int] = []
        known_rows: list[np.ndarray] = []
        draws: list[np.ndarray] = []
        taken: list[np.ndarray] = []
        contexts: list[DeckGameplayContext | None] = []

        for index, (evidence, residual) in enumerate(rows):
            counts = project_residual(self._cards, evidence, residual)
            if evidence.remaining_main == 0:
                rb_scores[index] = 0.0
                iwae_scores[index] = 0.0
                continue
            if evidence.hidden_slots:
                raise ValueError("deck scoring requires draws without hidden slots")
            if counts is None:
                continue
            indices.append(index)
            known_rows.append(self._cards.counts(evidence.known_main))
            draws.append(counts)
            taken.append(known_format_counts(self._cards, evidence))
            contexts.append(evidence.gameplay if self.use_gameplay else None)

        if indices:
            residuals = np.stack(draws)
            capacities = completion_capacities(
                self._cards, np.stack(taken), residuals.sum(axis=1)
            )
            supported = (residuals <= capacities).all(axis=1)
            if supported.any():
                kept = np.flatnonzero(supported)
                rb_vals, iwae_vals = self.model.order_bound_losses(
                    np.stack([known_rows[i] for i in kept]),
                    residuals[kept],
                    capacities[kept],
                    gameplay=[contexts[i] for i in kept],
                    perms=perms,
                    seed=seed,
                )
                for local, rb_v, iw_v in zip(kept, rb_vals, iwae_vals, strict=True):
                    target = indices[int(local)]
                    rb_scores[target] = float(rb_v)
                    iwae_scores[target] = float(iw_v)

        return rb_scores, iwae_scores
