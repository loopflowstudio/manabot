"""Conditional hand inputs and multiset likelihood shared by the backends.

Counts follow the format's card order. The hidden target subtracts copies
already known to the viewer; the available pool also reserves known library
copies. Probabilities are over card names, with multiplicity in every draw.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
import json
import math
from typing import Literal, Protocol

import numpy as np
from pydantic import Field

from manabot.belief.deck_belief import Format, FormatCards, format_identity
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, validate_training_model
from manabot.infra.identity import StrictModel
from manabot.policy.spans import PolicyObservation
import managym

MAX_EXACT_STATES = 512


class HandBeliefTraining(StrictModel):
    """Settings for fitting a separate predictor from completed closed games."""

    format_kind: Literal["limited_boosters", "constructed_sets"] = "limited_boosters"
    format_sets: tuple[str, ...] = ("tla",)
    hidden_dim: int = Field(default=64, ge=1)
    attention_layers: int = Field(default=2, ge=1)
    num_attention_heads: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    max_games_buffer: int = Field(default=512, ge=1)
    max_games_per_update: int = Field(default=16, ge=1)
    roots_per_seat: int = Field(default=8, ge=1)
    warmup_games: int = Field(default=16, ge=1)
    steps_per_update: int = Field(default=2, ge=1)
    batch_size: int = Field(default=16, ge=1)
    prefixes_per_row: int = Field(default=2, ge=1)
    seed_offset: int = 40_000

    def build_format(self) -> Format:
        if self.format_kind == "limited_boosters":
            return managym.format.Limited.of_boosters(list(self.format_sets))
        return managym.format.Constructed.of_sets(list(self.format_sets))

    def encoder_config(self, model: ModelConfig) -> ModelConfig:
        return hand_encoder_config(
            model,
            hidden_dim=self.hidden_dim,
            attention_layers=self.attention_layers,
            num_attention_heads=self.num_attention_heads,
        )


def hand_encoder_config(
    model: ModelConfig,
    *,
    hidden_dim: int = 64,
    attention_layers: int = 2,
    num_attention_heads: int = 4,
) -> ModelConfig:
    """Retain the observation readers while selecting a compact object encoder."""
    settings = {
        **model.checkpoint_payload(),
        "world": managym.WORLD_SETUP,
        "hidden_dim": hidden_dim,
        "attention_layers": attention_layers,
        "num_attention_heads": num_attention_heads,
        "attention_on": True,
        "attention_feedforward_dim": None,
        "value_aggregation": "masked_mean",
        "value_kind": "scalar",
        "policy_film": model.decision_memory != "none",
        "focus_film": False,
        "belief_count_buckets": 0,
        "belief_card_vocab_size": 0,
    }
    return validate_training_model(ModelConfig.model_validate(settings))


class PublicHandConstraints(StrictModel):
    hand_size: int
    pool: dict[str, int]
    known_hand: dict[str, int]
    known_library: dict[str, int] = Field(default_factory=dict)
    foretold: int
    face_down_exile: int = 0
    retained_selection: bool = False


@dataclass(frozen=True, slots=True)
class HandConditions:
    """Deck and branch constraints with matching [..., C] format columns."""

    deck: np.ndarray
    pool: np.ndarray
    known_hand: np.ndarray
    known_library: np.ndarray

    @property
    def available(self) -> np.ndarray:
        return self.pool - self.known_hand - self.known_library

    @property
    def features(self) -> np.ndarray:
        return np.stack(
            (self.deck, self.pool, self.known_hand, self.available), axis=-1
        )

    @classmethod
    def batch(cls, rows: list["HandConditions"]) -> "HandConditions":
        return cls(
            np.stack([row.deck for row in rows]),
            np.stack([row.pool for row in rows]),
            np.stack([row.known_hand for row in rows]),
            np.stack([row.known_library for row in rows]),
        )

    def select(self, indices: np.ndarray) -> "HandConditions":
        return HandConditions(
            self.deck[indices],
            self.pool[indices],
            self.known_hand[indices],
            self.known_library[indices],
        )


def hand_conditions(
    cards: FormatCards, deck: Mapping[str, int], constraints_json: str
) -> tuple[HandConditions, int] | None:
    """Read conditions and unknown hand size when the format can represent the deal."""
    raw = json.loads(constraints_json)
    constraints = PublicHandConstraints.model_validate(
        {key: raw[key] for key in PublicHandConstraints.model_fields if key in raw}
    )
    if (
        constraints.foretold
        or constraints.face_down_exile
        or constraints.retained_selection
    ):
        return None
    conditions = HandConditions(
        cards.counts(deck),
        cards.counts(constraints.pool),
        cards.counts(constraints.known_hand),
        cards.counts(constraints.known_library),
    )
    hidden_size = constraints.hand_size - sum(constraints.known_hand.values())
    if any(
        int(vector.sum()) != sum(counts.values())
        for vector, counts in (
            (conditions.deck, deck),
            (conditions.pool, constraints.pool),
            (conditions.known_hand, constraints.known_hand),
            (conditions.known_library, constraints.known_library),
        )
    ):
        return None
    available = conditions.available
    if (available < 0).any() or not 0 <= hidden_size <= available.sum():
        raise ValueError("hand conditions cannot fill the unknown slots")
    return conditions, hidden_size


@dataclass(frozen=True, slots=True)
class HandDraw:
    """Full opponent hand counts, including copies already seen by the viewer."""

    counts: tuple[tuple[str, int], ...]


class HandBelief(Protocol):
    """Draw one hand per proposed deck from one viewer's root."""

    @property
    def cards(self) -> FormatCards: ...

    @property
    def observation_space(self) -> ObservationSpace: ...

    def sample(
        self,
        observation: managym.ObservationBatch,
        conditions: HandConditions,
        sizes: np.ndarray,
        *,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> tuple[HandDraw, ...]: ...


class HandPredictionModel[Encoding](Protocol):
    """Encode policy rows and score each prefix with log probabilities over cards."""

    @property
    def cards(self) -> FormatCards: ...

    @property
    def observation_space(self) -> ObservationSpace: ...

    def encode_for_sampling(self, observation: PolicyObservation) -> Encoding: ...

    def next_card(
        self,
        encoded: Encoding,
        row_indices: np.ndarray,
        conditions: HandConditions,
        partial: np.ndarray,
    ) -> np.ndarray: ...


class LearnedHandBelief[Encoding]:
    """Encode the viewer's root once and batch draws across its proposed decks."""

    def __init__(self, model: HandPredictionModel[Encoding], fmt: Format) -> None:
        if model.cards.format_identity != format_identity(fmt):
            raise ValueError("hand predictor belongs to another format")
        self.model = model

    @property
    def cards(self) -> FormatCards:
        return self.model.cards

    @property
    def observation_space(self) -> ObservationSpace:
        return self.model.observation_space

    def sample(
        self,
        observation: managym.ObservationBatch,
        conditions: HandConditions,
        sizes: np.ndarray,
        *,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> tuple[HandDraw, ...]:
        if (
            observation.batch_size != 1
            or observation.layout != self.observation_space.layout
        ):
            raise ValueError("hand belief requires one row from its observation space")
        if check is not None:
            check()
        encoded = self.model.encode_for_sampling(observation)

        def next_card(indices: np.ndarray, partial: np.ndarray) -> np.ndarray:
            if check is not None:
                check()
            return self.model.next_card(
                encoded, np.zeros_like(indices), conditions.select(indices), partial
            )

        full = conditions.known_hand + draw_hidden_hands(
            conditions.available, sizes, next_card, np.random.default_rng(seed)
        )
        if check is not None:
            check()
        return tuple(
            HandDraw(
                tuple(
                    (name, int(count))
                    for name, count in zip(self.cards.names, row, strict=True)
                    if count
                )
            )
            for row in full
        )


def physical_hand_nll(available: np.ndarray, target: np.ndarray) -> float:
    """Negative multivariate hypergeometric log probability of the multiset."""
    validate_target(available, target)
    return log_choose(int(available.sum()), int(target.sum())) - sum(
        log_choose(int(available[i]), int(target[i])) for i in target.nonzero()[0]
    )


def validate_target(available: np.ndarray, target: np.ndarray) -> None:
    if target.shape != available.shape or np.any((target < 0) | (target > available)):
        raise ValueError("target hand violates available counts")


def log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


@dataclass(frozen=True, slots=True)
class HandLikelihood:
    nll: float
    exact: bool


def hand_likelihood(
    available: np.ndarray,
    target: np.ndarray,
    next_log_probabilities: Callable[[np.ndarray], np.ndarray],
    *,
    rng: np.random.Generator,
) -> HandLikelihood:
    """Sum paths over sub-multisets, or estimate mass with uniform orderings.

    The fallback averages ordered probabilities and multiplies by the number
    of distinct orders. Its negative log is an upper bound in expectation.
    """
    validate_target(available, target)
    support = np.flatnonzero(target)
    copies = target[support]
    if not len(support):
        return HandLikelihood(0.0, True)
    if math.prod(int(count) + 1 for count in copies) > MAX_EXACT_STATES:
        expanded = np.repeat(support, copies)
        orders = np.stack([rng.permutation(expanded) for _ in range(16)])
        permutations, size = orders.shape
        partial = np.zeros((permutations, size, len(target)), dtype=np.int32)
        for step in range(1, size):
            partial[:, step] = partial[:, step - 1]
            partial[np.arange(permutations), step, orders[:, step - 1]] += 1
        picks = orders.reshape(-1)
        # Chunk long hands so a large realized target cannot grow a head pass.
        flat = partial.reshape(-1, len(target))
        chosen = np.empty(len(flat), dtype=np.float64)
        for start in range(0, len(flat), MAX_EXACT_STATES):
            end = min(start + MAX_EXACT_STATES, len(flat))
            logp = next_log_probabilities(flat[start:end])
            chosen[start:end] = logp[np.arange(end - start), picks[start:end]]
        ordered_logp = chosen.reshape(permutations, size).sum(axis=1, dtype=np.float64)
        log_orders = math.lgamma(size + 1) - sum(
            math.lgamma(int(k) + 1) for k in copies
        )
        log_mass = (
            np.logaddexp.reduce(ordered_logp) - math.log(permutations) + log_orders
        )
        return HandLikelihood(float(-log_mass), False)

    shape = tuple(int(count) + 1 for count in copies)
    states = np.array(
        list(product(*(range(length) for length in shape))), dtype=np.int32
    )
    partials = np.zeros((len(states) - 1, len(target)), dtype=np.int32)
    partials[:, support] = states[:-1]
    logp = next_log_probabilities(partials)
    mass = np.full(len(states), -np.inf)
    mass[0] = 0.0
    depths = states.sum(1)
    strides = np.array([math.prod(shape[i + 1 :]) for i in range(len(shape))])
    for depth in range(int(depths[-1])):
        sources, columns = np.nonzero((depths[:, None] == depth) & (states < copies))
        destinations = sources + strides[columns]
        np.logaddexp.at(
            mass, destinations, mass[sources] + logp[sources, support[columns]]
        )
    return HandLikelihood(float(-mass[-1]), True)


def draw_hidden_hands(
    available: np.ndarray,
    sizes: np.ndarray,
    next_log_probabilities: Callable[[np.ndarray, np.ndarray], np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw unknown copies for each row, batching rows still taking cards."""
    partial = np.zeros_like(available)
    for step in range(int(sizes.max(initial=0))):
        active = np.flatnonzero(sizes > step)
        logp = next_log_probabilities(active, partial[active])
        weights = np.exp(logp.astype(np.float64))
        weights[partial[active] >= available[active]] = 0
        totals = weights.sum(axis=1, keepdims=True)
        if not np.isfinite(totals).all() or (totals <= 0).any():
            raise ValueError("hand predictor returned no finite feasible probability")
        cumulative = np.cumsum(weights, axis=1)
        last = cumulative[:, -1:]
        threshold = np.minimum(
            rng.random((len(active), 1)) * last, np.nextafter(last, 0)
        )
        picked = (cumulative <= threshold).sum(axis=1)
        partial[active, picked] += 1
    return partial
