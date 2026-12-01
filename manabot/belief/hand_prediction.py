"""Conditional hand inputs and multiset likelihood shared by the backends.

Each root has its own axis of catalog definition keys. The hidden target
subtracts copies already known to the viewer. The available pool also
reserves known library copies. Every draw accounts for card multiplicity.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import product
import math
from typing import Protocol

import numpy as np
from pydantic import Field

from manabot.belief.deck_belief import log_multinomial_orders
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig, validate_training_model
from manabot.infra.identity import StrictModel
from manabot.policy.spans import PolicyObservation
import managym

MAX_EXACT_STATES = 512


class HandBeliefTraining(StrictModel):
    """Settings for fitting a separate predictor from completed closed games."""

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

    def encoder_config(self, model: ModelConfig) -> ModelConfig:
        """Retain the observation readers while selecting a compact object encoder."""
        settings = {
            **model.checkpoint_payload(),
            "world": managym.WORLD_SETUP,
            "hidden_dim": self.hidden_dim,
            "attention_layers": self.attention_layers,
            "num_attention_heads": self.num_attention_heads,
            "attention_on": True,
            "stream_norm": True,
            "attention_feedforward_dim": None,
            "value_aggregation": "masked_mean",
            "value_kind": "scalar",
            # ModelConfig requires FiLM for memory; only the playing policy builds it.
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
class HandCard:
    name: str
    key: str
    definition_id: int  # One-based transport ID, zero is batch padding.


@dataclass(frozen=True, slots=True)
class HandCatalog:
    by_name: dict[str, HandCard]
    by_key: dict[str, HandCard]


@cache
def hand_catalog() -> HandCatalog:
    by_name: dict[str, HandCard] = {}
    by_key: dict[str, HandCard] = {}
    for row in managym.content_pool("world")["definitions"]:
        name = row["registry_name"]
        key = row["key"] or name
        card = HandCard(name, key, row["card_def_id"] + 1)
        by_key[key] = card
        # A playable deck card owns its name even if a token shares it.
        if row["eligibility"] == "eligible":
            by_name[name] = card
        else:
            by_name.setdefault(name, card)
    return HandCatalog(by_name, by_key)


@dataclass(frozen=True, slots=True)
class HandConditions:
    """One proposed deck and its public hand constraints, in definition-key order."""

    keys: tuple[str, ...]
    counts: np.ndarray  # [cards, 4]: deck, pool, known hand, known library
    hidden_size: int

    @property
    def available(self) -> np.ndarray:
        return self.counts[:, 1] - self.known_hand - self.counts[:, 3]

    @property
    def known_hand(self) -> np.ndarray:
        return self.counts[:, 2]

    def hand_counts(self, counts: np.ndarray) -> tuple[tuple[str, int], ...]:
        catalog = hand_catalog().by_key
        return tuple(
            sorted(
                (catalog[key].name, int(count))
                for key, count in zip(self.keys, counts, strict=True)
                if count
            )
        )

    def target(self, hand: Mapping[str, int]) -> np.ndarray:
        catalog = hand_catalog().by_key
        counts = np.array(
            [hand.get(catalog[key].name, 0) for key in self.keys], dtype=np.int32
        )
        target = counts - self.known_hand
        validate_target(self.available, target)
        if counts.sum() != sum(hand.values()) or target.sum() != self.hidden_size:
            raise ValueError("recorded hand has a different number of hidden cards")
        return target


@dataclass(frozen=True, slots=True)
class HandInputs:
    """Padded card axes for a head pass. Padding has no available copies."""

    definition_ids: np.ndarray  # [rows, cards]
    features: np.ndarray  # [rows, cards, 4]: deck, pool, known hand, available
    hidden_sizes: np.ndarray  # [rows] unknown hand slots at the root

    @classmethod
    def batch(cls, rows: Sequence[HandConditions]) -> "HandInputs":
        shape = (len(rows), max(len(row.keys) for row in rows))
        ids = np.zeros(shape, dtype=np.int64)
        features = np.zeros((*shape, 4), dtype=np.int32)
        catalog = hand_catalog().by_key
        for i, row in enumerate(rows):
            width = len(row.keys)
            ids[i, :width] = [catalog[key].definition_id for key in row.keys]
            features[i, :width, :3] = row.counts[:, :3]
            features[i, :width, 3] = row.available
        sizes = np.array([row.hidden_size for row in rows], dtype=np.int64)
        return cls(ids, features, sizes)

    def select(self, indices: np.ndarray) -> "HandInputs":
        return HandInputs(
            self.definition_ids[indices],
            self.features[indices],
            self.hidden_sizes[indices],
        )

    @property
    def available(self) -> np.ndarray:
        return self.features[..., 3]


def candidate_queries(definition_ids: np.ndarray, roots: int) -> np.ndarray:
    """Return `[roots, Q]` sorted distinct candidate ids, zero-padded at the end.

    `definition_ids` holds one deck row per root (training), or any number of
    proposed decks for a single root (search), which share one query row.
    """
    if len(definition_ids) == roots:
        groups = list(definition_ids)
    elif roots == 1:
        groups = [definition_ids.reshape(-1)]
    else:
        raise ValueError("candidate ids need one row per root or a single root")
    uniques = [np.unique(group[group > 0]) for group in groups]
    queries = np.zeros((roots, max(1, *map(len, uniques))), dtype=np.int64)
    for row, ids in zip(queries, uniques, strict=True):
        row[: len(ids)] = ids
    return queries


def candidate_slots(
    queries: np.ndarray, row_roots: np.ndarray, definition_ids: np.ndarray
) -> np.ndarray:
    """Return each deck card's slot in its root's query row, `[rows, cards]`.

    Padding ids map to slot 0; their zero counts keep them out of every head.
    """
    slots = np.zeros(definition_ids.shape, dtype=np.int64)
    for row, (root, ids) in enumerate(zip(row_roots, definition_ids, strict=True)):
        query = queries[root]
        width = int(np.count_nonzero(query))
        found = np.searchsorted(query[:width], ids)
        live = ids > 0
        if np.any(found[live] >= width) or np.any(query[found[live]] != ids[live]):
            raise ValueError("deck card is not among its root's encoded candidates")
        slots[row] = np.where(live, found, 0)
    return slots


def hand_conditions(
    deck: Mapping[str, int], constraints_json: str
) -> HandConditions | None:
    """Read the branch constraints on the union of the deck and public counts."""
    # The native snapshot also carries evidence used only by materialization.
    constraints = PublicHandConstraints.model_validate_json(
        constraints_json, extra="ignore"
    )
    if (
        constraints.foretold
        or constraints.face_down_exile
        or constraints.retained_selection
    ):
        return None
    sources = (
        deck,
        constraints.pool,
        constraints.known_hand,
        constraints.known_library,
    )
    catalog = hand_catalog().by_name
    names = set().union(*sources)
    cards = sorted((catalog[name] for name in names), key=lambda card: card.key)
    counts = np.array(
        [[source.get(card.name, 0) for source in sources] for card in cards],
        dtype=np.int32,
    ).reshape(-1, 4)
    conditions = HandConditions(
        tuple(card.key for card in cards),
        counts,
        constraints.hand_size - sum(constraints.known_hand.values()),
    )
    available = conditions.available
    if (available < 0).any() or not 0 <= conditions.hidden_size <= available.sum():
        raise ValueError("hand conditions cannot fill the unknown slots")
    return conditions


@dataclass(frozen=True, slots=True)
class HandDraw:
    """Full opponent hand counts, including copies already seen by the viewer."""

    counts: tuple[tuple[str, int], ...]


class HandBelief(Protocol):
    """Draw one hand per proposed deck from one viewer's root."""

    @property
    def identity(self) -> str: ...

    @property
    def decision_memory_include_own(self) -> bool | None:
        """Required capture setting, or None if the belief does not use memory."""
        ...

    def sample(
        self,
        observation: managym.Observation,
        conditions: Sequence[HandConditions],
        *,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> tuple[HandDraw, ...]: ...


class HandPredictionModel[Encoding](Protocol):
    """Encode one or more roots, then draw or score whole hidden hands.

    How a head factorizes a hand (card by card, or exactly over multisets) is
    its own property; callers see only `draw` and `nll`.
    """

    @property
    def identity(self) -> str | None: ...

    @property
    def observation_space(self) -> ObservationSpace: ...

    def encode_for_sampling(
        self, observation: PolicyObservation, definition_ids: np.ndarray
    ) -> Encoding: ...

    def draw(
        self,
        encoded: Encoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        rng: np.random.Generator,
        *,
        check: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Draw unknown copies `[rows, cards]` filling `inputs.hidden_sizes`."""
        ...

    def nll(
        self,
        encoded: Encoding,
        row: int,
        inputs: HandInputs,
        target: np.ndarray,
        rng: np.random.Generator,
    ) -> "HandLikelihood":
        """Score one deck row's hidden `target` against encoded root `row`."""
        ...


class LearnedHandBelief[Encoding]:
    """Encode the viewer's root once and batch draws across its proposed decks."""

    def __init__(self, model: HandPredictionModel[Encoding]) -> None:
        identity = model.identity
        if identity is None:
            raise ValueError("hand belief requires a loaded predictor checkpoint")
        self.identity = identity
        self.model = model

    @property
    def decision_memory_include_own(self) -> bool | None:
        config = self.model.observation_space.config
        if config.max_decision_records or config.decision_memory_include_own:
            return config.decision_memory_include_own
        return None

    def sample(
        self,
        observation: managym.Observation,
        conditions: Sequence[HandConditions],
        *,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> tuple[HandDraw, ...]:
        if check is not None:
            check()
        rows = encode_policy_batch(self.model.observation_space, [observation])
        inputs = HandInputs.batch(conditions)
        encoded = self.model.encode_for_sampling(rows, inputs.definition_ids)
        hidden = self.model.draw(
            encoded,
            np.zeros(len(conditions), dtype=np.int64),
            inputs,
            np.random.default_rng(seed),
            check=check,
        )
        if check is not None:
            check()
        full = inputs.features[..., 2] + hidden
        return tuple(
            HandDraw(row.hand_counts(counts[: len(row.keys)]))
            for row, counts in zip(conditions, full, strict=True)
        )


NextCard = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""`(row_indices, partial) -> log probabilities [rows, cards]` of the next card."""


def sequential_draw(
    next_card: NextCard,
    inputs: HandInputs,
    rng: np.random.Generator,
    *,
    check: Callable[[], None] | None = None,
) -> np.ndarray:
    """Draw card by card from a next-card head, checking before every pass."""

    def checked(indices: np.ndarray, partial: np.ndarray) -> np.ndarray:
        if check is not None:
            check()
        return next_card(indices, partial)

    return draw_hidden_hands(inputs.available, inputs.hidden_sizes, checked, rng)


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
    shape = tuple(int(count) + 1 for count in copies)
    if math.prod(shape) > MAX_EXACT_STATES:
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
        log_orders = log_multinomial_orders(copies)
        log_mass = (
            np.logaddexp.reduce(ordered_logp) - math.log(permutations) + log_orders
        )
        return HandLikelihood(float(-log_mass), False)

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
        cumulative = np.cumsum(weights, axis=1)
        last = cumulative[:, -1:]
        if not last.size or not np.isfinite(last).all() or (last <= 0).any():
            raise ValueError("hand predictor returned no finite feasible probability")
        threshold = np.minimum(
            rng.random((len(active), 1)) * last, np.nextafter(last, 0)
        )
        picked = (cumulative <= threshold).sum(axis=1)
        partial[active, picked] += 1
    return partial
