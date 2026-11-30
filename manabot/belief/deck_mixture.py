"""Fit and sample a multinomial mixture of opponent deck archetypes.

EM sees main-deck counts only. For independent draws given an archetype, the
revealed main-deck copies give its exact posterior. The proposal then applies
the format's copy mask and conditions further on any hidden-slot requirements.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from manabot.belief.deck_belief import (
    DeckBatch,
    DeckEvidence,
    Format,
    format_identity,
    format_keys,
    format_names,
    log_multinomial_orders,
    normalise_log_weights,
    residual_counts,
    sample_decks,
)
from manabot.belief.sampling_types import sampling_digest
from manabot.policy.checkpoint import encode_safetensors, read_safetensors

FORMAT = "manabot.archetype-mixture/v1"


@dataclass(frozen=True, slots=True, eq=False)
class ArchetypeMixture:
    """A fit with [components, cards] probabilities in definition-key order."""

    keys: tuple[str, ...]
    weights: np.ndarray
    probabilities: np.ndarray
    unseen_probability: np.ndarray
    alpha: float
    iterations: int
    seed: int
    corpus_digest: str
    identity: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not self.keys
            or any(not isinstance(key, str) or not key for key in self.keys)
            or len(self.keys) != len(set(self.keys))
        ):
            raise ValueError("archetype mixture requires unique definition keys")
        if (
            not math.isfinite(self.alpha)
            or self.alpha <= 0
            or type(self.iterations) is not int
            or self.iterations < 1
            or type(self.seed) is not int
            or self.seed < 0
            or not isinstance(self.corpus_digest, str)
            or len(self.corpus_digest) != 64
            or any(c not in "0123456789abcdef" for c in self.corpus_digest)
        ):
            raise ValueError("invalid archetype mixture fit metadata")

        weights = freeze_array(self.weights)
        probabilities = freeze_array(self.probabilities)
        unseen = freeze_array(self.unseen_probability)
        if (
            weights.ndim != 1
            or not weights.size
            or probabilities.shape != (weights.size, len(self.keys))
            or unseen.shape != weights.shape
            or any(
                not np.isfinite(array).all() or (array <= 0).any()
                for array in (weights, probabilities, unseen)
            )
            or not np.isclose(weights.sum(), 1)
            or not np.allclose(probabilities.sum(axis=1), 1)
            or (unseen > probabilities.min(axis=1)).any()
        ):
            raise ValueError("invalid archetype mixture probabilities")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "unseen_probability", unseen)
        object.__setattr__(self, "identity", sha256(mixture_bytes(self)).hexdigest())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArchetypeMixture):
            return NotImplemented
        return self.identity == other.identity

    def __hash__(self) -> int:
        return hash(self.identity)

    def reindex(self, keys: tuple[str, ...]) -> np.ndarray:
        """Bind by definition key, smoothing added cards and renormalising."""
        source = {key: i for i, key in enumerate(self.keys)}
        columns = np.array(
            [source.get(key, len(source)) for key in keys], dtype=np.intp
        )
        extended = np.column_stack((self.probabilities, self.unseen_probability))
        probabilities = extended[:, columns]
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return freeze_array(probabilities)


def freeze_array(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def mixture_bytes(mixture: ArchetypeMixture) -> bytes:
    return encode_safetensors(
        {
            "weights": mixture.weights,
            "probabilities": mixture.probabilities,
            "unseen_probability": mixture.unseen_probability,
        },
        {
            "format": FORMAT,
            "keys": json.dumps(mixture.keys),
            "alpha": json.dumps(mixture.alpha),
            "iterations": str(mixture.iterations),
            "seed": str(mixture.seed),
            "corpus_digest": mixture.corpus_digest,
        },
    )


def save_archetype_mixture(mixture: ArchetypeMixture, path: Path) -> None:
    """Publish the complete safetensors artifact in one file replacement."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(mixture_bytes(mixture))
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_archetype_mixture(path: Path) -> ArchetypeMixture:
    arrays, metadata = read_safetensors(path)
    if metadata.get("format") != FORMAT:
        raise ValueError("unknown archetype mixture format")
    if set(arrays) != {"weights", "probabilities", "unseen_probability"}:
        raise ValueError("archetype mixture arrays differ from the format")
    try:
        keys = json.loads(metadata["keys"])
        if not isinstance(keys, list):
            raise ValueError("definition keys must be a list")
        return ArchetypeMixture(
            tuple(keys),
            arrays["weights"],
            arrays["probabilities"],
            arrays["unseen_probability"],
            float(metadata["alpha"]),
            int(metadata["iterations"]),
            int(metadata["seed"]),
            metadata["corpus_digest"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid archetype mixture artifact: {error}") from error


def fit_archetype_mixture(
    decks: np.ndarray,
    keys: tuple[str, ...],
    *,
    components: int = 64,
    alpha: float = 0.05,
    iterations: int = 80,
    seed: int = 0,
) -> ArchetypeMixture:
    """Fit by EM with additive alpha pseudo-counts for every card."""
    if (
        decks.ndim != 2
        or decks.shape[1] != len(keys)
        or not len(decks)
        or not keys
        or not np.issubdtype(decks.dtype, np.integer)
        or (decks < 0).any()
        or not (decks > 0).any(axis=1).all()
    ):
        raise ValueError("fit requires nonempty main decks with integer counts by key")
    if (
        type(components) is not int
        or components < 1
        or type(iterations) is not int
        or iterations < 1
        or not math.isfinite(alpha)
        or alpha <= 0
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("invalid archetype mixture fit settings")

    counts = np.asarray(decks, dtype=np.float64, order="C")
    digest = sha256(json.dumps((keys, counts.shape)).encode())
    digest.update(counts.astype("<f8", copy=False))
    rng = np.random.default_rng(seed)
    initial = rng.choice(len(decks), size=components, replace=components > len(decks))
    card_mass = counts[initial] + alpha
    weights = np.full(components, 1 / components)
    for _ in range(iterations):
        probabilities = card_mass / card_mass.sum(axis=1, keepdims=True)
        log_joint = counts @ np.log(probabilities.T) + np.log(weights)
        likelihood = np.exp(log_joint - log_joint.max(axis=1, keepdims=True))
        responsibilities = likelihood / likelihood.sum(axis=1, keepdims=True)
        weights = np.maximum(responsibilities.sum(axis=0), np.finfo(float).tiny)
        weights /= weights.sum()
        card_mass = responsibilities.T @ counts + alpha

    total_mass = card_mass.sum(axis=1, keepdims=True)
    return ArchetypeMixture(
        keys,
        weights,
        card_mass / total_mass,
        alpha / total_mass[:, 0],
        alpha,
        iterations,
        seed,
        digest.hexdigest(),
    )


class MixtureDeckBelief:
    """Sample with the archetype posterior from the viewer's known main deck."""

    kind = "mixture"

    def __init__(self, mixture: ArchetypeMixture, fmt: Format) -> None:
        self.format = fmt
        self._format_identity = format_identity(fmt)
        self._names = format_names(fmt)
        self._uncapped = bool(fmt.unlimited[fmt.cards].all())
        self.probabilities = mixture.reindex(format_keys(fmt))
        self.log_weights = np.log(mixture.weights)
        self.log_probabilities = np.log(self.probabilities)
        self.identity = sampling_digest(
            [FORMAT, mixture.identity, self._format_identity]
        )

    def log_posterior(self, evidence: DeckEvidence) -> np.ndarray:
        """Log π(z | known main) using counts on the format's card catalog."""
        if evidence.format_identity != self._format_identity:
            raise ValueError("deck evidence belongs to another format")
        known = np.array([evidence.known_main.get(name, 0) for name in self._names])
        return normalise_log_weights(self.log_weights + self.log_probabilities @ known)

    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        """Score multiset log P(residual | evidence) marginalized over archetypes."""
        counts = residual_counts(
            self._format_identity,
            self._names,
            uncapped=self._uncapped,
            evidence=evidence,
            residual=residual,
        )
        if counts is None:
            return -math.inf
        if not counts.any():
            return 0.0
        posterior = self.log_posterior(evidence)
        log_joint = posterior + self.log_probabilities @ counts
        return log_multinomial_orders(counts) + float(np.logaddexp.reduce(log_joint))

    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> DeckBatch:
        return sample_decks(
            self.format,
            evidence,
            identity=self.identity,
            count=count,
            seed=seed,
            probabilities=self.probabilities,
            log_posterior=self.log_posterior(evidence),
            check=check,
        )
