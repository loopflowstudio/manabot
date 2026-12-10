"""Exact-world belief models, population data and held-out scoring."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from manabot.belief.encoding import (
    HAND_ZONE_ID,
    OPPONENT_OWNER_ROLE_ID,
    BeliefEncodingSchema,
)
from manabot.belief.range import BeliefError, BeliefState
from manabot.belief.state import (
    OPPONENT_ACTOR_ROLE_ID,
    VIEWER_ACTOR_ROLE_ID,
    BeliefUpdate,
    CompatibleDealBeliefModel,
    ViewerHistory,
)
from manabot.infra.torch import deterministic_cpu
from managym.decision import (
    PUBLIC_COMMITMENT_KINDS,
    SEMANTIC_DECISION_VERSION,
    Observation,
    TransitionReceipt,
)
from managym.possible_worlds import PossibleWorldSpace

SEMANTIC_HISTORY_SCHEMA = "manabot.viewer-public-commitment-multiset/v1"


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _validate_input(
    space: PossibleWorldSpace,
    history: ViewerHistory,
    schema: BeliefEncodingSchema,
) -> None:
    history.validate_world_space(space)
    if space.world_schema_identity != schema.world_schema_identity:
        raise BeliefError("world space does not match the belief-learning schema")
    if space.content_manifest_identity != schema.content_manifest_identity:
        raise BeliefError("world space changed the belief-learning content manifest")
    if history.schema_version != SEMANTIC_DECISION_VERSION:
        raise BeliefError("viewer history changed the semantic decision schema")


def _card_vocabulary(schema: BeliefEncodingSchema) -> tuple[tuple[int, str], ...]:
    rows = tuple(
        (row.card_def_id, row.card_name)
        for row in schema.rows
        if row.owner_role_id == OPPONENT_OWNER_ROLE_ID
        and row.hidden_zone_id == HAND_ZONE_ID
    )
    if not rows or len({card_id for card_id, _ in rows}) != len(rows):
        raise BeliefError("belief-learning schema needs one opponent-hand row per card")
    if tuple(sorted(rows)) != rows:
        raise BeliefError("belief-learning card vocabulary is not canonical")
    return rows


def semantic_history_schema_identity(schema: BeliefEncodingSchema) -> str:
    """Bind public-event tokens to managym semantics and the card vocabulary."""

    return _digest(
        {
            "schema": SEMANTIC_HISTORY_SCHEMA,
            "semantic_decision_version": SEMANTIC_DECISION_VERSION,
            "actor_roles": (VIEWER_ACTOR_ROLE_ID, OPPONENT_ACTOR_ROLE_ID),
            "commitment_kinds": PUBLIC_COMMITMENT_KINDS,
            "card_vocabulary": _card_vocabulary(schema),
        }
    )


@dataclass(frozen=True, slots=True)
class BeliefTrainingExample:
    """One viewer-safe candidate set plus one supervision-only world label."""

    world_space: PossibleWorldSpace
    viewer_history: ViewerHistory
    target_world: int
    supervision_receipt: str

    @property
    def identity(self) -> str:
        """Bind the private label to its canonical support and public history."""

        return _digest(
            {
                "schema": "manabot.belief-training-example/v1",
                "world_space_identity": self.world_space.identity,
                "viewer_history_identity": self.viewer_history.identity,
                "target_world": self.target_world,
                "supervision_receipt": self.supervision_receipt,
            }
        )


@dataclass(frozen=True, slots=True)
class BehaviorPopulationProvenance:
    """Frozen acting-population identity retained outside model inputs."""

    policy: str
    version: str

    def __post_init__(self) -> None:
        if not self.policy or not self.version:
            raise BeliefError("behavior-population policy and version are required")

    @property
    def identity(self) -> str:
        return _digest(
            {
                "schema": "manabot.behavior-population/v1",
                "policy": self.policy,
                "version": self.version,
            }
        )


@dataclass(frozen=True, slots=True)
class BeliefPopulationEpisodeProvenance:
    """Replay coordinates for one authority-sampled and transitioned deal."""

    source_world_space_identity: str
    sampled_world_index: int
    materialization_seed: int
    transition_receipt_identity: str

    def __post_init__(self) -> None:
        if not self.source_world_space_identity:
            raise BeliefError("population episode needs its source world space")
        if self.sampled_world_index < 0 or self.materialization_seed < 0:
            raise BeliefError("population replay coordinates cannot be negative")
        if len(self.transition_receipt_identity) != 64:
            raise BeliefError("population episode needs a transition receipt digest")

    @classmethod
    def from_transition(
        cls,
        *,
        source_world_space_identity: str,
        sampled_world_index: int,
        materialization_seed: int,
        transition: TransitionReceipt,
    ) -> "BeliefPopulationEpisodeProvenance":
        receipt_identity = _digest(
            {
                "schema": "manabot.population-transition/v1",
                "schema_version": transition.schema_version,
                "before_revision": transition.before_revision,
                "after_revision": transition.after_revision,
                "command_id": transition.command_id,
                "public_commitment": transition.public_commitment,
                "events": transition.events,
                "next_decision": transition.next_decision,
            }
        )
        return cls(
            source_world_space_identity=source_world_space_identity,
            sampled_world_index=sampled_world_index,
            materialization_seed=materialization_seed,
            transition_receipt_identity=receipt_identity,
        )

    @property
    def identity(self) -> str:
        return _digest(
            {
                "schema": "manabot.belief-population-episode-provenance/v1",
                "source_world_space_identity": self.source_world_space_identity,
                "sampled_world_index": self.sampled_world_index,
                "materialization_seed": self.materialization_seed,
                "transition_receipt_identity": self.transition_receipt_identity,
            }
        )


@dataclass(frozen=True, slots=True)
class BeliefPopulationEpisode:
    """One sampled deal and all authority-only labels captured from its rollout."""

    episode_id: str
    provenance: BeliefPopulationEpisodeProvenance
    examples: tuple[BeliefTrainingExample, ...]

    def __post_init__(self) -> None:
        if not self.episode_id or not self.examples:
            raise BeliefError("belief population episodes must be named and non-empty")

    @property
    def identity(self) -> str:
        return _digest(
            {
                "schema": "manabot.belief-population-episode/v1",
                "episode_id": self.episode_id,
                "provenance_identity": self.provenance.identity,
                "example_identities": tuple(
                    example.identity for example in self.examples
                ),
            }
        )


@dataclass(frozen=True, slots=True)
class BeliefPopulationDataset:
    """Immutable population evidence with provenance separated from examples."""

    episodes: tuple[BeliefPopulationEpisode, ...]
    source_distribution: str
    behavior_population: BehaviorPopulationProvenance
    sampling_seed: int

    def __post_init__(self) -> None:
        episode_ids = tuple(episode.episode_id for episode in self.episodes)
        if len(episode_ids) < 2 or len(set(episode_ids)) != len(episode_ids):
            raise BeliefError("belief population needs distinct sampled episodes")
        if not self.source_distribution:
            raise BeliefError("belief population needs a source distribution")

    @property
    def identity(self) -> str:
        return _digest(
            {
                "schema": "manabot.belief-population-dataset/v1",
                "episode_identities": tuple(
                    episode.identity for episode in self.episodes
                ),
                "source_distribution": self.source_distribution,
                "behavior_population_identity": self.behavior_population.identity,
                "sampling_seed": self.sampling_seed,
            }
        )


@dataclass(frozen=True, slots=True)
class BeliefPopulationSplit:
    """Deal-level split made before a fresh model is constructed."""

    source_dataset_identity: str
    split_seed: int
    training_episodes: tuple[BeliefPopulationEpisode, ...]
    held_out_episodes: tuple[BeliefPopulationEpisode, ...]

    def __post_init__(self) -> None:
        if not self.source_dataset_identity:
            raise BeliefError("belief population split needs its source dataset")
        if not self.training_episodes or not self.held_out_episodes:
            raise BeliefError("belief population split needs two non-empty arms")
        training_ids = {episode.episode_id for episode in self.training_episodes}
        held_out_ids = {episode.episode_id for episode in self.held_out_episodes}
        if training_ids & held_out_ids:
            raise BeliefError("belief population split overlaps deal episodes")

    @property
    def identity(self) -> str:
        return _digest(
            {
                "schema": "manabot.belief-population-split/v1",
                "source_dataset_identity": self.source_dataset_identity,
                "split_seed": self.split_seed,
                "training_episode_identities": tuple(
                    episode.identity for episode in self.training_episodes
                ),
                "held_out_episode_identities": tuple(
                    episode.identity for episode in self.held_out_episodes
                ),
            }
        )

    @property
    def training_examples(self) -> tuple[BeliefTrainingExample, ...]:
        return tuple(
            example
            for episode in self.training_episodes
            for example in episode.examples
        )

    @property
    def held_out_examples(self) -> tuple[BeliefTrainingExample, ...]:
        return tuple(
            example
            for episode in self.held_out_episodes
            for example in episode.examples
        )


def split_belief_population(
    dataset: BeliefPopulationDataset,
    *,
    held_out_episodes: int,
    seed: int,
) -> BeliefPopulationSplit:
    """Split complete deals before training without exposing episode identities."""

    if held_out_episodes < 1 or held_out_episodes >= len(dataset.episodes):
        raise BeliefError("held-out episode count must leave both split arms non-empty")
    order = np.random.default_rng(seed).permutation(len(dataset.episodes))
    held_out_indexes = {int(index) for index in order[:held_out_episodes]}
    training = tuple(
        episode
        for index, episode in enumerate(dataset.episodes)
        if index not in held_out_indexes
    )
    held_out = tuple(
        episode
        for index, episode in enumerate(dataset.episodes)
        if index in held_out_indexes
    )
    return BeliefPopulationSplit(
        source_dataset_identity=dataset.identity,
        split_seed=seed,
        training_episodes=training,
        held_out_episodes=held_out,
    )


def capture_materialized_world_supervision(
    engine: Any,
    *,
    world_space: PossibleWorldSpace,
    viewer_history: ViewerHistory,
    schema: BeliefEncodingSchema,
) -> BeliefTrainingExample:
    """Capture the authority hand behind an access-controlled training boundary."""

    _validate_input(world_space, viewer_history, schema)
    authority_observation = Observation.from_json(
        engine.semantic_observation_json(world_space.viewer)
    )
    if authority_observation.viewer != world_space.viewer:
        raise BeliefError("supervision authority changed the world-space viewer")
    if authority_observation.revision != world_space.source_revision:
        raise BeliefError(
            "supervision authority revision does not match the world space"
        )
    if authority_observation.viewer_state_hash != world_space.source_viewer_state_hash:
        raise BeliefError(
            "supervision authority observation does not match the world space"
        )
    true_hand = engine.hand_snapshot(world_space.opponent).cards
    if sum(true_hand.values()) != world_space.hand_size:
        raise BeliefError(
            "materialized hand does not match the public hidden-hand size"
        )
    canonical_hand = tuple(sorted(true_hand.items()))
    target = next(
        (world.index for world in world_space.worlds if world.hand == canonical_hand),
        None,
    )
    if target is None:
        raise BeliefError("materialized hand is outside the compatible world space")
    receipt = _digest(
        {
            "schema": "manabot.belief-supervision/materialized-world-v1",
            "world_space_identity": world_space.identity,
            "viewer_history_identity": viewer_history.identity,
            "target_world": target,
            "target_hand": canonical_hand,
        }
    )
    return BeliefTrainingExample(
        world_space=world_space,
        viewer_history=viewer_history,
        target_world=target,
        supervision_receipt=receipt,
    )


@dataclass(frozen=True, slots=True)
class PackedBeliefBatch:
    """Ragged exact-world candidate sets with deduplicated active-card counts.

    Each unique ``PossibleWorldSpace`` is stored once restricted to cards that
    appear in the batch's pools, with index maps back to the full vocabulary.
    """

    unique_world_counts: torch.Tensor
    world_row_indexes: torch.Tensor
    active_card_indexes: torch.Tensor
    card_count: int
    log_p0: torch.Tensor
    world_batch: torch.Tensor
    offsets: torch.Tensor
    target_world: torch.Tensor
    history_actor_role_ids: torch.Tensor
    history_kind_ids: torch.Tensor
    history_card_indexes: torch.Tensor
    history_batch: torch.Tensor

    @property
    def world_counts(self) -> torch.Tensor:
        """Dense ``(candidate_worlds, card_count)`` counts across the catalog."""

        dense = torch.zeros(
            (int(self.world_row_indexes.shape[0]), self.card_count),
            dtype=self.unique_world_counts.dtype,
            device=self.unique_world_counts.device,
        )
        if self.active_card_indexes.numel():
            dense[:, self.active_card_indexes] = self.unique_world_counts[
                self.world_row_indexes
            ]
        return dense


def _pack_inputs(
    inputs: Sequence[tuple[PossibleWorldSpace, ViewerHistory]],
    schema: BeliefEncodingSchema,
    *,
    targets: Sequence[int] | None,
) -> PackedBeliefBatch:
    if not inputs:
        raise BeliefError("belief training batch must be non-empty")
    vocabulary = _card_vocabulary(schema)
    names = tuple(name for _, name in vocabulary)
    name_columns = {name: index for index, name in enumerate(names)}
    active_columns = sorted(
        {
            name_columns[name]
            for space, _ in inputs
            for name, _ in space.pool
            if name in name_columns
        }
    )
    active_col_by_name = {
        names[col]: active_index for active_index, col in enumerate(active_columns)
    }
    unique_count_blocks: list[np.ndarray] = []
    unique_row_offset = 0
    row_index_blocks: list[np.ndarray] = []
    log_p0_blocks: list[np.ndarray] = []
    space_cache: dict[str, tuple[int, int, np.ndarray]] = {}
    offsets = [0]
    history_actor_roles: list[int] = []
    history_kinds: list[int] = []
    history_cards: list[int] = []
    history_batch: list[int] = []
    kind_ids = {kind: index for index, kind in enumerate(PUBLIC_COMMITMENT_KINDS)}
    card_ids = {name: index + 1 for index, name in enumerate(names)}
    for decision_index, (space, history) in enumerate(inputs):
        _validate_input(space, history, schema)
        cached = space_cache.get(space.identity)
        if cached is None:
            support = len(space.worlds)
            counts = np.zeros((support, len(active_columns)), dtype=np.float32)
            log_total = math.log(space.total_weight)
            log_weights = np.empty(support, dtype=np.float64)
            for row_index, world in enumerate(space.worlds):
                for card_name, count in world.hand:
                    col = active_col_by_name.get(card_name)
                    if col is not None:
                        counts[row_index, col] = count
                log_weights[row_index] = math.log(world.weight) - log_total
            row_start = unique_row_offset
            unique_row_offset += support
            unique_count_blocks.append(counts)
            cached = (row_start, support, log_weights)
            space_cache[space.identity] = cached
        row_start, support, log_weights = cached
        row_index_blocks.append(
            np.arange(row_start, row_start + support, dtype=np.int64)
        )
        log_p0_blocks.append(log_weights)
        offsets.append(offsets[-1] + support)
        encoded_events: list[tuple[int, int, int]] = []
        for event in history.semantic_events:
            if event.actor_role_id not in {
                VIEWER_ACTOR_ROLE_ID,
                OPPONENT_ACTOR_ROLE_ID,
            }:
                raise BeliefError("semantic history has an unknown actor role")
            kind = event.commitment.kind
            if kind not in kind_ids:
                raise BeliefError("semantic history has an unknown commitment kind")
            card_name = event.commitment.card
            if card_name is not None and card_name not in card_ids:
                raise BeliefError(
                    "semantic history card is outside the bound content vocabulary"
                )
            encoded_events.append(
                (
                    event.actor_role_id,
                    kind_ids[kind],
                    0 if card_name is None else card_ids[card_name],
                )
            )
        for actor_role_id, kind_id, card_id in sorted(encoded_events):
            history_actor_roles.append(actor_role_id)
            history_kinds.append(kind_id)
            history_cards.append(card_id)
            history_batch.append(decision_index)
    target_values = (
        [-1] * len(inputs) if targets is None else [int(target) for target in targets]
    )
    if len(target_values) != len(inputs):
        raise BeliefError("belief target count differs from the decision batch")
    for index, target in enumerate(target_values):
        support_size = offsets[index + 1] - offsets[index]
        if target < -1 or target >= support_size:
            raise BeliefError("belief target world is outside its local support")
    return PackedBeliefBatch(
        unique_world_counts=torch.from_numpy(
            np.concatenate(unique_count_blocks, axis=0)
        ),
        world_row_indexes=torch.from_numpy(np.concatenate(row_index_blocks, axis=0)),
        active_card_indexes=torch.tensor(active_columns, dtype=torch.int64),
        card_count=len(names),
        log_p0=torch.from_numpy(np.concatenate(log_p0_blocks, axis=0)),
        world_batch=torch.from_numpy(
            np.repeat(np.arange(len(inputs), dtype=np.int64), np.diff(offsets))
        ),
        offsets=torch.tensor(offsets, dtype=torch.int64),
        target_world=torch.tensor(target_values, dtype=torch.int64),
        history_actor_role_ids=torch.tensor(history_actor_roles, dtype=torch.int64),
        history_kind_ids=torch.tensor(history_kinds, dtype=torch.int64),
        history_card_indexes=torch.tensor(history_cards, dtype=torch.int64),
        history_batch=torch.tensor(history_batch, dtype=torch.int64),
    )


def pack_belief_examples(
    examples: Iterable[BeliefTrainingExample],
    schema: BeliefEncodingSchema,
) -> PackedBeliefBatch:
    """Pack variable-size canonical supports without exposing labels to inference."""

    rows = tuple(examples)
    return _pack_inputs(
        tuple((row.world_space, row.viewer_history) for row in rows),
        schema,
        targets=tuple(row.target_world for row in rows),
    )


def segment_log_softmax(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Normalize concatenated logits independently within every decision."""

    if values.ndim != 1 or offsets.ndim != 1 or offsets.numel() < 2:
        raise BeliefError("segment log-softmax requires flat values and offsets")
    segments = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        lower = int(start.item())
        upper = int(end.item())
        if lower >= upper:
            raise BeliefError("belief candidate segment must be non-empty")
        segments.append(torch.log_softmax(values[lower:upper], dim=0))
    return torch.cat(segments)


class ExactWorldBeliefModel(nn.Module):
    """Learned likelihood-ratio correction over each exact managym support."""

    architecture_identity = "manabot.exact-world-belief/v2"

    def __init__(
        self,
        schema: BeliefEncodingSchema,
        *,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if hidden_dim < 2:
            raise BeliefError("exact-world scorer hidden dimension is too small")
        self.schema = schema
        self.history_schema_identity = semantic_history_schema_identity(schema)
        card_count = len(_card_vocabulary(schema))
        self.candidate_encoder = nn.Sequential(
            nn.Linear(card_count, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.history_actor_embedding = nn.Embedding(2, hidden_dim)
        self.history_kind_embedding = nn.Embedding(
            len(PUBLIC_COMMITMENT_KINDS), hidden_dim
        )
        self.history_card_embedding = nn.Embedding(
            card_count + 1,
            hidden_dim,
            padding_idx=0,
        )
        self.history_event_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        final = self.history_event_encoder[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @property
    def identity(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.architecture_identity.encode("ascii"))
        digest.update(self.schema.identity.encode("ascii"))
        digest.update(self.history_schema_identity.encode("ascii"))
        for name, value in self.state_dict().items():
            digest.update(name.encode("ascii"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return f"{self.architecture_identity}/sha256:{digest.hexdigest()}"

    def correction_logits(self, batch: PackedBeliefBatch) -> torch.Tensor:
        device = next(self.parameters()).device
        world_batch = batch.world_batch.to(device=device)
        first = self.candidate_encoder[0]
        assert isinstance(first, nn.Linear)
        active = batch.active_card_indexes.to(device=device)
        unique_counts = batch.unique_world_counts.to(device=device)
        unique_candidates = F.linear(unique_counts, first.weight[:, active], first.bias)
        for layer in self.candidate_encoder[1:]:
            unique_candidates = layer(unique_candidates)
        candidates = unique_candidates[batch.world_row_indexes.to(device=device)]
        decision_count = int(batch.offsets.numel() - 1)
        contexts = torch.zeros(
            (decision_count, candidates.shape[-1]),
            dtype=candidates.dtype,
            device=device,
        )
        if batch.history_batch.numel():
            history_batch = batch.history_batch.to(device=device)
            events = self.history_actor_embedding(
                batch.history_actor_role_ids.to(device=device)
            )
            events = events + self.history_kind_embedding(
                batch.history_kind_ids.to(device=device)
            )
            events = events + self.history_card_embedding(
                batch.history_card_indexes.to(device=device)
            )
            contexts.index_add_(
                0,
                history_batch,
                self.history_event_encoder(events),
            )
            event_counts = torch.bincount(
                history_batch,
                minlength=decision_count,
            ).clamp_min(1)
            contexts = contexts / event_counts.sqrt().unsqueeze(-1)
        return (candidates * contexts[world_batch]).sum(dim=-1) / math.sqrt(
            candidates.shape[-1]
        )

    def log_probabilities(self, batch: PackedBeliefBatch) -> torch.Tensor:
        logits = self.correction_logits(batch).to(torch.float64)
        return segment_log_softmax(
            batch.log_p0.to(logits.device) + logits,
            batch.offsets.to(logits.device),
        )

    def negative_log_likelihood(self, batch: PackedBeliefBatch) -> torch.Tensor:
        if torch.any(batch.target_world < 0):
            raise BeliefError("belief NLL requires supervision targets")
        log_probabilities = self.log_probabilities(batch)
        device = log_probabilities.device
        indexes = batch.offsets[:-1].to(device) + batch.target_world.to(device)
        return -log_probabilities[indexes].mean()

    def update(
        self,
        *,
        previous: BeliefState | None,
        world_space: PossibleWorldSpace,
        viewer_history: ViewerHistory,
    ) -> BeliefUpdate:
        """Infer from viewer-safe history and exact compatible-deal support."""

        _validate_input(world_space, viewer_history, self.schema)
        if previous is not None and previous.space.viewer != world_space.viewer:
            raise BeliefError("previous belief crossed a viewer boundary")
        model_identity = self.identity
        if not viewer_history.semantic_events:
            reference = CompatibleDealBeliefModel().update(
                previous=previous,
                world_space=world_space,
                viewer_history=viewer_history,
            )
            belief = BeliefState.from_probabilities(
                world_space, model_identity, reference.belief.probabilities
            )
        else:
            batch = _pack_inputs(
                ((world_space, viewer_history),),
                self.schema,
                targets=None,
            )
            was_training = self.training
            self.eval()
            try:
                with torch.inference_mode():
                    probabilities = (
                        self.log_probabilities(batch).exp().detach().cpu().numpy()
                    )
            finally:
                self.train(was_training)
            belief = BeliefState.from_probabilities(
                world_space, model_identity, probabilities
            )
        return BeliefUpdate.from_belief(
            belief,
            previous=previous,
            viewer_history=viewer_history,
            consumed_history_range=(0, len(viewer_history.semantic_events)),
        )


@dataclass(frozen=True, slots=True)
class PopulationBeliefMetrics:
    """Joint score, marginal calibration, and uncertainty on one held-out arm."""

    examples: int
    joint_nll: float
    inclusion_brier: float
    inclusion_ece: float
    mean_entropy_nats: float
    mean_effective_support: float
    credible_50_coverage: float
    credible_90_coverage: float
    mean_90_credible_set_size: float


@dataclass(frozen=True, slots=True)
class PopulationBeliefComparison:
    """Learned and exact-p0 scores over identical held-out labels."""

    p0: PopulationBeliefMetrics
    learned: PopulationBeliefMetrics
    candidate_worlds: int


def _population_metrics(
    examples: Sequence[BeliefTrainingExample],
    batch: PackedBeliefBatch,
    log_probabilities: torch.Tensor,
    schema: BeliefEncodingSchema,
    *,
    calibration_bins: int,
) -> PopulationBeliefMetrics:
    if calibration_bins < 1:
        raise BeliefError("population calibration bins must be positive")
    values = log_probabilities.detach().cpu().to(torch.float64).numpy()
    names = tuple(name for _, name in _card_vocabulary(schema))
    active_col_by_name = {
        names[int(card_index)]: col
        for col, card_index in enumerate(batch.active_card_indexes.tolist())
    }
    unique_counts = batch.unique_world_counts.numpy()
    predictions: list[float] = []
    outcomes: list[float] = []
    nlls: list[float] = []
    entropies: list[float] = []
    effective_supports: list[float] = []
    coverage_50: list[float] = []
    coverage_90: list[float] = []
    credible_90_sizes: list[float] = []
    for index, example in enumerate(examples):
        lower = int(batch.offsets[index].item())
        upper = int(batch.offsets[index + 1].item())
        target = int(batch.target_world[index].item())
        segment_logs = values[lower:upper]
        probabilities = np.exp(segment_logs)
        if not math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-10):
            raise BeliefError("population prediction is not normalized")
        nlls.append(-float(segment_logs[target]))
        positive = probabilities > 0.0
        entropies.append(
            -float(np.sum(probabilities[positive] * segment_logs[positive]))
        )
        effective_supports.append(1.0 / float(np.square(probabilities).sum()))

        order = np.argsort(-probabilities, kind="stable")
        ordered = probabilities[order]
        cumulative = np.cumsum(ordered)

        def credible_set(level: float) -> np.ndarray:
            boundary = min(int(np.searchsorted(cumulative, level)), len(order) - 1)
            return np.flatnonzero(probabilities >= ordered[boundary])

        credible_50 = credible_set(0.50)
        credible_90 = credible_set(0.90)
        coverage_50.append(float(target in credible_50))
        coverage_90.append(float(target in credible_90))
        credible_90_sizes.append(float(len(credible_90)))

        row_indexes = batch.world_row_indexes[lower:upper].numpy()
        counts = unique_counts[row_indexes]
        active_names = {name for name, _ in example.world_space.pool}
        for name in names:
            if name not in active_names:
                continue
            col = active_col_by_name.get(name)
            if col is None:
                predictions.append(0.0)
                outcomes.append(0.0)
                continue
            predictions.append(float(probabilities[counts[:, col] > 0].sum()))
            outcomes.append(float(counts[target, col] > 0))
    predicted = np.asarray(predictions, dtype=np.float64)
    observed = np.asarray(outcomes, dtype=np.float64)
    calibration_error = 0.0
    for bin_index in range(calibration_bins):
        low = bin_index / calibration_bins
        high = (bin_index + 1) / calibration_bins
        selected = (predicted >= low) & (
            (predicted < high)
            | ((bin_index == calibration_bins - 1) & (predicted == 1.0))
        )
        if np.any(selected):
            calibration_error += float(np.count_nonzero(selected)) * abs(
                float(predicted[selected].mean() - observed[selected].mean())
            )
    return PopulationBeliefMetrics(
        examples=len(examples),
        joint_nll=float(np.mean(nlls)),
        inclusion_brier=float(np.mean(np.square(predicted - observed))),
        inclusion_ece=calibration_error / len(predictions),
        mean_entropy_nats=float(np.mean(entropies)),
        mean_effective_support=float(np.mean(effective_supports)),
        credible_50_coverage=float(np.mean(coverage_50)),
        credible_90_coverage=float(np.mean(coverage_90)),
        mean_90_credible_set_size=float(np.mean(credible_90_sizes)),
    )


def compare_population_to_p0(
    examples: Iterable[BeliefTrainingExample],
    schema: BeliefEncodingSchema,
    model: ExactWorldBeliefModel,
    *,
    calibration_bins: int = 5,
) -> PopulationBeliefComparison:
    """Compare a trained scorer with exact p0 on untouched episode labels."""

    rows = tuple(examples)
    batch = pack_belief_examples(rows, schema)
    with deterministic_cpu():
        model.eval()
        with torch.inference_mode():
            learned_log_probabilities = model.log_probabilities(batch)
    return PopulationBeliefComparison(
        p0=_population_metrics(
            rows,
            batch,
            batch.log_p0,
            schema,
            calibration_bins=calibration_bins,
        ),
        learned=_population_metrics(
            rows,
            batch,
            learned_log_probabilities,
            schema,
            calibration_bins=calibration_bins,
        ),
        candidate_worlds=int(batch.offsets[-1].item()),
    )


@dataclass(frozen=True, slots=True)
class BoundedPopulationTrainingResult:
    model: ExactWorldBeliefModel
    p0_nll: float
    initial_nll: float
    final_nll: float
    steps: int


def train_bounded_population(
    examples: Iterable[BeliefTrainingExample],
    schema: BeliefEncodingSchema,
    *,
    steps: int = 16,
    # Candidate counts span the full catalog while only a hand's cards are
    # nonzero, so default Linear init shrinks as 1/sqrt(card_count); 0.02
    # keeps 16-step convergence reliable as the catalog grows.
    learning_rate: float = 0.02,
    seed: int = 197,
    hidden_dim: int = 4,
) -> BoundedPopulationTrainingResult:
    """Fit a fresh exact-world scorer to one pre-split population arm."""

    if steps < 1 or steps > 64:
        raise BeliefError("bounded population steps must be between 1 and 64")
    with deterministic_cpu():
        torch.manual_seed(seed)
        model = ExactWorldBeliefModel(schema, hidden_dim=hidden_dim)
        batch = pack_belief_examples(examples, schema)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        with torch.no_grad():
            target_indexes = batch.offsets[:-1] + batch.target_world
            p0_nll = float((-batch.log_p0[target_indexes]).mean().item())
            initial_nll = float(model.negative_log_likelihood(batch).item())
        model.train()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = model.negative_log_likelihood(batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            final_nll = float(model.negative_log_likelihood(batch).item())
    return BoundedPopulationTrainingResult(
        model=model,
        p0_nll=p0_nll,
        initial_nll=initial_nll,
        final_nll=final_nll,
        steps=steps,
    )
