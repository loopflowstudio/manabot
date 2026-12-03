"""Admit seat input families and share the native decision settings for a game."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from manabot.env.decision_settings import DecisionSettings
from manabot.env.observation import ObservationSpace, encode_policy_batch, shared_space
from manabot.infra.config import ObservationConfig
from manabot.policy.spans import BatchRow, ObservationSelection
from manabot.scene.rows import SceneRows, SceneSpace
import managym

type PolicySpace = ObservationSpace | SceneSpace
type PolicyRows = ObservationSelection | SceneRows


class DecisionInput[R](Protocol):
    @property
    def settings(self) -> DecisionSettings: ...

    def decision_rows(
        self,
        engine: managym.Env | None,
        observation: managym.Observation,
        *,
        blank_decision_memory: bool = False,
    ) -> R: ...


@dataclass(frozen=True)
class V11Input:
    space: ObservationSpace

    @property
    def settings(self) -> DecisionSettings:
        return DecisionSettings.from_config(self.space.config)

    def decision_rows(
        self,
        engine: managym.Env | None,
        observation: managym.Observation,
        *,
        blank_decision_memory: bool = False,
    ) -> ObservationSelection:
        batch = encode_policy_batch(
            self.space, [observation], blank_decision_memory=blank_decision_memory
        )
        return ObservationSelection(self.space, ((batch, 0),))


class VectorReader(Protocol):
    def observation_rows(self) -> list[BatchRow]: ...

    def decision_observations(
        self, active: list[bool]
    ) -> list[managym.Observation | None]: ...


class VectorDecisions:
    """Share fused coordinates across policies, or gather only requested seats."""

    def __init__(
        self, vector: VectorReader, length: int, game: "GamePolicyInput"
    ) -> None:
        self.vector = vector
        self.length = length
        self.space = game.v11
        self.fused = vector.observation_rows() if not game.on_demand else None
        self.blank: dict[managym.ObservationBatch, managym.ObservationBatch] = {}

    def select(self, slots: np.ndarray, blank: list[bool]) -> tuple[BatchRow, ...]:
        if self.fused is not None:
            rows = tuple(self.fused[slot] for slot in slots)
        else:
            assert self.space is not None
            active = np.zeros(self.length, dtype=bool)
            active[slots] = True
            raw = self.vector.decision_observations(active.tolist())
            batch = encode_policy_batch(
                self.space, [obs for obs in raw if obs is not None]
            )
            indexes = np.searchsorted(np.flatnonzero(active), slots)
            rows = tuple((batch, int(index)) for index in indexes)
        if not any(blank):
            return rows
        result = []
        for (batch, index), strip in zip(rows, blank, strict=True):
            if strip:
                if batch not in self.blank:
                    self.blank[batch] = batch.blank_decision_memory()
                batch = self.blank[batch]
            result.append((batch, index))
        return tuple(result)


def decision_input(space: PolicySpace) -> DecisionInput[PolicyRows]:
    return V11Input(space) if isinstance(space, ObservationSpace) else space


def require_search_space(space: PolicySpace) -> ObservationSpace:
    if not isinstance(space, ObservationSpace):
        raise ValueError("Search does not support Scene checkpoints")
    return space


@dataclass(frozen=True)
class GamePolicyInput:
    settings: DecisionSettings
    v11: ObservationSpace | None
    on_demand: bool

    @property
    def decision_memory(self) -> bool:
        return self.v11 is not None and self.v11.config.max_decision_records > 0

    @property
    def decision_memory_include_own(self) -> bool:
        return self.v11 is not None and self.v11.config.decision_memory_include_own

    def replay_config(self) -> ObservationConfig:
        """Keep the existing game receipt format for replay readers."""
        if self.v11 is not None:
            return self.v11.config
        return ObservationConfig(**self.settings.model_dump())

    def shares_vector(self, other: "GamePolicyInput") -> bool:
        return (
            self.on_demand == other.on_demand
            and self.settings.max_actions == other.settings.max_actions
            and self.settings.action_overflow == other.settings.action_overflow
            and self.decision_memory_include_own == other.decision_memory_include_own
            and (self.v11.layout if self.v11 is not None else None)
            == (other.v11.layout if other.v11 is not None else None)
        )


def game_input(*spaces: PolicySpace, seat_mana: bool) -> GamePolicyInput:
    """Resolve shared capacity and widen the encoder only when a v11 seat reads it."""
    if not spaces:
        spaces = (ObservationSpace(),)
    settings = decision_input(spaces[0]).settings
    fields = ("max_actions", "action_overflow")
    if seat_mana:
        fields += ("mana_payment", "mana_floats")
    for space in spaces[1:]:
        other = decision_input(space).settings
        for field in fields:
            if getattr(other, field) != getattr(settings, field):
                raise ValueError(
                    f"players have different observation layouts ({field})"
                )
    v11 = [space for space in spaces if isinstance(space, ObservationSpace)]
    if len(v11) != len(spaces) and any(
        space.config.decision_memory_include_own for space in v11
    ):
        raise ValueError(
            "players have different observation layouts (decision_memory_include_own)"
        )
    shared = shared_space(*v11, seat_mana=seat_mana) if v11 else None
    return GamePolicyInput(settings, shared, shared is None or len(v11) != len(spaces))
