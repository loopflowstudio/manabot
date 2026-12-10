"""Native decision and mana settings shared by policy input families."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from managym import ManaFloats, ManaPayment

if TYPE_CHECKING:
    from manabot.infra.config import ObservationConfig


class DecisionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # The native action capacity, `ObservationLimits().actions`.
    max_actions: int = Field(default=512, gt=0)
    action_overflow: Literal["error", "first-legal"] = "error"
    mana_payment: ManaPayment = "manual"
    mana_floats: ManaFloats = "off"

    # compatibility: remove in 0.4.0 (retire-v11-flat)
    @classmethod
    def from_config(
        cls, config: "ObservationConfig | Mapping[str, object]"
    ) -> "DecisionSettings":
        """Read the decision fields of v11 `observation` settings."""
        values = dict(config)
        return cls.model_validate(
            {name: values[name] for name in cls.model_fields if name in values}
        )

    # compatibility: remove in 0.4.0 (retire-v11-flat)
    @classmethod
    def for_scene(
        cls, observation: "ObservationConfig | Mapping[str, object]"
    ) -> "DecisionSettings":
        """The `observation` settings a Scene run was given or recorded."""
        values = dict(observation)
        history = (
            "max_decision_records",
            "decision_memory_include_own",
            "policy_history_version",
        )
        if any(values.get(name) for name in history):
            raise ValueError("Scene does not support observation history")
        return cls.from_config(values)
