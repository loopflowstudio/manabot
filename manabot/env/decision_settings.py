"""Native decision and mana settings shared by policy input families."""

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from managym import ManaFloats, ManaPayment, ObservationLimits

if TYPE_CHECKING:
    from manabot.infra.config import ObservationConfig


class DecisionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_actions: int = Field(default=ObservationLimits().actions, gt=0)
    action_overflow: Literal["error", "first-legal"] = "error"
    mana_payment: ManaPayment = "manual"
    mana_floats: ManaFloats = "off"

    @classmethod
    def from_config(cls, config: "ObservationConfig") -> "DecisionSettings":
        return cls(
            max_actions=config.max_actions,
            action_overflow=config.action_overflow,
            mana_payment=config.mana_payment,
            mana_floats=config.mana_floats,
        )
