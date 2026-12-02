"""Derived architecture identities and parameter accounting for ordinary Agents.

ModelConfig remains the configuration authority. This receipt versions the executable
layout and binds resolved inputs; world/content and checkpoint bytes retain their
separate identities. Counting never constructs a model or advances its RNG:
a backend supplies each parameter's element count and trainability by name
(torch: `ActorCritic.architecture_receipt`), so this module imports no framework.
"""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.infra.identity import canonical_sha256

# Layout v2 hashed these values as omissions. Keep this projection independent
# of the defaults used for new models and of the fields saved in checkpoints.
HISTORICAL_AGENT_OMISSIONS = {
    "decision_memory": "none",
    "decision_memory_summaries": 1,
    "decision_memory_gate_scale": 1.0,
    "recent_events": False,
    "policy_film": False,
    "focus_film": False,
    "stream_norm": False,
    "attention_feedforward_dim": None,
    "attention_qk_norm": False,
    "attention_qk_norm_scale": 1.3,
    "attention_exclusive": False,
}
HISTORICAL_OBSERVATION_OMISSIONS = {
    "max_stack_objects": 32,
    "action_overflow": "error",
    "mana_payment": "manual",
    "mana_floats": "off",
    "decision_memory_include_own": False,
    "max_decision_records": 0,
    "max_decision_reference_details": 0,
    "max_decision_references": 0,
    "max_decision_members": 0,
    "policy_history_version": 0,
}


class ParameterCount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    total: int = Field(ge=0)
    trainable: int = Field(ge=0)

    @model_validator(mode="after")
    def bounded(self) -> "ParameterCount":
        if self.trainable > self.total:
            raise ValueError("trainable parameters exceed total")
        return self


class ArchitectureReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    parameters: ParameterCount
    components: dict[str, ParameterCount]


def architecture_identity(spec: ModelConfig, space: ObservationSpace) -> str:
    """Hash resolved meaning, not recipe labels, device, seeds or weight bytes.

    Increment layout_version when equations or parameter ownership change, even
    if tensor shapes stay equal. Source/runtime receipts additionally bind code.
    """
    resolved = ModelConfig.model_validate(spec.model_dump())
    payload = resolved.model_dump(mode="json")
    # The vocabulary selector hashes under its historical key so frozen
    # receipts verify; the rename changed no meaning.
    payload = {
        ("semantic_pack" if key == "world" else key): value
        for key, value in payload.items()
        if key not in HISTORICAL_AGENT_OMISSIONS
        or value != HISTORICAL_AGENT_OMISSIONS[key]
    }
    if (
        resolved.attention_feedforward_dim
        == resolved.hidden_dim * resolved.num_attention_heads
    ):
        payload.pop("attention_feedforward_dim", None)
    # Hashed record ids are the historical layout and hash as omitted; the
    # selector names the catalog layout only where it changes the model.
    payload.pop("record_vocabulary", None)
    if resolved.catalog_records():
        payload["record_vocabulary"] = "catalog"
    # Names added onto definitions are the historical form and hash as
    # omitted; keeping them on candidates changes the model only with a world.
    payload.pop("definition_names", None)
    if resolved.world is not None and not resolved.definition_names:
        payload["definition_names"] = False
    # These run capacities were absent from the original layout-version 2 receipts.
    observation = space.config.model_dump(
        mode="json",
        exclude={
            "max_relations",
            "max_effects",
            "max_effect_details",
            "max_effect_members",
        },
    )
    return canonical_sha256(
        {
            "layout_version": 2,
            "agent": payload,
            "observation": {
                key: value
                for key, value in observation.items()
                if key not in HISTORICAL_OBSERVATION_OMISSIONS
                or value != HISTORICAL_OBSERVATION_OMISSIONS[key]
            },
        }
    )


def architecture_receipt(
    spec: ModelConfig,
    space: ObservationSpace,
    parameters: Mapping[str, tuple[int, bool]],
) -> ArchitectureReceipt:
    """Count each parameter under its top-level owner, the first segment of its name.

    `parameters` maps a dotted parameter name to (element count, trainable), each
    distinct parameter once; buffers are excluded. Trainability describes the
    model at export, not optimizer exposures; admission compares structural
    totals, allowing frozen consumers.
    """
    totals: dict[str, int] = {}
    trainable: dict[str, int] = {}
    for name, (size, requires_grad) in parameters.items():
        owner = name.split(".", 1)[0]
        totals[owner] = totals.get(owner, 0) + size
        trainable[owner] = trainable.get(owner, 0) + (size if requires_grad else 0)
    return ArchitectureReceipt(
        identity=architecture_identity(spec, space),
        parameters=ParameterCount(
            total=sum(totals.values()), trainable=sum(trainable.values())
        ),
        components={
            name: ParameterCount(total=total, trainable=trainable[name])
            for name, total in sorted(totals.items())
        },
    )


def validate_architecture_receipt(actual: ArchitectureReceipt, saved: object) -> None:
    """Reject contradictory new metadata; callers allow absent historical receipts."""
    receipt = ArchitectureReceipt.model_validate(saved)
    if receipt.parameters.trainable != sum(
        v.trainable for v in receipt.components.values()
    ):
        raise ValueError("checkpoint architecture trainable count mismatch")
    if (
        receipt.identity != actual.identity
        or receipt.parameters.total != actual.parameters.total
        or {k: v.total for k, v in receipt.components.items()}
        != {k: v.total for k, v in actual.components.items()}
    ):
        raise ValueError("checkpoint architecture receipt mismatch")
