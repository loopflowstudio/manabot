"""The deck, policy inputs and collection procedure admitted for training.

Attempts and portable saves share this representation. Decode older setups
at the read boundary and check the fields those saves carried.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from itertools import zip_longest
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import numpy as np
from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python

from manabot.backends.torch import state
from manabot.backends.torch.policy import ActorCritic
from manabot.env.decision_memory import MEMORY_FIELDS
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig
from manabot.model.world import input_columns
from manabot.policy.readings import Readings, legacy_readings
from manabot.scene.checkpoint import training_input
from manabot.scene.input import program_vocabulary
from manabot.scene.rows import SceneSpace
from manabot.training.decks import UniformDecks
from manabot.training.learning import BatchClosure
from manabot.training.rollout.matchups import Curriculum
from manabot.training.state.policy_sources import PolicyReferences
from managym.disclosure import DecklistSampling

if TYPE_CHECKING:
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.training.loops.self_play import SelfPlay


Behavior = Literal["current-self", "ema-self", "random"]


class DeckReference(TypedDict):
    path: str
    digest: str
    deck_count: int
    decklists: DecklistSampling
    sampling: str


# compatibility: remove in 0.4.0 (implicit training saves)
class TrainingInputs(PolicyReferences):
    """The references in saves written before the full setup was recorded."""

    decks: DeckReference | None


class PolicyInput(TypedDict):
    readings: dict[str, list[str]]
    buffers: dict[str, list[object]]
    scene: NotRequired[str]


class CollectionSettings(TypedDict):
    learning_seats: Literal["one", "both"]
    batch_closure: BatchClosure
    games_per_stream: int | None
    matchup_curriculum: Curriculum
    deck_schedule: NotRequired[dict[str, object]]


class AdmittedSetup(PolicyReferences):
    """The inputs and rollout behavior shared by attempts and portable saves."""

    decks: MatchConfig | DeckReference
    behavior: Behavior
    policy_input: PolicyInput
    # compatibility: remove in 0.4.0 (implicit training saves)
    # Older setups predate collection admission.
    collection: NotRequired[CollectionSettings]


def explicit_fields(config: BaseModel) -> dict[str, object]:
    """Expand omitted fields without changing the model's identity encoding."""
    values = config.model_dump(mode="json")
    for name in type(config).model_fields.keys() - values.keys():
        values[name] = to_jsonable_python(getattr(config, name))
    return values


def deck_reference(source: UniformDecks) -> DeckReference:
    digest = source.digest
    return DeckReference(
        path=f"inputs/decks-{digest}.json",
        digest=digest,
        deck_count=len(source.decks),
        decklists=source.decklists,
        sampling=source.sampling,
    )


def buffer_digests(buffers: Mapping[str, np.ndarray]) -> dict[str, list[object]]:
    return {
        name: [str(value.dtype), list(value.shape), sha256(value.tobytes()).hexdigest()]
        for name, value in buffers.items()
    }


def named_readings(readings: Readings) -> dict[str, list[str]]:
    return {key: [str(value) for value in values] for key, values in readings.items()}


def collection_settings(settings: SelfPlay) -> CollectionSettings:
    """Read the collector's procedure. The deck source is bound in setup.decks."""
    collection = CollectionSettings(
        learning_seats=settings.learning_seats,
        batch_closure=settings.batch_closure,
        games_per_stream=settings.games_per_stream,
        matchup_curriculum=settings.matchup_curriculum,
    )
    if settings.deck_schedule is not None:
        collection["deck_schedule"] = settings.deck_schedule.model_dump(mode="json")
    return collection


def admitted_setup(
    settings: SelfPlay,
    agent: ActorCritic | ScenePolicy,
    references: PolicyReferences | None,
) -> AdmittedSetup:
    decks = (
        deck_reference(settings.deck_source)
        if settings.deck_source is not None
        else settings.match
    )
    assert decks is not None
    policy_input = PolicyInput(
        readings=named_readings(agent.readings)
        if isinstance(agent, ActorCritic)
        else {},
        buffers=buffer_digests(state.policy_buffers(agent)),
    )
    if settings.scene is not None:
        policy_input["scene"] = training_input(
            settings.scene, program_vocabulary(settings.scene.card_frames)
        )
    return AdmittedSetup(
        decks=decks,
        behavior=settings.behavior,
        collection=collection_settings(settings),
        policy_input=policy_input,
        pretrained=references["pretrained"] if references is not None else None,
        teacher=references["teacher"] if references is not None else None,
    )


def setup_payload(setup: AdmittedSetup | TrainingInputs) -> dict[str, object]:
    decks = setup["decks"]
    return {
        **setup,
        "decks": explicit_fields(decks) if isinstance(decks, MatchConfig) else decks,
    }


def decode_inputs(value: dict[str, object]) -> AdmittedSetup | TrainingInputs:
    # compatibility: remove in 0.4.0 (implicit training saves)
    if value.keys() & {"policy_input", "behavior", "collection"}:
        return TypeAdapter(AdmittedSetup).validate_python(value)
    return TypeAdapter(TrainingInputs).validate_python(value)


def differing_keys(
    saved: Mapping[str, object], current: Mapping[str, object]
) -> list[str]:
    changed = {
        key for key in saved.keys() & current.keys() if saved[key] != current[key]
    }
    return sorted(changed | (saved.keys() ^ current.keys()))


def resume_buffers(saved: Mapping[str, object], built: Mapping[str, object]) -> None:
    """Refuse a resume whose lookup buffers (card and name tables) changed."""
    differ = differing_keys(saved, built)
    if differ:
        raise ValueError(
            f"learner.safetensors: incompatible buffer {', '.join(differ)}; "
            "the card catalog changed since the run started; resume from the "
            "revision that started the run"
        )


def resume_setup(
    saved: AdmittedSetup | TrainingInputs | None,
    current: AdmittedSetup,
    space: ObservationSpace | SceneSpace,
    *,
    # compatibility: remove in 0.4.0 (implicit training saves)
    legacy_match: MatchConfig | None = None,
) -> None:
    saved_collection = saved.get("collection", {}) if saved is not None else {}
    # Missing historical settings use recipe defaults, but no old run had a schedule.
    for name, value in ({"deck_schedule": None} | saved_collection).items():
        if value != current.get("collection", {}).get(name):
            raise ValueError(
                f"resumed collection setting {name} differs from the saved run"
            )
    # compatibility: remove in 0.4.0 (implicit training saves)
    if saved is None:
        return
    decks = current["decks"]
    if isinstance(decks, MatchConfig):
        previous = saved["decks"] if saved["decks"] is not None else legacy_match
        if previous is not None and previous != decks:
            raise ValueError("resumed match differs from the saved run")
    elif saved["decks"] != decks:
        raise ValueError("resumed deck population differs from the saved run")
    if (
        saved["pretrained"] != current["pretrained"]
        or saved["teacher"] != current["teacher"]
    ):
        raise ValueError(
            "learner.safetensors: saved policies differ from the admitted run"
        )
    if "behavior" in saved and saved["behavior"] != current["behavior"]:
        raise ValueError(
            f"resumed behavior differs from the saved run "
            f"({saved['behavior']} -> {current['behavior']})"
        )
    current_input = current["policy_input"]
    if "policy_input" in saved:
        previous_input = saved["policy_input"]
        if previous_input.get("scene") != current_input.get("scene"):
            raise ValueError(
                "resumed Scene architecture or input differs from the saved run"
            )
        if isinstance(space, ObservationSpace):
            resume_readings(
                previous_input["readings"], current_input["readings"], space
            )
        resume_buffers(previous_input["buffers"], current_input["buffers"])
    elif isinstance(space, SceneSpace):
        raise ValueError("resumed run carries no Scene input binding")


def resume_readings(
    saved: dict[str, list[str]] | None,
    built: dict[str, list[str]],
    space: ObservationSpace,
    *,
    updates: int = 0,
) -> None:
    """Check named readings, including omissions in historical run states."""
    # compatibility: remove in 0.4.0 (implicit training saves)
    missing = saved is None
    if saved is None:
        if updates == 0:
            return
        legacy = legacy_readings(space)
        saved = {
            key: [str(value) for value in legacy[key][: len(values)]]
            for key, values in built.items()
        }
    if space.config.max_decision_records and saved.keys() == built.keys() - set(
        MEMORY_FIELDS
    ):
        saved = {
            **saved,
            **{key: ["own"] * space.shapes[key][-1] for key in MEMORY_FIELDS},
        }
    if saved == built:
        return

    columns = input_columns(space)

    def name(key: str, index: int) -> str:
        names = columns.get(key, ())
        return f"{key}.{names[index]}" if index < len(names) else f"{key}[{index}]"

    differ = sorted(
        f"{name(key, index)}: {was} -> {now}"
        for key in saved.keys() | built.keys()
        for index, (was, now) in enumerate(
            zip_longest(saved.get(key, ()), built.get(key, ()))
        )
        if was != now
    )
    shown = 8
    listed = ", ".join(differ[:shown]) + (
        f", and {len(differ) - shown} more" if len(differ) > shown else ""
    )
    written = "the saved run"
    if missing:
        written += ", which was written before input readings were recorded"
    raise ValueError(
        f"resumed model reads its inputs differently from {written} "
        f"({listed}); resume from the revision that started the "
        "run, or warm start from its last published policy"
    )
