"""Raw policy, EMA and Adam tensors shared by rolling saves and fork milestones.

A milestone records the parent settings beside the tensors so a fresh run can
check its policy inputs and record which learning settings it changed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from pydantic import TypeAdapter

from manabot.backends.torch import state
from manabot.env.decision_settings import DecisionSettings
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.files import atomic_output
from manabot.infra.identity import canonical_json
from manabot.policy.checkpoint import (
    LEARNER_KIND,
    PolicyCheckpoint,
    admit_checkpoint,
    checkpoint_buffer_arrays,
    decode_policy_record,
    policy_from_arrays,
    read_safetensor_metadata,
    read_safetensors,
    safetensor_parts,
    take_checkpoint_buffers,
)
from manabot.scene.checkpoint import SceneCheckpoint, scene_family, scene_from_arrays
from manabot.scene.input import program_vocabulary
from manabot.training.state.optimizer import AdamState, admit_adam, admit_policy_arrays
from manabot.training.state.training_setup import (
    AdmittedSetup,
    buffer_digests,
    differing_keys,
    named_readings,
    setup_payload,
)

if TYPE_CHECKING:
    from manabot.backends.torch.learner import Learner
    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.training.loops.self_play import Counts, SelfPlay
    from manabot.training.state.policy_sources import AdmittedPolicy
    from manabot.training.state.training_setup import TrainingInputs


def learner_header(
    settings: SelfPlay, setup: AdmittedSetup | TrainingInputs | None, *, has_ema: bool
) -> dict[str, str]:
    key, value = (
        ("observation", settings.v11_observation)
        if settings.decisions is None
        else ("decisions", settings.decisions)
    )
    header = {
        "schema": "canonical-v1",
        "has_ema": json.dumps(has_ema),
        key: canonical_json(value.model_dump(mode="json")).decode(),
    }
    if setup is not None:
        header["inputs"] = canonical_json(setup_payload(setup)).decode()
    return header


# compatibility: remove in 0.4.0 (retire-v11-flat)
def record_decisions(header: dict[str, str]) -> None:
    """Rename a Scene header that recorded its decisions as `observation`."""
    if "observation" in header:
        decisions = DecisionSettings.for_scene(json.loads(header.pop("observation")))
        header["decisions"] = canonical_json(decisions.model_dump(mode="json")).decode()


def write_learner(
    path: Path,
    *,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    step: int,
    header: dict[str, str],
    buffers: Mapping[str, np.ndarray] | None = None,
) -> None:
    adam = state.adam_state(learner, step=step)
    arrays = {"adam/step": np.array(adam.step, dtype=np.int64)}
    if buffers is not None:
        arrays.update(checkpoint_buffer_arrays(buffers))
    for prefix, values in (
        ("raw", state.policy_arrays(learner.agent)),
        ("ema", state.policy_arrays(ema) if ema is not None else {}),
        ("adam/exp_avg", adam.exp_avg),
        ("adam/exp_avg_sq", adam.exp_avg_sq),
    ):
        arrays.update({f"{prefix}/{name}": value for name, value in values.items()})
    metadata = header | {"param_steps": canonical_json(adam.param_steps).decode()}
    with atomic_output(path) as output:
        output.writelines(safetensor_parts(arrays, metadata))


def export_learner_milestone(
    path: Path,
    *,
    raw_policy: Path,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    settings: SelfPlay,
    counts: Counts,
    setup: AdmittedSetup,
) -> None:
    """Publish a standalone fork point without the rolling save's game state."""
    if path.exists():
        return
    policy_record = read_safetensor_metadata(raw_policy)
    header = learner_header(settings, setup, has_ema=ema is not None) | {
        "kind": LEARNER_KIND,
        "learning": canonical_json(settings.learning.model_dump(mode="json")).decode(),
        "policy": canonical_json(policy_record).decode(),
        "source": policy_record["source"],
        "update": str(counts.updates),
    }
    if ema is not None:
        header["ema_updates"] = str(counts.ema_updates())
    if settings.scene is None:
        header["model"] = canonical_json(
            settings.v11_model.checkpoint_payload()
        ).decode()
    write_learner(
        path,
        learner=learner,
        ema=ema,
        step=counts.optimizer_updates,
        header=header,
        buffers=state.policy_buffers(learner.agent),
    )


@dataclass(frozen=True)
class LearnerArrays:
    raw: dict[str, np.ndarray]
    ema: dict[str, np.ndarray]
    adam: AdamState


def admit_learner_arrays(
    arrays: dict[str, np.ndarray],
    header: Mapping[str, str],
    shapes: Mapping[str, tuple[int, ...]],
    *,
    ema_shapes: Mapping[str, tuple[int, ...]],
    optimizer_updates: int | None = None,
) -> LearnerArrays:
    """Consume the decoded tensor map and validate it before any live mutation."""
    steps = json.loads(header["param_steps"])
    if not isinstance(steps, dict):
        raise ValueError("param_steps must be a map")
    step = arrays.pop("adam/step")
    if step.shape != () or step.dtype != np.int64:
        raise ValueError("adam/step: incompatible shape or dtype")

    def take(prefix: str) -> dict[str, np.ndarray]:
        return {
            key.removeprefix(prefix): arrays.pop(key)
            for key in list(arrays)
            if key.startswith(prefix)
        }

    raw, averaged = take("raw/"), take("ema/")
    adam = AdamState(int(step), steps, take("adam/exp_avg/"), take("adam/exp_avg_sq/"))
    if arrays:
        raise ValueError(f"unexpected tensor keys {sorted(arrays)}")
    admit_policy_arrays(raw, shapes)
    admit_policy_arrays(averaged, ema_shapes)
    admit_adam(
        adam, shapes, step=adam.step if optimizer_updates is None else optimizer_updates
    )
    return LearnerArrays(raw, averaged, adam)


class LearningFork(TypedDict):
    parent_learning: dict[str, object]
    changed: list[str]


@dataclass(frozen=True)
class AdmittedLearner:
    source: AdmittedPolicy
    checkpoint: PolicyCheckpoint | SceneCheckpoint
    ema: dict[str, np.ndarray]
    adam: AdamState
    learning: LearningFork
    ema_updates: int


def read_pretrained_learner(
    pretrained: AdmittedPolicy | None,
    *,
    settings: SelfPlay,
) -> AdmittedLearner | None:
    """Admit the parent before constructing the arm's policy and optimizer."""
    if pretrained is None or not pretrained.is_learner:
        return None
    mapping = TypeAdapter(dict[str, object])
    try:
        arrays, header = read_safetensors(pretrained.path)
        if header.get("kind") != LEARNER_KIND or header.get("schema") != "canonical-v1":
            raise ValueError("unsupported learner milestone format")
        if "policy" not in header:
            update = TypeAdapter(int).validate_json(header["update"])
            sibling = f"{update:08d}-raw.safetensors"
            raise ValueError(
                "this milestone predates policy records and cannot be bound to the "
                f"current catalog, so start from the sibling {sibling} "
                "with warmup_updates."
            )
        policy_metadata = TypeAdapter(dict[str, str]).validate_json(header["policy"])
        policy_record = decode_policy_record(policy_metadata)
        is_scene = scene_family(policy_record)
        if is_scene != (settings.scene is not None):
            saved, requested = ("Scene", "v11") if is_scene else ("v11", "Scene")
            raise ValueError(f"checkpoint uses {saved}; this run requires {requested}")
        observation: ObservationConfig | None = None
        if is_scene:
            record_decisions(header)
            decisions = DecisionSettings.model_validate_json(header["decisions"])
            if decisions != settings.decisions:
                raise ValueError("decision settings differ from the requested fork")
        else:
            observation = ObservationConfig.from_checkpoint(
                mapping.validate_json(header["observation"])
            )
            if observation != settings.observation:
                raise ValueError("observation config differs from the requested fork")
        inputs = TypeAdapter(AdmittedSetup).validate_json(header["inputs"])[
            "policy_input"
        ]
        parent_learning = mapping.validate_json(header["learning"])
        has_ema = TypeAdapter(bool).validate_json(header["has_ema"], strict=True)
        update = TypeAdapter(int).validate_json(header["update"], strict=True)
        # Milestones written before the key existed carry the EMA from update zero.
        ema_updates = (
            TypeAdapter(int).validate_json(header["ema_updates"], strict=True)
            if "ema_updates" in header
            else update
        )
        if not has_ema:
            ema_updates = 0
        if update < 0 or ema_updates < 0:
            raise ValueError("milestone update counts must be nonnegative")
        buffers = take_checkpoint_buffers(arrays)
        if is_scene and buffers:
            raise ValueError("Scene learner milestones cannot contain lookup buffers")
        if differing := differing_keys(inputs["buffers"], buffer_digests(buffers)):
            raise ValueError(
                "milestone lookup buffers differ from the recorded digests "
                f"({', '.join(differing)})"
            )
        shapes = {
            key.removeprefix("raw/"): value.shape
            for key, value in arrays.items()
            if key.startswith("raw/")
        }
        tensors = admit_learner_arrays(
            arrays, header, shapes, ema_shapes=shapes if has_ema else {}
        )
        # Only this fork owns the decoded EMA and moments. Move them through
        # the raw policy's catalog joins before restoring them.
        adam = tensors.adam
        checkpoint: PolicyCheckpoint | SceneCheckpoint
        if settings.scene is not None:
            checkpoint = scene_from_arrays(tensors.raw, policy_record)
            checkpoint.require_model(settings.scene)
            if checkpoint.space != settings.scene_space:
                raise ValueError("policy record differs from the learner settings")
            if inputs["readings"]:
                raise ValueError("input readings differ from the learner record")
            checkpoint.bind_rows(
                program_vocabulary(settings.scene.card_frames),
                tensors.ema,
                adam.exp_avg,
                adam.exp_avg_sq,
            )
        else:
            model = ModelConfig.from_checkpoint(mapping.validate_json(header["model"]))
            if model != settings.v11_model:
                differing = differing_keys(
                    model.model_dump(mode="json"),
                    settings.v11_model.model_dump(mode="json"),
                )
                raise ValueError(
                    "model settings differ from the requested fork "
                    f"({', '.join(differing)})"
                )
            written = policy_from_arrays(tensors.raw, buffers, policy_metadata)
            if written.model != model or written.space.config != observation:
                raise ValueError("policy record differs from the learner settings")
            if named_readings(written.readings) != inputs["readings"]:
                raise ValueError("input readings differ from the learner record")
            checkpoint = admit_checkpoint(written)
            for name, rows in checkpoint.row_bindings.items():
                if name in tensors.ema:
                    tensors.ema[name] = rows.weights(tensors.ema[name])
                if name in adam.exp_avg:
                    adam.exp_avg[name] = rows.moments(adam.exp_avg[name])
                    adam.exp_avg_sq[name] = rows.moments(adam.exp_avg_sq[name])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise learner_fork_error(pretrained, error) from error
    learning = LearningFork(
        parent_learning=parent_learning,
        changed=differing_keys(
            parent_learning, settings.learning.model_dump(mode="json")
        ),
    )
    return AdmittedLearner(
        pretrained, checkpoint, tensors.ema, adam, learning, ema_updates
    )


def restore_pretrained_learner(
    fork: AdmittedLearner | None,
    *,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    counts: Counts,
) -> LearningFork | None:
    """Install the admitted parent state, carrying the optimizer and EMA clocks."""
    if fork is None:
        return None
    # create() already installed the bound raw policy and copied it into EMA.
    # A parent without EMA therefore needs only its optimizer restored.
    try:
        shapes = state.parameter_shapes(learner.agent)
        if fork.ema:
            admit_policy_arrays(fork.ema, shapes)
        admit_adam(fork.adam, shapes, step=fork.adam.step)
        if ema is not None and fork.ema:
            state.load_policy_arrays(ema, fork.ema)
        state.load_adam(learner, fork.adam)
    except (KeyError, ValueError) as error:
        raise learner_fork_error(fork.source, error) from error
    counts.optimizer_updates = fork.adam.step
    if ema is not None and fork.ema and fork.ema_updates > 0:
        counts.ema_update_offset = fork.ema_updates
    return fork.learning


def learner_fork_error(pretrained: AdmittedPolicy, error: Exception) -> ValueError:
    reference = pretrained.reference
    return ValueError(
        f"SelfPlay.pretrained learner from run {reference['run']} "
        f"update {reference['update']}: {error}"
    )
