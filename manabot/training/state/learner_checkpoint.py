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

from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.files import atomic_output
from manabot.infra.identity import canonical_json
from manabot.model.world import checkpoint_source
from manabot.policy.checkpoint import LEARNER_KIND, read_safetensors, safetensor_parts
from manabot.training.state.backend import require_continuation
from manabot.training.state.optimizer import AdamState, admit_adam, admit_policy_arrays
from manabot.training.state.training_setup import (
    AdmittedSetup,
    resume_buffers,
    setup_payload,
)

if TYPE_CHECKING:
    from manabot.policy.protocol import BackendPolicy
    from manabot.training.loops.self_play import Counts, SelfPlay
    from manabot.training.state.backend import (
        Continuation,
        SelfPlayBackend,
        SelfPlayLearner,
    )
    from manabot.training.state.policy_sources import AdmittedPolicy
    from manabot.training.state.training_setup import TrainingInputs


def learner_header(
    settings: SelfPlay, setup: AdmittedSetup | TrainingInputs | None, *, has_ema: bool
) -> dict[str, str]:
    header = {
        "schema": "canonical-v1",
        "has_ema": json.dumps(has_ema),
        "observation": canonical_json(
            settings.observation.model_dump(mode="json")
        ).decode(),
    }
    if setup is not None:
        header["inputs"] = canonical_json(setup_payload(setup)).decode()
    return header


def write_learner(
    path: Path,
    *,
    state: Continuation,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    step: int,
    header: dict[str, str],
) -> None:
    adam = state.adam_state(learner, step=step)
    arrays = {"adam/step": np.array(adam.step, dtype=np.int64)}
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
    state: Continuation,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    settings: SelfPlay,
    counts: Counts,
    setup: AdmittedSetup,
) -> None:
    """Publish a standalone fork point without the rolling save's game state."""
    if path.exists():
        return
    header = learner_header(settings, setup, has_ema=ema is not None) | {
        "kind": LEARNER_KIND,
        "model": canonical_json(settings.model.checkpoint_payload()).decode(),
        "learning": canonical_json(settings.learning.model_dump(mode="json")).decode(),
        "source": canonical_json(checkpoint_source()).decode(),
        "update": str(counts.updates),
    }
    write_learner(
        path,
        state=state,
        learner=learner,
        ema=ema,
        step=counts.optimizer_updates,
        header=header,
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


def load_learner_arrays(
    state: Continuation,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    arrays: LearnerArrays,
) -> int:
    """Install admitted weights and optimizer history in place."""
    state.load_policy_arrays(learner.agent, arrays.raw)
    if ema is not None:
        state.load_policy_arrays(ema, arrays.ema or arrays.raw)
    return state.load_adam(learner, arrays.adam)


class LearningFork(TypedDict):
    parent_learning: dict[str, object]
    changed: list[str]


def restore_pretrained_learner(
    pretrained: AdmittedPolicy | None,
    *,
    backend: SelfPlayBackend,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    settings: SelfPlay,
    setup: AdmittedSetup,
    counts: Counts,
) -> LearningFork | None:
    """Restore weights and Adam in place, carrying only the optimizer clock."""
    if pretrained is None or not pretrained.is_learner:
        return None
    path = pretrained.path
    state = require_continuation(backend)
    mapping = TypeAdapter(dict[str, object])
    try:
        arrays, header = read_safetensors(path)
        if header.get("kind") != LEARNER_KIND or header.get("schema") != "canonical-v1":
            raise ValueError("unsupported learner milestone format")
        model = ModelConfig.from_checkpoint(mapping.validate_json(header["model"]))
        if model != settings.model:
            parent_model = model.model_dump(mode="json")
            arm_model = settings.model.model_dump(mode="json")
            differing = sorted(
                key
                for key in parent_model.keys() | arm_model.keys()
                if parent_model.get(key) != arm_model.get(key)
            )
            raise ValueError(
                f"model settings differ from the requested fork ({', '.join(differing)})"
            )
        observation = ObservationConfig.from_checkpoint(
            mapping.validate_json(header["observation"])
        )
        if observation != settings.observation:
            raise ValueError("observation config differs from the requested fork")
        parent = TypeAdapter(AdmittedSetup).validate_json(header["inputs"])
        if parent["policy_input"]["readings"] != setup["policy_input"]["readings"]:
            raise ValueError("input readings differ from the requested fork")
        resume_buffers(
            parent["policy_input"]["buffers"], setup["policy_input"]["buffers"]
        )
        parent_learning = mapping.validate_json(header["learning"])
        has_ema = TypeAdapter(bool).validate_json(header["has_ema"], strict=True)
        shapes = state.parameter_shapes(learner.agent)
        tensors = admit_learner_arrays(
            arrays, header, shapes, ema_shapes=shapes if has_ema else {}
        )
    except (OSError, KeyError, ValueError) as error:
        reference = pretrained.reference
        raise ValueError(
            f"SelfPlay.pretrained learner from run {reference['run']} "
            f"update {reference['update']}: {error}"
        ) from error
    load_learner_arrays(state, learner, ema, tensors)
    counts.optimizer_updates = tensors.adam.step
    current = settings.learning.model_dump(mode="json")
    return LearningFork(
        parent_learning=parent_learning,
        changed=sorted(
            key
            for key in parent_learning.keys() | current.keys()
            if key not in parent_learning
            or key not in current
            or parent_learning[key] != current[key]
        ),
    )
