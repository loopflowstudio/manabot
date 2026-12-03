"""Portable self-play saves and learner milestones at completed updates.

Etude stages the files together. The learner header binds the counts, admitted
setup, live native games and private sampling state to one optimizer update.
Milestones carry the same policy and Adam tensors with the input contract for
starting a fresh run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from struct import error as StructError
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from etude.train.state import RestoredState
import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator

from manabot.belief.deck_hypothesis import BELIEF_CONTINUATION_FILES
from manabot.belief.hand_training import HAND_CONTINUATION_FILES
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.files import atomic_output
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.model.world import checkpoint_source
from manabot.policy.checkpoint import (
    LEARNER_KIND,
    read_safetensor_metadata,
    read_safetensors,
    safetensor_parts,
    write_safetensors,
)
from manabot.training.rollout.collection import (
    Collector,
    CollectorSnapshot,
    capture_collector,
)
from manabot.training.rollout.snapshots import RandomState
from manabot.training.state.optimizer import AdamState, admit_adam, admit_policy_arrays
from manabot.training.state.training_setup import (
    AdmittedSetup,
    TrainingInputs,
    admitted_setup,
    decode_inputs,
    resume_buffers,
    resume_readings,
    resume_setup,
    setup_payload,
)

if TYPE_CHECKING:
    from manabot.policy.protocol import BackendPolicy
    from manabot.training.loops.self_play import Counts, SelfPlay
    from manabot.training.state.backend import Continuation, SelfPlayLearner

LEARNER_FILE = "learner.safetensors"
SAMPLING_FILE = "sampling.safetensors"
HOST_FILE = "continuation.json"
# The learner header binds the save's other files by these digests.
DIGESTED_FILES = {
    "counts_sha256": "state.json counts",
    "continuation_sha256": HOST_FILE,
    "sampling_sha256": SAMPLING_FILE,
    "hand_belief_sha256": "hand belief files",
}


class HostContinuation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[2]
    collector: CollectorSnapshot
    minibatch_rng: dict[str, Any]
    python_rng: RandomState
    numpy_global_rng: tuple[Literal["MT19937"], list[int], int, int, float]

    @model_validator(mode="after")
    def validate_generators(self) -> "HostContinuation":
        # Check admission on isolated generators before restoring any live state.
        random.Random(0).setstate(self.python_rng)
        _, keys, position, gaussian, _ = self.numpy_global_rng
        if len(keys) != 624 or not 0 <= position <= 624 or gaussian not in (0, 1):
            raise ValueError("invalid NumPy global RNG state")
        if any(not 0 <= key < 2**32 for key in keys):
            raise ValueError("invalid NumPy global RNG key")
        probe = np.random.default_rng(0)
        probe.bit_generator.state = self.minibatch_rng
        if self.collector.opponent_rng is not None:
            probe.bit_generator.state = self.collector.opponent_rng
        return self


def host_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_host(folder: Path, host: HostContinuation) -> str:
    """Stage the host state and return the digest of the exact bytes written."""
    payload = host.model_dump_json().encode()
    (folder / HOST_FILE).write_bytes(payload)
    return host_sha256(payload)


def read_host(folder: Path) -> bytes:
    """Read the exact host bytes for digest verification before decoding."""
    path = folder / HOST_FILE
    if not path.is_file():
        raise ValueError(f"missing {HOST_FILE}")
    return path.read_bytes()


def capture_host(collector: Collector, rng: np.random.Generator) -> HostContinuation:
    name, keys, position, gaussian, cached = np.random.get_state()
    return HostContinuation(
        schema_version=2,
        collector=capture_collector(collector),
        minibatch_rng=rng.bit_generator.state,
        python_rng=random.getstate(),
        numpy_global_rng=(name, keys.tolist(), position, gaussian, cached),
    )


def restore_host_rng(host: HostContinuation, rng: np.random.Generator) -> None:
    rng.bit_generator.state = host.minibatch_rng
    random.setstate(host.python_rng)
    name, keys, position, gaussian, cached = host.numpy_global_rng
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached)
    )


@dataclass(frozen=True)
class RestoredContinuation:
    folder: Path
    host: HostContinuation
    sampling: dict[str, np.ndarray] | None = None
    sampling_reseeded: bool = False
    adam_steps_aligned: int = 0


def continuation_header(
    settings: SelfPlay,
    *,
    counts_digest: str,
    has_ema: bool,
    host_digest: str,
    sampling_path: Path,
    setup: AdmittedSetup | TrainingInputs | None,
) -> dict[str, str]:
    header = {
        "schema": "canonical-v1",
        "precision": settings.precision,
        "has_ema": json.dumps(has_ema),
        "observation": canonical_json(
            settings.observation.model_dump(mode="json")
        ).decode(),
        "counts_sha256": counts_digest,
        "continuation_sha256": host_digest,
        "sampling_sha256": file_sha256(sampling_path),
    }
    if setup is not None:
        header["inputs"] = canonical_json(setup_payload(setup)).decode()
    if settings.hand_belief is not None:
        digests = {}
        for name in HAND_CONTINUATION_FILES:
            path = sampling_path.with_name(name)
            if not path.is_file():
                raise ValueError(f"missing {name}")
            digests[name] = file_sha256(path)
        header["hand_belief_sha256"] = canonical_json(digests).decode()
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
    with atomic_output(path) as output:
        output.writelines(
            safetensor_parts(
                arrays,
                header
                | {
                    "param_steps": canonical_json(adam.param_steps).decode(),
                },
            )
        )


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
    header = {"kind": LEARNER_KIND, "schema": "canonical-v1"}
    header.update(
        {
            key: canonical_json(value).decode()
            for key, value in {
                "model": settings.model.checkpoint_payload(),
                "observation": settings.observation.model_dump(mode="json"),
                "learning": settings.learning.model_dump(mode="json"),
                "inputs": setup_payload(setup),
                "has_ema": ema is not None,
                "source": checkpoint_source(),
                "update": counts.updates,
            }.items()
        }
    )
    write_learner(
        path,
        state=state,
        learner=learner,
        ema=ema,
        step=counts.optimizer_updates,
        header=header,
    )


def export_continuation(
    folder: Path,
    *,
    state: Continuation,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    counts: Counts,
    settings: SelfPlay,
    collector: Collector,
    rng: np.random.Generator,
    setup: AdmittedSetup,
) -> None:
    host_digest = write_host(folder, capture_host(collector, rng))
    sampling = folder / SAMPLING_FILE
    write_safetensors(sampling, state.sampling_state(collector.numerics), {})
    write_learner(
        folder / LEARNER_FILE,
        state=state,
        learner=learner,
        ema=ema,
        step=counts.optimizer_updates,
        header=continuation_header(
            settings,
            counts_digest=canonical_sha256(counts.model_dump(mode="json")),
            has_ema=ema is not None,
            host_digest=host_digest,
            sampling_path=sampling,
            setup=setup,
        )
        | {
            "sampling_domain": state.sampling_domain(collector.numerics.device_name),
        },
    )


def read_tensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    try:
        return read_safetensors(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error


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
    path: Path,
    *,
    state: Continuation,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    settings: SelfPlay,
    setup: AdmittedSetup,
    counts: Counts,
) -> LearningFork:
    """Restore weights and Adam in place, carrying only the optimizer clock."""
    arrays, header = read_tensors(path)
    mapping = TypeAdapter(dict[str, object])
    try:
        if header.get("kind") != LEARNER_KIND or header.get("schema") != "canonical-v1":
            raise ValueError("unsupported learner milestone format")
        model = ModelConfig.from_checkpoint(mapping.validate_json(header["model"]))
        if model != settings.model:
            raise ValueError("model settings differ from the requested fork")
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
    except (KeyError, ValueError) as error:
        raise ValueError(f"pretrained learner {path.name}: {error}") from error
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


def admit_save_format(saved: RestoredState) -> None:
    """Refuse pre-portable saves before model or reading admission."""
    if (saved.path / "training.safetensors").exists():
        raise ValueError("training.safetensors: unsupported pre-portable MLX save")
    if "learner" in saved.record.files or (saved.path / "learner.pt").exists():
        raise ValueError(
            "state.json: this save holds learner.pt, written before portable saves; "
            "resume it with manabot 0.2.5, or start a new run warm-started from "
            "the run's published policy"
        )


def continuation_inputs(
    header: Mapping[str, str], digest: object
) -> AdmittedSetup | TrainingInputs | None:
    """Decode the setup after checking the digest recorded by Etude."""
    payload = header.get("inputs")
    # compatibility: remove in 0.4.0 (implicit training saves)
    if payload is None and digest is None:
        return None
    if (
        not isinstance(payload, str)
        or hashlib.sha256(payload.encode()).hexdigest() != digest
    ):
        raise ValueError(f"{LEARNER_FILE}: saved inputs differ from inputs_sha256")
    return decode_inputs(TypeAdapter(dict[str, object]).validate_json(payload))


def saved_training_inputs(
    saved: RestoredState,
) -> AdmittedSetup | TrainingInputs | None:
    """Read the selected save's input references before constructing the learner."""
    admit_save_format(saved)
    try:
        header = read_safetensor_metadata(saved.path / LEARNER_FILE)
    except (OSError, ValueError, StructError) as error:
        raise ValueError(f"{LEARNER_FILE}: {error}") from error
    return continuation_inputs(header, (saved.record.extra or {}).get("inputs_sha256"))


def resume_observation(saved: ObservationConfig, current: ObservationConfig) -> None:
    if saved != current:
        raise ValueError(f"{LEARNER_FILE}: saved observation config differs")


def restore_continuation(
    saved: RestoredState,
    *,
    state: Continuation,
    learner: SelfPlayLearner,
    ema: BackendPolicy | None,
    counts: Counts,
    settings: SelfPlay,
    setup: AdmittedSetup | None = None,
) -> RestoredContinuation:
    """Validate the entire snapshot before copying into the live policies and Adam."""
    folder, record = saved.path, saved.record
    if record.at.get("updates") != counts.updates:
        raise ValueError("state.json: updates differs from the saved counts")
    files = record.files
    # Etude decodes extra into Counts before the callback. Check the recorded
    # payload as well, so defaults or ignored fields cannot mask a damaged file.
    if record.extra is None:
        raise ValueError("state.json: missing saved counts")
    counts_digest = canonical_sha256(record.extra)
    decoded_counts = counts.model_dump(mode="json")
    # compatibility: remove in 0.4.0 (implicit training saves)
    if "readings" in record.extra and counts.readings is None:
        # The older encoder wrote an explicit null for missing readings.
        decoded_counts["readings"] = None
    if counts_digest != canonical_sha256(decoded_counts):
        raise ValueError("state.json: counts_sha256 differs from the decoded counts")
    expected_files = {name: name for name in (LEARNER_FILE, SAMPLING_FILE, HOST_FILE)}
    if settings.deck_belief is not None:
        for name in BELIEF_CONTINUATION_FILES:
            expected_files[name] = name
    if settings.hand_belief is not None:
        expected_files.update({name: name for name in HAND_CONTINUATION_FILES})
    if files != expected_files:
        raise ValueError(f"state.json: expected files {expected_files}, got {files}")
    arrays, header = read_tensors(folder / LEARNER_FILE)
    saved_inputs = continuation_inputs(header, counts.inputs_sha256)
    if setup is None:
        setup = admitted_setup(settings, learner.agent, state, saved_inputs)
    if saved_inputs is not None:
        resume_setup(saved_inputs, setup, learner.agent.observation_space)
    host_bytes = read_host(folder)
    sampling_path = folder / SAMPLING_FILE
    if not sampling_path.is_file():
        raise ValueError(f"missing {SAMPLING_FILE}")
    domain = header.get("sampling_domain", "")
    if domain not in {"mlx", "torch:cpu", "torch:mps", "torch:cuda"}:
        raise ValueError(f"{LEARNER_FILE}: invalid sampling_domain {domain!r}")
    expected_header = continuation_header(
        settings,
        counts_digest=counts_digest,
        has_ema=ema is not None,
        host_digest=host_sha256(host_bytes),
        sampling_path=sampling_path,
        setup=saved_inputs,
    )
    expected_keys = expected_header.keys() | {"sampling_domain", "param_steps"}
    # compatibility: remove in 0.4.0 (implicit training saves)
    legacy_input = saved_inputs is None or "collection" not in saved_inputs
    if legacy_input:
        expected_keys.add("buffers")
    if differing := header.keys() ^ expected_keys:
        raise ValueError(
            f"{LEARNER_FILE}: incompatible header keys {sorted(differing)}"
        )
    for key, value in expected_header.items():
        if header[key] == value:
            continue
        if key in DIGESTED_FILES:
            raise ValueError(
                f"{DIGESTED_FILES[key]} differs from the {key} that "
                f"{LEARNER_FILE} recorded; the save is damaged or mixed"
            )
        # compatibility: remove in 0.4.0 (implicit training saves)
        if key == "observation":
            try:
                previous = ObservationConfig.from_checkpoint(json.loads(header[key]))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{LEARNER_FILE}: saved observation config differs"
                ) from error
            resume_observation(previous, settings.observation)
            continue
        raise ValueError(
            f"{LEARNER_FILE}: saved {key} {header[key]!r}, this run {value!r}"
        )
    try:
        if counts.model is None:
            raise ValueError("state.json: missing saved model")
        tensors = admit_learner_arrays(
            arrays,
            header,
            state.parameter_shapes(learner.agent),
            ema_shapes=state.parameter_shapes(ema) if ema is not None else {},
            optimizer_updates=counts.optimizer_updates,
        )
    except (KeyError, ValueError) as error:
        raise ValueError(f"{LEARNER_FILE}: {error}") from error
    # compatibility: remove in 0.4.0 (implicit training saves)
    if legacy_input:
        policy_input = setup["policy_input"]
        resume_readings(
            counts.readings,
            policy_input["readings"],
            learner.agent.observation_space,
            updates=counts.updates,
        )
        buffers = TypeAdapter(dict[str, object]).validate_json(header["buffers"])
        resume_buffers(buffers, policy_input["buffers"])
    try:
        host = HostContinuation.model_validate_json(host_bytes)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{HOST_FILE}: {error}") from error
    reseeded = domain != state.sampling_domain(settings.device)
    sampling = None
    if not reseeded:
        sampling, _ = read_tensors(sampling_path)
        state.validate_sampling(settings.device, sampling)
    aligned = load_learner_arrays(state, learner, ema, tensors)
    return RestoredContinuation(folder, host, sampling, reseeded, aligned)
