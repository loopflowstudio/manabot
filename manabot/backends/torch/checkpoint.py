"""Portable ActorCritic checkpoints: exact weights, world and input admission.

save_checkpoint records the model architecture, observation configuration and
explicit native matchup in the shared safetensors container. load_checkpoint
reads that container or a legacy PyTorch `.pt` file, choosing by
the file's bytes, verifies bindings before loading weights and returns an
eval-mode model. Optimizer/collector recovery belongs to training. Historical
serialized keys remain unchanged; these are not training snapshots.

`BACKEND` is the torch `manabot.policy.protocol.Backend`, NumPy in and out
beside the native torch API (see the protocol section below).
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
import importlib
from pathlib import Path
import tempfile
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, overload

from etude.train.records import CheckpointRecord
import numpy as np
import torch

from manabot.backends.torch import arrays, rl
from manabot.backends.torch.policy import ActorCritic, ObjectEncoder
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.belief.encoding import (
    BeliefCheckpointBinding,
    BeliefEncodingSchema,
)
from manabot.env.observation import ObservationSpace
from manabot.infra.artifacts import (
    StoredArtifact,
    fetch_etude_checkpoint,
    materialize_artifact,
)
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.interface import saved_readings
from manabot.model.world import (
    checkpoint_setups,
    checkpoint_source,
    validate_policy_input,
)
from manabot.policy.checkpoint import (
    NotAContainer,
    ParameterArrays,
    PolicyCheckpoint,
    UnsupportedPolicy,
    admit_checkpoint,
    canonical_name,
    checkpoint_metadata,
    from_torch_state,
    read_metadata,
    read_saved_container,
    restore_value_semantic,
    save_policy_checkpoint,
    torch_name,
    write_safetensors,
)
from manabot.policy.prepare import Tables
from manabot.policy.protocol import Precision
from manabot.scene.checkpoint import (
    SceneCheckpoint,
    SceneVocabulary,
    read_scene_checkpoint,
    rebind_embeddings,
    scene_architecture,
    scene_family,
)
from manabot.scene.rows import SceneSpace
import managym

__all__ = [
    "load_checkpoint",
    "save_checkpoint",
]

if TYPE_CHECKING:
    from manabot.backends.torch.learner import Learner


def load_etude_checkpoint(record_path: Path) -> tuple[ActorCritic, ObservationSpace]:
    """Admit the exact policy named by an Etude checkpoint record.

    Require digest and size before loading weights. Local SDK snapshots and S3/R2
    destinations share the same admission; neither names nor tags select a model.
    """
    record = CheckpointRecord.model_validate_json(record_path.read_bytes())
    with tempfile.TemporaryDirectory(prefix="manabot-policy-") as directory:
        return load_checkpoint(
            str(fetch_etude_checkpoint(record.artifact, Path(directory) / "policy.pt"))
        )


@overload
def load_checkpoint(
    path: str | StoredArtifact,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> tuple[ActorCritic, ObservationSpace]: ...


@overload
def load_checkpoint(
    path: str | StoredArtifact,
    *,
    include_belief_binding: Literal[True],
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> tuple[ActorCritic, ObservationSpace, BeliefCheckpointBinding | None]: ...


def load_checkpoint(
    path: str | StoredArtifact,
    *,
    include_belief_binding: bool = False,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> (
    tuple[ActorCritic, ObservationSpace]
    | tuple[ActorCritic, ObservationSpace, BeliefCheckpointBinding | None]
):
    """Load saved configuration and validate world/schema; verify S3 bytes before loading.

    A PyTorch `.pt` file (a zip archive) loads as written; any other file is
    read as the shared container. Raises `NotAContainer` for a file that is
    neither (a truncated download, say), `UnsupportedPolicy` for a
    configuration the container does not carry, and `UnsupportedPolicyInput`
    for a checkpoint of another policy input. `bucketed_shapes` and
    `live_tokens` select the forward's padding and attention layout (see
    `ActorCritic`); they are execution choices, not checkpoint fields.
    """

    if isinstance(path, StoredArtifact):
        path = str(materialize_artifact(path))
    checkpoint = read_policy(path)
    agent = restore_policy(
        checkpoint, bucketed_shapes=bucketed_shapes, live_tokens=live_tokens
    )
    if include_belief_binding:
        return agent, checkpoint.space, agent.belief_binding
    return agent, checkpoint.space


def read_policy(path: str) -> PolicyCheckpoint:
    """Read and bind either policy format without constructing a Torch module."""
    try:
        return admit_checkpoint(read_written(Path(path)))
    except NotAContainer as error:
        raise NotAContainer(
            f"{path} is neither a PyTorch checkpoint (a zip archive) nor a "
            "policy checkpoint container; it may be truncated or another kind of file"
        ) from error


def restore_policy(
    checkpoint: PolicyCheckpoint,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> ActorCritic:
    """Assemble an admitted checkpoint with its saved decision and value semantics."""
    agent = assemble(
        checkpoint, bucketed_shapes=bucketed_shapes, live_tokens=live_tokens
    )
    record = checkpoint.record()
    restore_value_semantic(agent, record.get("bc", {}).get("value_semantic"))
    world_binding = record["world_binding"]
    validate_policy_input(agent, world_binding)
    agent.world_binding = world_binding
    agent.belief_binding = (
        BeliefCheckpointBinding.from_checkpoint(record)
        if agent.belief_count_buckets > 0
        else None
    )
    agent.eval()
    return agent


def read_written(path: Path) -> PolicyCheckpoint:
    """The writer's tensors and metadata from either format, before admission."""
    if not _is_torch_file(path):
        return read_saved_container(path)
    record = torch.load(path, map_location="cpu", weights_only=True)
    config = record["hypers"]
    observation = ObservationConfig.from_checkpoint(config["observation_hypers"])
    model = ModelConfig.from_checkpoint(config["agent_hypers"])
    state = record["model_state_dict"]
    buffers = set(Tables.BUFFERS.values())
    return from_torch_state(
        model,
        observation,
        {name: tensor.detach().numpy() for name, tensor in state.items()},
        checkpoint_metadata(record),
        parameter_names=[name for name in state if name not in buffers],
        readings=saved_readings(record, ObservationSpace(observation)),
    )


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Metadata from either policy format; containers read only their header."""
    path = Path(path)
    if not _is_torch_file(path):
        return read_metadata(path)
    record = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(record, dict):
        raise ValueError("policy checkpoint requires a mapping")
    state = record.pop("model_state_dict", None)
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint holds no policy")
    record["parameter_count"] = sum(
        value.numel() for value in state.values() if isinstance(value, torch.Tensor)
    )
    # Old files have no explicit parameter order. Keep the stored state order
    # for the learning-state importer to filter against actual parameter names.
    record["parameter_names"] = list(state)
    return record


def _is_torch_file(path: Path) -> bool:
    """`torch.save` writes a zip archive; the container starts with its
    8-byte header length."""
    with path.open("rb") as file:
        return file.read(4) == b"PK\x03\x04"


def assemble(
    checkpoint: PolicyCheckpoint,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
    object_encoder: bool = False,
) -> ActorCritic:
    """An `ActorCritic` holding a container's parameters and buffers; binds
    no world (`load_checkpoint` validates the binding)."""
    policy_type = ObjectEncoder if object_encoder else ActorCritic
    agent = policy_type(
        checkpoint.space,
        checkpoint.model,
        readings=checkpoint.readings,
        fact_kinds=checkpoint.fact_kinds,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens,
    )
    cards = agent.semantic_cards
    if cards is not None and checkpoint.report is not None:
        weight = checkpoint.parameters["semantic_cards.token_embedding.weight"]
        if cards.token_embedding.num_embeddings != weight.shape[0]:
            cards.token_embedding = torch.nn.Embedding(
                weight.shape[0], checkpoint.model.hidden_dim
            )
        program_shape = checkpoint.buffers["semantic_cards.tokens"].shape
        if cards.tokens.shape != program_shape:
            cards.tokens = torch.empty(program_shape, dtype=torch.long)
    torch_names = {canonical_name(name): name for name in agent.state_dict()}
    arrays = {**checkpoint.parameters, **checkpoint.buffers}
    unknown = sorted(set(arrays) - set(torch_names))
    if unknown:
        raise ValueError(f"container tensors with no policy parameter: {unknown}")
    agent.load_state_dict(
        {
            torch_names[name]: torch.from_numpy(np.array(value))
            for name, value in arrays.items()
        }
    )
    return agent


def policy_arrays(agent: torch.nn.Module) -> dict[str, np.ndarray]:
    """Live master parameters in the portable layout."""
    parameters = {}
    for name, parameter in agent.named_parameters():
        if parameter.dtype != torch.float32:
            raise TypeError(
                f"parameter {name}: expected float32, got {parameter.dtype}"
            )
        parameters[canonical_name(name)] = parameter.detach().cpu().numpy()
    return parameters


def policy_buffers(agent: torch.nn.Module) -> dict[str, np.ndarray]:
    """Only persistent buffers participate in the saved input contract."""
    names = dict(agent.named_parameters())
    return {
        name: tensor.cpu().numpy()
        for name, tensor in agent.state_dict().items()
        if name not in names
    }


def save_checkpoint(
    agent: ActorCritic,
    obs_space: ObservationSpace,
    path: str | Path,
    *,
    player_configs: Sequence[managym.PlayerConfig] | None,
    extra: dict[str, Any] | None = None,
    belief_schema: BeliefEncodingSchema | None = None,
) -> None:
    """Save a portable policy with its explicit world, input and value semantics.

    Pass `player_configs` to record the exact setups in the binding. Passing
    `None` allows the policy to play any admitted deck.
    """
    save_policy_checkpoint(
        agent,
        obs_space,
        path,
        parameters=policy_arrays(agent),
        buffers=policy_buffers(agent),
        readings=agent.readings,
        architecture=agent.architecture_receipt(),
        player_configs=player_configs,
        extra=extra,
        belief_schema=belief_schema,
    )


def save_scene_policy(
    agent: ScenePolicy,
    space: SceneSpace,
    path: str | Path,
    *,
    player_configs: Sequence[managym.PlayerConfig] | None,
    extra: dict[str, Any] | None,
) -> None:
    """Write Scene parameters with the learning keys they were indexed by."""
    if space != agent.observation_space:
        raise ValueError("Scene checkpoint space differs from the policy's")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model = asdict(agent.config)
    parameters = policy_arrays(agent)
    record = {
        "policy_input": "scene",
        "source": checkpoint_source(),
        "architecture": scene_architecture(agent.config),
        "world_binding": (
            {"world_digest": managym.world_identity()["card_digest"]}
            if player_configs is None
            else {"setups": checkpoint_setups(player_configs)[0]}
        ),
        "hypers": {
            "agent_hypers": model,
            "observation_hypers": space.config.model_dump(
                exclude={"policy_input_version"}
            ),
            "train_hypers": {},
            "training_setup": {
                "mana_payment": [space.config.mana_payment] * 2,
                "mana_floats": [space.config.mana_floats] * 2,
                "skip_trivial": True,
            },
        },
        "global_step": 0,
        "writer_catalog": SceneVocabulary.from_vocabulary(
            agent.vocabulary
        ).model_dump(),
        "bc": extra or {},
    }
    write_safetensors(target, parameters, checkpoint_metadata(record))


def restore_scene_policy(checkpoint: SceneCheckpoint) -> ScenePolicy:
    agent = ScenePolicy(**asdict(checkpoint.model), space=checkpoint.space)
    saved = checkpoint.vocabulary
    current = SceneVocabulary.from_vocabulary(agent.vocabulary)
    if saved.columns != current.columns:
        raise UnsupportedPolicy("Scene checkpoint uses a different node layout")
    parameters = dict(checkpoint.parameters)
    for name, saved_keys, current_keys, reserved in (
        ("words.weight", saved.words, current.words, 0),
        ("cards.weight", saved.cards, current.cards, 1),
    ):
        parameters[name] = rebind_embeddings(
            saved_keys, current_keys, parameters[name], reserved=reserved
        )
    agent.load_state_dict(
        {
            torch_name(name): torch.from_numpy(value.copy())
            for name, value in parameters.items()
        }
    )
    agent.world_binding = checkpoint.world_binding
    agent.eval()
    return agent


class TorchBackend:
    name: Literal["torch"] = "torch"
    arrays = arrays
    rl = rl

    @staticmethod
    def configure_cpu_inference() -> None:
        torch.set_num_threads(1)

    @property
    def belief_fit(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.belief_fit")

    @property
    def learner(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.learner")

    @property
    def runtime(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.runtime")

    @staticmethod
    def save_policy(
        agent: ActorCritic | ScenePolicy,
        obs_space: ObservationSpace | SceneSpace,
        path: str | Path,
        *,
        player_configs: Sequence[managym.PlayerConfig] | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(agent, ScenePolicy) and isinstance(obs_space, SceneSpace):
            save_scene_policy(
                agent, obs_space, path, player_configs=player_configs, extra=extra
            )
        elif isinstance(agent, ActorCritic) and isinstance(obs_space, ObservationSpace):
            save_checkpoint(
                agent, obs_space, path, player_configs=player_configs, extra=extra
            )
        else:
            raise TypeError(
                "checkpoint policy and observation space belong to different families"
            )

    @property
    def state(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.state")

    @property
    def belief(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.belief")

    @property
    def deck_hypothesis(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.deck_hypothesis")

    @property
    def deck_hypothesis_fit(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.deck_hypothesis_fit")

    @property
    def hand_prediction(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.hand_prediction")

    @property
    def hand_prediction_fit(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.hand_prediction_fit")

    @property
    def collection(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.collection")

    @staticmethod
    @contextmanager
    def seeded_inference(seed: int, *, cpu_only: bool = False) -> Iterator[None]:
        with (
            torch.random.fork_rng(devices=[] if cpu_only else None),
            torch.inference_mode(),
        ):
            torch.manual_seed(seed)
            yield

    @property
    def rollout(self) -> ModuleType:
        return importlib.import_module("manabot.backends.torch.rollout")

    @staticmethod
    def load_policy(
        path: str | Path | PolicyCheckpoint,
        *,
        bucketed_shapes: bool = False,
        live_tokens: bool = False,
    ) -> tuple[ActorCritic, ObservationSpace] | tuple[ScenePolicy, SceneSpace]:
        if not isinstance(path, PolicyCheckpoint):
            target = Path(path)
            if not _is_torch_file(target):
                try:
                    record = read_metadata(target)
                except NotAContainer:
                    pass
                else:
                    if scene_family(record):
                        checkpoint = read_scene_checkpoint(target, record)
                        return restore_scene_policy(checkpoint), checkpoint.space
        checkpoint = (
            path if isinstance(path, PolicyCheckpoint) else read_policy(str(path))
        )
        agent = restore_policy(
            checkpoint, bucketed_shapes=bucketed_shapes, live_tokens=live_tokens
        )
        return agent, checkpoint.space

    read_policy = staticmethod(read_policy)

    metadata = staticmethod(load_metadata)

    @staticmethod
    def seed(seed: int, *, deterministic: bool | None = None) -> None:
        torch.manual_seed(seed)
        if deterministic is not None:
            torch.backends.cudnn.deterministic = deterministic

    def load(
        self,
        checkpoint: PolicyCheckpoint,
        *,
        device: str | None = None,
        precision: Precision | None = None,
        bucketed_shapes: bool = False,
        minibatch_rows: int = 1,
        execution_rows: int | None = None,
        bootstrap_rows: int | None = None,
    ) -> tuple[ActorCritic, "Learner"]:
        device = "cpu" if device is None else device
        self.runtime.require_device(torch.device(device).type)
        if precision is None:
            precision = "float32"
        agent = assemble(checkpoint, bucketed_shapes=bucketed_shapes)
        return agent, self.learner.Learner(
            agent,
            device,
            precision="bf16" if precision == "bfloat16" else precision,
            minibatch_rows=minibatch_rows,
            execution_rows=execution_rows,
            bootstrap_rows=bootstrap_rows,
        )

    def parameter_layout(self, canonical: ParameterArrays) -> dict[str, np.ndarray]:
        """Torch tensors have the canonical shapes under torch's own names."""
        return {
            torch_name(name): np.asarray(value) for name, value in canonical.items()
        }

    gradient_layout = parameter_layout


BACKEND = TorchBackend()
