"""Torch thread, precision and device setup, and policy construction.

The composition root has already chosen the device; a missing one is refused,
never replaced by CPU.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict

import torch

from manabot.backends.torch import state
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.precision import apply_matmul_precision
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.observation import FACT_KINDS, ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy.checkpoint import memory_parameter, pretrained_memory_branch
from manabot.scene.checkpoint import SceneCheckpoint
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneSpace
from manabot.training.learning import Precision
from manabot.training.mps import mps_torch_error


def admit_execution(device: str) -> None:
    """Refuse an unavailable device before a run opens."""
    require_device(device)


def require_device(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; CPU fallback is forbidden")
    if device == "mps" and (error := mps_torch_error()) is not None:
        raise ValueError(error)
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable; CPU fallback is forbidden")


def configure(threads: int, precision: Precision, device: str) -> None:
    torch.set_num_threads(threads)
    apply_matmul_precision(precision)
    require_device(device)


def threads() -> int:
    return torch.get_num_threads()


def create_policy(
    space: ObservationSpace,
    config: ModelConfig,
    *,
    pretrained: ActorCritic | None = None,
) -> ActorCritic:
    """Construct float32 master weights. Collection and learning scope autocast."""
    model = ActorCritic(
        space,
        config,
        readings=pretrained.readings if pretrained is not None else None,
        fact_kinds=(
            FACT_KINDS
            if pretrained is None
            else pretrained.facts.kind.num_embeddings - 1
        ),
    )
    if pretrained is not None:
        weights = pretrained.state_dict()
        if any(not torch.isfinite(v).all() for v in weights.values()):
            raise ValueError("pretrained policy contains nonfinite tensors")
        cards = pretrained.semantic_cards
        if cards is not None and model.semantic_cards is not None:
            model.semantic_cards.resize_token_table(
                cards.token_embedding.num_embeddings, cards.tokens.shape
            )
        load_pretrained(model, weights, pretrained.config)
    return model


def create_scene_policy(
    space: SceneSpace,
    config: SceneConfig,
    *,
    pretrained: SceneCheckpoint | None = None,
) -> ScenePolicy:
    if pretrained is not None:
        pretrained.require_model(config)
        if pretrained.space != space:
            raise ValueError("pretrained Scene policy has another observation config")
    agent = ScenePolicy(**asdict(config), space=space)
    if pretrained is not None:
        state.load_policy_arrays(agent, pretrained.bound_parameters(agent.vocabulary))
        agent.world_binding = pretrained.world_binding
    return agent


def prepare_teacher(
    agent: ActorCritic,
    device: str,
    *,
    compile_forward: bool = True,
) -> ActorCritic:
    """Place a frozen kickstarting teacher on `device` and opt into CUDA compilation."""
    teacher = agent.to(device).eval()
    teacher._compile_forward = compile_forward and torch.device(device).type == "cuda"
    return teacher


@contextmanager
def scoped(threads: int, precision: Precision, device: str) -> Iterator[None]:
    require_device(device)
    previous_threads = torch.get_num_threads()
    previous_precision = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_num_threads(threads)
        apply_matmul_precision(precision)
        yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cudnn.allow_tf32 = previous_cudnn
        torch.set_num_threads(previous_threads)


@contextmanager
def preserve_rng(device: str) -> Iterator[None]:
    with torch.random.fork_rng(
        devices=[0] if device in {"cuda", "mps"} else [],
        device_type="mps" if device == "mps" else "cuda",
    ):
        yield


def load_pretrained(
    agent: ActorCritic, weights: dict[str, torch.Tensor], source: ModelConfig
) -> None:
    """Copy published weights into `agent` in place; strict unless a memory branch.

    A memory encoder started from a same-layout control keeps its newly
    initialized encoder, gates and projections. Every other tensor must come
    from the published policy, with its exact shape.
    """
    if not pretrained_memory_branch(
        source, agent.config, agent.observation_space.config
    ):
        agent.load_state_dict(weights, strict=True)
        return
    fresh = agent.state_dict()
    memory = {name for name in fresh if memory_parameter(name)}
    if set(fresh) - set(weights) != memory or set(weights) - set(fresh):
        raise ValueError(
            "pretrained copy would leave non-memory parameters unused or uninitialized"
        )
    agent.load_state_dict({**fresh, **weights}, strict=True)


def memory_metrics(device: str) -> dict[str, int]:
    if device == "cuda":
        return {"memory/peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated()}
    elif device == "mps":
        return {
            "memory/allocated_mps_bytes": torch.mps.current_allocated_memory(),
            "memory/driver_allocated_mps_bytes": torch.mps.driver_allocated_memory(),
        }
    return {}


def vram_peak_bytes(device: str) -> int | None:
    return torch.cuda.max_memory_reserved() if device == "cuda" else None


def reset_peak_memory(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
