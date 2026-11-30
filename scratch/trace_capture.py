"""Trace the first CPU forward that fails an exact capture replay."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from experiments import eval_precision_profile as experiment
from manabot.backends.torch.arrays import array_fields
from manabot.backends.torch.policy import ActorCritic
from manabot.eval import agent_loader


class Trace(TorchDispatchMode):
    def __init__(self, reference: "Trace | None" = None) -> None:
        self.steps: list[tuple[object, list[torch.Tensor]]] = []
        self.reference = reference
        self.index = 0
        self.differs = False

    def __torch_dispatch__(
        self,
        func: Any,
        types: object,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        output = func(*args, **(kwargs or {}))
        tensors = [x for x in tree_flatten(output)[0] if isinstance(x, torch.Tensor)]
        if self.reference is None:
            self.steps.append((func, [tensor.clone() for tensor in tensors]))
        elif not self.differs:
            old_op, old_tensors = self.reference.steps[self.index]
            if old_op != func or not all(
                torch.equal(x, y) for x, y in zip(tensors, old_tensors, strict=True)
            ):
                inputs = [
                    (tuple(x.shape), tuple(x.stride()), x.data_ptr() % 64)
                    for x in tree_flatten((args, kwargs))[0]
                    if isinstance(x, torch.Tensor)
                ]
                print("CPU TRACE", self.index, old_op, func, inputs, flush=True)
                self.differs = True
        self.index += 1
        return output


def trace_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    arena: ActorCritic | None = None
    originals: list[tuple[experiment.HostBatch, np.ndarray] | None] = []
    captured = experiment.play_pairings
    load_policy = agent_loader.load_torch_policy
    replay_call = experiment.run_call
    replay_index = 0

    @wraps(load_policy)
    def load(*args: Any, **kwargs: Any) -> ActorCritic:
        nonlocal arena
        policy = load_policy(*args, **kwargs)
        arena = policy
        return policy

    @wraps(captured)
    def capture(*args: Any, observe_forward: Callable[..., None], **kwargs: Any) -> Any:
        def record(batch: experiment.HostBatch, *rest: Any) -> None:
            originals.append((batch, rest[2]) if batch.batch == 3 else None)
            observe_forward(batch, *rest)

        return captured(*args, observe_forward=record, **kwargs)

    @wraps(replay_call)
    def replay(
        policy: ActorCritic, batch: experiment.HostBatch, *args: Any, **kwargs: Any
    ) -> Any:
        nonlocal replay_index
        result = replay_call(policy, batch, *args, **kwargs)
        if replay_index < len(originals):
            entry = originals[replay_index]
            replay_index += 1
            if entry is not None:
                original, arena_logits = entry
                assert arena is not None
                left = array_fields(original, np.ndarray)
                right = array_fields(batch, np.ndarray)
                assert left.keys() == right.keys()
                for key in left:
                    np.testing.assert_array_equal(left[key], right[key], err_msg=key)
                native, _ = replay_call(policy, original, *args, **kwargs)
                warmed, _ = replay_call(arena, batch, *args, **kwargs)
                if any(
                    not np.array_equal(result[0], logits)
                    for logits in (native, warmed, arena_logits)
                ):
                    print(
                        "CPU CAPTURE",
                        torch.backends.cpu.get_cpu_capability(),
                        replay_index,
                        "different storage",
                        not np.array_equal(native, result[0]),
                        "different model",
                        not np.array_equal(warmed, result[0]),
                        "different original logits",
                        not np.array_equal(arena_logits, result[0]),
                        flush=True,
                    )
                    trace = Trace()
                    with trace:
                        replay_call(policy, batch, *args, **kwargs)
                    with Trace(trace):
                        replay_call(policy, original, *args, **kwargs)
                    with Trace(trace):
                        replay_call(arena, batch, *args, **kwargs)
        return result

    monkeypatch.setattr(agent_loader, "load_torch_policy", load)
    monkeypatch.setattr(experiment, "play_pairings", capture)
    monkeypatch.setattr(experiment, "run_call", replay)
