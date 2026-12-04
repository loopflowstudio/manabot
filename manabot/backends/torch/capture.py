"""Record and replay the inputs to a real Torch damped-policy update.

The capture retains the initial checkpoint, packed observations, targets and
coefficients. Instrumentation observes the production forward and readback,
excluding serialization from measured engine time.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import platform
import shutil
import time
from typing import Any, TypedDict
from unittest.mock import patch

from etude.train.tracking import TrainingRun
import numpy as np
import torch

from manabot.backends.torch.arrays import to_numpy
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ObservationConfig
from manabot.policy.captured_observations import pack_observation, unpack_observation
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection, PolicyObservation
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops import self_play as execution
from manabot.training.loops.self_play import SelfPlay
from manabot.training.rollout.collection import Collector, RolloutBatch
from manabot.training.updates.health import CheckSet, MinibatchReadback
from manabot.training.updates.objective import Array


@dataclass(frozen=True)
class Targets:
    """Constants of one minibatch: sampled actions [B], advantages [B], value
    targets [B] or loss/draw/win mixtures [B,3], actor-selected rows [B],
    behavior log-likelihoods [B,A] (-inf off support) and reference probabilities [B,A]."""

    actions: np.ndarray
    advantages: np.ndarray
    value_targets: np.ndarray
    actor_mask: np.ndarray
    behavior_logs: np.ndarray
    reference: np.ndarray


@dataclass(frozen=True)
class Settings:
    """The damped update's coefficients for one minibatch."""

    learning_rate: float
    clip: float
    collection_kl: float
    tau: float
    max_grad_norm: float
    reference_forward_kl: float = 0.0
    logit_z_loss: float = 0.0


class CollectionCall(TypedDict):
    index: int
    source_call: int
    B: int
    prepare: float
    forward: float


def capture(
    out: Path,
    settings: SelfPlay,
    run: TrainingRun,
    *,
    collection_indices: tuple[int, ...] | None = None,
    learner_count: int | None = None,
) -> None:
    """Record selected inputs from one damped update and time the entire collection."""
    learning = settings.learning
    if not isinstance(learning, DampedPolicyLearning):
        raise ValueError("backend capture requires damped-policy learning")
    out.mkdir(parents=True, exist_ok=False)
    (out / "collection").mkdir()
    (out / "learner").mkdir()
    (out / "settings.json").write_text(settings.model_dump_json(indent=2))

    calls: list[CollectionCall] = []
    minibatches: list[dict[str, Any]] = []
    collection_seconds = 0.0
    collection_policy = 0.0
    learner_decisions = 0
    recording_seconds = 0.0
    in_collection = False
    collection_index = -1
    original_prepare = PolicyInference.prepare
    original_forward = ActorCritic.forward_distribution
    original_collect = execution.collect
    original_add = MinibatchReadback.add

    def prepare(
        self: PolicyInference, obs: PolicyObservation
    ) -> Prepared[torch.Tensor]:
        nonlocal recording_seconds, collection_policy, collection_index
        if not in_collection:
            return original_prepare(self, obs)
        collection_index += 1
        tick = time.perf_counter()
        prepared = original_prepare(self, obs)
        elapsed = time.perf_counter() - tick
        collection_policy += elapsed
        if (
            collection_indices is not None
            and collection_index not in collection_indices
        ):
            return prepared
        index = len(calls)
        calls.append(
            {
                "index": index,
                "source_call": collection_index,
                "B": prepared.batch,
                "prepare": elapsed,
                "forward": 0.0,
            }
        )
        recording_start = time.perf_counter()
        np.savez(
            out / "collection" / f"{index:05d}.npz",
            **pack_observation(obs),
        )
        recording_seconds += time.perf_counter() - recording_start
        return prepared

    def forward(
        self: ActorCritic, obs: Prepared[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal collection_policy
        tick = time.perf_counter()
        result = original_forward(self, obs)
        if in_collection:
            elapsed = time.perf_counter() - tick
            collection_policy += elapsed
            if calls and calls[-1]["source_call"] == collection_index:
                calls[-1]["forward"] += elapsed
        return result

    def collect(self: Collector, *args: Any, **kwargs: Any) -> RolloutBatch:
        nonlocal in_collection, collection_seconds, learner_decisions
        in_collection = True
        tick = time.perf_counter()
        try:
            batch = original_collect(self, *args, **kwargs)
            learner_decisions = int(batch.actions.size)
        finally:
            in_collection = False
            collection_seconds = time.perf_counter() - tick
        return batch

    def add(
        self: MinibatchReadback,
        checks: Sequence[CheckSet],
        evidence: Callable[[], Mapping[str, Array]],
        metrics: dict[str, Array],
        *,
        row_metrics: dict[str, Array],
        row_weight: float,
    ) -> None:
        original_add(
            self,
            checks,
            evidence,
            metrics,
            row_metrics=row_metrics,
            row_weight=row_weight,
        )
        if learner_count is not None and len(minibatches) >= learner_count:
            return
        frame = inspect.currentframe()
        assert frame is not None and frame.f_back is not None
        local = frame.f_back.f_locals
        assert frame.f_back.f_code.co_name == "update_damped_iteration"
        loss = metrics["loss"]
        assert isinstance(loss, torch.Tensor)
        arrays = pack_observation(local["rows"].observation)
        arrays.update(
            actions=to_numpy(local["minibatch_actions"]),
            advantages=to_numpy(local["minibatch_advantages"]),
            value_targets=to_numpy(local["minibatch_targets"]),
            reference=to_numpy(local["reference"]),
            actor_mask=to_numpy(local["actor_mask"]),
            behavior_logs=to_numpy(local["behavior_logs"]),
        )
        np.savez(out / "learner" / f"{len(minibatches):03d}.npz", **arrays)
        minibatches.append(
            {
                "index": len(minibatches),
                "B": len(arrays["actions"]),
                "loss": float(loss.detach()),
                "iteration": int(local["iteration"]),
                "learning_rate": float(local["rate"]),
                "tau": float(local["tau"]),
                "clip": learning.clip,
                "collection_kl": learning.collection_kl,
                "reference_forward_kl": learning.reference_forward_kl,
                **learning.model_dump(include={"logit_z_loss"}),
                "reference": learning.reference,
                "max_grad_norm": learning.max_grad_norm,
                "time": time.perf_counter(),
            }
        )
        del local, frame

    started = time.perf_counter()
    meta: dict[str, Any] = {
        "host_before": platform.platform(),
        "torch": torch.__version__,
    }
    with (
        patch.object(PolicyInference, "prepare", prepare),
        patch.object(ActorCritic, "forward_distribution", forward),
        patch.object(execution, "collect", collect),
        patch.object(MinibatchReadback, "add", add),
    ):
        execution.self_play(settings, run, updates=1)
    if collection_indices is not None:
        missing = set(collection_indices).difference(
            call["source_call"] for call in calls
        )
        if missing:
            raise ValueError(
                f"capture did not reach collection calls {sorted(missing)}"
            )
    initial = run.out / "policies" / "00000000-raw.safetensors"
    if not calls or not minibatches:
        raise RuntimeError("capture did not complete one update")
    shutil.copyfile(initial, out / "initial.pt")
    meta.update(
        status="completed",
        wall=time.perf_counter() - started,
        collection_wall=collection_seconds,
        collection_policy=collection_policy,
        engine=collection_seconds - collection_policy - recording_seconds,
        recording_seconds=recording_seconds,
        learner_decisions=learner_decisions,
        calls=len(calls),
        minibatches=len(minibatches),
        host_after=platform.platform(),
    )
    (out / "calls.json").write_text(json.dumps(calls, indent=1))
    (out / "minibatches.json").write_text(json.dumps(minibatches, indent=1))
    (out / "capture.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


def minibatches(
    capture: Path, count: int | None, *, space: ObservationSpace | None = None
) -> Iterator[tuple[ObservationSelection, Targets, Settings, dict[str, Any]]]:
    """Captured learner minibatches as (observation, targets, settings, meta)."""
    if space is None:
        config = json.loads((capture / "settings.json").read_text())["observation"]
        space = ObservationSpace(ObservationConfig.from_checkpoint(config))
    rows = json.loads((capture / "minibatches.json").read_text())
    for row in rows[:count]:
        with np.load(
            capture / "learner" / f"{row['index']:03d}.npz", allow_pickle=False
        ) as arrays:
            obs = unpack_observation(arrays, space)
            targets = Targets(
                actions=arrays["actions"],
                advantages=arrays["advantages"],
                value_targets=arrays["value_targets"],
                actor_mask=arrays["actor_mask"],
                behavior_logs=arrays["behavior_logs"],
                reference=arrays["reference"],
            )
        settings = Settings(
            learning_rate=row["learning_rate"],
            clip=row["clip"],
            collection_kl=row["collection_kl"],
            tau=row["tau"],
            reference_forward_kl=row.get("reference_forward_kl", 0.0),
            logit_z_loss=row.get("logit_z_loss", 0.0),
            max_grad_norm=row["max_grad_norm"],
        )
        yield obs, targets, settings, row
