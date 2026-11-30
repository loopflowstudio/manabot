"""Capture real Torch policy calls and learner inputs for backend comparisons.

`capture` runs one update of supplied self-play settings in an Etude run, retaining
the initial checkpoint, packed observation batches, selected targets and per-minibatch settings.
The instrumentation observes the production damped update at its readback
boundary. Hook frame access is confined here; readers use `backends.parity`.
Disk serialization is subtracted from the shared engine time, never counted as
engine work. Captures are execution evidence, not resumable training state.
"""

from collections.abc import Callable, Mapping, Sequence
import inspect
import json
from pathlib import Path
import platform
import shutil
import time
from typing import Any

from etude.train.tracking import TrainingRun
import numpy as np
import torch

from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.policy.captured_observations import pack_observation
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection, PolicyObservation
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops import self_play as execution
from manabot.training.loops.self_play import SelfPlay
from manabot.training.rollout.collection import Collector, RolloutBatch
from manabot.training.updates.health import CheckSet, MinibatchReadback
from manabot.training.updates.objective import Array
import managym


def capture(out: Path, settings: SelfPlay, run: TrainingRun) -> None:
    """Record one real damped update; restore hooks even when execution fails."""
    if not isinstance(settings.learning, DampedPolicyLearning):
        raise ValueError("backend capture requires damped-policy learning")
    out.mkdir(parents=True, exist_ok=False)
    (out / "collection").mkdir()
    (out / "learner").mkdir()
    (out / "settings.json").write_text(settings.model_dump_json(indent=2))

    calls: list[dict[str, Any]] = []
    minibatches: list[dict[str, Any]] = []
    collection_seconds = 0.0
    learner_decisions = 0
    recording_seconds = 0.0
    in_collection = False
    original_prepare = PolicyInference.prepare
    original_forward = ActorCritic.forward_distribution
    original_collect = execution.collect
    original_add = MinibatchReadback.add

    def prepare(
        self: PolicyInference, obs: PolicyObservation
    ) -> Prepared[torch.Tensor]:
        nonlocal recording_seconds
        if not in_collection:
            return original_prepare(self, obs)
        tick = time.perf_counter()
        prepared = original_prepare(self, obs)
        if not isinstance(obs, (ObservationSelection, managym.ObservationBatch)):
            raise ValueError("backend capture requires a native observation batch")
        calls.append(
            {
                "index": len(calls),
                "B": prepared.batch,
                "prepare": time.perf_counter() - tick,
                "forward": 0.0,
            }
        )
        recording_start = time.perf_counter()
        np.savez(
            out / "collection" / f"{len(calls) - 1:05d}.npz",
            **pack_observation(obs),
        )
        recording_seconds += time.perf_counter() - recording_start
        return prepared

    def forward(
        self: ActorCritic, obs: Prepared[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tick = time.perf_counter()
        result = original_forward(self, obs)
        if in_collection and calls:
            calls[-1]["forward"] += time.perf_counter() - tick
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
        frame = inspect.currentframe()
        assert frame is not None and frame.f_back is not None
        local = frame.f_back.f_locals
        assert frame.f_back.f_code.co_name == "update_damped_iteration"
        loss = metrics["loss"]
        assert isinstance(loss, torch.Tensor)
        count = len(local["rows_host"])
        learning = local["learning"]
        arrays = pack_observation(local["rows"].observation)
        arrays.update(
            actions=local["minibatch_actions"].detach().cpu().numpy(),
            advantages=local["minibatch_advantages"].detach().cpu().numpy(),
            value_targets=local["minibatch_targets"].detach().cpu().numpy(),
            reference=local["reference"].detach().cpu().numpy(),
            actor_mask=local["actor_mask"].detach().cpu().numpy(),
            behavior_logs=local["behavior_logs"].detach().cpu().numpy(),
        )
        np.savez(out / "learner" / f"{len(minibatches):03d}.npz", **arrays)
        minibatches.append(
            {
                "index": len(minibatches),
                "B": count,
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

    PolicyInference.prepare = prepare  # type: ignore[method-assign]
    ActorCritic.forward_distribution = forward  # type: ignore[method-assign]
    execution.collect = collect  # type: ignore[method-assign]
    MinibatchReadback.add = add  # type: ignore[method-assign]
    started = time.perf_counter()
    meta: dict[str, Any] = {
        "host_before": platform.platform(),
        "torch": torch.__version__,
    }
    try:
        execution.self_play(settings, run, updates=1)
    finally:
        PolicyInference.prepare = original_prepare  # type: ignore[method-assign]
        ActorCritic.forward_distribution = original_forward  # type: ignore[method-assign]
        execution.collect = original_collect  # type: ignore[method-assign]
        MinibatchReadback.add = original_add  # type: ignore[method-assign]
    initial = run.out / "policies" / "00000000-raw.safetensors"
    if not calls or not minibatches:
        raise RuntimeError("capture did not complete one update")
    shutil.copyfile(initial, out / "initial.pt")
    policy = sum(c["prepare"] + c["forward"] for c in calls)
    meta.update(
        status="completed",
        wall=time.perf_counter() - started,
        collection_wall=collection_seconds,
        collection_policy=policy,
        engine=collection_seconds - policy - recording_seconds,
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
