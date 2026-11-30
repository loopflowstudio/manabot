"""Torch collection numerics: frozen forwards and the collector's private RNG.

The same generator samples both learning rows and current-self opponents.
Scopes retain the established inference preparation and forward modes.
"""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import cast

import numpy as np
import torch

from manabot.backends.torch.arrays import (
    array_fields,
    device_of,
    on_device,
    readback,
    to_numpy,
)
from manabot.backends.torch.learner import forward_precision
from manabot.backends.torch.policy import (
    ActorCritic,
    PolicyInference,
    collection_memory,
    move_inference_prepared,
    prepare_inference_host,
)
from manabot.backends.torch.rl import (
    NumericalError,
    action_logs,
    expected_outcome,
    normalize_policy_logs,
    outcome_probabilities,
    policy_logs,
    require,
)
from manabot.backends.torch.rollout import check_packed, packing_mask
from manabot.backends.torch.runtime import supports_collection_pipeline
from manabot.infra.profiler import Profiler
from manabot.policy.collection_memory import CollectionMemory
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.policy.spans import ObservationSelection, PolicyObservation
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import (
    InferredChunk,
    SampledRows,
    prepared_chunks,
)
from manabot.training.rollout.selection_data import SelectionDraw

__all__ = [
    "CollectionSession",
]


class CollectionSession:
    packing_mask = staticmethod(packing_mask)
    check_packed = staticmethod(check_packed)

    def __init__(
        self, *, device: str, seed: int, precision: Precision = "float32"
    ) -> None:
        self.device = torch.device(device)
        self.precision = precision
        self.rng = torch.Generator(device=self.device).manual_seed(seed + 1)

    @property
    def device_name(self) -> str:
        return str(self.device)

    @property
    def _supports_pipeline(self) -> bool:
        return supports_collection_pipeline(self.device)

    def snapshot_rng(self) -> torch.Tensor:
        return self.rng.get_state().clone()

    def restore_rng(self, state: object) -> None:
        if not isinstance(state, torch.Tensor):
            raise ValueError("expected Torch generator state")
        self.rng.set_state(state)

    @contextmanager
    def scope(self, agent: BackendPolicy) -> Iterator["CollectionScope"]:
        policy = cast(ActorCritic, agent)
        inference = PolicyInference(policy)
        if inference.device.type != self.device.type or (
            self.device.index is not None
            and inference.device.index != self.device.index
        ):
            raise ValueError("collector and inference policy devices differ")
        with ExitStack() as stack:
            # Keep the cached catalog in the same precision as collection forwards.
            with forward_precision(self.precision, self.device):
                stack.enter_context(inference)
            second_cohort_memory = collection_memory()
            stack.callback(second_cohort_memory.clear)
            yield CollectionScope(self, policy, inference, second_cohort_memory)


@dataclass(frozen=True)
class ForwardRows:
    logs: torch.Tensor
    values: torch.Tensor
    outcomes: torch.Tensor | None
    health: torch.Tensor
    needs: np.ndarray | None


class CollectionScope:
    def __init__(
        self,
        session: CollectionSession,
        agent: ActorCritic,
        inference: PolicyInference,
        second_cohort_memory: CollectionMemory[torch.Tensor],
    ) -> None:
        self.session, self.agent, self.inference = session, agent, inference
        # The producer reads cache roots while the other cohort's forward may
        # advance its own cache. Even identical early prefixes have separate lives.
        self._cohort_memory = (inference.memory, second_cohort_memory)

    def opponent_actions(
        self,
        observation: ObservationSelection,
        *,
        execution_rows: int | None = None,
    ) -> np.ndarray:
        return self.sample(
            observation, Profiler(), execution_rows=execution_rows
        ).actions

    @staticmethod
    def _policy_logs(logits: torch.Tensor, obs: Prepared[torch.Tensor]) -> torch.Tensor:
        try:
            return policy_logs(logits, obs.legal)
        except NumericalError as error:
            error.tensors.update(
                {
                    f"observation/{key}": value.detach()
                    for key, value in array_fields(obs, torch.Tensor).items()
                }
            )
            raise

    def _forward(
        self, obs: Prepared[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        with forward_precision(self.session.precision, self.session.device):
            logits, value = self.agent.forward_distribution(obs)
        logits, value = logits.float(), value.float()
        if self.agent.config.value_kind == "categorical_wdl":
            outcomes = outcome_probabilities(value)
            return logits, expected_outcome(outcomes), outcomes
        return logits, value, None

    @torch.no_grad()
    def sample(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        parts: list[ForwardRows] = []
        for obs in prepared_chunks(
            observation, execution_rows, self.inference.prepare, profiler
        ):
            with profiler.track("Policy inference and action selection"):
                parts.append(self._forward_rows(obs))
            del obs
        with profiler.track("Policy inference and action selection"):
            return self._sample_rows(observation, parts)

    def prepare_step(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        cohort: int,
        execution_rows: int | None,
    ) -> Iterator[Callable[[], InferredChunk]]:
        """Prepare one host chunk at a time for the worker to transfer and run."""
        memory = self._cohort_memory[cohort]
        stream = (
            torch.cuda.current_stream(self.inference.device)
            if self.inference.device.type == "cuda"
            else None
        )

        def prepare(
            rows: ObservationSelection,
        ) -> tuple[ObservationSelection, Prepared[np.ndarray], dict[str, int] | None]:
            batch, roots = prepare_inference_host(self.inference, rows, memory)
            return rows, batch, roots

        remaining = len(observation.coordinates)
        parts: list[ForwardRows] = []
        for rows, batch, roots in prepared_chunks(
            observation, execution_rows, prepare, profiler
        ):
            remaining -= len(rows.coordinates)
            yield partial(
                self._infer_chunk,
                rows,
                batch,
                roots,
                memory,
                stream,
                parts,
                observation if remaining == 0 else None,
            )
            del rows, batch, roots

    @torch.no_grad()
    def _infer_chunk(
        self,
        rows: ObservationSelection,
        batch: Prepared[np.ndarray],
        roots: dict[str, int] | None,
        memory: CollectionMemory[torch.Tensor],
        stream: torch.cuda.Stream | None,
        parts: list[ForwardRows],
        observation: ObservationSelection | None,
    ) -> InferredChunk:
        start = perf_counter()
        # Catalog programs and cached memory states are ordered on the caller's stream.
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            parts.append(
                self._forward_rows(
                    move_inference_prepared(self.inference, rows, batch, roots, memory)
                )
            )
            sampled = (
                self._sample_rows(observation, parts)
                if observation is not None
                else None
            )
        return InferredChunk(perf_counter() - start, sampled)

    def _forward_rows(self, obs: Prepared[torch.Tensor]) -> ForwardRows:
        logits, values, outcomes = self._forward(obs)
        if logits.shape != obs.legal.shape or logits.ndim < 2:
            self._policy_logs(logits, obs)
        logs = normalize_policy_logs(logits, obs.legal)
        # A nonfinite legal logit cannot produce all finite legal logs.
        health = (
            (torch.isfinite(logs) | ~obs.legal).all() & torch.isfinite(values).all()
            if obs.legal_support
            else logs.new_zeros((), dtype=torch.bool)
        )
        return ForwardRows(logs, values.reshape(-1), outcomes, health, obs.bucket_needs)

    def _sample_rows(
        self,
        observation: ObservationSelection,
        parts: list[ForwardRows],
    ) -> SampledRows:
        logs = torch.cat([part.logs for part in parts])
        values = torch.cat([part.values for part in parts])
        health = torch.stack([part.health for part in parts])
        outcomes = [part.outcomes for part in parts if part.outcomes is not None]
        needs = [part.needs for part in parts if part.needs is not None]
        # Safe weights keep a failed forward out of multinomial's device assertions.
        weights = torch.where(health.all(), logs.exp(), 1.0)
        rng_state = self.session.rng.get_state()
        # One draw per row group, regardless of its forward's execution chunking.
        actions = torch.multinomial(weights, 1, generator=self.session.rng).squeeze(-1)
        selected = action_logs(logs, actions)
        actions_host, selected_host, values_host, logs_host, valid_chunks, *wdl = (
            readback(
                actions,
                selected,
                values,
                logs,
                health,
                *((torch.cat(outcomes),) if outcomes else ()),
            )
        )
        if not valid_chunks.all():
            self.session.rng.set_state(rng_state)
            chunk = int(np.argmin(valid_chunks))
            start = chunk * len(parts[0].logs)
            stop = start + len(parts[chunk].logs)
            rows = (
                observation
                if len(parts) == 1
                else observation.select(slice(start, stop))
            )
            # The rejected forward can have retained invalid GRU states.
            memory = collection_memory()
            batch, roots = prepare_inference_host(self.inference, rows, memory)
            obs = move_inference_prepared(self.inference, rows, batch, roots, memory)
            logits, value, _ = self._forward(obs)
            self._policy_logs(logits, obs)
            require(
                torch.isfinite(value),
                "nonfinite_collection_values",
                values=value,
                valid=obs.legal,
            )
            raise NumericalError(
                "nonfinite_collection_outputs",
                {
                    "logs": parts[chunk].logs,
                    "values": values[start:stop],
                    "valid": obs.legal,
                },
            )
        return SampledRows(
            actions_host,
            selected_host,
            values_host,
            logs_host,
            wdl[0] if wdl else None,
            np.concatenate(needs) if needs else None,
        )


class SelectionPredictor:
    """Frozen policy predictions and the retained selection-game sampling stream."""

    def __init__(self, agent: ActorCritic, seed: int) -> None:
        self.agent = agent
        self.generator = torch.Generator().manual_seed(seed)

    @torch.inference_mode()
    def predict(self, encoded: PolicyObservation) -> SelectionDraw:
        agent, generator = self.agent, self.generator
        tensors = on_device(
            agent.prepare(
                encoded,
                inference=True,
            ),
            device_of(agent),
        )
        logits, value = agent(tensors)
        probabilities = logits.softmax(-1)
        action = int(torch.multinomial(probabilities[0], 1, generator=generator))
        return SelectionDraw(action, float(value.item()), to_numpy(probabilities[0]))
