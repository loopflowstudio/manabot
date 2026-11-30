"""Torch collection numerics: frozen forwards and the collector's private RNG.

The same generator samples both learning rows and current-self opponents.
Scopes retain the established inference preparation and forward modes.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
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
from manabot.backends.torch.policy import ActorCritic, PolicyInference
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
from manabot.env.memory_store import select_rows
from manabot.env.observation import ObservationBuffers
from manabot.infra.profiler import Profiler
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import SampledRows, prepared_chunks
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
            yield CollectionScope(self, policy, inference)


class CollectionScope:
    def __init__(
        self, session: CollectionSession, agent: ActorCritic, inference: PolicyInference
    ) -> None:
        self.session, self.agent, self.inference = session, agent, inference

    def opponent_actions(
        self, observation: ObservationBuffers, *, execution_rows: int | None = None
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

    def sample(
        self,
        observation: ObservationBuffers,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        logs_parts: list[torch.Tensor] = []
        value_parts: list[torch.Tensor] = []
        outcome_parts: list[torch.Tensor] = []
        needs_parts: list[np.ndarray] = []
        health_parts: list[torch.Tensor] = []
        with torch.no_grad():
            for obs in prepared_chunks(
                observation, execution_rows, self.inference.prepare, profiler
            ):
                with profiler.track("Policy inference and action selection"):
                    logits, value, outcomes = self._forward(obs)
                    if logits.shape != obs.legal.shape or logits.ndim < 2:
                        self._policy_logs(logits, obs)
                    logs = normalize_policy_logs(logits, obs.legal)
                    # A nonfinite legal logit cannot produce all finite legal logs.
                    health_parts.append(
                        (torch.isfinite(logs) | ~obs.legal).all()
                        & torch.isfinite(value).all()
                        if obs.legal_support
                        else logs.new_zeros((), dtype=torch.bool)
                    )
                    logs_parts.append(logs)
                    value_parts.append(value.reshape(-1))
                    if outcomes is not None:
                        outcome_parts.append(outcomes)
                    if obs.bucket_needs is not None:
                        needs_parts.append(obs.bucket_needs)
                # Only small outputs survive a chunk, never Prepared or activations.
                del obs, logits, value
            with profiler.track("Policy inference and action selection"):
                logs = torch.cat(logs_parts)
                values = torch.cat(value_parts)
                health = torch.stack(health_parts)
                # Safe weights keep a failed forward out of multinomial's device
                # assertions. A rejected group also leaves the sampler's RNG intact.
                weights = torch.where(health.all(), logs.exp(), 1.0)
                rng_state = self.session.rng.get_state()
                # One call in the original row order preserves the sampling stream.
                actions = torch.multinomial(
                    weights, 1, generator=self.session.rng
                ).squeeze(-1)
                selected = action_logs(logs, actions)
                (
                    actions_host,
                    selected_host,
                    values_host,
                    logs_host,
                    valid_chunks,
                    *wdl,
                ) = readback(
                    actions,
                    selected,
                    values,
                    logs,
                    health,
                    *((torch.cat(outcome_parts),) if outcome_parts else ()),
                )
            if not valid_chunks.all():
                self.session.rng.set_state(rng_state)
                chunk = int(np.argmin(valid_chunks))
                width = len(logs_parts[0])
                start = chunk * width
                stop = start + len(logs_parts[chunk])
                rows = (
                    observation
                    if len(logs_parts) == 1
                    else select_rows(observation, slice(start, stop))
                )
                obs = self.inference.prepare(rows)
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
                        "logs": logs_parts[chunk],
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
            np.concatenate(needs_parts) if needs_parts else None,
        )


class SelectionPredictor:
    """Frozen policy predictions and the retained selection-game sampling stream."""

    def __init__(self, agent: ActorCritic, seed: int) -> None:
        self.agent = agent
        self.generator = torch.Generator().manual_seed(seed)

    @torch.inference_mode()
    def predict(self, encoded: dict[str, np.ndarray]) -> SelectionDraw:
        agent, generator = self.agent, self.generator
        tensors = on_device(
            agent.prepare(
                {key: value[None] for key, value in encoded.items()},
                inference=True,
            ),
            device_of(agent),
        )
        logits, value = agent(tensors)
        probabilities = logits.softmax(-1)
        action = int(torch.multinomial(probabilities[0], 1, generator=generator))
        return SelectionDraw(action, float(value.item()), to_numpy(probabilities[0]))
