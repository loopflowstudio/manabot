"""Torch collection numerics: frozen forwards and the collector's private RNG.

The same generator samples both learning rows and current-self opponents.
Scopes retain the established inference preparation and forward modes.
"""

from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from manabot.backends.torch import policy
from manabot.backends.torch.arrays import (
    array_fields,
    device_of,
    on_device,
    readback,
    to_numpy,
)
from manabot.backends.torch.compile import compilation_allowed
from manabot.backends.torch.policy import (
    ActorCritic,
    PolicyInference,
    collection_memory,
    prepare_inference,
)
from manabot.backends.torch.precision import forward_precision
from manabot.backends.torch.rl import (
    NumericalError,
    action_logs,
    expected_outcome,
    outcome_probabilities,
    policy_logs,
    require,
)
from manabot.backends.torch.rollout import check_packed, packing_mask
from manabot.backends.torch.scene_policy import SceneInference, ScenePolicy
from manabot.infra.profiler import Profiler
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.policy.spans import ObservationSelection, PolicyObservation
from manabot.scene.rows import SceneRows
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import (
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
        self,
        *,
        device: str,
        seed: int,
        precision: Precision = "float32",
        layout: InferenceLayout | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.precision = precision
        # Rows this session collects are prepared, and later learned, under it.
        self.layout = layout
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
    def scope(self, agent: BackendPolicy | ScenePolicy) -> Iterator["CollectionScope"]:
        policy = agent if isinstance(agent, ScenePolicy) else cast(ActorCritic, agent)
        device = device_of(policy)
        if device.type != self.device.type or (
            self.device.index is not None and device.index != self.device.index
        ):
            raise ValueError("collector and inference policy devices differ")
        with ExitStack() as stack:
            if isinstance(policy, ScenePolicy):
                scene = (
                    SceneInference(policy, compile_board=True)
                    if device.type == "cuda"
                    and self.precision == "bf16"
                    and compilation_allowed()
                    else policy.scene_inference()
                )
                inference = stack.enter_context(closing(scene))
            else:
                # Cache the catalog in the same precision as collection forwards.
                with forward_precision(self.precision, self.device):
                    inference = stack.enter_context(
                        PolicyInference(policy, layout=self.layout)
                    )
            yield CollectionScope(self, policy, inference)


@dataclass(frozen=True)
class ForwardRows:
    logs: torch.Tensor
    values: torch.Tensor
    outcomes: torch.Tensor | None
    health: torch.Tensor
    needs: np.ndarray | None


@dataclass
class CollectionScope:
    session: CollectionSession
    agent: ActorCritic | ScenePolicy
    inference: PolicyInference | SceneInference

    def opponent_actions(
        self,
        observation: ObservationSelection | SceneRows,
        *,
        execution_rows: int | None = None,
    ) -> np.ndarray:
        return self.sample(
            observation, Profiler(), execution_rows=execution_rows
        ).actions

    def _prepare(
        self, observation: ObservationSelection | SceneRows, *, diagnosing: bool = False
    ) -> Prepared[torch.Tensor]:
        if isinstance(self.agent, ScenePolicy):
            if not isinstance(observation, SceneRows):
                raise TypeError("ScenePolicy requires native Scene rows")
            assert isinstance(self.inference, SceneInference)
            if diagnosing:
                self.inference.close()
            return on_device(self.inference.prepare(observation), self.session.device)
        if not isinstance(observation, ObservationSelection):
            raise TypeError("v11 policy requires a native ObservationSelection")
        assert isinstance(self.inference, PolicyInference)
        if diagnosing:
            # A rejected forward may have cached invalid GRU states.
            self.inference.memory.clear()
            return prepare_inference(self.inference, observation, collection_memory())
        return self.inference.prepare(observation)

    @staticmethod
    def _policy_logs(
        logits: torch.Tensor, obs: Prepared[torch.Tensor], *, check_numerics: bool
    ) -> torch.Tensor:
        try:
            return policy_logs(logits, obs.legal, check_numerics=check_numerics)
        except NumericalError as error:
            error.tensors.update(
                {
                    f"observation/{key}": value.detach()
                    for key, value in array_fields(obs, torch.Tensor).items()
                }
            )
            raise

    def _predictions(
        self, obs: Prepared[torch.Tensor], profiler: Profiler
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits, value = policy.forward_inference(
            self.inference.forward_distribution
            if isinstance(self.inference, SceneInference)
            else self.agent.forward_distribution,
            obs,
            self.session.precision,
            self.session.device,
            profiler,
        )
        logits, value = logits.float(), value.float()
        if self.agent.config.value_kind == "categorical_wdl":
            outcomes = outcome_probabilities(value)
            return logits, expected_outcome(outcomes), outcomes
        return logits, value, None

    @torch.no_grad()
    def sample(
        self,
        observation: ObservationSelection | SceneRows,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        parts: list[ForwardRows] = []
        for obs in prepared_chunks(
            observation, execution_rows, self._prepare, profiler
        ):
            with profiler.track("Policy inference and action selection"):
                parts.append(self._forward_rows(obs, profiler))
            del obs
        with profiler.track("Policy inference and action selection"):
            return self._sample_rows(observation, parts, profiler)

    def _forward_rows(
        self, obs: Prepared[torch.Tensor], profiler: Profiler
    ) -> ForwardRows:
        logits, values, outcomes = self._predictions(obs, profiler)
        logs = self._policy_logs(logits, obs, check_numerics=False)
        # A nonfinite legal logit cannot produce all finite legal logs.
        health = (
            (torch.isfinite(logs) | ~obs.legal).all() & torch.isfinite(values).all()
            if obs.legal_support
            else logs.new_zeros((), dtype=torch.bool)
        )
        return ForwardRows(logs, values.reshape(-1), outcomes, health, obs.bucket_needs)

    def _sample_rows(
        self,
        observation: ObservationSelection | SceneRows,
        parts: list[ForwardRows],
        profiler: Profiler,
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
            obs = self._prepare(rows, diagnosing=True)
            logits, value, _ = self._predictions(obs, profiler)
            self._policy_logs(logits, obs, check_numerics=True)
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
