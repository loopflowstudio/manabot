"""MLX collection numerics: frozen forwards and a private split-key RNG."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import mlx.core as mx
import numpy as np

from manabot.backends.mlx.arrays import mlx_device, to_numpy, training_precision
from manabot.backends.mlx.policy import MLXActorCritic, PolicyInference
from manabot.backends.mlx.rl import (
    NumericalError,
    action_logs,
    expected_outcome,
    normalize_policy_logs,
    outcome_probabilities,
    policy_logs,
    require,
)
from manabot.backends.mlx.rollout import check_packed, observation_arrays, packing_mask
from manabot.infra.profiler import Profiler
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.policy.spans import ObservationSelection, PolicyObservation
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import SampledRows, prepared_chunks
from manabot.training.rollout.selection_data import SelectionDraw


class CollectionSession:
    packing_mask = staticmethod(packing_mask)
    check_packed = staticmethod(check_packed)

    def __init__(
        self, *, device: str, seed: int, precision: Precision = "float32"
    ) -> None:
        self.device_name = device
        self.device = mlx_device(device)
        self.precision = precision
        self._key = mx.random.key(seed + 1)

    def next_key(self) -> mx.array:
        self._key, draw = mx.random.split(self._key)
        return draw

    def snapshot_rng(self) -> np.ndarray:
        return np.array(self._key)

    def restore_rng(self, state: object) -> None:
        key = np.asarray(state)
        if key.shape != (2,) or key.dtype != np.uint32:
            raise ValueError("expected an MLX uint32 sampling key")
        self._key = mx.array(key)

    @contextmanager
    def scope(self, agent: BackendPolicy) -> Iterator["CollectionScope"]:
        mlx_agent = cast(MLXActorCritic, agent)
        expected = training_precision(self.precision)
        if mlx_agent.precision != expected or mlx_agent.inference_device != self.device:
            raise ValueError(
                f"MLX collection requires {self.device_name}/{expected}, "
                f"policy uses {mlx_agent.device_type}/{mlx_agent.precision}"
            )
        # All draws in this collection use the same frozen weights and catalog.
        with (
            PolicyInference(mlx_agent) as inference,
            mx.stream(self.device),
            mlx_agent.forward_precision(),
        ):
            inference.cache_programs()
            yield CollectionScope(self, inference)


@dataclass
class CollectionScope:
    session: CollectionSession
    inference: PolicyInference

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
    def _policy_logs(logits: mx.array, obs: Prepared[np.ndarray]) -> mx.array:
        try:
            return policy_logs(logits, mx.array(obs.legal))
        except NumericalError as error:
            error.tensors.update(
                {
                    f"observation/{name}": mx.array(value)
                    for name, value in observation_arrays(obs).items()
                }
            )
            raise

    def _forward(
        self, obs: Prepared[np.ndarray]
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        agent = self.inference.agent
        logits, value = agent.forward_distribution(obs)
        value = value.astype(mx.float32)
        if agent.config.value_kind == "categorical_wdl":
            outcomes = outcome_probabilities(value)
            return logits, expected_outcome(outcomes), outcomes
        return logits, value, None

    def sample(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        logs_parts: list[mx.array] = []
        value_parts: list[mx.array] = []
        outcome_parts: list[mx.array] = []
        health_parts: list[mx.array] = []
        needs_parts: list[np.ndarray] = []
        for obs in prepared_chunks(
            observation, execution_rows, self.inference.prepare, profiler
        ):
            with profiler.track("Policy inference and action selection"):
                logits, value, outcomes = self._forward(obs)
                valid = mx.array(obs.legal)
                if logits.shape != valid.shape or logits.ndim < 2:
                    self._policy_logs(logits, obs)
                logs = normalize_policy_logs(logits, valid)
                # Nonfinite legal logits cannot produce all finite legal logs.
                health_parts.append(
                    (mx.isfinite(logs) | mx.logical_not(valid)).all()
                    & mx.isfinite(value).all()
                    if obs.legal_support
                    else mx.array(False)
                )
                logs_parts.append(logs)
                value_parts.append(value.reshape(-1))
                if outcomes is not None:
                    outcome_parts.append(outcomes)
                if obs.bucket_needs is not None:
                    needs_parts.append(obs.bucket_needs)
            del obs, logits, value, outcomes, valid
        with profiler.track("Policy inference and action selection"):
            logs = mx.concatenate(logs_parts)
            values = mx.concatenate(value_parts)
            health = mx.stack(health_parts)
            outcomes = mx.concatenate(outcome_parts) if outcome_parts else None
            # Draw once for the original group. Use finite scores if it is rejected.
            key = self.session._key
            scores = mx.where(health.all(), logs, 0.0)
            actions = mx.random.categorical(scores, key=self.session.next_key())
            selected = action_logs(logs, actions)
            wdl = (outcomes,) if outcomes is not None else ()
            mx.eval(actions, selected, values, logs, health, *wdl)
            valid_chunks = to_numpy(health)
            if not valid_chunks.all():
                self.session._key = key
                chunk = int(np.argmin(valid_chunks))
                start = chunk * len(logs_parts[0])
                stop = start + len(logs_parts[chunk])
                rows = (
                    observation
                    if len(logs_parts) == 1
                    else observation.select(slice(start, stop))
                )
                self._diagnose(rows, logs_parts[chunk], values[start:stop])
        return SampledRows(
            to_numpy(actions).astype(np.int64),
            to_numpy(selected),
            to_numpy(values),
            to_numpy(logs),
            to_numpy(outcomes) if outcomes is not None else None,
            np.concatenate(needs_parts) if needs_parts else None,
        )

    def _diagnose(
        self, rows: ObservationSelection, logs: mx.array, values: mx.array
    ) -> None:
        # A rejected forward may have retained invalid GRU states.
        self.inference.memory.clear()
        obs = self.inference.agent.prepare(rows, inference=True)
        logits, value, _ = self._forward(obs)
        self._policy_logs(logits, obs)
        valid = mx.array(obs.legal)
        require(
            mx.isfinite(value), "nonfinite_collection_values", values=value, valid=valid
        )
        raise NumericalError(
            "nonfinite_collection_outputs",
            {"logs": logs, "values": values, "valid": valid},
        )


class SelectionPredictor:
    """Frozen MLX policy predictions with a private split-key sampling stream."""

    def __init__(self, agent: MLXActorCritic, seed: int) -> None:
        self.agent = agent
        self._key = mx.random.key(seed)

    def predict(self, encoded: PolicyObservation) -> SelectionDraw:
        prepared = self.agent.prepare(encoded, inference=True)
        with mx.stream(self.agent.inference_device):
            logits, value = self.agent(prepared)
        # Sample and normalize the same float32 logits reported by evaluate().
        scores = logits[0].astype(mx.float32)
        probabilities = mx.softmax(scores)
        self._key, draw = mx.random.split(self._key)
        action = mx.random.categorical(scores, key=draw)
        mx.eval(action, probabilities, value)
        return SelectionDraw(int(action), float(value.item()), to_numpy(probabilities))
