"""MLX collection numerics: frozen forwards and a private split-key RNG."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple, cast

import mlx.core as mx
import numpy as np

from manabot.backends.mlx import policy
from manabot.backends.mlx.arrays import mlx_device, to_numpy, training_precision
from manabot.backends.mlx.policy import MLXActorCritic, PolicyInference
from manabot.backends.mlx.rl import (
    NumericalError,
    action_logs,
    expected_outcome,
    outcome_probabilities,
    policy_logs,
    require,
)
from manabot.backends.mlx.rollout import check_packed, observation_arrays, packing_mask
from manabot.infra.profiler import Profiler
from manabot.policy.inference import InferenceLayout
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
        self,
        *,
        device: str,
        seed: int,
        precision: Precision = "float32",
        layout: InferenceLayout | None = None,
    ) -> None:
        self.device_name = device
        self.device = mlx_device(device)
        self.precision = precision
        # Rows this session collects are prepared, and later learned, under it.
        self.layout = layout
        self._key = mx.random.key(seed + 1)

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
            PolicyInference(mlx_agent, layout=self.layout) as inference,
            mx.stream(self.device),
            mlx_agent.forward_precision(),
        ):
            inference.cache_programs()
            yield CollectionScope(self, inference)


class ForwardRows(NamedTuple):
    """Chunk outputs that MLX can schedule together as an array tree."""

    logs: mx.array
    values: mx.array
    outcomes: mx.array | None
    healthy: mx.array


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

    def sample(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        parts: list[ForwardRows] = []
        needs: list[np.ndarray] = []
        remaining = len(observation.coordinates)
        for obs in prepared_chunks(
            observation, execution_rows, self.inference.prepare, profiler
        ):
            with profiler.track("Policy inference and action selection"):
                part = self._forward_rows(obs, profiler, check_numerics=False)
                remaining -= obs.batch
                # Metal runs the previous chunk during host preparation. Drain it
                # before launching another so forward activations stay bounded.
                if parts:
                    mx.eval(parts[-1])
                if remaining:
                    mx.async_eval(part)
                parts.append(part)
                if obs.bucket_needs is not None:
                    needs.append(obs.bucket_needs)
            del obs

        with profiler.track("Policy inference and action selection"):
            logs = mx.concatenate([part.logs for part in parts])
            values = mx.concatenate([part.values for part in parts])
            health = mx.stack([part.healthy for part in parts])
            wdl = [part.outcomes for part in parts if part.outcomes is not None]
            outcomes = mx.concatenate(wdl) if wdl else None
            # Use finite scores for rejected groups and commit the key only on success.
            next_key, draw = mx.random.split(self.session._key)
            scores = mx.where(health.all(), logs, 0.0)
            actions = mx.random.categorical(scores, key=draw)
            selected = action_logs(logs, actions)
            mx.eval(actions, selected, values, logs, health, outcomes)
            valid_chunks = to_numpy(health)
            if not valid_chunks.all():
                chunk = int(np.argmin(valid_chunks))
                start = chunk * len(parts[0].logs)
                part = parts[chunk]
                rows = observation.select(slice(start, start + len(part.logs)))
                self._diagnose(rows, part, profiler)
            self.session._key = next_key
        return SampledRows(
            to_numpy(actions).astype(np.int64),
            to_numpy(selected),
            to_numpy(values),
            to_numpy(logs),
            to_numpy(outcomes) if outcomes is not None else None,
            np.concatenate(needs) if needs else None,
        )

    def _forward_rows(
        self, obs: Prepared[np.ndarray], profiler: Profiler, *, check_numerics: bool
    ) -> ForwardRows:
        agent = self.inference.agent
        logits, value = policy.forward_inference(
            agent, obs, profiler, distribution=True
        )
        valid = mx.array(obs.legal)
        try:
            logs = policy_logs(logits, valid, check_numerics=check_numerics)
        except NumericalError as error:
            error.tensors.update(
                (f"observation/{name}", mx.array(array))
                for name, array in observation_arrays(obs).items()
            )
            raise

        outcomes = None
        if agent.config.value_kind == "categorical_wdl":
            outcomes = outcome_probabilities(value)
            value = expected_outcome(outcomes)
        if check_numerics:
            require(
                mx.isfinite(value),
                "nonfinite_collection_values",
                values=value,
                valid=valid,
            )
        # Nonfinite legal logits cannot produce all finite legal logs.
        healthy = (
            (mx.isfinite(logs) | mx.logical_not(valid)).all() & mx.isfinite(value).all()
            if obs.legal_support
            else mx.array(False)
        )
        return ForwardRows(logs, value.reshape(-1), outcomes, healthy)

    def _diagnose(
        self, rows: ObservationSelection, part: ForwardRows, profiler: Profiler
    ) -> None:
        # A rejected forward may have retained invalid GRU states.
        self.inference.memory.clear()
        obs = self.inference.agent.prepare(
            rows, inference=True, layout=self.inference.layout
        )
        self._forward_rows(obs, profiler, check_numerics=True)
        raise NumericalError(
            "nonfinite_collection_outputs",
            {"logs": part.logs, "values": part.values, "valid": mx.array(obs.legal)},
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
