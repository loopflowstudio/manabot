"""JAX collection numerics: frozen forwards and a private split-key RNG."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.arrays import (
    from_numpy,
    jax_device,
    to_numpy,
    training_precision,
)
from manabot.backends.jax.policy import JAXActorCritic, PolicyInference
from manabot.backends.jax.rl import (
    NumericalError,
    policy_logs,
    require,
)
from manabot.backends.jax.rollout import check_packed, observation_arrays, packing_mask
from manabot.infra.profiler import Profiler
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.policy.spans import ObservationSelection, PolicyObservation
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import SampledRows, prepared_chunks
from manabot.training.rollout.selection_data import SelectionDraw


def _collection_bucket(b: int) -> int:
    if b <= 64:
        return 64
    if b <= 256:
        return 256
    if b <= 512:
        return 512
    return 1 << (b - 1).bit_length()


def _pad_leading(arr: jax.Array, target_b: int, fill: float | int | bool = 0) -> jax.Array:
    b = arr.shape[0]
    if b >= target_b:
        return arr
    pad_widths = [(0, target_b - b)] + [(0, 0)] * (arr.ndim - 1)
    return jnp.pad(arr, pad_widths, constant_values=fill)


@jax.jit
def _policy_logs_and_checks_jit(
    logits: jax.Array, valid: jax.Array, value: jax.Array, b_real: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Compute normalized float32 log-probs and all 4 finiteness flags in one XLA kernel."""
    b_pad = logits.shape[0]
    live = jnp.arange(b_pad, dtype=jnp.int32) < b_real
    live_2d = live[:, None]
    # Give padded rows a dummy legal slot 0 so softmax/all-checks stay valid.
    eff_valid = jnp.where(
        live_2d, valid, jnp.arange(valid.shape[-1])[None, :] == 0
    )
    logits_f32 = jnp.where(live_2d, logits.astype(jnp.float32), 0.0)
    illegal = jnp.logical_not(eff_valid)
    nonempty = jnp.all(jnp.where(live, jnp.any(valid, axis=-1), True))
    logits_ok = jnp.all(jnp.where(live_2d, jnp.isfinite(logits_f32) | illegal, True))
    safe_logits = jnp.where(eff_valid, logits_f32, 0.0)
    max_logits = jnp.max(
        jnp.where(eff_valid, safe_logits, -jnp.inf), axis=-1, keepdims=True
    )
    shifted = jnp.where(eff_valid, safe_logits - max_logits, 0.0)
    exp_shifted = jnp.where(eff_valid, jnp.exp(shifted), 0.0)
    log_denom = jnp.log(jnp.sum(exp_shifted, axis=-1, keepdims=True))
    logs = jnp.where(eff_valid, shifted - log_denom, -jnp.inf)
    logs_ok = jnp.all(jnp.where(live_2d, jnp.isfinite(logs) | illegal, True))
    values_ok = jnp.all(jnp.where(live, jnp.isfinite(value.reshape(b_pad, -1)).all(axis=-1), True))
    flags = jnp.stack([nonempty, logits_ok, logs_ok, values_ok])
    return logs, flags


@jax.jit
def _categorical_value_jit(value: jax.Array) -> tuple[jax.Array, jax.Array]:
    outcomes = jax.nn.softmax(value.astype(jnp.float32), axis=-1)
    expected = outcomes[..., 2] - outcomes[..., 0]
    return outcomes, expected


@jax.jit
def _sample_actions_jit(
    logs: jax.Array, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    actions = jax.random.categorical(key, logs, axis=-1).astype(jnp.int32)
    selected = jnp.take_along_axis(logs, actions[:, None], axis=-1)[:, 0]
    return actions, selected


def collection_compile_counts() -> dict[str, int]:
    return {
        "col_logs": int(_policy_logs_and_checks_jit._cache_size()),
        "col_val": int(_categorical_value_jit._cache_size()),
        "col_sample": int(_sample_actions_jit._cache_size()),
    }


class CollectionSession:
    packing_mask = staticmethod(packing_mask)
    check_packed = staticmethod(check_packed)

    def __init__(
        self, *, device: str, seed: int, precision: Precision = "float32"
    ) -> None:
        self.device_name = device
        self.device = jax_device(device)
        self.precision = precision
        self._key = jax.device_put(jax.random.key(seed + 1), self.device)

    def next_key(self) -> jax.Array:
        self._key, draw = jax.random.split(self._key)
        return draw

    def snapshot_rng(self) -> np.ndarray:
        return np.asarray(jax.random.key_data(self._key), dtype=np.uint32).copy()

    def restore_rng(self, state: object) -> None:
        key = np.asarray(state)
        if key.shape != (2,) or key.dtype != np.uint32:
            raise ValueError("expected a JAX uint32 sampling key")
        self._key = jax.device_put(jax.random.wrap_key_data(key), self.device)

    @contextmanager
    def scope(self, agent: BackendPolicy) -> Iterator["CollectionScope"]:
        jax_agent = cast(JAXActorCritic, agent)
        expected = training_precision(self.precision, device=self.device)
        if jax_agent.precision != expected or jax_agent.device != self.device:
            raise ValueError(
                f"JAX collection requires {self.device_name}/{expected}, "
                f"policy uses {jax_agent.device_type}/{jax_agent.precision}"
            )
        with PolicyInference(jax_agent) as inference:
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

    def _raise_policy_error(
        self, logits: jax.Array, obs: Prepared[np.ndarray]
    ) -> None:
        try:
            policy_logs(logits, from_numpy(obs.legal, self.session.device))
        except NumericalError as error:
            error.tensors.update(
                {
                    f"observation/{name}": from_numpy(value, self.session.device)
                    for name, value in observation_arrays(obs).items()
                }
            )
            raise

    def sample(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        logs_parts: list[jax.Array] = []
        value_parts: list[jax.Array] = []
        outcome_parts: list[np.ndarray] = []
        needs_parts: list[np.ndarray] = []
        agent = self.inference.agent
        for obs in prepared_chunks(
            observation, execution_rows, self.inference.prepare, profiler
        ):
            with profiler.track("Policy inference and action selection"):
                logits, value = agent.forward_distribution(obs)
                b_real = logits.shape[0]
                b_pad = _collection_bucket(b_real)
                valid = from_numpy(obs.legal, self.session.device)
                value_pad = _pad_leading(value.astype(jnp.float32), b_pad, fill=0.0)
                if agent.config.value_kind == "categorical_wdl":
                    outcomes_pad, expected_pad = _categorical_value_jit(value_pad)
                    value_for_check = expected_pad
                    outcome_parts.append(to_numpy(outcomes_pad[:b_real]))
                else:
                    value_for_check = value_pad
                logs_pad, flags_dev = _policy_logs_and_checks_jit(
                    _pad_leading(logits, b_pad, fill=0.0),
                    _pad_leading(valid, b_pad, fill=False),
                    value_for_check,
                    jnp.asarray(b_real, dtype=jnp.int32),
                )
                # Single host sync for all four invariants (avoid 4 separate syncs).
                flags = np.asarray(flags_dev)
                if not (flags[0] and flags[1] and flags[2]):
                    self._raise_policy_error(logits, obs)
                if not flags[3]:
                    require(
                        jnp.isfinite(value_for_check[:b_real]),
                        "nonfinite_collection_values",
                        values=value_for_check[:b_real],
                        valid=valid,
                    )
                logs_parts.append(logs_pad[:b_real])
                value_parts.append(value_for_check[:b_real].reshape(-1))
                if obs.bucket_needs is not None:
                    needs_parts.append(obs.bucket_needs)
            del obs, logits, value
        # Draw once for the original group, independent of execution chunk size.
        logs = (
            logs_parts[0]
            if len(logs_parts) == 1
            else jnp.concatenate(logs_parts, axis=0)
        )
        values = (
            value_parts[0]
            if len(value_parts) == 1
            else jnp.concatenate(value_parts, axis=0)
        )
        b_total = logs.shape[0]
        b_sample_pad = _collection_bucket(b_total)
        logs_sample_pad = _pad_leading(logs, b_sample_pad, fill=-jnp.inf)
        if b_sample_pad > b_total:
            logs_sample_pad = logs_sample_pad.at[b_total:, 0].set(0.0)
        actions_pad, selected_pad = _sample_actions_jit(
            logs_sample_pad, self.session.next_key()
        )
        actions = actions_pad[:b_total]
        selected = selected_pad[:b_total]
        return SampledRows(
            to_numpy(actions).astype(np.int64),
            to_numpy(selected),
            to_numpy(values),
            to_numpy(logs),
            np.concatenate(outcome_parts) if outcome_parts else None,
            np.concatenate(needs_parts) if needs_parts else None,
        )


class SelectionPredictor:
    """Frozen JAX policy predictions with a private split-key sampling stream."""

    def __init__(self, agent: JAXActorCritic, seed: int) -> None:
        self.agent = agent
        self._key = jax.device_put(jax.random.key(seed), agent.device)

    def predict(self, encoded: PolicyObservation) -> SelectionDraw:
        prepared = self.agent.prepare(encoded, inference=True)
        logits, value = self.agent(prepared)
        scores = logits[0].astype(jnp.float32)
        probabilities = jax.nn.softmax(scores, axis=-1)
        self._key, draw = jax.random.split(self._key)
        action = jax.random.categorical(draw, scores)
        return SelectionDraw(
            int(action), float(value.item()), to_numpy(probabilities)
        )
