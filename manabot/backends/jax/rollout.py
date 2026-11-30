"""Rollout admission for the updates: a collected batch's observations as the
JAX policy reads them.

Mirrors `manabot.backends.mlx.rollout`, backed by the shared host admission and
one-ahead prefetch in `manabot.training.rollout.admission.AdmittedRows`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import fields
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from manabot.backends.jax.arrays import from_numpy, to_numpy
from manabot.backends.jax.rl import NumericalError, check_behavior, legal_mask, require
from manabot.policy.prepare import Prepared
from manabot.training.rollout.admission import AdmittedRows

if TYPE_CHECKING:
    from manabot.training.rollout.actions import ActionRows, PackedActions


def observation_arrays(obs: Prepared[np.ndarray]) -> dict[str, np.ndarray]:
    """Top-level host arrays retained as numerical incident evidence."""
    return {
        item.name: value
        for item in fields(obs)
        if isinstance(value := getattr(obs, item.name), np.ndarray)
    }


class AdmittedRollout(AdmittedRows):
    """A rollout batch whose observations one JAX policy reads."""

    def next_observation(self, device: object) -> Prepared | None:
        return next(
            self.next_observations(device, max(1, len(self.batch.next_done))), None
        )

    def next_observations(self, device: object, size: int) -> Iterator[Prepared]:
        return self.bootstrap_inputs(size)

    def rows(
        self, indexes: NDArray[np.int64], device: object
    ) -> "tuple[Prepared, ActionRows]":
        return self.prepare_rows(indexes)

    def minibatches(
        self, order: NDArray[np.int64], size: int, device: object
    ) -> AbstractContextManager[
        Iterator[tuple[NDArray[np.int64], Prepared[np.ndarray], ActionRows]]
    ]:
        return self.prefetch_minibatches(order, size)

    def legal(self, obs: Prepared) -> jax.Array:
        """The legal-action mask [B,A] of rows this rollout returned."""
        return from_numpy(obs.legal, self.agent.device)

    evidence = staticmethod(observation_arrays)


def packing_mask(
    mask: NDArray[np.generic], logs: NDArray[np.generic]
) -> NDArray[np.bool_]:
    """Validate legal support and padding before the host drops padding rows."""
    valid = (
        mask if mask.dtype == np.bool_ else to_numpy(legal_mask(jnp.asarray(mask)))
    )
    if valid.ndim != 2 or logs.shape != valid.shape:
        raise ValueError("packed actions require matching [B,A] distributions")
    if np.any(~np.isneginf(logs[~valid])):
        require(
            jnp.asarray(np.isneginf(logs) | valid),
            "illegal_log_mass",
            logs=jnp.asarray(logs),
            valid=jnp.asarray(valid),
        )
    counts = valid.sum(-1)
    if np.any(counts == 0):
        require(
            jnp.asarray(counts != 0),
            "empty_legal_support",
            valid=jnp.asarray(valid),
        )
    return valid


def check_packed(
    packed: PackedActions,
    actions: NDArray[np.generic],
    selected_logs: NDArray[np.generic],
    *,
    action_counts: NDArray[np.int32] | None = None,
) -> None:
    """Admit all behavior evidence in bounded CPU chunks with original row ids."""
    if actions.size != len(packed.offsets) - 1 or selected_logs.shape != actions.shape:
        raise NumericalError(
            "behavior_shape",
            {
                "actions": jnp.asarray(actions),
                "selected_logs": jnp.asarray(selected_logs),
                "offsets": jnp.asarray(packed.offsets),
            },
        )
    for start in range(0, len(packed.offsets) - 1, 32):
        indexes = np.arange(start, min(start + 32, len(packed.offsets) - 1))
        rows = packed._behavior(indexes, action_counts)
        try:
            check_behavior(
                jnp.asarray(rows.log_probabilities, dtype=jnp.float32),
                jnp.asarray(actions.reshape(-1)[indexes], dtype=jnp.int32),
                jnp.asarray(selected_logs.reshape(-1)[indexes], dtype=jnp.float32),
                jnp.asarray(rows.observation["actions_valid"], dtype=bool),
            )
        except NumericalError as error:
            error.tensors["minibatch_indexes"] = jnp.asarray(indexes, dtype=jnp.int32)
            raise
