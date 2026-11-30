"""Encode prepared decision records and joined public references into board summaries.

Pure functional JAX implementation matching `manabot.backends.torch.decision_memory`
and `manabot.backends.mlx.decision_memory`. Supports both GRU (including tree folds
with cached serving roots) and Transformer encoders.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.gru import dense_schedule, gru_scan
from manabot.backends.jax.live_tokens import mha_forward
from manabot.policy.decision_memory import MemoryRows


def _linear(
    x: jax.Array, weight: jax.Array, bias: jax.Array | None = None
) -> jax.Array:
    out = x @ weight.T
    return out if bias is None else out + bias


def _layer_norm(
    x: jax.Array, weight: jax.Array, bias: jax.Array, eps: float = 1e-5
) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x_f32 - mean), axis=-1, keepdims=True)
    normed = (x_f32 - mean) * jax.lax.rsqrt(var + eps)
    return normed.astype(x.dtype) * weight + bias


def _gelu(x: jax.Array) -> jax.Array:
    # PyTorch nn.GELU() defaults to exact erf GELU (approximate="none").
    return jax.nn.gelu(x, approximate=False)


def _feature_map(
    params: Mapping[str, jax.Array], prefix: str, x: jax.Array
) -> jax.Array:
    x = _gelu(_linear(x, params[f"{prefix}.0.weight"], params[f"{prefix}.0.bias"]))
    return _gelu(_linear(x, params[f"{prefix}.2.weight"], params[f"{prefix}.2.bias"]))


def _pool(
    values: jax.Array, groups: np.ndarray, count: int
) -> tuple[jax.Array, jax.Array]:
    """Pool joined rows with square-root count normalization."""
    pooled = jnp.zeros((count, 64), dtype=values.dtype)
    counts = jnp.zeros((count, 1), dtype=values.dtype)
    if len(groups):
        routes = jnp.asarray(groups, dtype=jnp.int32)
        pooled = pooled.at[routes].add(values)
        counts = counts.at[routes].add(jnp.ones((len(groups), 1), dtype=values.dtype))
    return pooled * jax.lax.rsqrt(jnp.maximum(counts, 1.0)), counts > 0


def _memory_layer(
    params: Mapping[str, jax.Array], prefix: str, sequence: jax.Array, mask: jax.Array
) -> jax.Array:
    """Torch's pre-norm TransformerEncoderLayer with ReLU and zero dropout."""
    x = _layer_norm(
        sequence, params[f"{prefix}.norm1.weight"], params[f"{prefix}.norm1.bias"]
    )
    attended = mha_forward(
        x,
        x,
        x,
        params[f"{prefix}.self_attn.qkv_weight"],
        params[f"{prefix}.self_attn.qkv_bias"],
        params[f"{prefix}.self_attn.out_proj.weight"],
        params[f"{prefix}.self_attn.out_proj.bias"],
        num_heads=4,
        mask=mask,
    )
    sequence = sequence + attended
    normed2 = _layer_norm(
        sequence, params[f"{prefix}.norm2.weight"], params[f"{prefix}.norm2.bias"]
    )
    ff = _linear(
        jax.nn.relu(
            _linear(
                normed2,
                params[f"{prefix}.linear1.weight"],
                params[f"{prefix}.linear1.bias"],
            )
        ),
        params[f"{prefix}.linear2.weight"],
        params[f"{prefix}.linear2.bias"],
    )
    return sequence + ff


def decision_memory_forward(
    params: Mapping[str, jax.Array],
    encoder: Literal["transformer", "gru"],
    summaries: int,
    rows: MemoryRows[np.ndarray],
    tokens: jax.Array,
    definitions: jax.Array,
    names: jax.Array,
) -> jax.Array:
    """Compute `[B, summaries, width]` decision-memory board summaries."""
    batch = len(rows.lengths)
    memory_type = params["decision_memory.memory_type"]
    width = memory_type.shape[-1]
    dtype = tokens.dtype
    result = jnp.zeros((batch, summaries, width), dtype=dtype)
    if not rows.schedule.sizes and (rows.fold is None or not rows.fold.node_count):
        return result

    details = jnp.zeros((0, 64), dtype=dtype)
    if len(rows.detail_fields):
        details = _feature_map(
            params,
            "decision_memory.detail_map",
            jnp.concatenate(
                (
                    tokens[jnp.asarray(rows.detail_fields, dtype=jnp.int32)],
                    tokens[jnp.asarray(rows.detail_values, dtype=jnp.int32)],
                    jnp.asarray(rows.detail_numbers, dtype=dtype),
                ),
                axis=-1,
            ),
        )
    pooled, _ = _pool(details, rows.detail_references, len(rows.reference_numbers))
    refs = jnp.zeros((0, 64), dtype=dtype)
    if len(rows.reference_numbers):
        refs = _feature_map(
            params,
            "decision_memory.reference_map",
            jnp.concatenate(
                (
                    definitions[jnp.asarray(rows.reference_definitions, dtype=jnp.int32)],
                    jnp.asarray(rows.reference_numbers, dtype=dtype),
                    pooled,
                ),
                axis=-1,
            ),
        )
    fold = rows.fold
    if fold is not None and fold.root_references is not None:
        refs = jnp.concatenate((fold.root_references.astype(dtype), refs), axis=0)
    members = jnp.zeros((0, 64), dtype=dtype)
    if len(rows.member_references):
        members = _feature_map(
            params,
            "decision_memory.member_map",
            jnp.concatenate(
                (
                    refs[jnp.asarray(rows.member_references, dtype=jnp.int32)],
                    jnp.asarray(rows.member_positions, dtype=dtype),
                ),
                axis=-1,
            ),
        )
    count = len(rows.numbers)
    grouped, present = _pool(members, rows.member_groups, count * 3)
    names_frozen0 = jnp.concatenate((jax.lax.stop_gradient(names[:1]), names[1:]), axis=0)
    rec_in = jnp.concatenate(
        (
            jnp.asarray(rows.numbers, dtype=dtype),
            tokens[jnp.asarray(rows.kinds, dtype=jnp.int32)],
            tokens[jnp.asarray(rows.choices, dtype=jnp.int32)],
            names_frozen0[jnp.asarray(rows.choice_names, dtype=jnp.int32)],
            jnp.concatenate((grouped, present.astype(dtype)), axis=-1).reshape(
                count, 3 * 65
            ),
        ),
        axis=-1,
    )
    records = _layer_norm(
        _gelu(
            _linear(
                rec_in,
                params["decision_memory.record_output.0.weight"],
                params["decision_memory.record_output.0.bias"],
            )
        ),
        params["decision_memory.record_output.2.weight"],
        params["decision_memory.record_output.2.bias"],
    )

    join_w = params["decision_memory.join_norm.weight"]
    join_b = params["decision_memory.join_norm.bias"]
    out_w = params["decision_memory.output.weight"]
    out_b = params["decision_memory.output.bias"]

    if encoder == "gru":
        wx = params["decision_memory.gru.input_weight"]
        wh = params["decision_memory.gru.hidden_weight"]
        bx = params["decision_memory.gru.input_bias"]
        bh = params["decision_memory.gru.hidden_bias"]
        if fold is None:
            sched = dense_schedule(rows.schedule.gather, rows.schedule.sizes)
            _, final = gru_scan(
                records,
                jnp.asarray(sched.gather_grid, dtype=jnp.int32),
                jnp.asarray(sched.valid_grid, dtype=bool),
                wx,
                wh,
                bx,
                bh,
            )
            hidden = final[: sched.real_sequences][
                jnp.asarray(rows.schedule.restore, dtype=jnp.int32)
            ]
            projected = _linear(hidden, out_w, out_b).reshape(-1, summaries, width)
            return result.at[jnp.asarray(rows.nonempty_batches, dtype=jnp.int32)].set(
                _layer_norm(projected + memory_type, join_w, join_b)
            )
        states = jnp.zeros((fold.node_count + 1, 64), dtype=dtype)
        if fold.root_states is not None:
            states = states.at[jnp.asarray(fold.root_nodes, dtype=jnp.int32)].set(
                fold.root_states.astype(dtype)
            )
        for level in fold.levels:
            sched = dense_schedule(level.records, level.schedule.sizes)
            all_s, final = gru_scan(
                records,
                jnp.asarray(sched.gather_grid, dtype=jnp.int32),
                jnp.asarray(sched.valid_grid, dtype=bool),
                wx,
                wh,
                bx,
                bh,
                initial=states[jnp.asarray(level.parents, dtype=jnp.int32)],
            )
            if level.record_nodes is None:
                states = states.at[jnp.asarray(level.nodes, dtype=jnp.int32)].set(
                    final[: sched.real_sequences][
                        jnp.asarray(level.schedule.restore, dtype=jnp.int32)
                    ]
                )
            else:
                flat_s = all_s.reshape(-1, 64)[
                    jnp.asarray(sched.packed_coords, dtype=jnp.int32)
                ]
                states = states.at[
                    jnp.asarray(level.record_nodes, dtype=jnp.int32)
                ].set(flat_s)
        if fold.retain is not None:
            fold.retain(jax.lax.stop_gradient(states), jax.lax.stop_gradient(refs))
        tails = jnp.asarray(fold.tails, dtype=jnp.int32)
        hidden = _linear(states[tails], out_w, out_b).reshape(batch, summaries, width)
        return _layer_norm(hidden + memory_type, join_w, join_b) * (tails != 0)[
            :, None, None
        ].astype(dtype)

    lengths = np.asarray(rows.lengths)
    ages = lengths[rows.record_batches] - 1 - rows.record_slots
    records = records + _linear(
        jnp.asarray(ages[:, None], dtype=dtype) / 128.0,
        params["decision_memory.recency.weight"],
    )
    sequence = jnp.zeros((batch, rows.width, 64), dtype=dtype)
    sequence = sequence.at[
        jnp.asarray(rows.record_batches, dtype=jnp.int32),
        jnp.asarray(rows.record_slots, dtype=jnp.int32),
    ].set(records)
    queries = jnp.broadcast_to(
        params["decision_memory.queries"], (batch, summaries, 64)
    )
    sequence = jnp.concatenate((sequence, queries), axis=1)
    present_mask = np.arange(rows.width) < lengths[:, None]
    mask = jnp.asarray(
        np.concatenate((present_mask, np.ones((batch, summaries), bool)), axis=1)
    )[:, None, None, :]
    for layer_idx in range(2):
        sequence = _memory_layer(
            params, f"decision_memory.transformer.layers.{layer_idx}", sequence, mask
        )
    out_summaries = _linear(sequence[:, -summaries:], out_w, out_b) + memory_type
    return _layer_norm(out_summaries, join_w, join_b) * jnp.asarray(
        lengths > 0, dtype=dtype
    )[:, None, None]
