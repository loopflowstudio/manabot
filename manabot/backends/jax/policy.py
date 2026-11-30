"""`ActorCritic` in JAX: the same encoder, attention stack, action heads and critic.

`JAXActorCritic` mirrors `manabot.backends.torch.policy.ActorCritic` and
`manabot.backends.mlx.policy.MLXActorCritic` module for module, storing float32
master weights in a flat `dict[str, jax.Array]` keyed by canonical parameter
names (`manabot.policy.checkpoint`).

Forward passes run through `@jax.jit`-compiled pure functions (`_forward_heads_jit`,
`_programs_jit`). When `bucketed_shapes=True`, variable-length packed axes
(batch size `B`, live-token count `L`, `max_live`, legal action count `K`,
fact/effect schedules) are padded to coarse power-of-two buckets with masks so
XLA compiles a small bounded set of executables and reuses them across an entire
training run without changing numerical outputs.

Compute precision is policy-owned: `"float32"` uses strict IEEE fp32 matmuls
(`default_matmul_precision("highest")`), `"tf32"` uses TF32 tensor cores on
CUDA, and `"bfloat16"` casts weights and activations to bfloat16 while keeping
master weights, GRU recurrences (when in float32), logits, critic outputs, loss
and Adam in float32.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.arrays import (
    JAXPrecision,
    default_precision,
    device_name,
    jax_device,
    matmul_precision_mode,
    precision_dtype,
    to_numpy,
)
from manabot.backends.jax.decision_memory import decision_memory_forward
from manabot.backends.jax.gru import (
    bucket_size,
    dense_from_packed,
    dense_schedule,
    gru_scan,
)
from manabot.backends.jax.live_tokens import attend_live, mha_forward
from manabot.backends.jax.rl import expected_outcome, outcome_probabilities
from manabot.belief.encoding import (
    BeliefCheckpointBinding,
    BeliefEncodingSchema,
    BeliefRows,
)
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy import admission
from manabot.policy.buckets import object_trimming
from manabot.policy.checkpoint import Dimensions
from manabot.policy.collection_memory import CollectionMemory
from manabot.policy.prepare import (
    AttentionLayout,
    CatalogPrograms,
    CompactAttention,
    FactLayout,
    Prepared,
    Tables,
    prepare,
)
from manabot.policy.protocol import InferenceResult, Precision
from manabot.policy.readings import Readings
from manabot.policy.spans import (
    ObservationSpans,
    PolicyObservation,
    observation_spans,
)
import managym

# -- parameter initialization ---------------------------------------------------


def _split(key: jax.Array) -> tuple[jax.Array, jax.Array]:
    k1, k2 = jax.random.split(key)
    return k1, k2


def _init_linear(
    params: dict[str, jax.Array],
    prefix: str,
    in_dim: int,
    out_dim: int,
    key: jax.Array,
    *,
    bias: bool = True,
    zeros: bool = False,
) -> jax.Array:
    if zeros:
        params[f"{prefix}.weight"] = jnp.zeros((out_dim, in_dim), dtype=jnp.float32)
        if bias:
            params[f"{prefix}.bias"] = jnp.zeros((out_dim,), dtype=jnp.float32)
        return key
    key, k_w, k_b = jax.random.split(key, 3)
    bound = float(in_dim**-0.5)
    params[f"{prefix}.weight"] = jax.random.uniform(
        k_w, (out_dim, in_dim), minval=-bound, maxval=bound, dtype=jnp.float32
    )
    if bias:
        params[f"{prefix}.bias"] = jax.random.uniform(
            k_b, (out_dim,), minval=-bound, maxval=bound, dtype=jnp.float32
        )
    return key


def _init_projection(
    params: dict[str, jax.Array],
    prefix: str,
    in_dim: int,
    out_dim: int,
    key: jax.Array,
) -> jax.Array:
    key = _init_linear(params, f"{prefix}.projection.0", in_dim, out_dim, key)
    return _init_linear(params, f"{prefix}.projection.2", out_dim, out_dim, key)


def _init_layernorm(params: dict[str, jax.Array], prefix: str, dim: int) -> None:
    params[f"{prefix}.weight"] = jnp.ones((dim,), dtype=jnp.float32)
    params[f"{prefix}.bias"] = jnp.zeros((dim,), dtype=jnp.float32)


def _init_embedding(
    params: dict[str, jax.Array],
    prefix: str,
    rows: int,
    width: int,
    key: jax.Array,
    *,
    padding_zero: bool = False,
) -> jax.Array:
    key, k = _split(key)
    weight = jax.random.normal(k, (rows, width), dtype=jnp.float32)
    if padding_zero and rows > 0:
        weight = weight.at[0].set(0.0)
    params[f"{prefix}.weight"] = weight
    return key


def _init_gru(
    params: dict[str, jax.Array],
    prefix: str,
    in_dim: int,
    hidden: int,
    key: jax.Array,
) -> jax.Array:
    key, k_x, k_h = jax.random.split(key, 3)
    bound = float(hidden**-0.5)
    params[f"{prefix}.input_weight"] = jax.random.uniform(
        k_x, (3 * hidden, in_dim), minval=-bound, maxval=bound, dtype=jnp.float32
    )
    params[f"{prefix}.hidden_weight"] = jax.random.uniform(
        k_h, (3 * hidden, hidden), minval=-bound, maxval=bound, dtype=jnp.float32
    )
    params[f"{prefix}.input_bias"] = jnp.zeros((3 * hidden,), dtype=jnp.float32)
    params[f"{prefix}.hidden_bias"] = jnp.zeros((3 * hidden,), dtype=jnp.float32)
    return key


def _init_mha(
    params: dict[str, jax.Array],
    prefix: str,
    width: int,
    key: jax.Array,
) -> jax.Array:
    key, k_qkv, k_out = jax.random.split(key, 3)
    # Xavier uniform matching PyTorch MultiheadAttention in_proj_weight / out_proj.
    bound_qkv = float((6.0 / (4 * width)) ** 0.5)
    params[f"{prefix}.qkv_weight"] = jax.random.uniform(
        k_qkv, (3 * width, width), minval=-bound_qkv, maxval=bound_qkv, dtype=jnp.float32
    )
    params[f"{prefix}.qkv_bias"] = jnp.zeros((3 * width,), dtype=jnp.float32)
    bound_out = float((6.0 / (2 * width)) ** 0.5)
    params[f"{prefix}.out_proj.weight"] = jax.random.uniform(
        k_out, (width, width), minval=-bound_out, maxval=bound_out, dtype=jnp.float32
    )
    params[f"{prefix}.out_proj.bias"] = jnp.zeros((width,), dtype=jnp.float32)
    return key


def _init_attention_block(
    params: dict[str, jax.Array],
    prefix: str,
    width: int,
    feedforward: int,
    key: jax.Array,
    *,
    ownership: bool,
) -> jax.Array:
    if ownership:
        params[f"{prefix}.perspective"] = jnp.zeros((width,), dtype=jnp.float32)
    key = _init_mha(params, f"{prefix}.mha", width, key)
    _init_layernorm(params, f"{prefix}.norm1", width)
    key = _init_linear(params, f"{prefix}.mlp.0", width, feedforward, key)
    key = _init_linear(params, f"{prefix}.mlp.2", feedforward, width, key)
    _init_layernorm(params, f"{prefix}.norm2", width)
    return key


def init_policy_params(
    dims: Dimensions,
    tables: Tables,
    config: ModelConfig,
    key: jax.Array,
) -> dict[str, jax.Array]:
    """Initialize all float32 canonical parameters matching Torch and MLX names/shapes."""
    params: dict[str, jax.Array] = {}
    hidden = dims.hidden

    if tables.definition_rows is None:
        key = _init_embedding(
            params,
            "card_definitions",
            managym.CARD_DEFINITION_COUNT + 1,
            hidden,
            key,
            padding_zero=True,
        )
    else:
        key = _init_embedding(
            params,
            "semantic_cards.token_embedding",
            dims.token_rows,
            hidden,
            key,
            padding_zero=True,
        )
        key = _init_gru(params, "semantic_cards.encoder", hidden, hidden, key)
        key = _init_linear(
            params, "semantic_cards.decklist_projection", 4 * hidden, hidden, key
        )
        key = _init_linear(
            params, "semantic_cards.library_projection", hidden, hidden, key, bias=False
        )
        if config.stream_norm:
            _init_layernorm(params, "semantic_cards.hand_norm", hidden)
            _init_layernorm(params, "semantic_cards.library_norm", hidden)
            _init_layernorm(params, "semantic_cards.decklist_norm", hidden)

    key = _init_projection(params, "player_embedding", dims.player, hidden, key)
    key = _init_projection(params, "card_embedding", dims.card, hidden, key)
    key = _init_projection(params, "perm_embedding", dims.permanent, hidden, key)
    key = _init_projection(params, "action_embedding", dims.action, hidden, key)

    if config.attention_on:
        key = _init_attention_block(
            params, "attention", hidden, dims.feedforward, key, ownership=True
        )

    key = _init_projection(
        params, "action_layer", (dims.focus + 1) * hidden, hidden, key
    )
    key = _init_linear(params, "policy_head.0", hidden, hidden, key)
    key = _init_linear(params, "policy_head.2", hidden, 1, key)

    key = _init_linear(params, "value_head.0", hidden, hidden, key)
    key = _init_linear(params, "value_head.3", hidden, hidden, key)
    key = _init_linear(
        params,
        "value_head.5",
        hidden,
        3 if config.value_kind == "categorical_wdl" else 1,
        key,
    )

    for idx in range(dims.layers - 1):
        key = _init_attention_block(
            params,
            f"extra_attention.{idx}",
            hidden,
            dims.feedforward,
            key,
            ownership=False,
        )

    if config.value_aggregation == "value_token":
        key, k = _split(key)
        params["value_token"] = (
            jax.random.normal(k, (1, 1, hidden), dtype=jnp.float32) * hidden**-0.5
        )
    if config.policy_film:
        key = _init_linear(params, "policy_film", hidden, hidden, key, zeros=True)

    for idx in range(dims.links):
        key = _init_linear(params, f"link_from_target.{idx}", hidden, hidden, key)
        key = _init_linear(params, f"link_to_target.{idx}", hidden, hidden, key)

    hashed_buckets = 0 if config.catalog_records() else tables.record_buckets
    if hashed_buckets:
        key = _init_embedding(params, "facts.ident", hashed_buckets, hidden, key)
        key = _init_embedding(params, "facts.detail", hashed_buckets, hidden, key)
        key = _init_embedding(params, "facts.source", hashed_buckets, hidden, key)
    key = _init_embedding(params, "facts.kind", dims.fact_kinds + 1, hidden, key)
    key = _init_linear(params, "facts.numeric", dims.fact, hidden, key)
    key = _init_linear(params, "facts.program_numeric", 1, hidden, key)
    key = _init_gru(params, "facts.program_sequence", hidden, hidden, key)
    key = _init_linear(params, "facts.output", hidden, hidden, key)

    if hashed_buckets:
        key = _init_embedding(
            params, "shared_effects.modification", hashed_buckets, hidden, key
        )
        key = _init_embedding(
            params, "shared_effects.detail", hashed_buckets, hidden, key
        )
        key = _init_embedding(
            params, "shared_effects.source", hashed_buckets, hidden, key
        )
    key = _init_embedding(params, "shared_effects.detail_kind", 20, hidden, key)
    key = _init_linear(params, "shared_effects.detail_number", 1, hidden, key)
    key = _init_linear(
        params, "shared_effects.header", dims.effect + 2 * hidden, hidden, key
    )
    key = _init_gru(params, "shared_effects.reducer.gru", hidden, hidden, key)
    key = _init_linear(params, "shared_effects.reducer.output", hidden, hidden, key)

    key = _init_embedding(
        params,
        "name_candidates.embedding",
        dims.name_rows,
        hidden,
        key,
        padding_zero=True,
    )

    if config.decision_memory != "none":
        summaries = config.decision_memory_summaries
        key = _init_linear(
            params, "decision_memory.detail_map.0", 2 * hidden + 5, 64, key
        )
        key = _init_linear(params, "decision_memory.detail_map.2", 64, 64, key)
        key = _init_linear(
            params, "decision_memory.reference_map.0", hidden + 64 + 8, 64, key
        )
        key = _init_linear(params, "decision_memory.reference_map.2", 64, 64, key)
        key = _init_linear(params, "decision_memory.member_map.0", 65, 64, key)
        key = _init_linear(params, "decision_memory.member_map.2", 64, 64, key)
        key = _init_linear(
            params, "decision_memory.record_output.0", 38 + 3 * hidden + 3 * 65, 64, key
        )
        _init_layernorm(params, "decision_memory.record_output.2", 64)
        _init_layernorm(params, "decision_memory.join_norm", hidden)
        key, k = _split(key)
        params["decision_memory.memory_type"] = (
            jax.random.normal(k, (1, summaries, hidden), dtype=jnp.float32)
            * hidden**-0.5
        )
        if config.decision_memory == "gru":
            key = _init_gru(params, "decision_memory.gru", 64, 64, key)
            key = _init_linear(
                params, "decision_memory.output", 64, summaries * hidden, key
            )
        else:
            for layer_idx in range(2):
                lp = f"decision_memory.transformer.layers.{layer_idx}"
                key = _init_mha(params, f"{lp}.self_attn", 64, key)
                _init_layernorm(params, f"{lp}.norm1", 64)
                _init_layernorm(params, f"{lp}.norm2", 64)
                key = _init_linear(params, f"{lp}.linear1", 64, 128, key)
                key = _init_linear(params, f"{lp}.linear2", 128, 64, key)
            key, k = _split(key)
            params["decision_memory.queries"] = (
                jax.random.normal(k, (1, summaries, 64), dtype=jnp.float32) / 8.0
            )
            key = _init_linear(
                params, "decision_memory.recency", 1, 64, key, bias=False
            )
            key = _init_linear(params, "decision_memory.output", 64, hidden, key)
        for prefix in ("attention", *(f"extra_attention.{i}" for i in range(dims.layers - 1))):
            params[f"{prefix}.memory_gate"] = jnp.zeros((), dtype=jnp.float32)
            key = _init_linear(
                params, f"{prefix}.memory_projection", hidden, hidden, key, bias=False
            )

    if config.recent_events:
        key = _init_projection(
            params, "recent_events", 8 + 2 * (2 * hidden + 14), hidden, key
        )

    key = _init_projection(
        params, "continuation", dims.relation + 4 * hidden, hidden, key
    )
    key = _init_projection(params, "stack_embedding", dims.stack, hidden, key)
    key = _init_linear(params, "stack_source", hidden, hidden, key, zeros=True)

    if config.stream_norm:
        _init_layernorm(params, "final_norm", hidden)
        for name in ("player", "card", "permanent", "definition", "context", "stack"):
            _init_layernorm(params, f"stream_norms.{name}", hidden)

    if config.belief_count_buckets > 0:
        if config.belief_card_vocab_size < 1:
            raise ValueError(
                "belief_card_vocab_size must be positive when belief input is enabled"
            )
        key = _init_embedding(
            params, "belief_card_embedding", config.belief_card_vocab_size, hidden, key
        )
        key = _init_embedding(
            params,
            "belief_owner_embedding",
            config.belief_owner_role_vocab_size,
            hidden,
            key,
        )
        key = _init_embedding(
            params,
            "belief_zone_embedding",
            config.belief_hidden_zone_vocab_size,
            hidden,
            key,
        )
        key = _init_projection(
            params, "belief_count_embedding", config.belief_count_buckets, hidden, key
        )
        key = _init_projection(params, "belief_global_embedding", 2, hidden, key)

    if config.focus_film:
        key = _init_linear(
            params, "focus_film", dims.focus * hidden, hidden, key, bias=False
        )

    if config.value_aggregation == "attention_readout":
        key, k = _split(key)
        params["value_readout.query"] = (
            jax.random.normal(k, (1, 1, hidden), dtype=jnp.float32) * hidden**-0.5
        )
        key = _init_mha(params, "value_readout.mha", hidden, key)

    return params


# -- pure functional building blocks -------------------------------------------


def _linear(
    x: jax.Array, weight: jax.Array, bias: jax.Array | None = None
) -> jax.Array:
    out = x @ weight.T
    return out if bias is None else out + bias


def _projection(
    params: Mapping[str, jax.Array], prefix: str, x: jax.Array
) -> jax.Array:
    h = jax.nn.relu(
        _linear(x, params[f"{prefix}.projection.0.weight"], params[f"{prefix}.projection.0.bias"])
    )
    return _linear(
        h, params[f"{prefix}.projection.2.weight"], params[f"{prefix}.projection.2.bias"]
    )


def _tanh_projection(
    params: Mapping[str, jax.Array], prefix: str, x: jax.Array
) -> jax.Array:
    h = jnp.tanh(
        _linear(x, params[f"{prefix}.projection.0.weight"], params[f"{prefix}.projection.0.bias"])
    )
    return _linear(
        h, params[f"{prefix}.projection.2.weight"], params[f"{prefix}.projection.2.bias"]
    )


def _layer_norm(
    x: jax.Array, weight: jax.Array, bias: jax.Array, eps: float = 1e-5
) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x_f32 - mean), axis=-1, keepdims=True)
    normed = (x_f32 - mean) * jax.lax.rsqrt(var + eps)
    return normed.astype(x.dtype) * weight + bias


def _take(table: jax.Array, rows: jax.Array) -> jax.Array:
    return jnp.take(table, rows, axis=0)


def _program_number(value: jax.Array) -> jax.Array:
    """Signed log magnitude matching Torch and MLX order."""
    return jnp.sign(value) * jnp.log1p(jnp.abs(value)) / 10.0


def _attention_block(
    params: Mapping[str, jax.Array],
    prefix: str,
    objects: jax.Array,
    sign: jax.Array,
    mask: jax.Array,
    keep: jax.Array,
    *,
    num_heads: int,
    pre_norm: bool,
    ownership: bool,
    live: CompactAttention[jax.Array] | None,
    live_valid: jax.Array | None,
    summaries: jax.Array | None,
    memory_gate_scale: float,
) -> jax.Array:
    if summaries is not None:
        gate = jnp.tanh(memory_gate_scale * params[f"{prefix}.memory_gate"])
        delta = (
            _linear(jnp.mean(summaries, axis=1), params[f"{prefix}.memory_projection.weight"])
            * gate
        )
        added = delta[live.batches] if live is not None else delta[:, None]
        objects = objects + added * (sign != 0).astype(objects.dtype) * keep
    owned = (
        objects + sign * params[f"{prefix}.perspective"] if ownership else objects
    )
    attention_input = (
        _layer_norm(owned, params[f"{prefix}.norm1.weight"], params[f"{prefix}.norm1.bias"])
        if pre_norm
        else owned
    )
    if live is None:
        attended = mha_forward(
            attention_input,
            attention_input,
            attention_input,
            params[f"{prefix}.mha.qkv_weight"],
            params[f"{prefix}.mha.qkv_bias"],
            params[f"{prefix}.mha.out_proj.weight"],
            params[f"{prefix}.mha.out_proj.bias"],
            num_heads=num_heads,
            mask=mask,
        )
    else:
        attended = attend_live(
            attention_input,
            params[f"{prefix}.mha.qkv_weight"],
            params[f"{prefix}.mha.qkv_bias"],
            params[f"{prefix}.mha.out_proj.weight"],
            params[f"{prefix}.mha.out_proj.bias"],
            num_heads=num_heads,
            live=live,
            live_valid=live_valid,
        )
    residual = owned + attended
    if pre_norm:
        normed2 = _layer_norm(
            residual, params[f"{prefix}.norm2.weight"], params[f"{prefix}.norm2.bias"]
        )
        mlp = _linear(
            jax.nn.relu(
                _linear(normed2, params[f"{prefix}.mlp.0.weight"], params[f"{prefix}.mlp.0.bias"])
            ),
            params[f"{prefix}.mlp.2.weight"],
            params[f"{prefix}.mlp.2.bias"],
        )
        return (residual + mlp) * keep
    x = _layer_norm(
        residual, params[f"{prefix}.norm1.weight"], params[f"{prefix}.norm1.bias"]
    )
    mlp = _linear(
        jax.nn.relu(
            _linear(x, params[f"{prefix}.mlp.0.weight"], params[f"{prefix}.mlp.0.bias"])
        ),
        params[f"{prefix}.mlp.2.weight"],
        params[f"{prefix}.mlp.2.bias"],
    )
    return (
        _layer_norm(x + mlp, params[f"{prefix}.norm2.weight"], params[f"{prefix}.norm2.bias"])
        * keep
    )


def _attention_stack(
    params: Mapping[str, jax.Array],
    objects: jax.Array,
    sign: jax.Array,
    mask: jax.Array,
    keep: jax.Array,
    *,
    layers: int,
    num_heads: int,
    stream_norm: bool,
    live: CompactAttention[jax.Array] | None,
    live_valid: jax.Array | None,
    summaries: jax.Array | None,
    memory_gate_scale: float,
) -> jax.Array:
    objects = _attention_block(
        params,
        "attention",
        objects,
        sign,
        mask,
        keep,
        num_heads=num_heads,
        pre_norm=stream_norm,
        ownership=True,
        live=live,
        live_valid=live_valid,
        summaries=summaries,
        memory_gate_scale=memory_gate_scale,
    )
    for idx in range(layers - 1):
        objects = _attention_block(
            params,
            f"extra_attention.{idx}",
            objects,
            sign,
            mask,
            keep,
            num_heads=num_heads,
            pre_norm=stream_norm,
            ownership=False,
            live=live,
            live_valid=live_valid,
            summaries=summaries,
            memory_gate_scale=memory_gate_scale,
        )
    if stream_norm:
        return (
            _layer_norm(
                objects, params["final_norm.weight"], params["final_norm.bias"]
            )
            * keep
        )
    return objects


@dataclass(frozen=True)
class _ForwardSpec:
    """Hashable static configuration for JIT specialization."""

    hidden: int
    layers: int
    heads: int
    links: int
    has_programs: bool
    catalog_records: bool
    definition_names: bool
    stream_norm: bool
    attention_on: bool
    focus_film: bool
    policy_film: bool
    recent_events: bool
    value_aggregation: str
    value_kind: str
    decision_memory: str
    decision_memory_summaries: int
    decision_memory_gate_scale: float
    catalog_size: int
    compute_dtype_name: str
    matmul_mode: str
    # Batch structural flags (vary rarely, at most a few combinations).
    use_cached_programs: bool
    has_program_rows: bool
    has_fact_programs: bool
    has_effects: bool
    has_belief: bool
    attention_mode: Literal["padded", "live", "columns", "packed_groups"]
    has_legal_actions: bool
    has_summaries: bool
    has_named_defs: bool
    # Static tuple lengths when applicable.
    packed_group_count: int = 0
    program_real_s: int = 0
    fact_prog_real_s: int = 0
    effect_real_s: int = 0


def _encode_programs_impl(
    params: Mapping[str, jax.Array],
    gather_grid: jax.Array,
    valid_grid: jax.Array,
    restore: jax.Array,
    rows: jax.Array,
    *,
    catalog_size: int,
    hidden: int,
    real_s: int,
    compute_dtype: jnp.dtype,
    matmul_mode: str,
) -> jax.Array:
    with jax.default_matmul_precision(matmul_mode):
        weights = params["semantic_cards.token_embedding.weight"].astype(compute_dtype)
        table = jnp.zeros((catalog_size + 1, hidden), dtype=compute_dtype)
        if real_s == 0:
            return table
        # Keep GRU recurrence in float32 under bfloat16 (matching Torch's packed_gru)
        # or compute_dtype? MLX uses compute_dtype; Torch uses float32. Keeping GRU
        # in float32 matches Torch closely and prevents bfloat16 recurrence drift!
        gru_dtype = jnp.float32
        _, final = gru_scan(
            weights.astype(gru_dtype),
            gather_grid,
            valid_grid,
            params["semantic_cards.encoder.input_weight"].astype(gru_dtype),
            params["semantic_cards.encoder.hidden_weight"].astype(gru_dtype),
            params["semantic_cards.encoder.input_bias"].astype(gru_dtype),
            params["semantic_cards.encoder.hidden_bias"].astype(gru_dtype),
        )
        encoded = _take(final[:real_s], restore).astype(compute_dtype)
        return table.at[rows].add(encoded)


_encode_programs_jit = jax.jit(
    _encode_programs_impl,
    static_argnames=("catalog_size", "hidden", "real_s", "compute_dtype", "matmul_mode"),
)


def _forward_heads_impl(
    params: Mapping[str, jax.Array],
    arrays: Mapping[str, jax.Array],
    spec: _ForwardSpec,
) -> tuple[jax.Array, jax.Array]:
    """Pure functional ActorCritic forward compiled into one XLA executable."""
    compute_dtype = jnp.bfloat16 if spec.compute_dtype_name == "bfloat16" else jnp.float32
    with jax.default_matmul_precision(spec.matmul_mode):
        # Cast master weights differentiably when running in bfloat16.
        if compute_dtype == jnp.bfloat16:
            p = {k: v.astype(compute_dtype) for k, v in params.items()}
        else:
            p = params

        hidden = spec.hidden
        b = arrays["agent_player"].shape[0]

        def stream(name: str, x: jax.Array) -> jax.Array:
            if not spec.stream_norm:
                return x
            return _layer_norm(
                x, p[f"stream_norms.{name}.weight"], p[f"stream_norms.{name}.bias"]
            )

        def def_table(table: jax.Array) -> jax.Array:
            if not spec.stream_norm:
                return table
            normed = _layer_norm(
                table[1:],
                p["stream_norms.definition.weight"],
                p["stream_norms.definition.bias"],
            )
            return jnp.concatenate(
                [jnp.zeros((1, table.shape[1]), dtype=normed.dtype), normed], axis=0
            )

        def masked_norm(
            norm_prefix: str, x: jax.Array, weights: jax.Array
        ) -> jax.Array:
            if not spec.stream_norm:
                return x
            present = jnp.any(
                (weights > 0).reshape(weights.shape[0], weights.shape[1], -1),
                axis=-1,
            )
            return (
                _layer_norm(
                    x, p[f"{norm_prefix}.weight"], p[f"{norm_prefix}.bias"]
                )
                * present.astype(compute_dtype)[..., None]
            )

        # 1. Semantic card programs.
        programs: jax.Array | None = None
        if spec.has_programs:
            if spec.use_cached_programs:
                programs = arrays["cached_programs"].astype(compute_dtype)
            elif spec.has_program_rows:
                programs = _encode_programs_impl(
                    params,
                    arrays["prog_gather"],
                    arrays["prog_valid"],
                    arrays["prog_restore"],
                    arrays["prog_rows"],
                    catalog_size=spec.catalog_size,
                    hidden=hidden,
                    real_s=spec.program_real_s,
                    compute_dtype=compute_dtype,
                    matmul_mode=spec.matmul_mode,
                )
            else:
                programs = jnp.zeros((spec.catalog_size + 1, hidden), dtype=compute_dtype)

        if programs is None:
            raw_table = p["card_definitions.weight"]
            definitions = def_table(
                jnp.concatenate(
                    [jax.lax.stop_gradient(raw_table[:1]), raw_table[1:]], axis=0
                )
            )
        else:
            if spec.definition_names and spec.has_named_defs:
                names_emb = _take(
                    p["name_candidates.embedding.weight"], arrays["named_names"]
                )
                public_programs = programs.at[arrays["named_rows"]].add(names_emb)
            else:
                public_programs = programs
            definitions = def_table(public_programs)

        tokens = (
            p["semantic_cards.token_embedding.weight"]
            if spec.catalog_records
            else None
        )

        # 2. Object table: players, cards, permanents, stack, optional belief.
        card_programs = _take(definitions, arrays["card_rows"])
        agent_player = stream(
            "player",
            _projection(
                p, "player_embedding", arrays["agent_player"].astype(compute_dtype)
            ),
        )
        opponent_player = stream(
            "player",
            _projection(
                p, "player_embedding", arrays["opponent_player"].astype(compute_dtype)
            ),
        )
        if spec.has_programs:
            attenuation = 1.0 if spec.stream_norm else 60.0
            known_counts = arrays["known_counts"].astype(compute_dtype)
            known = jnp.sum(
                _take(definitions, arrays["known_rows"])
                * known_counts[..., None]
                / attenuation,
                axis=2,
            )
            known = masked_norm("semantic_cards.hand_norm", known, known_counts)

            lib_weights = arrays["library_weights"].astype(compute_dtype)
            lib_pooled = jnp.sum(
                _take(definitions, arrays["library_rows"])
                * lib_weights[..., None]
                / attenuation,
                axis=2,
            )
            lib_proj = _linear(lib_pooled, p["semantic_cards.library_projection.weight"])
            known = known + masked_norm(
                "semantic_cards.library_norm", lib_proj, lib_weights
            )

            deck_counts = arrays["deck_counts"].astype(compute_dtype)
            deck_pooled = jnp.einsum(
                "bsrh,bsrc->bsch",
                _take(definitions, arrays["deck_rows"]),
                deck_counts,
            ).reshape(b, 2, 4 * hidden)
            deck_proj = _linear(
                deck_pooled,
                p["semantic_cards.decklist_projection.weight"],
                p["semantic_cards.decklist_projection.bias"],
            )
            known = known + masked_norm(
                "semantic_cards.decklist_norm", deck_proj, deck_counts
            )
            agent_player = agent_player + known[:, 0:1]
            opponent_player = opponent_player + known[:, 1:2]

        agent_cards = (
            stream(
                "card",
                _projection(
                    p, "card_embedding", arrays["agent_cards"].astype(compute_dtype)
                ),
            )
            + card_programs[:, 0]
        )
        opponent_cards = (
            stream(
                "card",
                _projection(
                    p, "card_embedding", arrays["opponent_cards"].astype(compute_dtype)
                ),
            )
            + card_programs[:, 1]
        )
        permanents = stream(
            "permanent",
            _projection(
                p, "perm_embedding", arrays["permanents"].astype(compute_dtype)
            ),
        ) + _take(definitions, arrays["permanent_rows"])
        stack = stream(
            "stack",
            _projection(
                p, "stack_embedding", arrays["stack"].astype(compute_dtype)
            ),
        ) + _take(definitions, arrays["stack_rows"])

        parts = [
            agent_player,
            opponent_player,
            agent_cards,
            opponent_cards,
            permanents[:, 0],
            permanents[:, 1],
            stack,
        ]
        if spec.has_belief:
            b_rows = (
                _take(p["belief_card_embedding.weight"], arrays["belief_cards"])
                + _take(p["belief_owner_embedding.weight"], arrays["belief_owners"])
                + _take(p["belief_zone_embedding.weight"], arrays["belief_zones"])
                + _projection(
                    p,
                    "belief_count_embedding",
                    arrays["belief_probs"].astype(compute_dtype),
                )
            )
            parts.append(b_rows * arrays["belief_valid"].astype(compute_dtype)[..., None])
            parts.append(
                _projection(
                    p,
                    "belief_global_embedding",
                    arrays["belief_globals"].astype(compute_dtype),
                )[:, None]
            )

        objects = jnp.concatenate(parts, axis=1)
        count = objects.shape[1]

        # 3. Permanent links.
        card_count = arrays["agent_cards"].shape[1]
        perm_per_seat = arrays["permanents"].shape[2]
        perm_start = 2 + 2 * card_count
        perm_count = 2 * perm_per_seat
        flat_obj = objects.reshape(b * count, hidden)
        perms_slice = objects[:, perm_start : perm_start + perm_count]
        delta = jnp.zeros_like(flat_obj)
        local = jnp.zeros_like(perms_slice)
        for idx in range(spec.links):
            targets = arrays[f"link_targets_{idx}"]
            linked = arrays[f"link_masks_{idx}"].astype(compute_dtype)[..., None]
            to_vec = _linear(
                perms_slice,
                p[f"link_to_target.{idx}.weight"],
                p[f"link_to_target.{idx}.bias"],
            )
            delta = delta.at[targets].add((to_vec * linked).reshape(-1, hidden))
            from_vec = _linear(
                _take(flat_obj, targets).reshape(perms_slice.shape),
                p[f"link_from_target.{idx}.weight"],
                p[f"link_from_target.{idx}.bias"],
            )
            local = local + from_vec * linked
        objects = (objects + delta.reshape(b, count, hidden)).at[
            :, perm_start : perm_start + perm_count
        ].add(local)

        # 4. Stack sources.
        stack_start = perm_start + perm_count
        stack_count = arrays["stack"].shape[1]
        sources = _take(
            objects.reshape(b * count, hidden), arrays["stack_targets"]
        ).reshape(b, stack_count, hidden)
        stack_delta = (
            _linear(sources, p["stack_source.weight"], p["stack_source.bias"])
            * arrays["stack_mask"].astype(compute_dtype)[..., None]
        )
        objects = objects.at[:, stack_start : stack_start + stack_count].add(stack_delta)

        # 5. Facts.
        f_kinds = arrays["fact_kinds"]
        f_shape = f_kinds.shape
        if tokens is None:
            f_ids = (
                _take(p["facts.ident.weight"], arrays["fact_id_rows"])
                + _take(p["facts.detail.weight"], arrays["fact_detail_rows"])
                + _take(p["facts.source.weight"], arrays["fact_source_rows"])
            )
        else:
            f_ids = (
                _take(tokens, arrays["fact_id_rows"])
                * arrays["fact_id_mask"].astype(compute_dtype)[..., None]
                + _take(tokens, arrays["fact_detail_rows"])
                * arrays["fact_detail_mask"].astype(compute_dtype)[..., None]
                + _take(tokens, arrays["fact_token_rows"])
                * arrays["fact_token_mask"].astype(compute_dtype)[..., None]
                + _take(definitions, arrays["fact_source_rows"])
            )
        hidden_rows = (
            _take(p["facts.kind.weight"], f_kinds)
            + f_ids
            + _linear(
                arrays["fact_columns"].astype(compute_dtype),
                p["facts.numeric.weight"],
                p["facts.numeric.bias"],
            )
        )
        if spec.has_fact_programs:
            flat_f = hidden_rows.reshape(-1, hidden)
            prog_num = _program_number(
                arrays["fp_numbers"].astype(jnp.float32)
            ).astype(compute_dtype)[:, None]
            prog_vec = _take(flat_f, arrays["fp_rows"]) + _linear(
                prog_num,
                p["facts.program_numeric.weight"],
                p["facts.program_numeric.bias"],
            )
            gru_dtype = jnp.float32
            all_s, _ = gru_scan(
                prog_vec.astype(gru_dtype),
                arrays["fp_gather"],
                arrays["fp_valid"],
                params["facts.program_sequence.input_weight"].astype(gru_dtype),
                params["facts.program_sequence.hidden_weight"].astype(gru_dtype),
                params["facts.program_sequence.input_bias"].astype(gru_dtype),
                params["facts.program_sequence.hidden_bias"].astype(gru_dtype),
            )
            packed_states = all_s.reshape(-1, hidden)[arrays["fp_packed_coords"]].astype(
                compute_dtype
            )
            prog_vec = prog_vec + _take(packed_states, arrays["fp_unpack"])
            flat_f = jnp.where(
                arrays["fp_mask"][:, None],
                _take(prog_vec, arrays["fp_positions"]),
                flat_f,
            )
            hidden_rows = flat_f.reshape(*f_shape, hidden)
        f_encoded = (
            _linear(
                jnp.tanh(hidden_rows), p["facts.output.weight"], p["facts.output.bias"]
            )
            * arrays["fact_linked"].astype(compute_dtype)[..., None]
        )
        # Allocate 1 extra discard slot at index b*count for padded targets.
        f_delta = jnp.zeros((b * count + 1, hidden), dtype=compute_dtype).at[
            arrays["fact_targets"]
        ].add(f_encoded.reshape(-1, hidden))
        objects = objects + f_delta[: b * count].reshape(b, count, hidden)

        # 6. Shared effects.
        if spec.has_effects:
            flat_obj = objects.reshape(b * count, hidden)
            eff_ctrl = (
                _take(flat_obj, arrays["eff_controller"])
                * arrays["eff_controller_mask"].astype(compute_dtype)[:, None]
            )
            eff_src = (
                _take(flat_obj, arrays["eff_source_object"])
                * arrays["eff_source_object_mask"].astype(compute_dtype)[:, None]
            )
            eff_header = _linear(
                jnp.concatenate(
                    [arrays["eff_numeric"].astype(compute_dtype), eff_ctrl, eff_src],
                    axis=-1,
                ),
                p["shared_effects.header.weight"],
                p["shared_effects.header.bias"],
            )
            if tokens is None:
                eff_mod = _take(
                    p["shared_effects.modification.weight"], arrays["eff_mod_rows"]
                )
                eff_sources = _take(
                    p["shared_effects.source.weight"], arrays["eff_src_rows"]
                )
                eff_detail = _take(
                    p["shared_effects.detail.weight"], arrays["eff_det_rows"]
                )
            else:
                eff_mod = _take(tokens, arrays["eff_mod_rows"])
                eff_sources = _take(definitions, arrays["eff_src_rows"])
                eff_detail = _take(tokens, arrays["eff_det_rows"])
            eff_det_num = _program_number(
                arrays["eff_det_numbers"].astype(jnp.float32)
            ).astype(compute_dtype)[:, None]
            eff_detail = (
                eff_detail
                + _take(p["shared_effects.detail_kind.weight"], arrays["eff_det_kinds"])
                + _linear(
                    eff_det_num,
                    p["shared_effects.detail_number.weight"],
                    p["shared_effects.detail_number.bias"],
                )
                * arrays["eff_det_is_num"].astype(compute_dtype)[:, None]
            )
            eff_table = jnp.concatenate(
                [
                    jnp.stack(
                        [eff_mod, eff_sources, jnp.tanh(eff_header)], axis=1
                    ).reshape(-1, hidden),
                    eff_detail,
                ],
                axis=0,
            )
            eff_seq = _take(eff_table, arrays["eff_token_indexes"])
            gru_dtype = jnp.float32
            _, eff_final = gru_scan(
                eff_seq.astype(gru_dtype),
                arrays["eff_gather"],
                arrays["eff_valid"],
                params["shared_effects.reducer.gru.input_weight"].astype(gru_dtype),
                params["shared_effects.reducer.gru.hidden_weight"].astype(gru_dtype),
                params["shared_effects.reducer.gru.input_bias"].astype(gru_dtype),
                params["shared_effects.reducer.gru.hidden_bias"].astype(gru_dtype),
            )
            eff_pooled = _take(
                eff_final[: spec.effect_real_s], arrays["eff_restore"]
            ).astype(compute_dtype)
            eff_encoded = _linear(
                jnp.tanh(eff_pooled),
                p["shared_effects.reducer.output.weight"],
                p["shared_effects.reducer.output.bias"],
            )
            eff_delta = jnp.zeros((b * count + 1, hidden), dtype=compute_dtype).at[
                arrays["eff_routes"]
            ].add(
                _take(eff_encoded, arrays["eff_member_records"])
                * arrays["eff_member_valid"].astype(compute_dtype)[:, None]
            )
            objects = objects + eff_delta[: b * count].reshape(b, count, hidden)

        # 7. Continuation relations and recent events.
        flat_obj = objects.reshape(b * count, hidden)
        rel_linked = [
            _take(flat_obj, arrays[f"rel_obj_{i}"]).reshape(b, -1, hidden)
            * arrays[f"rel_mask_{i}"].astype(compute_dtype)[..., None]
            for i in range(2)
        ]
        rel_defs = _take(definitions, arrays["rel_rows"])
        rel_valid = arrays["rel_valid"].astype(compute_dtype)
        rel_encoded = (
            _tanh_projection(
                p,
                "continuation",
                jnp.concatenate(
                    [
                        arrays["rel_features"].astype(compute_dtype),
                        *rel_linked,
                        rel_defs[:, :, 0],
                        rel_defs[:, :, 1],
                    ],
                    axis=-1,
                ),
            )
            * rel_valid[..., None]
        )
        rel_rows = rel_encoded.shape[1]
        rel_count = jnp.sum(rel_valid, axis=1, keepdims=True)
        shared = jnp.sum(rel_encoded, axis=1) / jnp.maximum(rel_count, 1.0)
        frames = arrays["frame_indexes"]
        pooled_frames = jnp.zeros((b * rel_rows, hidden), dtype=compute_dtype).at[
            frames
        ].add(rel_encoded.reshape(b * rel_rows, hidden))
        frame_counts = jnp.zeros((b * rel_rows,), dtype=compute_dtype).at[frames].add(
            rel_valid.reshape(-1)
        )
        frame_context = pooled_frames / jnp.maximum(frame_counts, 1.0)[:, None]
        present = rel_count > 0

        if spec.recent_events:
            ev_feats = [
                (arrays["ev_kinds"][..., None] == jnp.arange(6)).astype(compute_dtype),
                arrays["ev_amounts"].astype(compute_dtype),
                jnp.log1p(arrays["ev_ages"].astype(jnp.float32)).astype(compute_dtype)[
                    ..., None
                ],
            ]
            for idx in range(2):
                ctx = _take(flat_obj, arrays["ev_focus"][..., idx])
                ev_feats.extend(
                    (
                        _take(definitions, arrays["ev_definitions"][..., idx]),
                        ctx
                        * arrays["ev_focus_mask"][..., idx, None].astype(compute_dtype),
                        (
                            arrays["ev_owners"][..., idx, None] == jnp.arange(3)
                        ).astype(compute_dtype),
                        (
                            arrays["ev_zones"][..., idx, None] == jnp.arange(8)
                        ).astype(compute_dtype),
                        (
                            arrays["ev_status"][..., idx, None] == jnp.arange(3)
                        ).astype(compute_dtype),
                    )
                )
            ev_encoded = _tanh_projection(
                p, "recent_events", jnp.concatenate(ev_feats, axis=-1)
            )
            ev_valid = arrays["ev_validity"].astype(compute_dtype)
            ev_counts = arrays["ev_counts"].astype(compute_dtype)
            ev_pooled = jnp.sum(ev_encoded * ev_valid[..., None], axis=1) / jnp.maximum(
                ev_counts, 1.0
            )
            shared = shared + ev_pooled
            present = present | jnp.any(arrays["ev_validity"] != 0, axis=-1, keepdims=True)

        if spec.stream_norm:
            shared = stream("context", shared) * present.astype(compute_dtype)

        validity = arrays["validity"].astype(compute_dtype)
        objects = objects + shared[:, None] * validity[..., None]

        # 8. Object attention stack.
        summaries = arrays["summaries"].astype(compute_dtype) if spec.has_summaries else None
        if not spec.attention_on:
            encoded = objects
        else:
            sign = jnp.where(arrays["is_agent"], 1.0, -1.0).astype(compute_dtype)[
                ..., None
            ]
            if spec.attention_mode == "packed_groups":
                enc_parts = []
                flat_o = objects.reshape(-1, hidden)
                flat_s = sign.reshape(-1, 1)
                for g_idx in range(spec.packed_group_count):
                    slots = arrays[f"pg_{g_idx}"]
                    indices = jnp.maximum(slots, 0)
                    att = _take(flat_o, indices)
                    own = _take(flat_s, indices)
                    keep_b = slots >= 0
                    mask_g = keep_b[:, None, None, :]
                    keep_f = keep_b[..., None].astype(compute_dtype)
                    att = _attention_stack(
                        p,
                        att,
                        own,
                        mask_g,
                        keep_f,
                        layers=spec.layers,
                        num_heads=spec.heads,
                        stream_norm=spec.stream_norm,
                        live=None,
                        live_valid=None,
                        summaries=None,
                        memory_gate_scale=spec.decision_memory_gate_scale,
                    )
                    enc_parts.append(att.reshape(-1, hidden))
                enc_parts.append(jnp.zeros((1, hidden), dtype=compute_dtype))
                encoded = _take(jnp.concatenate(enc_parts, axis=0), arrays["pg_restore"])
            else:
                attended, att_validity = objects, validity
                att_count = count
                if spec.attention_mode == "columns":
                    cols = arrays["attention_columns"]
                    attended = jnp.take(objects, cols, axis=1)
                    att_validity = jnp.take(validity, cols, axis=1)
                    sign = jnp.take(sign, cols, axis=1)
                if spec.value_aggregation == "value_token":
                    vtok = jnp.broadcast_to(p["value_token"], (b, 1, hidden))
                    attended = jnp.concatenate((attended, vtok), axis=1)
                    sign = jnp.concatenate(
                        (sign, jnp.zeros_like(sign[:, :1])), axis=1
                    )
                    att_validity = jnp.concatenate(
                        (att_validity, jnp.ones_like(att_validity[:, :1])), axis=1
                    )
                    if spec.attention_mode == "columns":
                        att_count += 1
                att_shape = attended.shape
                if spec.attention_mode == "live":
                    live_idx = arrays["live_index"]
                    live_valid = arrays["live_valid"]
                    live_att = CompactAttention(
                        arrays["live_batches"],
                        arrays["live_slots"],
                        arrays["live_key_mask"].astype(compute_dtype),
                    )
                    flat_att = attended.reshape(-1, hidden)
                    flat_sign = sign.reshape(-1, 1)
                    packed_att = jnp.where(
                        live_valid[:, None], _take(flat_att, live_idx), 0.0
                    )
                    packed_sign = jnp.where(
                        live_valid[:, None], _take(flat_sign, live_idx), 0.0
                    )
                    keep = live_valid[:, None].astype(compute_dtype)
                    out_packed = _attention_stack(
                        p,
                        packed_att,
                        packed_sign,
                        live_att.key_mask,
                        keep,
                        layers=spec.layers,
                        num_heads=spec.heads,
                        stream_norm=spec.stream_norm,
                        live=live_att,
                        live_valid=live_valid,
                        summaries=summaries,
                        memory_gate_scale=spec.decision_memory_gate_scale,
                    )
                    total_slots = att_shape[0] * att_shape[1]
                    scatter_idx = jnp.where(live_valid, live_idx, total_slots)
                    restored = jnp.zeros(
                        (total_slots + 1, hidden), dtype=compute_dtype
                    ).at[scatter_idx].set(out_packed)
                    encoded = restored[:total_slots].reshape(att_shape)
                else:
                    keep = att_validity[..., None]
                    mask = (att_validity != 0)[:, None, None, :]
                    out_att = _attention_stack(
                        p,
                        attended,
                        sign,
                        mask,
                        keep,
                        layers=spec.layers,
                        num_heads=spec.heads,
                        stream_norm=spec.stream_norm,
                        live=None,
                        live_valid=None,
                        summaries=summaries,
                        memory_gate_scale=spec.decision_memory_gate_scale,
                    )
                    if spec.attention_mode == "columns":
                        cols_out = arrays["attention_columns_out"]
                        restored = jnp.zeros(
                            (b, att_count, hidden), dtype=out_att.dtype
                        )
                        encoded = restored.at[:, cols_out].set(out_att)
                    else:
                        encoded = out_att

        # 9. Critic head.
        agg = spec.value_aggregation
        if agg == "value_token":
            v_in = encoded[:, -1]
        elif agg == "attention_readout":
            q = jnp.broadcast_to(p["value_readout.query"], (b, 1, hidden))
            v_mask = (validity != 0)[:, None, None, :]
            v_in = mha_forward(
                q,
                encoded,
                encoded,
                p["value_readout.mha.qkv_weight"],
                p["value_readout.mha.qkv_bias"],
                p["value_readout.mha.out_proj.weight"],
                p["value_readout.mha.out_proj.bias"],
                num_heads=spec.heads,
                mask=v_mask,
            )[:, 0]
        else:
            v_in = encoded
        v_proj = jax.nn.relu(
            _linear(v_in, p["value_head.0.weight"], p["value_head.0.bias"])
        )
        if agg == "historical_mean":
            v_proj = jnp.mean(v_proj, axis=1)
        elif agg == "masked_mean":
            v_proj = jnp.sum(v_proj * validity[..., None], axis=1) / jnp.maximum(
                jnp.sum(validity, axis=1, keepdims=True), 1.0
            )
        v_h = jax.nn.relu(
            _linear(v_proj, p["value_head.3.weight"], p["value_head.3.bias"])
        )
        values = _linear(v_h, p["value_head.5.weight"], p["value_head.5.bias"])

        # 10. Policy head over legal actions.
        encoded_objects = encoded[:, :count]
        legal = arrays["legal"]
        if not spec.has_legal_actions:
            return jnp.full(legal.shape, -1e8, dtype=jnp.float32), values

        legal_batches = arrays["legal_batches"]
        actions = _projection(
            p, "action_embedding", arrays["action_features"].astype(compute_dtype)
        )
        actions = (
            actions
            + _take(frame_context, arrays["action_frames"])
            * arrays["action_frame_mask"].astype(compute_dtype)[:, None]
        )
        names_w = p["name_candidates.embedding.weight"]
        actions = (
            actions
            + _take(names_w, arrays["name_rows"])
            * arrays["name_mask"].astype(compute_dtype)[:, None]
        )
        prefix = jnp.concatenate(
            [jnp.zeros((1, hidden), dtype=names_w.dtype), jnp.cumsum(names_w[1:], axis=0)],
            axis=0,
        )
        totals = _take(prefix, arrays["group_last"]) - _take(
            prefix, arrays["group_first"]
        )
        actions = (
            actions
            + totals
            / arrays["group_counts"].astype(compute_dtype)[:, None]
            * arrays["group_mask"].astype(compute_dtype)[:, None]
        )
        if programs is not None:
            actions = actions + _take(programs, arrays["candidate_rows"])
        actions = actions + _take(shared, legal_batches)

        post = encoded_objects.reshape(b * count, hidden)
        focus = arrays["focus"]
        focused = _take(post, focus.reshape(-1)).reshape(*focus.shape, hidden)
        focused = (
            focused * arrays["focus_mask"].astype(compute_dtype)[..., None]
        ).reshape(focus.shape[0], -1)
        if spec.focus_film:
            actions = actions * (1.0 + _linear(focused, p["focus_film.weight"]))
        informed = _projection(
            p, "action_layer", jnp.concatenate([actions, focused], axis=-1)
        )
        if spec.policy_film:
            valid_mask = validity[..., None]
            pooled_state = jnp.sum(encoded_objects * valid_mask, axis=1) / jnp.maximum(
                jnp.sum(valid_mask, axis=1), 1.0
            )
            film = _linear(
                pooled_state, p["policy_film.weight"], p["policy_film.bias"]
            )
            informed = informed * (1.0 + _take(film, legal_batches))
        scores_h = jax.nn.relu(
            _linear(informed, p["policy_head.0.weight"], p["policy_head.0.bias"])
        )
        scores = _linear(
            scores_h, p["policy_head.2.weight"], p["policy_head.2.bias"]
        )[:, 0].astype(jnp.float32)
        logits = jnp.where(
            legal,
            _take(scores, arrays["logit_positions"].reshape(-1)).reshape(legal.shape),
            -1e8,
        )
        return logits, values


_forward_heads_jit = jax.jit(_forward_heads_impl, static_argnames=("spec",))


def compile_counts() -> dict[str, int]:
    """Return XLA compilation cache sizes for profiling."""
    return {
        "forward_heads": int(_forward_heads_jit._cache_size()),
        "encode_programs": int(_encode_programs_jit._cache_size()),
    }


# -- padding helpers for bounded XLA shapes ------------------------------------


def _pad_1d(arr: np.ndarray, target: int, fill: int | float | bool = 0) -> np.ndarray:
    n = arr.shape[0]
    if n >= target:
        return arr
    pad_shape = (target - n, *arr.shape[1:])
    pad = np.full(pad_shape, fill, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def _pad_batch_axis(
    arr: np.ndarray, target_b: int, fill: int | float | bool = 0
) -> np.ndarray:
    b = arr.shape[0]
    if b >= target_b:
        return arr
    pad_shape = (target_b - b, *arr.shape[1:])
    pad = np.full(pad_shape, fill, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def _coarse_bucket(n: int, *, minimum: int, step_factor: int = 2) -> int:
    if n <= 0:
        return 0
    size = minimum
    while size < n:
        size *= step_factor
    return size


# -- policy class --------------------------------------------------------------


@dataclass
class _Static:
    """Per-model constants, precomputed catalog schedule and inference caches."""

    named_rows: jax.Array
    named_names: jax.Array
    full_prog_gather: jax.Array | None
    full_prog_valid: jax.Array | None
    full_prog_restore: jax.Array | None
    full_prog_rows: jax.Array | None
    full_prog_real_s: int
    tables: Tables
    space: ObservationSpace
    cache: dict[str, jax.Array] = field(default_factory=dict)
    binding_cache: admission.BindingCache = field(
        default_factory=admission.BindingCache
    )


def _params_version(params: Mapping[str, jax.Array]) -> tuple[int, ...]:
    return tuple(id(v) for v in params.values())


class JAXActorCritic:
    """JAX `BackendPolicy`: canonical float32 parameters + compiled XLA forward."""

    def __init__(
        self,
        dims: Dimensions,
        tables: Tables,
        config: ModelConfig,
        space: ObservationSpace,
        *,
        device: str | jax.Device = "cpu",
        precision: JAXPrecision | Precision | None = None,
        bucketed_shapes: bool = False,
        live_tokens: bool = False,
        seed: int = 0,
    ) -> None:
        admission.history_config(config, space)
        target = jax_device(device)
        if precision is None:
            precision = default_precision(dims.hidden)
        precision_dtype(precision)
        self._precision: JAXPrecision = (
            "bfloat16" if precision == "bfloat16" else precision
        )
        self._device: jax.Device = target
        self._in_forward_precision: bool = False
        self._traced_params: dict[str, jax.Array] | None = None
        self.dims = dims
        self.config = config
        self.bucketed_shapes = bucketed_shapes
        self.live_tokens = live_tokens
        self.value_semantic: Literal["signed_outcome", "win_logit"] | None = (
            "signed_outcome" if config.value_kind == "categorical_wdl" else None
        )
        self.belief_binding: BeliefCheckpointBinding | None = None

        key = jax.random.key(seed)
        raw_params = init_policy_params(dims, tables, config, key)
        self.params: dict[str, jax.Array] = {
            k: jax.device_put(v, target) for k, v in raw_params.items()
        }

        has_prog = tables.definition_rows is not None
        named = (
            np.flatnonzero(tables.name_definitions)
            if has_prog
            else np.empty(0, np.int64)
        )
        full_prog_gather = None
        full_prog_valid = None
        full_prog_restore = None
        full_prog_rows = None
        full_prog_real_s = 0
        if has_prog:
            full = tables.full_programs
            if len(full.rows):
                sched = dense_schedule(full.tokens, full.schedule.sizes, bucketed=False)
                full_prog_gather = jax.device_put(sched.gather_grid, target)
                full_prog_valid = jax.device_put(sched.valid_grid, target)
                full_prog_restore = jax.device_put(
                    full.schedule.restore.astype(np.int32), target
                )
                full_prog_rows = jax.device_put(full.rows.astype(np.int32), target)
                full_prog_real_s = sched.real_sequences

        self._static = _Static(
            named_rows=jax.device_put(
                tables.name_program_rows[named].astype(np.int32), target
            ),
            named_names=jax.device_put(named.astype(np.int32), target),
            full_prog_gather=full_prog_gather,
            full_prog_valid=full_prog_valid,
            full_prog_restore=full_prog_restore,
            full_prog_rows=full_prog_rows,
            full_prog_real_s=full_prog_real_s,
            tables=tables,
            space=space,
        )
        self._rng_key = jax.random.key(seed)

    @property
    def device(self) -> jax.Device:
        return self._device

    @property
    def device_type(self) -> str:
        return device_name(self._device)

    @property
    def precision(self) -> JAXPrecision:
        return self._precision

    @property
    def compute_dtype(self) -> jnp.dtype:
        return (
            precision_dtype(self._precision)
            if self._in_forward_precision
            else jnp.float32
        )

    def set_precision(self, precision: JAXPrecision | Precision) -> None:
        precision_dtype(precision)
        if self._in_forward_precision:
            raise ValueError("change precision outside the forward precision scope")
        if precision != self._precision:
            self.clear_cache()
            self._precision = precision

    @contextmanager
    def forward_precision(self) -> Iterator[None]:
        if self._in_forward_precision:
            yield
            return
        self._in_forward_precision = True
        try:
            yield
        finally:
            self._in_forward_precision = False

    @contextmanager
    def bind_params(self, traced_params: dict[str, jax.Array]) -> Iterator[None]:
        previous = self._traced_params
        self._traced_params = traced_params
        try:
            yield
        finally:
            self._traced_params = previous

    def _active_params(self) -> dict[str, jax.Array]:
        return self._traced_params if self._traced_params is not None else self.params

    def to(self, device: str | jax.Device) -> "JAXActorCritic":
        target = jax_device(device)
        if target == self._device:
            return self
        self.clear_cache()
        self._device = target
        self.params = {k: jax.device_put(v, target) for k, v in self.params.items()}
        st = self._static
        st.named_rows = jax.device_put(st.named_rows, target)
        st.named_names = jax.device_put(st.named_names, target)
        if st.full_prog_gather is not None:
            st.full_prog_gather = jax.device_put(st.full_prog_gather, target)
            st.full_prog_valid = jax.device_put(st.full_prog_valid, target)
            st.full_prog_restore = jax.device_put(st.full_prog_restore, target)
            st.full_prog_rows = jax.device_put(st.full_prog_rows, target)
        return self

    def eval(self) -> "JAXActorCritic":
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "JAXActorCritic":
        """Copy parameters and mutable flags for EMA while sharing immutable device tables."""
        clone = object.__new__(JAXActorCritic)
        memo[id(self)] = clone
        clone._precision = self._precision
        clone._device = self._device
        clone._in_forward_precision = False
        clone._traced_params = None
        clone.dims = self.dims
        clone.config = self.config
        clone.bucketed_shapes = self.bucketed_shapes
        clone.live_tokens = self.live_tokens
        clone.value_semantic = self.value_semantic
        clone.belief_binding = self.belief_binding
        clone.params = {k: jnp.array(v, copy=True) for k, v in self.params.items()}
        st = self._static
        clone._static = _Static(
            named_rows=st.named_rows,
            named_names=st.named_names,
            full_prog_gather=st.full_prog_gather,
            full_prog_valid=st.full_prog_valid,
            full_prog_restore=st.full_prog_restore,
            full_prog_rows=st.full_prog_rows,
            full_prog_real_s=st.full_prog_real_s,
            tables=st.tables,
            space=st.space,
        )
        clone._rng_key = self._rng_key
        return clone

    @property
    def readings(self) -> Readings:
        return self._static.tables.layout.readings

    @property
    def observation_space(self) -> ObservationSpace:
        return self._static.space

    @property
    def parameter_count(self) -> int:
        return sum(int(value.size) for value in self.params.values())

    @property
    def belief_count_buckets(self) -> int:
        return self.config.belief_count_buckets

    @property
    def has_programs(self) -> bool:
        return self._static.tables.definition_rows is not None

    @property
    def resident_bytes(self) -> int:
        tables = self._static.tables
        buffers = [getattr(tables, name) for name in Tables.BUFFERS]
        return (
            sum(int(value.nbytes) for value in self.params.values())
            + sum(int(value.nbytes) for value in buffers if value is not None)
            + (
                (len(tables.catalog_lengths) + 1) * self.dims.hidden * 4
                if self.has_programs
                else 0
            )
        )

    def buffers(self) -> dict[str, np.ndarray]:
        tables = self._static.tables
        exported: dict[str, np.ndarray] = {}
        for field_name, buffer_name in Tables.BUFFERS.items():
            value = getattr(tables, field_name)
            if value is None or (value.size == 0 and field_name != "is_agent"):
                continue
            exported[buffer_name] = (
                value[None] if field_name == "is_agent" and value.ndim == 1 else value
            )
        return exported

    def object_trimming(self) -> bool:
        return object_trimming(self.config)

    def admit_belief(self, belief_schema: BeliefEncodingSchema) -> None:
        belief_schema.admit_model(self.config)

    @staticmethod
    def normalize_logits(logits: np.ndarray, *, double: bool = False) -> np.ndarray:
        if double:
            values = np.asarray(logits, np.float64)
            weights = np.exp(values - values.max(axis=-1, keepdims=True))
            return weights / weights.sum(axis=-1, keepdims=True)
        return to_numpy(jax.nn.softmax(jnp.asarray(logits, dtype=jnp.float32), axis=-1))

    def inference_scope(self, *, cache_catalog: bool = True) -> "PolicyInference":
        return PolicyInference(self, cache_catalog=cache_catalog)

    def memory_gates(self) -> dict[str, float]:
        if self.config.decision_memory == "none":
            return {}
        prefixes = (
            "attention",
            *(f"extra_attention.{i}" for i in range(self.dims.layers - 1)),
        )
        return {
            f"gate_{i}": float(
                jnp.tanh(
                    self.config.decision_memory_gate_scale
                    * self.params[f"{prefix}.memory_gate"]
                )
            )
            for i, prefix in enumerate(prefixes)
        }

    def _binding(self) -> str:
        return self._static.binding_cache.get(
            self.config, self.observation_space, self.readings
        )

    def prepare(
        self,
        obs: PolicyObservation,
        *,
        inference: bool = False,
        belief: BeliefRows[np.ndarray] | None = None,
        memory_roots: Mapping[str, int] | None = None,
    ) -> Prepared[np.ndarray]:
        measured = self._admit_observation(obs, belief)
        return self._prepare_rows(measured, inference, belief, memory_roots)

    def prepare_admitted(
        self,
        obs: PolicyObservation,
        *,
        inference: bool = False,
        belief: BeliefRows[np.ndarray] | None = None,
        needs: np.ndarray | None = None,
        memory_roots: Mapping[str, int] | None = None,
    ) -> Prepared[np.ndarray]:
        space = self._static.space
        rows = observation_spans(
            obs,
            space,
            bucketed=self.bucketed_shapes,
            objects=self.object_trimming(),
            minimum_needs=needs,
        )
        return self._prepare_rows(rows, inference, belief, memory_roots)

    def _prepare_rows(
        self,
        obs: ObservationSpans,
        inference: bool,
        belief: BeliefRows[np.ndarray] | None,
        memory_roots: Mapping[str, int] | None,
    ) -> Prepared[np.ndarray]:
        attention: AttentionLayout = "padded"
        if self.live_tokens and self.config.attention_on:
            attention = "live_tokens"
        elif inference:
            attention = "bucketed_columns" if self.bucketed_shapes else "used_columns"
        facts: FactLayout = "padded"
        if self.bucketed_shapes:
            facts = "bucketed_live_rows"
        elif inference:
            facts = "used_columns"
        # Bucketed learners keep the full catalog schedule so its GRU shape stays fixed.
        select_programs = not inference and not self.bucketed_shapes
        return prepare(
            obs,
            self._static.tables,
            attention=attention,
            belief=belief,
            facts=facts,
            select_programs=select_programs,
            binding=self._binding(),
            memory_summaries=self.config.decision_memory_summaries
            if self.config.decision_memory != "none"
            else 0,
            memory_fold=self.config.decision_memory == "gru",
            memory_roots=memory_roots,
            value_token=self.config.value_aggregation == "value_token",
        )

    def check_observation(
        self, obs: PolicyObservation, *, belief: BeliefRows[np.ndarray] | None = None
    ) -> np.ndarray | None:
        measured = self._admit_observation(obs, belief)
        return measured.needs

    def _admit_observation(
        self, obs: PolicyObservation, belief: BeliefRows[np.ndarray] | None
    ) -> ObservationSpans:
        definition_count = (
            0
            if self.has_programs
            else int(self.params["card_definitions.weight"].shape[0])
        )
        spec = admission.Spec(
            self.config, self._static.space, self._static.tables, definition_count
        )
        return admission.admit(
            obs,
            spec,
            bucketed=self.bucketed_shapes,
            belief=belief,
        )

    # Programs ----------------------------------------------------------------------

    def programs(
        self, programs: CatalogPrograms[np.ndarray] | None = None
    ) -> jax.Array | None:
        if not self.has_programs:
            return None
        with self.forward_precision():
            compute_dtype = self.compute_dtype
            matmul_mode = matmul_precision_mode(self._precision)
            catalog_size = len(self._static.tables.catalog_lengths)
            if programs is None:
                if self._static.full_prog_real_s == 0:
                    return jax.device_put(
                        jnp.zeros((catalog_size + 1, self.dims.hidden), dtype=compute_dtype),
                        self._device,
                    )
                assert self._static.full_prog_gather is not None
                assert self._static.full_prog_valid is not None
                assert self._static.full_prog_restore is not None
                assert self._static.full_prog_rows is not None
                return _encode_programs_jit(
                    self._active_params(),
                    self._static.full_prog_gather,
                    self._static.full_prog_valid,
                    self._static.full_prog_restore,
                    self._static.full_prog_rows,
                    catalog_size=catalog_size,
                    hidden=self.dims.hidden,
                    real_s=self._static.full_prog_real_s,
                    compute_dtype=compute_dtype,
                    matmul_mode=matmul_mode,
                )
            if not len(programs.rows):
                return jax.device_put(
                    jnp.zeros((catalog_size + 1, self.dims.hidden), dtype=compute_dtype),
                    self._device,
                )
            sched = dense_schedule(
                programs.tokens, programs.schedule.sizes, bucketed=self.bucketed_shapes
            )
            return _encode_programs_jit(
                self._active_params(),
                jax.device_put(sched.gather_grid, self._device),
                jax.device_put(sched.valid_grid, self._device),
                jax.device_put(programs.schedule.restore.astype(np.int32), self._device),
                jax.device_put(programs.rows.astype(np.int32), self._device),
                catalog_size=catalog_size,
                hidden=self.dims.hidden,
                real_s=sched.real_sequences,
                compute_dtype=compute_dtype,
                matmul_mode=matmul_mode,
            )

    def cache_programs(self) -> None:
        programs = self.programs()
        if programs is not None:
            programs.block_until_ready()
            self._static.cache["programs"] = programs

    def clear_cache(self) -> None:
        self._static.cache.clear()

    # Sampling & host evaluation ----------------------------------------------------

    @staticmethod
    def sample_rows(
        logits: np.ndarray, masks: np.ndarray, seeds: list[int], deterministic: bool
    ) -> list[int]:
        valid = masks != 0
        if (
            logits.shape != masks.shape
            or not valid.any(1).all()
            or not np.isfinite(logits[valid]).all()
        ):
            raise ValueError("invalid legal logits or empty action support")
        actions: list[int] = []
        for row, seed in enumerate(seeds):
            values = jnp.asarray(logits[row], dtype=jnp.float32)
            action = (
                int(jnp.argmax(values))
                if deterministic
                else int(jax.random.categorical(jax.random.key(seed), values))
            )
            if not valid[row, action]:
                raise ValueError("policy selected a masked offer")
            actions.append(action)
        return actions

    def sample(
        self,
        batch: Prepared[np.ndarray],
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        sampling: Literal["categorical", "multinomial"] = "categorical",
    ) -> np.ndarray:
        if not batch.legal_support:
            raise ValueError("No valid actions available")
        logits, _ = self(batch)
        if deterministic:
            actions = jnp.argmax(logits, axis=-1)
        else:
            self._rng_key, draw = jax.random.split(self._rng_key)
            actions = jax.random.categorical(draw, logits / temperature, axis=-1)
        return to_numpy(actions).astype(np.int64)

    def sample_logits(
        self,
        logits: np.ndarray,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        sampling: Literal["categorical", "multinomial"] = "categorical",
    ) -> np.ndarray:
        values = jax.device_put(jnp.asarray(logits, dtype=jnp.float32), self._device)
        if deterministic:
            actions = jnp.argmax(values, axis=-1)
        else:
            self._rng_key, draw = jax.random.split(self._rng_key)
            actions = jax.random.categorical(draw, values / temperature, axis=-1)
        return to_numpy(actions).astype(np.int64)

    def win_probabilities(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        _, values = self(batch)
        return to_numpy(jax.nn.sigmoid(values))

    def evaluate_logits(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        logits, _ = self.forward_distribution(batch)
        return to_numpy(logits)

    def evaluate(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        logits, values = self(batch)
        return to_numpy(logits), to_numpy(values)

    def evaluate_probabilities(
        self, batch: Prepared[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        logits, values = self(batch)
        probabilities = jax.nn.softmax(logits, axis=-1)
        return to_numpy(probabilities), to_numpy(values)

    def __call__(self, batch: Prepared[np.ndarray]) -> tuple[jax.Array, jax.Array]:
        logits, raw = self.forward_distribution(batch)
        if self.config.value_kind == "categorical_wdl":
            return logits, expected_outcome(outcome_probabilities(raw))
        return logits, raw.squeeze(-1)

    def forward_distribution(
        self, batch: Prepared[np.ndarray]
    ) -> tuple[jax.Array, jax.Array]:
        with self.forward_precision():
            logits, values = self.forward_heads(batch)
            return logits, values.astype(jnp.float32)

    # Forward assembly & JIT dispatch -----------------------------------------------

    def _pack_inputs(
        self,
        batch: Prepared[np.ndarray],
        *,
        summaries: jax.Array | None,
    ) -> tuple[dict[str, jax.Array], _ForwardSpec, int]:
        """Convert `Prepared[np.ndarray]` into a device array dict + static spec.

        When `bucketed_shapes=True`, pads dynamic axes (`B`, `L`, `max_live`, `K`,
        fact/effect schedules) to coarse buckets so XLA compiles a small fixed set
        of executables without altering numerical values.
        """
        st = self._static
        b_real = batch.batch
        pad_batch = (
            self.bucketed_shapes
            and batch.packed_attention is None
            and batch.belief is None
            and summaries is None
        )
        b_pad = _coarse_bucket(b_real, minimum=8) if pad_batch else b_real
        # Pad `B` only when it doesn't break flat object/relation indexing.
        # Because `objects` has shape `[B, count, H]`, adding trailing rows
        # `b_real..b_pad-1` keeps every valid flat index `b * count + s` unchanged!
        count = (
            2
            + 2 * batch.agent_cards.shape[1]
            + 2 * batch.permanents.shape[2]
            + batch.stack.shape[1]
        )
        if batch.belief is not None:
            count += batch.belief.cards.shape[1] + 1
        rel_rows = batch.relation_features.shape[1]

        def put(arr: np.ndarray, *, int32: bool = False) -> jax.Array:
            if int32:
                arr = np.asarray(arr, dtype=np.int32)
            elif arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            elif arr.dtype == np.int64:
                arr = arr.astype(np.int32)
            return jax.device_put(arr, self._device)

        arrays: dict[str, jax.Array] = {}

        # Programs.
        cached = st.cache.get("programs")
        use_cached = cached is not None
        has_prog_rows = False
        prog_real_s = 0
        if self.has_programs:
            if use_cached:
                assert cached is not None
                arrays["cached_programs"] = cached
            elif batch.programs is None:
                if st.full_prog_real_s > 0:
                    has_prog_rows = True
                    prog_real_s = st.full_prog_real_s
                    assert st.full_prog_gather is not None
                    assert st.full_prog_valid is not None
                    assert st.full_prog_restore is not None
                    assert st.full_prog_rows is not None
                    arrays["prog_gather"] = st.full_prog_gather
                    arrays["prog_valid"] = st.full_prog_valid
                    arrays["prog_restore"] = st.full_prog_restore
                    arrays["prog_rows"] = st.full_prog_rows
            elif len(batch.programs.rows):
                has_prog_rows = True
                sched = dense_schedule(
                    batch.programs.tokens,
                    batch.programs.schedule.sizes,
                    bucketed=self.bucketed_shapes,
                )
                prog_real_s = sched.real_sequences
                arrays["prog_gather"] = put(sched.gather_grid, int32=True)
                arrays["prog_valid"] = put(sched.valid_grid)
                arrays["prog_restore"] = put(batch.programs.schedule.restore, int32=True)
                arrays["prog_rows"] = put(batch.programs.rows, int32=True)

        has_named_defs = bool(self.config.definition_names and len(st.named_rows) > 0)
        if has_named_defs:
            arrays["named_rows"] = st.named_rows
            arrays["named_names"] = st.named_names

        # Core object tables (padded along batch axis when b_pad > b_real).
        arrays["agent_player"] = put(_pad_batch_axis(batch.agent_player, b_pad))
        arrays["opponent_player"] = put(_pad_batch_axis(batch.opponent_player, b_pad))
        arrays["agent_cards"] = put(_pad_batch_axis(batch.agent_cards, b_pad))
        arrays["opponent_cards"] = put(_pad_batch_axis(batch.opponent_cards, b_pad))
        arrays["card_rows"] = put(_pad_batch_axis(batch.card_rows, b_pad), int32=True)
        arrays["permanents"] = put(_pad_batch_axis(batch.permanents, b_pad))
        arrays["permanent_rows"] = put(
            _pad_batch_axis(batch.permanent_rows, b_pad), int32=True
        )
        arrays["stack"] = put(_pad_batch_axis(batch.stack, b_pad))
        arrays["stack_rows"] = put(_pad_batch_axis(batch.stack_rows, b_pad), int32=True)
        arrays["validity"] = put(_pad_batch_axis(batch.validity, b_pad, fill=0))
        arrays["is_agent"] = put(
            _pad_batch_axis(batch.is_agent, b_pad)
            if batch.is_agent.shape[0] == b_real
            else batch.is_agent
        )

        if self.has_programs:
            arrays["known_rows"] = put(
                _pad_batch_axis(batch.known_rows, b_pad), int32=True
            )
            arrays["known_counts"] = put(_pad_batch_axis(batch.known_counts, b_pad))
            arrays["library_rows"] = put(
                _pad_batch_axis(batch.library_rows, b_pad), int32=True
            )
            arrays["library_weights"] = put(
                _pad_batch_axis(batch.library_weights, b_pad)
            )
            arrays["deck_rows"] = put(
                _pad_batch_axis(batch.deck_rows, b_pad), int32=True
            )
            arrays["deck_counts"] = put(_pad_batch_axis(batch.deck_counts, b_pad))

        if batch.belief is not None:
            arrays["belief_cards"] = put(batch.belief.cards, int32=True)
            arrays["belief_owners"] = put(batch.belief.owners, int32=True)
            arrays["belief_zones"] = put(batch.belief.zones, int32=True)
            arrays["belief_probs"] = put(batch.belief.probabilities)
            arrays["belief_valid"] = put(batch.belief.validity)
            arrays["belief_globals"] = put(batch.belief.globals)

        # Links and stack sources.
        perm_count = 2 * batch.permanents.shape[2]
        for idx, (targets, mask) in enumerate(
            zip(batch.link_targets, batch.link_masks, strict=True)
        ):
            t_2d = targets.reshape(b_real, perm_count)
            t_pad = _pad_batch_axis(t_2d, b_pad, fill=0).reshape(-1)
            m_pad = _pad_batch_axis(mask, b_pad, fill=0)
            arrays[f"link_targets_{idx}"] = put(t_pad, int32=True)
            arrays[f"link_masks_{idx}"] = put(m_pad)

        st_2d = batch.stack_targets.reshape(b_real, batch.stack.shape[1])
        arrays["stack_targets"] = put(
            _pad_batch_axis(st_2d, b_pad, fill=0).reshape(-1), int32=True
        )
        arrays["stack_mask"] = put(_pad_batch_axis(batch.stack_mask, b_pad, fill=0))

        # Facts.
        f_routes = batch.facts
        if f_routes.compact:
            # Already [1, R] (and power-of-two when bucketed_live_rows).
            arrays["fact_kinds"] = put(f_routes.kinds, int32=True)
            arrays["fact_columns"] = put(f_routes.columns)
            arrays["fact_id_rows"] = put(f_routes.id_rows, int32=True)
            arrays["fact_detail_rows"] = put(f_routes.detail_rows, int32=True)
            arrays["fact_source_rows"] = put(f_routes.source_rows, int32=True)
            arrays["fact_linked"] = put(f_routes.linked)
            arrays["fact_targets"] = put(f_routes.targets, int32=True)
            if self.config.catalog_records():
                arrays["fact_id_mask"] = put(f_routes.id_mask)
                arrays["fact_detail_mask"] = put(f_routes.detail_mask)
                arrays["fact_token_rows"] = put(f_routes.token_rows, int32=True)
                arrays["fact_token_mask"] = put(f_routes.token_mask)
        else:
            f_width = f_routes.kinds.shape[1]
            arrays["fact_kinds"] = put(
                _pad_batch_axis(f_routes.kinds, b_pad), int32=True
            )
            arrays["fact_columns"] = put(_pad_batch_axis(f_routes.columns, b_pad))
            arrays["fact_id_rows"] = put(
                _pad_batch_axis(f_routes.id_rows, b_pad), int32=True
            )
            arrays["fact_detail_rows"] = put(
                _pad_batch_axis(f_routes.detail_rows, b_pad), int32=True
            )
            arrays["fact_source_rows"] = put(
                _pad_batch_axis(f_routes.source_rows, b_pad), int32=True
            )
            arrays["fact_linked"] = put(
                _pad_batch_axis(f_routes.linked, b_pad, fill=0)
            )
            ft_2d = f_routes.targets.reshape(b_real, f_width)
            arrays["fact_targets"] = put(
                _pad_batch_axis(ft_2d, b_pad, fill=b_pad * count).reshape(-1),
                int32=True,
            )
            if self.config.catalog_records():
                arrays["fact_id_mask"] = put(_pad_batch_axis(f_routes.id_mask, b_pad))
                arrays["fact_detail_mask"] = put(
                    _pad_batch_axis(f_routes.detail_mask, b_pad)
                )
                arrays["fact_token_rows"] = put(
                    _pad_batch_axis(f_routes.token_rows, b_pad), int32=True
                )
                arrays["fact_token_mask"] = put(
                    _pad_batch_axis(f_routes.token_mask, b_pad)
                )

        has_fact_programs = f_routes.programs is not None
        fact_prog_real_s = 0
        if f_routes.programs is not None:
            fp = f_routes.programs
            fp_sched = dense_from_packed(
                fp.schedule, bucketed=self.bucketed_shapes, min_t=8, min_s=16
            )
            fact_prog_real_s = fp_sched.real_sequences
            t_len = len(fp.rows)
            t_pad = (
                _coarse_bucket(t_len, minimum=64) if self.bucketed_shapes else t_len
            )
            arrays["fp_rows"] = put(_pad_1d(fp.rows, t_pad, fill=0), int32=True)
            arrays["fp_numbers"] = put(_pad_1d(fp.numbers, t_pad, fill=0))
            arrays["fp_gather"] = put(fp_sched.gather_grid, int32=True)
            arrays["fp_valid"] = put(fp_sched.valid_grid)
            arrays["fp_packed_coords"] = put(
                _pad_1d(fp_sched.packed_coords, t_pad, fill=0), int32=True
            )
            arrays["fp_unpack"] = put(
                _pad_1d(fp.schedule.unpack, t_pad, fill=0), int32=True
            )
            if f_routes.compact:
                arrays["fp_positions"] = put(fp.positions, int32=True)
                arrays["fp_mask"] = put(fp.mask)
            else:
                f_width = f_routes.kinds.shape[1]
                arrays["fp_positions"] = put(
                    _pad_batch_axis(
                        fp.positions.reshape(b_real, f_width), b_pad, fill=0
                    ).reshape(-1),
                    int32=True,
                )
                arrays["fp_mask"] = put(
                    _pad_batch_axis(
                        fp.mask.reshape(b_real, f_width), b_pad, fill=False
                    ).reshape(-1)
                )

        # Shared effects.
        has_effects = batch.effects is not None
        effect_real_s = 0
        if batch.effects is not None:
            er = batch.effects
            l_eff = er.numeric.shape[0]
            dt_eff = er.detail_rows.shape[0]
            m_eff = er.routes.shape[0]
            ti_eff = er.token_indexes.shape[0]
            if self.bucketed_shapes:
                l_pad = _coarse_bucket(l_eff, minimum=32)
                dt_pad = _coarse_bucket(max(dt_eff, 1), minimum=64)
                m_pad = _coarse_bucket(max(m_eff, 1), minimum=64)
                ti_pad = _coarse_bucket(max(ti_eff, 1), minimum=64)
            else:
                l_pad, dt_pad, m_pad, ti_pad = l_eff, dt_eff, m_eff, ti_eff
            # When l_eff is padded to l_pad, detail tokens in `eff_table` shift
            # from offset `3 * l_eff` to `3 * l_pad`; remap `token_indexes` >= 3*l_eff.
            tok_idx = er.token_indexes.astype(np.int32)
            if l_pad > l_eff:
                tok_idx = np.where(
                    tok_idx >= 3 * l_eff, tok_idx + 3 * (l_pad - l_eff), tok_idx
                )
            eff_sched = dense_from_packed(
                er.schedule, bucketed=self.bucketed_shapes, min_t=8, min_s=32
            )
            effect_real_s = eff_sched.real_sequences
            arrays["eff_numeric"] = put(_pad_1d(er.numeric, l_pad))
            arrays["eff_controller"] = put(
                _pad_1d(er.controller, l_pad, fill=0), int32=True
            )
            arrays["eff_controller_mask"] = put(
                _pad_1d(er.controller_mask, l_pad, fill=0)
            )
            arrays["eff_source_object"] = put(
                _pad_1d(er.source_object, l_pad, fill=0), int32=True
            )
            arrays["eff_source_object_mask"] = put(
                _pad_1d(er.source_object_mask, l_pad, fill=0)
            )
            arrays["eff_mod_rows"] = put(
                _pad_1d(er.modification_rows, l_pad, fill=0), int32=True
            )
            arrays["eff_src_rows"] = put(
                _pad_1d(er.source_rows, l_pad, fill=0), int32=True
            )
            arrays["eff_det_rows"] = put(
                _pad_1d(er.detail_rows, dt_pad, fill=0), int32=True
            )
            arrays["eff_det_kinds"] = put(
                _pad_1d(er.detail_kinds, dt_pad, fill=0), int32=True
            )
            arrays["eff_det_numbers"] = put(_pad_1d(er.detail_numbers, dt_pad, fill=0))
            arrays["eff_det_is_num"] = put(
                _pad_1d(er.detail_is_number, dt_pad, fill=0)
            )
            arrays["eff_token_indexes"] = put(
                _pad_1d(tok_idx, ti_pad, fill=0), int32=True
            )
            arrays["eff_gather"] = put(eff_sched.gather_grid, int32=True)
            arrays["eff_valid"] = put(eff_sched.valid_grid)
            arrays["eff_restore"] = put(
                _pad_1d(er.schedule.restore, l_pad, fill=0), int32=True
            )
            arrays["eff_routes"] = put(
                _pad_1d(er.routes, m_pad, fill=b_pad * count), int32=True
            )
            arrays["eff_member_records"] = put(
                _pad_1d(er.member_records, m_pad, fill=0), int32=True
            )
            eff_m_valid = np.zeros((m_pad,), dtype=bool)
            eff_m_valid[:m_eff] = True
            arrays["eff_member_valid"] = put(eff_m_valid)

        # Relations.
        for i in range(2):
            ro_2d = batch.relation_objects[i].reshape(b_real, rel_rows)
            arrays[f"rel_obj_{i}"] = put(
                _pad_batch_axis(ro_2d, b_pad, fill=0).reshape(-1), int32=True
            )
            arrays[f"rel_mask_{i}"] = put(
                _pad_batch_axis(batch.relation_object_masks[i], b_pad, fill=0)
            )
        arrays["rel_rows"] = put(
            _pad_batch_axis(batch.relation_rows, b_pad), int32=True
        )
        arrays["rel_valid"] = put(
            _pad_batch_axis(batch.relation_valid, b_pad, fill=0)
        )
        arrays["rel_features"] = put(_pad_batch_axis(batch.relation_features, b_pad))
        fi_2d = batch.frame_indexes.reshape(b_real, rel_rows)
        if b_pad > b_real:
            extra_fi = (
                np.arange(b_real, b_pad, dtype=np.int32)[:, None] * rel_rows
                + np.arange(rel_rows, dtype=np.int32)[None, :]
            )
            fi_padded = np.concatenate([fi_2d.astype(np.int32), extra_fi], axis=0)
        else:
            fi_padded = fi_2d
        arrays["frame_indexes"] = put(fi_padded.reshape(-1), int32=True)

        # Recent events.
        if self.config.recent_events:
            assert batch.events is not None
            ev = batch.events
            arrays["ev_kinds"] = put(_pad_batch_axis(ev.kinds, b_pad), int32=True)
            arrays["ev_amounts"] = put(_pad_batch_axis(ev.amounts, b_pad))
            arrays["ev_ages"] = put(_pad_batch_axis(ev.ages, b_pad))
            arrays["ev_validity"] = put(_pad_batch_axis(ev.validity, b_pad, fill=0))
            arrays["ev_counts"] = put(_pad_batch_axis(ev.counts, b_pad, fill=0))
            arrays["ev_definitions"] = put(
                _pad_batch_axis(ev.definitions, b_pad), int32=True
            )
            arrays["ev_owners"] = put(_pad_batch_axis(ev.owners, b_pad), int32=True)
            arrays["ev_zones"] = put(_pad_batch_axis(ev.zones, b_pad), int32=True)
            arrays["ev_focus"] = put(_pad_batch_axis(ev.focus, b_pad), int32=True)
            arrays["ev_focus_mask"] = put(
                _pad_batch_axis(ev.focus_mask, b_pad, fill=0)
            )
            arrays["ev_status"] = put(_pad_batch_axis(ev.status, b_pad), int32=True)

        if summaries is not None:
            arrays["summaries"] = summaries

        # Attention layout.
        attention_mode: Literal["padded", "live", "columns", "packed_groups"] = "padded"
        packed_group_count = 0
        if self.config.attention_on:
            if batch.packed_attention is not None:
                attention_mode = "packed_groups"
                packed_group_count = len(batch.packed_attention.groups)
                for g_idx, group in enumerate(batch.packed_attention.groups):
                    arrays[f"pg_{g_idx}"] = put(group, int32=True)
                arrays["pg_restore"] = put(batch.packed_attention.restore, int32=True)
            elif batch.live_index is not None:
                attention_mode = "live"
                compact = batch.compact_attention
                assert compact is not None
                l_real = len(batch.live_index)
                longest_real = compact.key_mask.shape[-1]
                if self.bucketed_shapes:
                    l_pad = _coarse_bucket(max(l_real, 1), minimum=512)
                    longest_pad = bucket_size(longest_real, minimum=16)
                else:
                    l_pad, longest_pad = l_real, longest_real
                live_valid = np.zeros((l_pad,), dtype=bool)
                live_valid[:l_real] = True
                arrays["live_index"] = put(
                    _pad_1d(batch.live_index, l_pad, fill=0), int32=True
                )
                arrays["live_valid"] = put(live_valid)
                arrays["live_batches"] = put(
                    _pad_1d(compact.batches, l_pad, fill=0), int32=True
                )
                arrays["live_slots"] = put(
                    _pad_1d(compact.slots, l_pad, fill=0), int32=True
                )
                km = compact.key_mask  # [b_real, 1, 1, longest_real]
                if b_pad > b_real or longest_pad > longest_real:
                    km_pad = np.full(
                        (b_pad, 1, 1, longest_pad), -np.inf, dtype=np.float32
                    )
                    km_pad[:b_real, :, :, :longest_real] = km
                    km = km_pad
                arrays["live_key_mask"] = put(km)
            elif batch.attention_columns is not None:
                attention_mode = "columns"
                cols = batch.attention_columns.astype(np.int32)
                arrays["attention_columns"] = put(cols, int32=True)
                cols_out = (
                    np.append(cols, count).astype(np.int32)
                    if self.config.value_aggregation == "value_token"
                    else cols
                )
                arrays["attention_columns_out"] = put(cols_out, int32=True)

        # Legal actions.
        arrays["legal"] = put(_pad_batch_axis(batch.legal, b_pad, fill=False))
        has_legal_actions = bool(batch.legal_batches.size > 0)
        if has_legal_actions:
            k_real = len(batch.legal_batches)
            k_pad = _coarse_bucket(k_real, minimum=256) if self.bucketed_shapes else k_real
            arrays["legal_batches"] = put(
                _pad_1d(batch.legal_batches, k_pad, fill=0), int32=True
            )
            arrays["action_features"] = put(_pad_1d(batch.action_features, k_pad))
            arrays["action_frames"] = put(
                _pad_1d(batch.action_frames, k_pad, fill=0), int32=True
            )
            arrays["action_frame_mask"] = put(
                _pad_1d(batch.action_frame_mask, k_pad, fill=0)
            )
            arrays["name_rows"] = put(
                _pad_1d(batch.name_rows, k_pad, fill=0), int32=True
            )
            arrays["name_mask"] = put(_pad_1d(batch.name_mask, k_pad, fill=0))
            arrays["group_first"] = put(
                _pad_1d(batch.group_first, k_pad, fill=0), int32=True
            )
            arrays["group_last"] = put(
                _pad_1d(batch.group_last, k_pad, fill=0), int32=True
            )
            arrays["group_counts"] = put(_pad_1d(batch.group_counts, k_pad, fill=1.0))
            arrays["group_mask"] = put(_pad_1d(batch.group_mask, k_pad, fill=0))
            if self.has_programs:
                arrays["candidate_rows"] = put(
                    _pad_1d(batch.candidate_rows, k_pad, fill=0), int32=True
                )
            arrays["focus"] = put(_pad_1d(batch.focus, k_pad, fill=0), int32=True)
            arrays["focus_mask"] = put(_pad_1d(batch.focus_mask, k_pad, fill=0))
            arrays["logit_positions"] = put(
                _pad_batch_axis(batch.logit_positions, b_pad, fill=0), int32=True
            )

        spec = _ForwardSpec(
            hidden=self.dims.hidden,
            layers=self.dims.layers,
            heads=self.dims.heads,
            links=self.dims.links,
            has_programs=self.has_programs,
            catalog_records=self.config.catalog_records(),
            definition_names=self.config.definition_names,
            stream_norm=self.config.stream_norm,
            attention_on=self.config.attention_on,
            focus_film=self.config.focus_film,
            policy_film=self.config.policy_film,
            recent_events=self.config.recent_events,
            value_aggregation=self.config.value_aggregation,
            value_kind=self.config.value_kind,
            decision_memory=self.config.decision_memory,
            decision_memory_summaries=self.config.decision_memory_summaries,
            decision_memory_gate_scale=self.config.decision_memory_gate_scale,
            catalog_size=len(st.tables.catalog_lengths) if self.has_programs else 0,
            compute_dtype_name="bfloat16"
            if self.compute_dtype == jnp.bfloat16
            else "float32",
            matmul_mode=matmul_precision_mode(self._precision),
            use_cached_programs=use_cached,
            has_program_rows=has_prog_rows,
            has_fact_programs=has_fact_programs,
            has_effects=has_effects,
            has_belief=batch.belief is not None,
            attention_mode=attention_mode,
            has_legal_actions=has_legal_actions,
            has_summaries=summaries is not None,
            has_named_defs=has_named_defs,
            packed_group_count=packed_group_count,
            program_real_s=prog_real_s,
            fact_prog_real_s=fact_prog_real_s,
            effect_real_s=effect_real_s,
        )
        return arrays, spec, b_real

    def forward_heads(self, batch: Prepared[np.ndarray]) -> tuple[jax.Array, jax.Array]:
        """Inside forward_precision, expose the critic before its host-facing float32 cast."""
        if not isinstance(batch, Prepared):
            raise TypeError("policy forward requires a Prepared batch")
        if batch.guard is not None:
            batch.guard(self)
        if batch.binding != self._binding():
            raise ValueError("prepared batch belongs to another policy configuration")

        active = self._active_params()
        summaries: jax.Array | None = None
        if self.config.decision_memory != "none":
            assert batch.memory is not None and self.has_programs
            compute_dtype = self.compute_dtype
            programs = self._static.cache.get("programs")
            if programs is None:
                programs = self.programs(batch.programs)
            assert programs is not None
            public_programs = programs
            if self.config.definition_names and len(self._static.named_rows):
                names_emb = _take(
                    active["name_candidates.embedding.weight"].astype(compute_dtype),
                    self._static.named_names,
                )
                public_programs = programs.at[self._static.named_rows].add(names_emb)
            mem_params = (
                {k: v.astype(compute_dtype) for k, v in active.items() if k.startswith("decision_memory.")}
                if compute_dtype == jnp.bfloat16
                else active
            )
            with jax.default_matmul_precision(matmul_precision_mode(self._precision)):
                summaries = decision_memory_forward(
                    mem_params,
                    self.config.decision_memory,
                    self.config.decision_memory_summaries,
                    batch.memory,
                    active["semantic_cards.token_embedding.weight"].astype(compute_dtype),
                    public_programs,
                    active["name_candidates.embedding.weight"].astype(compute_dtype),
                )

        arrays, spec, b_real = self._pack_inputs(batch, summaries=summaries)
        logits, values = _forward_heads_jit(active, arrays, spec)
        if logits.shape[0] != b_real:
            logits = logits[:b_real]
            values = values[:b_real]
        return logits, values


def _frozen_state(states: jax.Array, index: int) -> jax.Array:
    return jax.lax.stop_gradient(states[index])


class PolicyInference:
    """An unchanged inference policy and its optional weight-only program cache."""

    def __init__(self, agent: JAXActorCritic, *, cache_catalog: bool = True) -> None:
        if agent._in_forward_precision:
            raise RuntimeError("open inference scopes outside forward_precision")
        self.agent = agent
        self.cache_catalog = cache_catalog
        self._closed = False
        self._weights = _params_version(agent.params)
        self._device = agent.device
        self.memory = CollectionMemory[jax.Array](
            lambda items: jnp.concatenate(items, axis=0),
            lambda items: jnp.stack(items, axis=0),
            _frozen_state,
            lambda *_args: None,
        )
        self._precision = agent.precision
        self._binding = agent._binding()
        agent.clear_cache()

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("inference scope is closed")
        if (
            self._binding != self.agent._binding()
            or self._precision != self.agent.precision
            or self._device != self.agent.device
            or _params_version(self.agent.params) != self._weights
        ):
            self.memory.clear()
            raise RuntimeError("inference policy changed within its scope")

    def cache_programs(self) -> None:
        self._check()
        if self.cache_catalog and "programs" not in self.agent._static.cache:
            self.agent.cache_programs()

    def __enter__(self) -> "PolicyInference":
        self._check()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._closed = True
        self.memory.clear()
        self.agent.clear_cache()

    def prepare(self, obs: PolicyObservation) -> Prepared[np.ndarray]:
        self._check()
        if self.agent.config.decision_memory != "gru":
            return self.agent.prepare(obs, inference=True)
        roots = self.memory.roots(obs)
        batch = self.agent.prepare(obs, inference=True, memory_roots=roots)
        bound = self.memory.bind(cast(Prepared[jax.Array], batch), obs, roots)
        return replace(cast(Prepared[np.ndarray], bound), guard=self.check_forward)

    def check_forward(self, agent: object) -> None:
        if agent is not self.agent:
            raise RuntimeError("prepared memory belongs to another inference policy")
        self._check()

    def infer(
        self,
        obs: PolicyObservation,
        *,
        span: Callable[[str], AbstractContextManager[object]] | None = None,
    ) -> InferenceResult:
        self._check()
        measure = span or (lambda name: nullcontext())
        with measure("input_admission_and_transfer_host"):
            batch = self.prepare(obs)
        with measure("forward_host"):
            self.cache_programs()
            logits, _ = self.agent(batch)
            logits.block_until_ready()
        with measure("output_transfer_host"):
            return InferenceResult(to_numpy(logits))
