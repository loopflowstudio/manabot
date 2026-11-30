"""Prepare standalone encoder fixtures through the policy's host routing code."""

from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

import numpy as np
import torch

from manabot.backends.torch.arrays import device_of, on_device
from manabot.backends.torch.policy import ActorCritic, _catalog_order
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.env.observation import (
    FACT_KIND_INDEX,
    FACT_VALID_INDEX,
    FACT_VALUE_INDEX,
    ObservationSpace,
)
from manabot.env.shared_effects import EFFECT_SPANS, EFFECT_VALID
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.policy.admission import Spec, admit
from manabot.policy.prepare import (
    CatalogPrograms,
    EffectRoutes,
    FactRoutes,
    Layout,
    Prepared,
    Tables,
    bind_packed_input,
    catalog_programs,
    prepare,
)
from manabot.policy.readings import Readings, legacy_readings, read_numeric
from manabot.policy.spans import (
    ObservationSelection,
    RowSpans,
    batch_layout,
    observation_spans,
)
from manabot.verify.choice_inputs import encode
import managym


def dense_action_features(agent: ActorCritic, rows: torch.Tensor) -> torch.Tensor:
    """Read every action slot for dense comparisons with the legal-row forward."""
    features = read_numeric(rows.detach().cpu().numpy(), agent.readings["actions"])
    return torch.from_numpy(features).to(rows.device)


def _tables(
    catalog: SemanticCardEncoder | None, readings: Readings | None = None
) -> Tables:
    """Tables over `readings`, by default those of a checkpoint that records none."""
    buffers = {
        "name_candidates.definitions": np.zeros(1, np.int64),
        "_is_agent_template": np.zeros(0, bool),
    }
    if catalog is not None:
        buffers.update(
            {
                f"semantic_cards.{name}": value.detach().cpu().numpy()
                for name, value in catalog.named_buffers()
            }
        )
        buffers["name_candidates.program_rows"] = np.zeros(1, np.int64)
    return replace(
        Tables.from_buffers(
            buffers,
            Layout(
                legacy_readings(ObservationSpace()) if readings is None else readings
            ),
        ),
        order_lengths=_catalog_order,
    )


def _device(value: Any, objects: torch.Tensor) -> Any:
    # These fixture dataclasses are generic in their array leaves.
    if isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value).to(objects.device)
        return tensor.to(objects.dtype) if tensor.is_floating_point() else tensor
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{f.name: _device(getattr(value, f.name), objects) for f in fields(value)},
        )
    return value


def native_rows(key: str, rows: np.ndarray, valid: np.ndarray) -> RowSpans:
    """Pack a padded `[B,N,W]` projection back into the native records it reads.

    The inverse of `RowSpans.features`: split words rejoin into one field.
    Live rows keep their order; their padded slots are not retained.
    """
    layout = batch_layout(ObservationSpace().layout).records[key]
    live = rows[valid]
    records = np.zeros(len(live), layout.dtype)
    for name, index in layout.fields:
        if index in layout.words:
            word = (live[:, index].astype(np.int64) << 16) | live[:, index + 1].astype(
                np.int64
            )
            records[name] = word.astype(np.uint32).view(records.dtype[name])
        else:
            records[name] = live[:, index]
    offsets = np.concatenate(([0], np.cumsum(valid.sum(1)))).astype(np.int32)
    return RowSpans(records, layout, offsets, (len(rows),))


def _packed_fixture(
    space: ObservationSpace, rows: dict[str, RowSpans], batch_size: int
) -> managym.ObservationBatch:
    """Install synthetic records in the same packed layout used by the policy."""
    empty = managym.encode_observation_batch([], space.layout)
    restore, (layout, _, raw) = empty.__reduce__()
    for key, (seat_axis, _, values) in raw.items():
        raw[key] = seat_axis, bytes(4 * (1 + batch_size * (1 + seat_axis))), values
    for key, row in rows.items():
        raw[key] = False, row.offsets.tobytes(), row.records.tobytes()
    return restore(layout, batch_size, raw)


def _prepare_routes(
    space: ObservationSpace,
    rows: dict[str, RowSpans],
    batch_size: int,
    tables: Tables,
) -> Prepared[np.ndarray]:
    batch = _packed_fixture(space, rows, batch_size)
    spans = observation_spans(batch, space, bucketed=False, objects=False)
    plan = bind_packed_input(space.layout, tables, 1, include_own=False)
    return prepare(
        spans, tables, packed_input=plan, admit_packed=False, include_programs=False
    )


def _rebase(indexes: np.ndarray, source_width: int, width: int) -> np.ndarray:
    batches, slots = np.divmod(indexes, source_width)
    return batches * width + slots


def fact_rows(
    facts: torch.Tensor,
    objects: torch.Tensor,
    catalog: SemanticCardEncoder | None = None,
    readings: Readings | None = None,
) -> FactRoutes[torch.Tensor]:
    """Route padded fact projections, whose payloads are already scaled."""
    values = facts.detach().cpu().numpy()
    if not torch.is_grad_enabled():
        values = values[:, (values[..., FACT_VALID_INDEX] == 1).any(0)]
    valid = values[..., FACT_VALID_INDEX] == 1
    space = ObservationSpace(ObservationConfig(max_facts=max(1, values.shape[1])))
    values = values.copy()
    payload = slice(FACT_VALUE_INDEX, FACT_VALUE_INDEX + 2)
    divisors = batch_layout(space.layout).fact_divisors
    scaled = (
        values[..., payload][valid]
        * divisors[values[..., FACT_KIND_INDEX][valid].astype(np.int64), None]
    )
    if not np.array_equal(scaled, np.round(scaled)):
        raise ValueError("fact payloads must be encoder-scaled integers")
    values[..., payload][valid] = scaled
    prepared = _prepare_routes(
        space,
        {"facts": native_rows("facts", values, valid)},
        len(values),
        _tables(catalog, readings),
    )
    routes = replace(
        prepared.facts,
        targets=_rebase(
            prepared.facts.targets, prepared.validity.shape[1], objects.shape[1]
        ),
    )
    return cast(FactRoutes[torch.Tensor], _device(routes, objects))


def effect_rows(
    headers: torch.Tensor,
    details: torch.Tensor,
    members: torch.Tensor,
    objects: torch.Tensor,
    catalog: SemanticCardEncoder | None = None,
) -> EffectRoutes[torch.Tensor] | None:
    """Route padded shared-effect projections through the native CSR reader."""
    header_rows = headers.detach().cpu().numpy()
    live = header_rows[..., EFFECT_VALID] == 1
    tables = {"effects": native_rows("effects", header_rows, live)}
    # Each live header owns its detail and member spans, in header order.
    batches, slots = np.nonzero(live)
    spans = header_rows[batches, slots][:, EFFECT_SPANS].astype(np.int64)
    for key, value, start in (
        ("effect_details", details, 0),
        ("effect_members", members, 2),
    ):
        rows = value.detach().cpu().numpy()
        owned = np.zeros(rows.shape[:2], bool)
        for batch, (offset, count) in zip(
            batches, spans[:, start : start + 2], strict=True
        ):
            owned[batch, offset : offset + count] = True
        tables[key] = native_rows(key, rows, owned)
    prepared = _prepare_routes(
        ObservationSpace(), tables, len(header_rows), _tables(catalog)
    )
    effects = prepared.effects
    if effects is None:
        return None
    width = prepared.validity.shape[1]
    routes = replace(
        effects,
        controller=_rebase(effects.controller, width, objects.shape[1]),
        source_object=_rebase(effects.source_object, width, objects.shape[1]),
        routes=_rebase(effects.routes, width, objects.shape[1]),
    )
    return cast(EffectRoutes[torch.Tensor], _device(routes, objects))


def fixture_tensors(raw: managym.Observation) -> dict[str, torch.Tensor]:
    """Editable logical fields for tests that construct synthetic model inputs."""
    space = ObservationSpace()
    selection = encode(raw, space)
    return {key: torch.from_numpy(selection.project(key)) for key in space.shapes}


def device_input(
    agent: ActorCritic,
    obs: managym.Observation
    | ObservationSelection
    | managym.ObservationBatch
    | Prepared[np.ndarray],
) -> Prepared[torch.Tensor]:
    if isinstance(obs, Prepared):
        return on_device(obs, device_of(agent))
    if isinstance(obs, managym.Observation):
        obs = managym.encode_observation_batch([obs], agent.observation_space.layout)
    return on_device(
        agent.prepare(obs, inference=not torch.is_grad_enabled()), device_of(agent)
    )


def record_spec(space: ObservationSpace, cards: SemanticCardEncoder) -> Spec:
    tables = _tables(cards)
    assert tables.definition_rows is not None
    return Spec(
        ModelConfig(world=managym.WORLD_SETUP),
        space,
        tables,
        len(tables.definition_rows),
    )


def admit_record_rows(spec: Spec, **records: np.ndarray) -> None:
    """Exercise admission on a one-row batch of synthetic native records."""
    layout = batch_layout(spec.space.layout).records
    rows = {
        key: RowSpans(values, layout[key], np.array([0, len(values)], np.int32), (1,))
        for key, values in records.items()
    }
    admit(_packed_fixture(spec.space, rows, 1), spec, bucketed=False)


def program_input(
    cards: SemanticCardEncoder, rows: torch.Tensor | None = None
) -> CatalogPrograms[torch.Tensor]:
    """Standalone program fixtures use the same host schedule as policy preparation."""
    host = catalog_programs(
        cards.tokens.detach().cpu().numpy(),
        cards.lengths.detach().cpu().numpy(),
        None if rows is None else rows.detach().cpu().numpy(),
        order_lengths=_catalog_order,
    )
    return on_device(host, device_of(cards))
