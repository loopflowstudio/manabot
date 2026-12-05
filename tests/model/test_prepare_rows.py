"""Host preparation preserves the admitted observation's joins and coordinates."""

from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import array_fields, on_device, transfer
from manabot.backends.torch.policy import ActorCritic
from manabot.belief.encoding import BeliefRows
from manabot.env.match import Match
from manabot.env.observation import (
    FACT_CONTINUATION_PROGRAM,
    PERMANENT_DEFINITION_INDEX,
    ObservationSpace,
    column,
    encode_policy_batch,
)
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.policy.admission import admit
from manabot.policy.buckets import MIN_BUCKET, bucket
from manabot.policy.prepare import (
    FACT_LAYOUTS,
    OBJECT_KEYS,
    OBJECT_VALIDITY_KEYS,
    AttentionLayout,
    FactLayout,
    PackedOptions,
    Prepared,
    prepare,
)
from manabot.policy.readings import fresh_readings, legacy_readings, read_numeric
from manabot.policy.spans import (
    ObservationSpans,
    RowSpans,
    batch_layout,
    observation_spans,
)
from manabot.verify.representation import shared_effect_root
from manabot.verify.text_observation import priority_root
import managym
from scripts.bench_policy_input import tla_batch
from tests.fixtures.observation_rows import packed_batch
from tests.model.prepared_routes import device_input


@lru_cache(maxsize=3)
def _observations(history: bool) -> tuple[ObservationSpace, managym.ObservationBatch]:
    space = ObservationSpace(ObservationConfig(policy_history_version=int(history)))
    env = managym.Env(seed=11)
    env.reset(Match().to_rust())
    observations: list[managym.Observation] = []
    for _ in range(3):
        observations.append(env.observation_for_player(env.current_agent_index()))
        env.step(0)
    return space, encode_policy_batch(space, observations)


def _effect_batch(space: ObservationSpace, rows: int = 2) -> managym.ObservationBatch:
    env = shared_effect_root(1)
    obs = env.observation_for_player(env.current_agent_index())
    return encode_policy_batch(space, [obs] * rows)


def _spans(
    batch: managym.ObservationBatch,
    space: ObservationSpace,
    *,
    bucketed: bool = False,
    objects: bool = True,
) -> ObservationSpans:
    return observation_spans(batch, space, bucketed=bucketed, objects=objects)


def kept_object_slots(space: ObservationSpace, spans: ObservationSpans) -> np.ndarray:
    """Original coordinates in compact order, directly from each segment's width."""
    parts = []
    start = 0
    for key in OBJECT_KEYS:
        parts.append(start + np.arange(spans.capacities[key]))
        start += space.shapes[key][0]
    return np.concatenate(parts)


@pytest.mark.parametrize(
    "kind",
    [
        "default",
        "masked_mean",
        "history",
        "wdl",
        "film",
        "no_attention",
        "two_layers",
        "hashed",
        "no_world",
    ],
)
@pytest.mark.parametrize("bucketed", [False, True])
def test_prepared_joins_match_admitted_rows(kind: str, bucketed: bool) -> None:
    space, obs = _observations(kind == "history")
    config = ModelConfig(
        hidden_dim=8,
        num_attention_heads=2,
        world=None if kind == "no_world" else managym.WORLD_SETUP,
        value_aggregation="masked_mean" if kind == "masked_mean" else "historical_mean",
        recent_events=kind == "history",
        value_kind="categorical_wdl" if kind == "wdl" else "scalar",
        policy_film=kind == "film",
        attention_on=kind != "no_attention",
        attention_layers=2 if kind == "two_layers" else 1,
        record_vocabulary="hashed" if kind == "hashed" else "catalog",
    )
    agent = ActorCritic(space, config, bucketed_shapes=bucketed)
    spec = agent._admission_spec()
    tables = spec.tables
    device_input(agent, obs)
    measured = admit(obs, spec, bucketed=bucketed)
    assert (measured.buckets is not None) == bucketed
    assert "tables" not in vars(measured)
    full = _spans(obs, space)
    slots = kept_object_slots(space, measured)
    prepared = prepare(
        measured,
        spec.packed_input,
        binding=spec.binding,
        attention="live_tokens",
    )
    assert "tables" not in vars(measured)

    def trimmed(key: str) -> np.ndarray:
        return measured.dense(key)

    expected_cards = tables.rows(trimmed("semantic_cards"))
    expected_permanents = tables.rows(
        np.stack(
            [
                trimmed(key)[..., PERMANENT_DEFINITION_INDEX]
                for key in ("agent_permanents", "opponent_permanents")
            ],
            axis=1,
        )
    )
    np.testing.assert_array_equal(prepared.card_rows, expected_cards)
    np.testing.assert_array_equal(prepared.permanent_rows, expected_permanents)
    np.testing.assert_array_equal(
        prepared.known_rows, tables.rows(trimmed("known_hand")[..., 0])
    )
    np.testing.assert_array_equal(prepared.known_counts, trimmed("known_hand")[..., 1])
    legal = full.dense("actions_valid").astype(bool)
    np.testing.assert_array_equal(prepared.legal, legal)
    b, a = np.nonzero(legal)
    # Every legal row in order, read by its readings.
    readings = agent.readings["actions"]
    np.testing.assert_array_equal(
        prepared.action_features,
        read_numeric(full.dense("actions")[b, a][:, : len(readings)], readings),
    )
    objects = prepared.validity.shape[1]
    focus = trimmed("action_focus")[b, a]
    np.testing.assert_array_equal(
        prepared.focus, b[:, None] * objects + np.searchsorted(slots, focus.clip(min=0))
    )
    np.testing.assert_array_equal(
        prepared.live_index, np.flatnonzero(prepared.validity)
    )
    np.testing.assert_array_equal(
        prepared.live_offsets, np.r_[0, (prepared.validity != 0).sum(1).cumsum()]
    )
    stack = full.dense("stack")
    fixed_owners = agent._is_agent_template.expand(len(stack), -1).numpy()
    owners = np.concatenate(
        (fixed_owners, stack[..., column("stack", "is_mine")] > 0), axis=1
    )
    np.testing.assert_array_equal(prepared.is_agent, owners[:, slots])
    compact = prepare(
        measured,
        spec.packed_input,
        attention="used_columns",
        facts="padded" if bucketed else "used_columns",
    )
    assert compact.facts.kinds.shape[1] == (
        measured.capacities["facts"]
        if bucketed
        else int(measured.tables["facts"].counts.max(initial=0))
    )
    turn_state = read_numeric(
        trimmed("player_turn_state")[:, :1], agent.readings["player_turn_state"]
    )
    np.testing.assert_array_equal(
        prepared.agent_player[..., -turn_state.shape[-1] :], turn_state
    )
    if kind == "history":
        assert prepared.events is not None
        np.testing.assert_array_equal(
            prepared.events.validity, trimmed("events_valid").astype(bool)
        )
    assert prepared.binding == spec.binding


def test_live_tokens_keep_flat_coordinates_on_unequal_boards() -> None:
    space = ObservationSpace()
    obs = encode_policy_batch(
        space,
        [
            priority_root(("Lightning Bolt",), lands).scenario_refresh()
            for lands in (("Mountain",), ("Mountain", "Gray Ogre"))
        ],
    )
    spans = _spans(obs, space)
    spec = ActorCritic(
        space, ModelConfig(hidden_dim=8, num_attention_heads=2)
    )._admission_spec()
    prepared = prepare(
        spans,
        spec.packed_input,
        attention="live_tokens",
        value_token=True,
    )
    assert prepared.live_index is not None and prepared.live_offsets is not None
    assert all(
        array.flags.c_contiguous
        for array in (
            prepared.relation_rows,
            prepared.name_rows,
            prepared.group_last,
            prepared.live_index,
            prepared.live_offsets,
        )
    )

    # A value token follows the last object slot, even on the shorter board.
    present = np.pad(prepared.validity, ((0, 0), (0, 1)), constant_values=1)
    counts = present.astype(bool).sum(axis=1)
    assert counts[0] < counts[1]
    np.testing.assert_array_equal(prepared.live_index, np.flatnonzero(present))
    np.testing.assert_array_equal(prepared.live_offsets, np.r_[0, counts.cumsum()])


@pytest.mark.parametrize(
    ("attention", "facts", "message"),
    [
        (cast(AttentionLayout, "packed_groups"), "padded", "unknown attention layout"),
        ("padded", cast(FactLayout, "live_rows"), "unknown fact layout"),
    ],
)
def test_retired_preparation_layouts_are_rejected(
    attention: AttentionLayout, facts: FactLayout, message: str
) -> None:
    space, obs = _observations(False)
    plan = (
        ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
        ._admission_spec()
        .packed_input
    )
    with pytest.raises(ValueError, match=message):
        prepare(_spans(obs, space), plan, attention=attention, facts=facts)

    options = PackedOptions(
        capacities={},
        remap=None,
        attention=attention,
        facts=facts,
        value_token=False,
        select_programs=False,
        belief=None,
    )
    with pytest.raises(ValueError, match=message):
        plan.native.prepare(obs, options, False)


def test_padded_numeric_features_match_dense_readings_at_each_slot() -> None:
    space, obs = _observations(False)
    spans = _spans(obs, space)
    agent = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    prepared = agent.prepare(obs)

    def readings(key: str) -> np.ndarray:
        values = spans.dense(key)
        return read_numeric(
            values[..., : len(agent.readings[key])], agent.readings[key]
        )

    turn_state = spans.dense("card_turn_state")
    for seat, key in enumerate(("agent_cards", "opponent_cards")):
        expected = np.concatenate((readings(key), turn_state[:, seat, :, None]), -1)
        np.testing.assert_array_equal(getattr(prepared, key), expected)
    for seat, key in enumerate(("agent_permanents", "opponent_permanents")):
        np.testing.assert_array_equal(prepared.permanents[:, seat], readings(key))
    np.testing.assert_array_equal(prepared.stack, readings("stack"))
    np.testing.assert_array_equal(prepared.relation_features, readings("relations"))


def belief_batch() -> tuple[
    ObservationSpace, managym.ObservationBatch, BeliefRows[np.ndarray]
]:
    space = ObservationSpace()
    game = managym.Env(seed=11)
    raw, _ = game.reset(Match().to_rust())
    obs = managym.encode_observation_batch([raw, raw, raw], space.layout)
    belief = BeliefRows(
        cards=np.array([[1, 2]] * 3),
        owners=np.array([[0, 1]] * 3),
        zones=np.array([[1, 2]] * 3),
        probabilities=np.array([[[0.2, 0.8], [1, 0]]] * 3, np.float32),
        validity=np.array([[0, 1], [0, 0], [0, 1]], np.float32),
        globals=np.zeros((3, 2), np.float32),
    )
    return space, obs, belief


def test_belief_rows_extend_all_flat_object_coordinates() -> None:
    space, obs, belief = belief_batch()
    config = ModelConfig(
        hidden_dim=8,
        num_attention_heads=2,
        belief_count_buckets=2,
        belief_card_vocab_size=3,
    )
    agent = ActorCritic(space, config)
    spec = agent._admission_spec()
    spans = admit(obs, spec, bucketed=False, belief=belief)
    batch = prepare(
        spans,
        spec.packed_input,
        belief=belief,
        attention="live_tokens",
        value_token=True,
    )
    assert batch.belief is belief
    visible_objects = sum(space.shapes[key][0] for key in OBJECT_VALIDITY_KEYS)
    assert batch.validity.shape[1] == visible_objects + 3
    np.testing.assert_array_equal(
        batch.validity[:, -3:], [[0, 1, 1], [0, 0, 1], [0, 1, 1]]
    )
    np.testing.assert_array_equal(batch.is_agent[:, -3:], [[True, False, False]] * 3)
    decisions, offers = np.nonzero(batch.legal)
    focus = spans.dense("action_focus")[decisions, offers]
    np.testing.assert_array_equal(
        batch.focus, decisions[:, None] * batch.validity.shape[1] + focus.clip(min=0)
    )
    expected = np.column_stack((batch.validity, np.ones(batch.batch)))
    np.testing.assert_array_equal(batch.live_index, np.flatnonzero(expected))
    np.testing.assert_array_equal(np.diff(batch.live_offsets), expected.sum(1))
    for attention in ("used_columns", "bucketed_columns"):
        columns = prepare(
            spans,
            spec.packed_input,
            belief=belief,
            attention=attention,
        ).attention_columns
        assert columns is not None
        assert set(np.flatnonzero(batch.validity.any(0))).issubset(columns)
    with pytest.raises(ValueError, match="valid belief rows must be normalized"):
        agent.prepare(
            obs,
            belief=replace(belief, probabilities=np.zeros_like(belief.probabilities)),
        )
    with pytest.raises(ValueError, match="batch size"):
        agent.prepare(obs, belief=replace(belief, cards=belief.cards[:1]))
    with pytest.raises(ValueError, match="binary"):
        agent.prepare(obs, belief=replace(belief, validity=belief.validity + 0.5))
    with pytest.raises(ValueError, match="belief-free"):
        admit(obs, replace(spec, model=ModelConfig()), bucketed=False, belief=belief)


@pytest.mark.parametrize("legacy", [False, True])
def test_bucketed_prepare_translates_only_extracted_joins(legacy: bool) -> None:
    """Every object join of a trimmed batch names the same object as untrimmed."""
    space = ObservationSpace(ObservationConfig(policy_history_version=1))
    obs = _effect_batch(space)
    config = ModelConfig(
        hidden_dim=8,
        num_attention_heads=2,
        world=managym.WORLD_SETUP,
        recent_events=True,
        value_aggregation="masked_mean",
    )
    readings = legacy_readings(space) if legacy else fresh_readings(space)
    padded = ActorCritic(space, config, readings=readings)
    agent = ActorCritic(space, config, bucketed_shapes=True, readings=readings)
    expected = padded.prepare(obs)
    actual = agent.prepare(obs)
    measured = _spans(obs, space, bucketed=True)
    assert measured.buckets is not None and measured.buckets.trims_objects
    slots = kept_object_slots(space, measured)
    full_objects = expected.validity.shape[1]
    objects = actual.validity.shape[1]
    assert objects == len(slots) < full_objects

    def translated(flat: np.ndarray) -> np.ndarray:
        batch, slot = np.divmod(np.asarray(flat), full_objects)
        assert np.isin(slot, slots).all()
        return batch * objects + np.searchsorted(slots, slot)

    present = expected.focus_mask > 0
    np.testing.assert_array_equal(
        actual.focus[present], translated(expected.focus[present])
    )
    assert expected.effects is not None and actual.effects is not None
    for name in ("controller", "source_object", "routes"):
        mask = getattr(expected.effects, f"{name}_mask", None)
        values = getattr(expected.effects, name)
        live = np.ones(len(values), bool) if mask is None else mask > 0
        assert live.any() or name == "source_object", name
        np.testing.assert_array_equal(
            getattr(actual.effects, name)[live], translated(values[live]), name
        )
    width = measured.capacities["agent_permanents"]
    for targets, masks, kept in zip(
        expected.link_targets, expected.link_masks, actual.link_targets, strict=True
    ):
        full = targets.reshape(obs.batch_size, 2, -1)[..., :width]
        linked = masks.reshape(obs.batch_size, 2, -1)[..., :width] > 0
        np.testing.assert_array_equal(
            kept.reshape(obs.batch_size, 2, width)[linked], translated(full[linked])
        )
    np.testing.assert_array_equal(actual.legal, expected.legal)
    np.testing.assert_array_equal(actual.action_features, expected.action_features)
    kept_relations = actual.relation_features.shape[1]
    np.testing.assert_array_equal(
        actual.relation_features, expected.relation_features[:, :kept_relations]
    )
    assert not expected.relation_features[:, kept_relations:].any()


@pytest.mark.parametrize("catalog", [False, True])
def test_effect_routes_preserve_memberships(catalog: bool) -> None:
    space = ObservationSpace()
    obs = _effect_batch(space)
    config = ModelConfig(
        hidden_dim=8,
        num_attention_heads=2,
        world=managym.WORLD_SETUP,
        record_vocabulary="catalog" if catalog else "hashed",
    )
    agent = ActorCritic(space, config)
    spec = agent._admission_spec()
    spans = admit(obs, spec, bucketed=False)
    batch = prepare(spans, spec.packed_input)
    effects = batch.effects
    assert effects is not None
    headers = spans.tables["effects"]
    members = spans.tables["effect_members"]
    record_batches, _ = headers.coordinates
    expected_routes: list[int] = []
    expected_records: list[int] = []
    for i, (b, header) in enumerate(zip(record_batches, headers.integers, strict=True)):
        start = header[column("effects", "member_offset")]
        count = header[column("effects", "member_count")]
        owned = members.group(int(b))[start : start + count]
        expected_routes.extend(
            (b * batch.validity.shape[1] + owned[:, 0].astype(int) - 1).tolist()
        )
        expected_records.extend([i] * count)
    assert expected_records
    np.testing.assert_array_equal(effects.routes, expected_routes)
    np.testing.assert_array_equal(effects.member_records, expected_records)
    assert sum(effects.schedule.lengths) == len(effects.token_indexes)


def _with_table(spans: ObservationSpans, key: str, table: RowSpans) -> ObservationSpans:
    return replace(spans, batch=packed_batch(spans.batch, {key: table}))


def test_program_integers_stay_raw_and_sequences_keep_their_boundaries() -> None:
    space, obs = _observations(False)
    spans = _spans(obs, space)
    facts = spans.tables["facts"]
    signed = [-2147483648, 70000, -71]
    records = np.zeros(3 * len(signed), facts.layout.dtype)
    records["object"] = 1
    records["kind"] = FACT_CONTINUATION_PROGRAM
    records["valid"] = 1
    records["value"] = 4
    records["value_2"] = np.tile([0, 1, 0], 3)
    records["detail"] = np.tile(signed, 3)
    programs_input = _with_table(
        spans,
        "facts",
        RowSpans(
            records, facts.layout, np.arange(0, 10, 3, dtype=np.int32), facts.groups
        ),
    )
    config = ModelConfig(hidden_dim=8, num_attention_heads=2)
    agent = ActorCritic(space, config)
    spec = agent._admission_spec()
    batch = prepare(programs_input, spec.packed_input)
    programs = batch.facts.programs
    assert programs is not None
    np.testing.assert_array_equal(
        programs.numbers, np.tile(signed, 3).astype(np.float32)
    )
    assert programs.schedule.lengths == (2, 1, 2, 1, 2, 1)
    np.testing.assert_array_equal(
        programs.schedule.gather[programs.schedule.unpack],
        np.arange(9),
    )


def _marked_turn_state(spans: ObservationSpans) -> ObservationSpans:
    """Distinct card turn-state values, so a misaligned card row is visible."""
    table = spans.tables["card_turn_state"]
    records = np.arange(1, len(table.records) + 1, dtype=table.records.dtype)
    return _with_table(spans, "card_turn_state", replace(table, records=records))


def test_object_buckets_keep_turn_rows_aligned() -> None:
    space, obs = _observations(False)
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=8, num_attention_heads=2, value_aggregation="masked_mean"
        ),
        bucketed_shapes=True,
    )
    measured = _marked_turn_state(_spans(obs, space, bucketed=True))
    assert measured.buckets is not None and measured.buckets.trims_objects
    turn_state = measured.dense("card_turn_state")
    assert turn_state.shape[2] == measured.capacities["agent_cards"]
    assert turn_state.any()
    spec = agent._admission_spec()
    batch = prepare(measured, spec.packed_input)
    np.testing.assert_array_equal(batch.agent_cards[..., -1], turn_state[:, 0])
    np.testing.assert_array_equal(batch.opponent_cards[..., -1], turn_state[:, 1])


@pytest.mark.parametrize("catalog", [False, True])
def test_masked_mean_forward_and_gradients_survive_object_buckets(
    catalog: bool,
) -> None:
    """Turn-state rows stay attached to cards when object padding is removed."""
    torch.set_num_threads(1)
    space, obs = _observations(False)
    config = ModelConfig(
        hidden_dim=8,
        num_attention_heads=2,
        value_aggregation="masked_mean",
        world=managym.WORLD_SETUP if catalog else None,
    )
    torch.manual_seed(76)
    padded = ActorCritic(space, config).eval()
    bucketed = ActorCritic(space, config, bucketed_shapes=True).eval()
    bucketed.load_state_dict(padded.state_dict())
    legal = torch.from_numpy(_spans(obs, space).dense("actions_valid")).bool()

    def prepared(model: ActorCritic) -> Prepared[torch.Tensor]:
        spans = _marked_turn_state(
            _spans(
                obs,
                space,
                bucketed=model.bucketed_shapes,
                objects=model.object_trimming(),
            )
        )
        spec = model._admission_spec()
        host = prepare(
            spans,
            spec.packed_input,
            binding=model._binding(),
            value_token=model.value_token is not None,
        )
        return device_input(model, host)

    outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for model in (padded, bucketed):
        logits, values = model(prepared(model))
        outputs.append((logits, values))
        (logits[legal].square().mean() + values.square().mean()).backward()
    for left, right in zip(outputs[0], outputs[1], strict=True):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
    for left, right in zip(padded.parameters(), bucketed.parameters(), strict=True):
        if left.grad is None or right.grad is None:
            assert left.grad is right.grad
        else:
            torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-4)
    with torch.no_grad():
        for left, right in zip(
            padded(device_input(padded, obs)),
            bucketed(device_input(bucketed, obs)),
            strict=True,
        ):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("bucketed", [False, True])
@pytest.mark.parametrize("history", [False, True])
def test_admission_rejects_mismatched_layout_and_missing_checkpoint_definition(
    bucketed: bool,
    history: bool,
) -> None:
    space = ObservationSpace(ObservationConfig(policy_history_version=int(history)))
    env = shared_effect_root(2)
    branch = env.clone_env()
    branch.step(0)
    batch = managym.encode_observation_batch([branch, env, branch], space.layout)
    policy = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=8,
            num_attention_heads=2,
            world=managym.WORLD_SETUP,
            recent_events=history,
        ),
        bucketed_shapes=bucketed,
        live_tokens=True,
    )
    with pytest.raises(ValueError, match="layout differs"):
        other = ActorCritic(
            ObservationSpace(
                space.config.model_copy(
                    update={
                        "max_permanents_per_player": space.config.max_permanents_per_player
                        + 1
                    }
                )
            ),
            policy.config,
        )
        other.check_observation(batch)
    spec = policy._admission_spec()
    assert spec.tables.definition_rows is not None
    lookup = spec.tables.definition_rows.copy()
    # The native definition fits the runtime catalog, but this checkpoint cannot read it.
    used = _spans(batch, space).dense("agent_permanents")[
        ..., PERMANENT_DEFINITION_INDEX
    ]
    lookup[int(used[used > 0][0])] = -1
    with pytest.raises(ValueError, match="unadmitted semantic definition"):
        admit(
            batch,
            replace(spec, tables=replace(spec.tables, definition_rows=lookup)),
            bucketed=bucketed,
        )


@pytest.mark.parametrize("rows", [0, 8])
def test_native_preparation_respects_saved_fact_kinds(rows: int) -> None:
    space = ObservationSpace()
    batch = (
        tla_batch(space, rows)
        if rows
        else managym.encode_observation_batch([], space.layout)
    )
    policy = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    spec = policy._admission_spec()
    spec = replace(spec, tables=replace(spec.tables, fact_kinds=2))
    spans = observation_spans(batch, space, bucketed=False, objects=False)
    kinds = spans.tables["facts"].records["kind"]
    known = (kinds > 0) & (kinds <= spec.tables.fact_kinds)
    if rows:
        assert (kinds > spec.tables.fact_kinds).any()
    for facts in FACT_LAYOUTS:
        actual = prepare(
            spans,
            spec.packed_input,
            attention="live_tokens",
            facts=facts,
        )
        np.testing.assert_array_equal(
            actual.facts.kinds[actual.facts.kinds > 0], kinds[known]
        )


def test_native_cpu_forward_shares_aligned_inputs() -> None:
    space, batch = _observations(False)
    policy = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2)).eval()
    prepared = policy.prepare(batch.gather([(batch, 0)]), inference=True)
    with (
        patch.object(
            torch.Tensor,
            "clone",
            side_effect=AssertionError("unexpected CPU input clone"),
        ),
        torch.no_grad(),
    ):
        moved, size, copies = transfer(prepared, "cpu")
        logits, values = policy(moved)

    assert (size, copies) == (0, 0)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()
    moved.agent_player[0, 0, 0] = 123.0
    assert prepared.agent_player[0, 0, 0] == 123.0


@pytest.mark.parametrize("writable", [False, True])
def test_cpu_transfer_aligns_external_float_arrays(writable: bool) -> None:
    space, batch = _observations(False)
    policy = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    prepared = policy.prepare(batch)
    player = prepared.agent_player
    stored = torch.empty(player.size + 1, dtype=torch.float32).numpy()
    unaligned = stored[1:].reshape(player.shape)
    unaligned[:] = player
    unaligned.flags.writeable = writable
    assert unaligned.ctypes.data % 64 != 0

    moved = on_device(replace(prepared, agent_player=unaligned), "cpu")
    assert moved.agent_player.data_ptr() % 64 == 0
    assert not np.shares_memory(moved.agent_player.numpy(), unaligned)
    np.testing.assert_array_equal(moved.agent_player.numpy(), unaligned)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_native_transfer_moves_each_slab_once() -> None:
    space = ObservationSpace()
    root = shared_effect_root(2)
    policy = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    spec = policy._admission_spec()
    batch = managym.encode_observation_batch([root, root], space.layout)
    spans = observation_spans(batch, space, bucketed=True, objects=True)
    prepared = prepare(
        spans,
        spec.packed_input,
        include_programs=False,
    )
    host = array_fields(prepared, np.ndarray)
    moved, size, copies = transfer(prepared, "mps")
    device = array_fields(moved, torch.Tensor)
    assert copies == 3  # One each for floats, indexes, and masks.
    slabs = {id(array.base): memoryview(array.base).nbytes for array in host.values()}
    assert size == sum(slabs.values())
    assert host.keys() == device.keys()
    for key, array in host.items():
        np.testing.assert_array_equal(device[key].cpu().numpy(), array)

    edited = replace(prepared, permanents=prepared.permanents + 1)
    moved, edited_size, edited_copies = transfer(edited, "mps")
    assert edited_copies == copies + 1
    assert edited_size == size + edited.permanents.nbytes
    np.testing.assert_array_equal(moved.permanents.cpu().numpy(), edited.permanents)


def test_native_admission_reports_unknown_full_width_effect_keys() -> None:
    space = ObservationSpace()
    root = shared_effect_root(2)
    batch = managym.encode_observation_batch([root, root], space.layout)
    policy = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    spec = policy._admission_spec()
    assert spec.tables.catalog_records
    assert not hasattr(managym, "_policy_input")
    admit(batch, spec, bucketed=False)
    copied = deepcopy(spec)
    assert copied.packed_input is not spec.packed_input
    admit(batch, copied, bucketed=False)
    restore, (layout, count, tables, first_legal) = batch.__reduce__()
    seat_axis, offsets, original = tables["effects"]
    dtype = batch_layout(layout).records["effects"].dtype
    effects = np.frombuffer(original, dtype=dtype).copy()
    starts = np.frombuffer(offsets, np.int32)[:-1]
    assert len(starts) == 2 and starts[0] < starts[1] < len(effects)
    # Both inputs have the same half words except for the high sign bit.
    effects["modification"][starts] = [-1, 2**31 - 1]
    tables["effects"] = seat_axis, offsets, effects.tobytes()
    bad = restore(layout, count, tables, first_legal)
    missing = r"outside the record vocabulary; missing keys: \(1, 0x7fffffff\), \(1, 0xffffffff\)$"
    with pytest.raises(ValueError, match=missing):
        admit(bad, spec, bucketed=False)
    with pytest.raises(ValueError, match=missing):
        policy.prepare(bad, inference=True)


def test_bucketed_columns_add_only_empty_columns() -> None:
    space = ObservationSpace()
    env = shared_effect_root(2)
    branch = env.clone_env()
    branch.step(0)
    native = managym.encode_observation_batch([branch, env, branch], space.layout)
    agent = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    spec = agent._admission_spec()
    spans = observation_spans(native, space, bucketed=False, objects=False)
    batch = prepare(
        spans,
        spec.packed_input,
        attention="bucketed_columns",
    )
    columns = batch.attention_columns
    assert columns is not None
    assert len(columns) >= MIN_BUCKET and len(columns) & (len(columns) - 1) == 0
    used = np.flatnonzero((batch.validity != 0).any(0))
    assert set(used) <= set(columns)
    assert not batch.validity[:, np.setdiff1d(columns, used)].any()
    padded = prepare(spans, spec.packed_input)
    assert padded.attention_columns is None
    np.testing.assert_equal(
        asdict(replace(batch, attention_columns=None)), asdict(padded)
    )
    with pytest.raises(ValueError, match="attention layout"):
        prepare(spans, spec.packed_input, attention="bucketed")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fact layout"):
        prepare(spans, spec.packed_input, facts="bucketed")  # type: ignore[arg-type]


def test_torch_learners_and_dense_attention_prepare_no_columns() -> None:
    space, obs = _observations(False)
    config = ModelConfig(hidden_dim=8, num_attention_heads=2)
    agent = ActorCritic(space, config)
    assert agent.prepare(obs).attention_columns is None
    cpu_batch = agent.prepare(obs, inference=True)
    assert cpu_batch.attention_columns is not None
    off = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, attention_on=False),
    )
    assert off.prepare(obs, inference=True).attention_columns is None
    live = ActorCritic(space, config, live_tokens=True).prepare(obs, inference=True)
    assert live.attention_columns is None and live.live_index is not None
    if torch.backends.mps.is_available():
        columns = agent.to("mps").prepare(obs, inference=True).attention_columns
        assert columns is not None
        assert len(columns) == bucket(
            len(cpu_batch.attention_columns), cpu_batch.validity.shape[1]
        )
        assert set(cpu_batch.attention_columns) <= set(columns)
        assert agent.prepare(obs).attention_columns is None


DEVICES = ["cpu", *(["mps"] if torch.backends.mps.is_available() else [])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "kind",
    [
        "historical_mean",
        "masked_mean",
        "value_token",
        "attention_readout",
        "bucketed_shapes",
        "belief",
    ],
)
def test_bucketed_columns_keep_logits_and_values(kind: str, device: str) -> None:
    torch.manual_seed(0)
    belief = None
    if kind == "belief":
        space, native, belief = belief_batch()
    else:
        space, native = _observations(False)
    aggregations = ("masked_mean", "value_token", "attention_readout")
    config = ModelConfig(
        hidden_dim=16,
        num_attention_heads=2,
        attention_layers=2,
        value_aggregation=kind if kind in aggregations else "historical_mean",
        belief_count_buckets=2 if kind == "belief" else 0,
        belief_card_vocab_size=3 if kind == "belief" else 0,
    )
    agent = ActorCritic(space, config, bucketed_shapes=kind == "bucketed_shapes")
    spec = agent._admission_spec()
    agent.to(device)
    rows = _spans(
        native,
        space,
        bucketed=kind == "bucketed_shapes",
        objects=agent.object_trimming(),
    )

    def run(
        attention: AttentionLayout,
    ) -> tuple[np.ndarray, np.ndarray, Prepared[np.ndarray]]:
        batch = prepare(
            rows,
            spec.packed_input,
            attention=attention,
            belief=belief,
            value_token=agent.value_token is not None,
            binding=agent._binding(),
        )
        logits, values = agent.evaluate(batch)
        return logits, values, batch

    logits, values, padded = run("padded")
    compact_logits, compact_values, compact = run("bucketed_columns")
    assert compact.attention_columns is not None
    assert len(compact.attention_columns) < padded.validity.shape[1]
    legal = padded.legal
    np.testing.assert_array_equal(compact_logits[~legal], logits[~legal])
    np.testing.assert_allclose(
        compact_logits[legal], logits[legal], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(compact_values, values, atol=1e-5, rtol=1e-5)
