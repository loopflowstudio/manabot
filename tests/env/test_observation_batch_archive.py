"""Archived rows earn the same structural guarantees as live encoder output."""

import hashlib
import json
import pickle
import struct

import numpy as np
import pytest

from manabot.env.match import Match
from manabot.verify.representation import shared_effect_root
import managym


@pytest.fixture(scope="module")
def batch() -> managym.ObservationBatch:
    env = managym.Env(seed=111, decision_memory=True, decision_memory_include_own=True)
    env.reset(Match().to_rust())
    opening = env.observation_for_player(env.current_agent_index())
    for _ in range(9):
        env.step(0)
    for _ in range(24):
        if env.observation_for_player(0).turn.turn_number > opening.turn.turn_number:
            break
        env.step(0)
    else:
        pytest.fail("Next turn did not start")
    layout = managym.ObservationLayout(
        policy_history=True,
        limits=managym.ObservationLimits(
            actions=128,
            decision_records=64,
            decision_references=128,
            decision_reference_details=2048,
            decision_members=512,
        ),
    )
    return managym.encode_observation_batch(
        [opening, env, shared_effect_root(1)], layout
    )


def test_archive_roundtrip_preserves_live_rows_and_layout(
    batch: managym.ObservationBatch,
) -> None:
    fields = batch.layout.csr_fields["player_turn_state"]
    assert fields[-1][:2] == ("was_active_last_turn", "uint8")
    stride = sum(np.dtype(dtype).itemsize for _, dtype, _ in fields)
    values = batch.tables()["player_turn_state"][2]
    rows = np.frombuffer(values, np.uint8).reshape(-1, 2, stride)
    assert rows[0, :, -1].sum() == 0
    assert rows[1, :, -1].sum() == 1
    for source in (
        batch,
        batch.blank_decision_memory(),
        batch.gather([(batch, 2), (batch, 0), (batch, 2)]),
        batch.gather([]),
    ):
        loaded = managym.ObservationBatch.from_bytes(source.to_bytes())
        assert loaded.layout == source.layout
        assert loaded.layout.csr_fields == source.layout.csr_fields
        assert loaded.tables() == source.tables()
        assert loaded.action_counts == source.action_counts
        assert loaded.batch_size == source.batch_size
        # A restored table can participate in a mixed gather with a live table.
        coords = [
            (owner, i) for i in range(source.batch_size) for owner in (loaded, source)
        ]
        assert source.gather(coords).action_counts == [
            c for c in source.action_counts for _ in range(2)
        ]


def seal(header: bytes, body: bytes) -> bytes:
    content = header + b"\n" + body
    return content + hashlib.sha256(content).digest()


def test_format_one_archive_without_new_limits() -> None:
    limits = managym.ObservationLimits(permanents_per_player=40, relations=64)
    layout = managym.ObservationLayout(limits=limits)
    obs, _ = managym.Env(seed=17).reset(Match().to_rust())
    batch = managym.encode_observation_batch([obs], layout)
    header, payload = batch.to_bytes()[:-32].split(b"\n", 1)
    info = json.loads(header)
    for field in (
        "max_relations",
        "max_effects",
        "max_effect_details",
        "max_effect_members",
    ):
        del info["config"][field]
    loaded = managym.ObservationBatch.from_bytes(
        seal(json.dumps(info).encode(), payload)
    )
    assert loaded.layout.limits == limits
    assert loaded.tables() == batch.tables()


@pytest.mark.parametrize(
    "before_rules_examples, fingerprint",
    [
        (True, "f50b325cae172c6168bd78836b4bf17acbf407b2f4dd6104282ea459d48bf2e7"),
        (False, "b894ea40241ee0008a9d3554e7ce694f6c269e59b560f48bdbf9fcd10453b7b8"),
    ],
    ids=["before-rules-examples", "before-preceding-active-seat"],
)
def test_archive_reads_earlier_v11_rows(
    batch: managym.ObservationBatch,
    before_rules_examples: bool,
    fingerprint: str,
) -> None:
    # The stacked base at f0096d010 had these exact packed prefixes.
    added_fields = {"player_turn_state": ("was_active_last_turn",)}
    if before_rules_examples:
        added_fields.update(
            {
                "name_candidates": ("artifact_only",),
                "player_turn_state": (
                    "spells_cast_last_turn",
                    "exhaust_abilities_activated",
                    "was_active_last_turn",
                ),
                "agent_permanents": ("double_faced_orientation",),
                "opponent_permanents": ("double_faced_orientation",),
            }
        )

    def schema(*, legacy: bool) -> str:
        digest = hashlib.sha256()
        packed = batch.layout.csr_fields
        for key, array in sorted(batch.layout.arrays.items()):
            fields = packed.get(key, [("value", "uint8", 0)])
            shape = array["shape"]
            kinds = dict(array["row_kind_names"])
            if legacy and key in added_fields:
                count = len(added_fields[key])
                assert (
                    tuple(name for name, _, _ in fields[-count:]) == added_fields[key]
                )
                fields = fields[:-count]
                shape = [*shape[:-1], shape[-1] - count]
            if legacy and before_rules_examples and key == "facts":
                assert kinds.pop("chosen_opponent") == 21
            descriptor = (key, array["axes"], shape, fields, kinds)
            digest.update(
                json.dumps(descriptor, separators=(",", ":"), sort_keys=True).encode()
            )
        return digest.hexdigest()

    header = json.loads(batch.to_bytes().split(b"\n", 1)[0])
    assert header["schema"] == schema(legacy=False)
    header["schema"] = schema(legacy=True)
    assert header["schema"] == fingerprint
    payload = bytearray()
    expected = batch.tables()
    for key, (seat_axis, offsets, values) in sorted(expected.items()):
        payload.extend(offsets)
        if key in added_fields:
            fields = batch.layout.csr_fields[key]
            widths = [np.dtype(dtype).itemsize for _, dtype, _ in fields]
            stride = sum(widths)
            old_stride = stride - sum(widths[-len(added_fields[key]) :])
            rows = np.frombuffer(values, np.uint8).reshape(-1, stride)
            assert len(rows) > 0
            prefix = rows[:, :old_stride]
            values = prefix.tobytes()
            expected[key] = (
                seat_axis,
                offsets,
                np.pad(prefix, ((0, 0), (0, stride - old_stride))).tobytes(),
            )
        payload.extend(values)
    descriptor = json.dumps(header).encode()
    restored = managym.ObservationBatch.from_bytes(seal(descriptor, payload))
    assert restored.layout == batch.layout
    assert restored.tables() == expected
    last = batch.batch_size - 1
    assert (
        batch.gather([(restored, last), (batch, 0)]).tables()
        == batch.gather([(batch, last), (batch, 0)]).tables()
    )
    with pytest.raises(ValueError, match="truncated"):
        managym.ObservationBatch.from_bytes(seal(descriptor, payload[:-1]))
    header["schema"] = "0" * 64
    with pytest.raises(ValueError, match="incompatible packed observation layout"):
        managym.ObservationBatch.from_bytes(seal(json.dumps(header).encode(), payload))


def test_archive_keeps_the_batch_action_overflow_mode() -> None:
    env = managym.Env(seed=17)
    obs, _ = env.reset(Match().to_rust())
    layout = managym.ObservationLayout(limits=managym.ObservationLimits(actions=1))
    first_legal = managym.encode_observation_batch([obs], layout, "first-legal")
    assert first_legal.action_counts == [1]
    for batch in (
        first_legal,
        first_legal.blank_decision_memory(),
        first_legal.gather([(first_legal, 0)]),
        pickle.loads(pickle.dumps(first_legal)),
        managym.ObservationBatch.from_bytes(first_legal.to_bytes()),
    ):
        assert batch.layout == layout
        assert batch.action_counts == [1]
        info = json.loads(batch.to_bytes().split(b"\n", 1)[0])
        assert info["config"]["action_overflow"] == "FirstLegal"

    mixed_layout = managym.ObservationLayout()
    strict = managym.encode_observation_batch([obs], mixed_layout)
    permissive = managym.encode_observation_batch([obs], mixed_layout, "first-legal")
    mixed = strict.gather([(strict, 0), (permissive, 0)])
    assert mixed.layout == strict.layout == permissive.layout
    assert (
        json.loads(strict.to_bytes().split(b"\n", 1)[0])["config"]["action_overflow"]
        == "Error"
    )
    assert (
        json.loads(mixed.to_bytes().split(b"\n", 1)[0])["config"]["action_overflow"]
        == "FirstLegal"
    )


def test_archive_rejects_truncation_or_changed_bytes(
    batch: managym.ObservationBatch,
) -> None:
    raw = batch.to_bytes()
    for damaged in (b"", raw[:-1], raw[:-32] + bytes(32)):
        with pytest.raises(ValueError, match="corrupt|truncated"):
            managym.ObservationBatch.from_bytes(damaged)
    header, payload = raw[:-32].split(b"\n", 1)
    with pytest.raises(ValueError, match="truncated"):
        managym.ObservationBatch.from_bytes(seal(header, payload[:-1]))
    with pytest.raises(ValueError, match="trailing"):
        managym.ObservationBatch.from_bytes(seal(header, payload + b"!"))


def test_archive_checks_layout_before_reading_rows(
    batch: managym.ObservationBatch,
) -> None:
    header, payload = batch.to_bytes()[:-32].split(b"\n", 1)
    for version in (9, 10):
        info = json.loads(header)
        info["config"].update(layout="Legacy", turn_state=version == 10)
        with pytest.raises(ValueError, match="v11.*v0.2.7"):
            managym.ObservationBatch.from_bytes(
                seal(json.dumps(info).encode(), payload)
            )
    info = json.loads(header)
    info["config"]["max_actions"] += 1
    with pytest.raises(ValueError, match="layout"):
        managym.ObservationBatch.from_bytes(seal(json.dumps(info).encode(), payload))


@pytest.mark.parametrize(
    ("table", "field", "value", "message"),
    [
        ("actions", "offset:0", 1, "first row offset"),
        ("actions", "offset:1", -1, "offsets or capacity"),
        ("actions", "offset:1", 129, "offsets or capacity"),
        ("action_focus", "offset:1", 0, "action companion offsets differ"),
        # In capacity, but absent from the opening player's live card prefix.
        ("action_focus", "value", 50, "live row"),
        ("actions", "continuation", 64, "frame"),
        ("effects", "member_count", 0x7FFF_FFFF, "partition"),
        ("decision_records", "member_offset", 1, "member offset"),
        ("decision_members", "reference", 0, "member reference"),
        ("decision_references", "detail_count", 0x7FFF_FFFF, "partition"),
    ],
)
def test_archive_rejects_invalid_structures_with_valid_checksum(
    batch: managym.ObservationBatch, table: str, field: str, value: int, message: str
) -> None:
    header = batch.to_bytes().split(b"\n", 1)[0]
    payload = bytearray()
    for key, (_, offsets, values) in batch.tables().items():
        if key == table:
            if field.startswith("offset:"):
                edited = bytearray(offsets)
                struct.pack_into("=i", edited, 4 * int(field.split(":")[1]), value)
                offsets = bytes(edited)
            else:
                fields = batch.layout.csr_fields[key]
                dtype = np.dtype([(name, kind) for name, kind, _ in fields])
                edited = bytearray(values)
                struct.pack_into("=i", edited, dtype.fields[field][1], value)
                values = bytes(edited)
        payload.extend(offsets)
        payload.extend(values)
    with pytest.raises(ValueError, match=message):
        managym.ObservationBatch.from_bytes(seal(header, payload))
