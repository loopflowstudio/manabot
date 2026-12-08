"""Archived rows earn the same structural guarantees as live encoder output."""

import hashlib
import json
import pickle
import struct

import numpy as np
import pytest

from manabot.env.match import Match
import managym
from tests.fixtures.representation import shared_effect_root


@pytest.fixture(scope="module")
def batch() -> managym.ObservationBatch:
    env = managym.Env(seed=111, decision_memory=True, decision_memory_include_own=True)
    opening, _ = env.reset(Match().to_rust())
    for _ in range(33):
        obs = env.step(0)[0]
        memory = env.decision_memory_counts()[env.current_agent_index()]
        if (
            obs.turn.turn_number > opening.turn.turn_number
            and all(memory)
            and obs.stack_objects
        ):
            break
    else:
        pytest.fail(
            "Expected a later turn with a stack entry and live decision memory rows"
        )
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
    assert [name for name, _, _ in fields[-2:]] == [
        "flipped_coin",
        "plays_outside_hand",
    ]
    dtype = np.dtype([(name, kind) for name, kind, _ in fields])
    values = batch.tables()["player_turn_state"][2]
    rows = np.frombuffer(values, dtype).reshape(-1, 2)
    assert rows[0, :]["was_active_last_turn"].sum() == 0
    assert rows[1, :]["was_active_last_turn"].sum() == 1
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


# Each writer stored a prefix of today's packed row. Keep the suffixes in
# wire order so the fixture also detects a reordered or renamed column.
OCCURRENCES = {
    "agent_player": ("additional_end_steps",),
    "opponent_player": ("additional_end_steps",),
    "player_turn_state": (
        "combat_phases",
        "end_steps",
        "flipped_coin",
        "plays_outside_hand",
    ),
}
TURN_BEFORE_EQUIP = ("equip_abilities_activated", "max_attack_batch_power")
TURN_BEFORE_COMBAT_DAMAGE = ("combat_damage_taken", *TURN_BEFORE_EQUIP)
TURN_BEFORE_COUNTERS = (
    "plus_one_counters_put_on_creatures",
    *TURN_BEFORE_COMBAT_DAMAGE,
)
TURN_BEFORE_PROLIFERATE = ("proliferated", *TURN_BEFORE_COUNTERS)
TURN_BEFORE_LAST_TURN_FIELDS = (
    "spells_cast_last_turn",
    "exhaust_abilities_activated",
    "was_active_last_turn",
    *TURN_BEFORE_PROLIFERATE,
)
# Every earlier writer predates the enduring story, equip and attack power columns.
STORY = {
    "agent_player": ("enduring_story",),
    "opponent_player": ("enduring_story",),
    "player_turn_state": TURN_BEFORE_EQUIP,
}
DAY_NIGHT = {
    "agent_player": ("is_day", "is_night", "enduring_story"),
    "opponent_player": ("is_day", "is_night", "enduring_story"),
}
ATTACHED_PLAYER = ("attached_to_me", "attached_to_opponent")
PERMANENT_SUFFIXES = {
    "agent_permanents": ATTACHED_PLAYER,
    "opponent_permanents": ATTACHED_PLAYER,
}
FRA_TABLE_SUFFIXES = {
    **DAY_NIGHT,
    "name_candidates": ("artifact_only",),
    "agent_permanents": ("double_faced_orientation", *ATTACHED_PLAYER),
    "opponent_permanents": ("double_faced_orientation", *ATTACHED_PLAYER),
}


def pre_tmt(schema: str, older: dict[str, tuple[str, ...]], *, id: str):
    suffixes = dict(older)
    turn = suffixes.get("player_turn_state", ())
    if "plays_outside_hand" not in turn:
        suffixes["player_turn_state"] = (*turn, "plays_outside_hand")
    suffixes["stack"] = (*older.get("stack", ()), "sneak_defender")
    for key in ("agent_permanents", "opponent_permanents"):
        suffixes[key] = (*older.get(key, ()), "kicked")
    return pytest.param(schema, suffixes, id=id)


def before_occurrences(schema: str, older: dict[str, tuple[str, ...]], *, id: str):
    suffixes = {"relations": ("mana_remaining",)}
    suffixes.update(
        (key, (*older.get(key, ()), *OCCURRENCES.get(key, ())))
        for key in older.keys() | OCCURRENCES.keys()
    )
    return pre_tmt(schema, suffixes, id=id)


@pytest.mark.parametrize(
    ("schema", "suffixes"),
    [
        pytest.param(
            "584a0ab4a79bfa7f9bc63cd35a8d978f3519a6b3f628b0cd6258fa999b579043",
            {"player_turn_state": ("plays_outside_hand",)},
            id="pre-plays-outside-hand",
        ),
        pre_tmt(
            "fa101c9beca83b9799d47eccc1e09d280bee851d55d3eb31b1ea95f7a1a5969e",
            {},
            id="pre-tmt-1",
        ),
        pre_tmt(
            "7c65ddb043154e3c2dae530cabfb9c6e4cdd1e39578d4df46a6b0ce4fa249cd1",
            {},
            id="pre-counter-put-facts",
        ),
        pre_tmt(
            "ecdc3b4b37ae8548c587aa52748c6b5e562503e97d8bdc8601fedc3a3348f18b",
            {"player_turn_state": ("flipped_coin",)},
            id="pre-flipped-coin",
        ),
        pre_tmt(
            "a55ed29157d50f9017821852d3c38d98a84e811af0c24b8090e34ea5e843a61c",
            {"relations": ("mana_remaining",)},
            id="pre-mana-remaining",
        ),
        pre_tmt(
            "01b52e6527f79fc325177b99bb564aae29d8567d0196fc4625724342c16da5b5",
            {"relations": ("mana_remaining",), "player_turn_state": ("flipped_coin",)},
            id="pre-coin-and-mana-remaining",
        ),
        before_occurrences(
            "881f44c61f973f89aa400d3c4c2db8dfdfa15b742ddf53bb9f6caa7b2eccfee2",
            {},
            id="pre-turn-occurrences",
        ),
        before_occurrences(
            "f50b325cae172c6168bd78836b4bf17acbf407b2f4dd6104282ea459d48bf2e7",
            {
                **FRA_TABLE_SUFFIXES,
                "player_turn_state": (
                    "cards_discarded",
                    "cards_from_library_to_graveyard",
                    "scried",
                    "surveilled",
                    "noncombat_damage_taken",
                    "noncombat_damage_taken_last_turn",
                    "searched_library",
                    *TURN_BEFORE_LAST_TURN_FIELDS,
                ),
                "agent_permanents": (
                    "dealt_combat_damage",
                    "double_faced_orientation",
                    *ATTACHED_PLAYER,
                ),
                "opponent_permanents": (
                    "dealt_combat_damage",
                    "double_faced_orientation",
                    *ATTACHED_PLAYER,
                ),
            },
            id="pre-fra",
        ),
        before_occurrences(
            "3861acf3b93fba8c636de929181cb0274297711e532fe0fc002419846e0eae28",
            {**FRA_TABLE_SUFFIXES, "player_turn_state": TURN_BEFORE_LAST_TURN_FIELDS},
            id="fra",
        ),
        before_occurrences(
            "af9b62781fe2a9588ed776bc070ed2c2225bb8d46c62b4e8fc369024e6b3ed60",
            {
                **DAY_NIGHT,
                **PERMANENT_SUFFIXES,
                "player_turn_state": TURN_BEFORE_PROLIFERATE,
            },
            id="pre-vow-and-proliferate",
        ),
        before_occurrences(
            "df9ded6e1356188c0b90f4cbde667b44f9cb1854accdccc5664796f5668364df",
            {
                **STORY,
                **PERMANENT_SUFFIXES,
                "player_turn_state": TURN_BEFORE_PROLIFERATE,
            },
            id="pre-proliferate",
        ),
        before_occurrences(
            "90bfdfa6122573b6cbaef97a382586207f4a3242170ff9c0fd46e03a3fae6e13",
            {
                **DAY_NIGHT,
                **PERMANENT_SUFFIXES,
                "player_turn_state": TURN_BEFORE_COUNTERS,
            },
            id="pre-vow",
        ),
        before_occurrences(
            "e126e507e9dc554e4f121a8563c6fb0394a29e7b03b979fe135a2bfb6a15bf73",
            {**STORY, **PERMANENT_SUFFIXES, "player_turn_state": TURN_BEFORE_COUNTERS},
            id="pre-counters",
        ),
        before_occurrences(
            "c990e2eb9ef1fa7b5562e021e94747b255f529ac73950e980146b094adbcc8aa",
            {
                **STORY,
                **PERMANENT_SUFFIXES,
                "player_turn_state": TURN_BEFORE_COMBAT_DAMAGE,
            },
            id="pre-attached-player-and-combat-damage",
        ),
        before_occurrences(
            "d211a69815147b61a304fc10cb0d208de911448765f3f76b02acaa252284ee0d",
            {**STORY, "player_turn_state": TURN_BEFORE_COMBAT_DAMAGE},
            id="pre-combat-damage",
        ),
        before_occurrences(
            "dcd2612b1a4a1160dea665298ffe7979b50ff03769aada7bdd7538ffbc44c220",
            {**STORY, **PERMANENT_SUFFIXES},
            id="pre-attached-player",
        ),
    ],
)
def test_archive_reads_historical_v11_rows(
    batch: managym.ObservationBatch,
    schema: str,
    suffixes: dict[str, tuple[str, ...]],
) -> None:
    header = json.loads(batch.to_bytes().split(b"\n", 1)[0])
    # Use the historical shape identity independently of the current encoder.
    header["schema"] = schema
    # Every writer in this list predates the player speed column.
    suffixes = {
        **suffixes,
        **{
            key: (*suffixes.get(key, ()), "speed")
            for key in ("agent_player", "opponent_player")
        },
    }
    payload = bytearray()
    expected = batch.tables()
    for key, (seat_axis, offsets, values) in sorted(expected.items()):
        payload.extend(offsets)
        if key in suffixes:
            fields = batch.layout.csr_fields[key]
            suffix = suffixes[key]
            assert tuple(name for name, _, _ in fields[-len(suffix) :]) == suffix
            dtype = np.dtype([(name, kind) for name, kind, _ in fields])
            stride = dtype.itemsize
            old_stride = dtype.fields[suffix[0]][1]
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
