from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from conformance import authored_match_parity, authority_probe
from conformance.authored_match_parity import ParityDivergence, verify_receipt
from manabot.semantic.learning import TOKEN_KINDS
from managym import EventEntityKindEnum


def test_viewer_receipt_uses_keys_for_catalog_joins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def viewer_state(definition: int) -> dict:
        return {
            "agent": {
                "known_hand": {str(definition): 1},
                "known_library": {"0": definition},
                "combat_damage_sources": [[definition, True], [None, False]],
            },
            "agent_cards": [{"id": 7, "registry_key": definition}],
            "stack_objects": [{"source_card_registry_key": -1}],
            "recent_events": [
                {
                    "target_kind": int(EventEntityKindEnum.DEFINITION),
                    "target_id": definition,
                    "source_kind": int(EventEntityKindEnum.OBJECT),
                    "source_id": 7,
                }
            ],
            "shared_effects": [
                {
                    "source_registry_key": definition,
                    "program": [
                        [TOKEN_KINDS["definition_ref"], definition],
                        [TOKEN_KINDS["integer"], 7],
                    ],
                }
            ],
        }

    monkeypatch.setattr(authority_probe, "definition_keys", lambda: {7: "lea.island"})
    original = authored_match_parity._stable_viewer_state(viewer_state(7))
    monkeypatch.setattr(
        authority_probe, "definition_keys", lambda: {7: "lea.forest", 8: "lea.island"}
    )
    assert authored_match_parity._stable_viewer_state(viewer_state(8)) == original
    assert original["recent_events"][0]["target_id"] == "lea.island"
    assert original["recent_events"][0]["source_id"] == 7
    assert original["agent_cards"] == [{"id": 7, "registry_key": "lea.island"}]


def test_checked_authored_match_parity_receipt() -> None:
    receipt = verify_receipt()
    assert (
        receipt["identity"]["authority_receipt_sha256"]
        == hashlib.sha256(
            authored_match_parity.AUTHORITY_RECEIPT_PATH.read_bytes()
        ).hexdigest()
    )
    assert "relevant_source" not in receipt["identity"]
    assert receipt["summary"] == {
        "commands_per_surface": 174,
        "checkpoints_per_surface": 175,
        "ordered_transition_groups_per_surface": 174,
        "viewer_projection_checks": 1050,
        "canonical_player_projections": 2,
        "spectator_admitted": False,
        "first_divergence": None,
    }
    stale = receipt["stale_object_proof"]
    assert stale["captured_render_ref"] == {"entity": 94, "incarnation": 1}
    assert stale["current_rejection"] == {
        "code": "stale_object",
        "state_witness_unchanged": True,
        "semantic_event_cursor_unchanged": True,
    }
    assert stale["retained_command_rejection"] == {
        "code": "stale_revision",
        "state_witness_unchanged": True,
        "semantic_event_cursor_unchanged": True,
    }
    assert receipt["surfaces"]["live"]["presentation"] == {
        "0": {
            "events": 308,
            "sha256": "1a194304081755ad661bc6d5bd1a1d7d95a928ed04cc558be20c0bc52d8e3bd2",
        },
        "1": {
            "events": 308,
            "sha256": "68851bc61234b10cd4186c11307fdcfa38a5d1d809df0f9066810a02b769ad68",
        },
    }


def test_first_divergence_names_authority_receipt() -> None:
    message = str(ParityDivergence("headless", 37, "state_witness", "a", "b"))
    assert "surface=headless from_revision=37 field=state_witness" in message
    digest = hashlib.sha256(authored_match_parity.AUTHORITY_RECEIPT_PATH.read_bytes())
    assert f"authority_receipt_sha256={digest.hexdigest()}" in message


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("identity", "authority_receipt_sha256", "updated"),
        ("summary", "commands_per_surface", 134),
    ],
)
def test_verify_rejects_authority_or_behavior_drift_without_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    section: str,
    field: str,
    value: str | int,
) -> None:
    checked = {
        "identity": {"authority_receipt_sha256": "previous"},
        "summary": {"commands_per_surface": 135},
    }
    receipt_path = tmp_path / "receipt.json"
    original = json.dumps(checked).encode()
    receipt_path.write_bytes(original)
    monkeypatch.setattr(authored_match_parity, "RECEIPT_PATH", receipt_path)
    generated = json.loads(original)
    generated[section][field] = value
    monkeypatch.setattr(authored_match_parity, "build_receipt", lambda: generated)
    with pytest.raises(RuntimeError, match="receipt is stale.*record-conformance"):
        verify_receipt()
    assert receipt_path.read_bytes() == original


@pytest.mark.parametrize("path_name", ["AUTHORITY_RECEIPT_PATH", "RECEIPT_PATH"])
def test_verify_names_the_recorder_for_a_conflicted_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path_name: str
) -> None:
    path = tmp_path / "conflicted.json"
    path.write_text("<<<<<<< HEAD\n")
    monkeypatch.setattr(authored_match_parity, path_name, path)
    with pytest.raises(RuntimeError, match="conflicted.json.*record-conformance"):
        verify_receipt()


def test_authority_digest_comes_from_the_receipt_being_replayed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "authority.json"
    raw = authored_match_parity.AUTHORITY_RECEIPT_PATH.read_bytes() + b"\n"
    path.write_bytes(raw)
    monkeypatch.setattr(authored_match_parity, "AUTHORITY_RECEIPT_PATH", path)
    receipt, digest = authored_match_parity._load_authority()
    assert receipt == json.loads(raw)
    assert digest == hashlib.sha256(raw).hexdigest()


def test_divergence_survives_context_manager_unwinding() -> None:
    from contextlib import contextmanager

    @contextmanager
    def scope():
        yield

    with pytest.raises(ParityDivergence, match="state_witness"):
        with scope():
            raise ParityDivergence("headless", 37, "state_witness", "a", "b")
