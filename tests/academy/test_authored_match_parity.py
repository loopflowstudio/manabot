from __future__ import annotations

import json
from pathlib import Path

import pytest

from conformance import authored_match_parity
from conformance.authored_match_parity import ParityDivergence, verify_receipt


def test_checked_authored_match_parity_receipt() -> None:
    receipt = verify_receipt()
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
            "sha256": "5ec2965ee3fbaea604778a91b29042fe163b9881f4c9d2fc369171a5806f1e22",
        },
        "1": {
            "events": 308,
            "sha256": "3cd259a1bff63a3acad19da89fa2d0141213a20e89c40e27b53e26bc8b8b84c2",
        },
    }


def test_first_divergence_names_both_source_identities() -> None:
    message = str(ParityDivergence("headless", 37, "state_witness", "a", "b"))
    assert "surface=headless from_revision=37 field=state_witness" in message
    assert "authority_receipt_sha256=" in message
    assert "relevant_source_sha256=" in message
    assert "unavailable" not in message


@pytest.mark.parametrize("commands", [135, 134])
def test_relocated_source_preserves_receipt_and_rejects_behavior_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, commands: int
) -> None:
    checked = {
        "identity": {"relevant_source": {"sha256": "historical"}},
        "summary": {"commands_per_surface": 135},
    }
    receipt_path = tmp_path / "receipt.json"
    original = json.dumps(checked).encode()
    receipt_path.write_bytes(original)
    monkeypatch.setattr(authored_match_parity, "RECEIPT_PATH", receipt_path)
    monkeypatch.setattr(
        authored_match_parity,
        "build_receipt",
        lambda: {
            "identity": {"relevant_source": {"sha256": "relocated"}},
            "summary": {"commands_per_surface": commands},
        },
    )
    if commands == 135:
        assert verify_receipt() == checked
    else:
        with pytest.raises(RuntimeError, match="receipt is stale"):
            verify_receipt()
    assert receipt_path.read_bytes() == original


def test_divergence_survives_context_manager_unwinding() -> None:
    from contextlib import contextmanager

    import pytest

    @contextmanager
    def scope():
        yield

    with pytest.raises(ParityDivergence, match="state_witness"):
        with scope():
            raise ParityDivergence("headless", 37, "state_witness", "a", "b")


def test_live_rejection_reports_the_server_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions = authored_match_parity._load_authority()["decisions"]
    first_hero = next(row for row in decisions if int(row["actor"]) == 0)
    rejection = {"type": "error", "code": "stale_revision"}
    outcomes = iter(
        [
            {"frame": {"status": "playing", "revision": first_hero["from_revision"]}},
            rejection,
        ]
    )
    monkeypatch.setattr(
        authored_match_parity, "_receive_outcome", lambda websocket: next(outcomes)
    )
    with pytest.raises(ParityDivergence) as raised:
        authored_match_parity._run_live(decisions)
    assert raised.value.field == "command_status"
    assert raised.value.actual == rejection
