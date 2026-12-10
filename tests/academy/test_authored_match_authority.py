"""Terminal release-stack authority evidence for the selected authored match."""

import json

from conformance.authored_match_receipt import (
    AUTHORITY_RECEIPT_PATH,
    DeterministicServerOfferPolicy,
    _program_index,
    generate_authored_match_receipt,
)
from scripts.refresh_academy_fixtures import NAVIGATION


def test_release_stack_authored_match_receipt_is_terminal_and_authoritative() -> None:
    checked = json.loads(AUTHORITY_RECEIPT_PATH.read_text(encoding="utf-8"))
    generated = generate_authored_match_receipt()
    assert generated == checked

    summary = checked["summary"]
    decisions = checked["decisions"]
    assert summary["deliberate_commands"] == len(decisions) > 0
    assert summary["automatic_rules_actions"] == 0
    assert summary["fallback_counters"] == {
        "legacy_fixed_action": 0,
        "card_name_dispatch": 0,
        "candidate_cap": 0,
        "client_legality": 0,
    }
    assert [row["ordinal"] for row in decisions] == list(range(len(decisions)))
    assert {row["actor"] for row in decisions} == {0, 1}
    assert all(
        row["command"]["expected_revision"] == row["from_revision"] for row in decisions
    )
    assert all(row["command"]["prompt_id"] == row["prompt_id"] for row in decisions)
    assert all(row["command"]["offer_id"] == row["offer"]["id"] for row in decisions)
    assert all(row["offer_count"] == row["legal_action_count"] > 0 for row in decisions)
    assert all(
        row["command_receipt"]["command_id"] == row["command"]["command_id"]
        for row in decisions
    )
    assert all(
        row["command_receipt"]["resulting_revision"] == row["to_revision"]
        for row in decisions
    )
    assert all(
        row["state"]["after"] == row["command_receipt"]["resulting_state_digest"]
        for row in decisions
    )

    _, programs = _program_index()
    admitted = set(programs)
    encountered = {program["key"] for program in checked["encountered_typed_programs"]}
    referenced = {
        key for decision in decisions for key in decision["encountered_programs"]
    }
    assert encountered == referenced
    assert encountered
    assert encountered <= admitted

    match_definitions = checked["identity"]["match_definitions"]
    assert {
        program["definition_key"] for program in checked["encountered_typed_programs"]
    } <= set(match_definitions)
    assert "fin.a_realm_reborn" not in match_definitions

    terminal = checked["terminal_witness"]
    assert terminal["terminal"] is True
    assert terminal["winner"] in (0, 1)
    assert terminal["revision"] == len(decisions)
    assert terminal["state_digest"] == decisions[-1]["state"]["after"]


def test_automatic_source_payments_preserve_strategic_random_stream() -> None:
    fixture = json.loads(NAVIGATION.read_text())["positions"]
    policy = DeterministicServerOfferPolicy(0, automatic_source_payments=True)
    payment = [
        offer
        for offer in fixture["PAY_OR_NOT"]["frame"]["offers"]
        if offer["label"] in {"Tap Forest for {G}", "Pay the cost"}
    ]
    assert (
        policy.choose(payment, actor=0, revision=0, prompt_family="PAY_OR_NOT")[
            "action_type"
        ]
        == "PAY_COST"
    )
    target = fixture["CHOOSE_TARGET"]["frame"]["offers"]
    reference = DeterministicServerOfferPolicy(0)
    assert policy.choose(
        target, actor=0, revision=1, prompt_family="CHOOSE_TARGET"
    ) == reference.choose(target, actor=0, revision=1, prompt_family="CHOOSE_TARGET")
    # Mandatory tap costs have no automatic payment: retain their legal choice.
    taps = [offer for offer in payment if offer["action_type"] == "TAP_FOR_COST"]
    assert policy.choose(taps, actor=0, revision=2, prompt_family="PAY_OR_NOT") in taps
