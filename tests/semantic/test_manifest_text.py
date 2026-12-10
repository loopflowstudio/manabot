"""A manifest's public target alias and private printing in acting-seat captures."""

import re

from manabot.semantic.text_observation import capture_text_decision, submit_response
from manabot.verify.text_observation import priority_root
import managym


def take(env: managym.Env, pattern: str) -> str:
    decision = capture_text_decision(env)
    action = next(a for a in decision.actions if re.search(pattern, a.description))
    submit_response(env, decision, action.reference)
    return action.description


def manifest(env: managym.Env) -> str:
    take(env, r"Cast .*Manifest Dread")
    take(env, r"Tap for mana .*Forest")
    take(env, r"Tap for mana .*Forest")
    take(env, "Pass priority")
    take(env, "Pass priority")
    selected = re.search(r"Native description: Manifest (.+)", take(env, "Select"))
    assert selected is not None
    return selected[1]


def test_manifest_target_alias_from_both_seats() -> None:
    env = priority_root(
        ("Manifest Dread", "Lightning Bolt"),
        ("Forest", "Forest", "Mountain"),
        opponent=("Mountain",),
    )
    owner = env.current_agent_index()
    assert owner is not None
    env.scenario_force_card_in_hand(1 - owner, "Lightning Bolt")
    env.scenario_refresh()

    selected = manifest(env)

    for viewer in (owner, 1 - owner):
        assert env.current_agent_index() == viewer
        decision = capture_text_decision(env)
        row = next(
            line
            for line in decision.text.splitlines()
            if "(face-down permanent)" in line and "power/toughness 2/2" in line
        )
        assert "; face down" in row
        assert "; mana value 0;" in row and "; cost " not in row
        alias = re.search(r"P\d+ \(face-down permanent\)", row)
        assert alias is not None
        printing = re.search(r"\[(D\d+)\]", row)
        if viewer == owner:
            assert printing is not None
            assert f"{printing[1]} — {selected}." in decision.text
        else:
            assert printing is None

        branch = env.clone_env()
        take(branch, r"Cast .*Lightning Bolt")
        targets = capture_text_decision(branch)
        assert any(alias[0] in a.description for a in targets.actions)
        if viewer == owner:
            take(env, "Pass priority")


def test_clone_of_a_manifest_has_no_cost_clause_for_either_seat() -> None:
    env = priority_root(("Manifest Dread", "Clone"), ("Forest",) * 2 + ("Island",) * 4)
    owner = env.current_agent_index()
    assert owner is not None
    manifest(env)

    take(env, r"Cast .*Clone")
    take(env, "Pass priority")
    take(env, "Pass priority")
    take(env, r"Target P\d+ \(face-down permanent\)")

    for viewer in (owner, 1 - owner):
        assert env.current_agent_index() == viewer
        decision = capture_text_decision(env)
        (row,) = (
            line
            for line in decision.text.splitlines()
            if re.match(r"P\d+ \(nameless permanent\):", line)
        )
        assert "; copy of a nameless permanent;" in row
        assert "; face down" not in row and "; mana value 0;" in row
        assert "; cost " not in row
        if viewer == owner:
            take(env, "Pass priority")


def test_a_dead_manifests_granted_trigger_renders_without_its_printing() -> None:
    env = priority_root(
        ("Manifest Dread", "Undying Malice", "Lightning Bolt"),
        ("Forest", "Forest", "Swamp", "Mountain"),
    )
    owner = env.current_agent_index()
    selected = manifest(env)
    for spell in ("Undying Malice", "Lightning Bolt"):
        take(env, rf"Cast .*{spell}")
        take(env, r"Target P\d+ \(face-down permanent\)")
        take(env, "Pass priority")
        take(env, "Pass priority")

    lines = []
    for viewer in (owner, 1 - owner):
        assert env.current_agent_index() == viewer
        decision = capture_text_decision(env)
        (stack,) = (
            line for line in decision.text.splitlines() if line.startswith("S1:")
        )
        # The departed face-down source has neither a live link nor a printing.
        assert "source unavailable or expired object;" in stack
        assert "a face-down permanent — When this dies: Return this card" in stack
        assert selected not in stack
        assert "no current link" not in decision.text
        lines.append(stack.replace("controller You", "controller Opponent"))
        if viewer == owner:
            take(env, "Pass priority")
    assert lines[0] == lines[1]
