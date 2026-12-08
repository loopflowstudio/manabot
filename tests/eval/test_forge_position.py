"""The private Forge seam returns a live native decision, not a detached view."""

import json
from pathlib import Path

import pytest

from manabot.eval.forge.decks import smoke_fdn_deck
from managym import (
    ActionEnum,
    ActionSpaceEnum,
    AgentError,
    Env,
    GameSetup,
    PlayerConfig,
)
from managym._managym import _build_external_position


def test_captured_forge_positions_publish_playable_native_decisions() -> None:
    captures = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "managym/tests/fixtures/forge_positions.json"
        ).read_text()
    )
    deck = {card.name: card.count for card in smoke_fdn_deck()}
    setup = GameSetup(
        [PlayerConfig("A", deck), PlayerConfig("B", deck)],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    expected = {
        "opening": ActionSpaceEnum.MODAL,
        "declareAttackers": ActionSpaceEnum.DECLARE_ATTACKER,
        "declareBlockers": ActionSpaceEnum.DECLARE_BLOCKER,
        "stack": ActionSpaceEnum.PRIORITY,
    }
    for name, capture in captures.items():
        env, ids, _ = _build_external_position(json.dumps(capture), setup, seed=42)
        observation = env.decision_observation()
        assert observation.validate()
        assert observation.decklists_closed
        assert observation.agent.player_index == capture["position"]["viewer"]
        assert observation.action_space.action_space_type == expected[name]
        assert set(ids["card"]) == {card["id"] for card in capture["position"]["cards"]}
        assert set(ids["stack"]) == {
            item["id"] for item in capture["position"]["stack"]
        }
        if name == "declareBlockers":
            block = next(
                ix
                for ix, action in enumerate(observation.action_space.actions)
                if action.action_type == ActionEnum.DECLARE_BLOCKER and action.declared
            )
            after, _, terminated, _, _ = env.step(block)
            assert not terminated and after.validate()
        if name == "stack":
            assert observation.opponent.spells_cast == 1

    capture = captures["opening"]
    capture["position"]["seats"][1]["hand_size"] += 1
    with pytest.raises(AgentError, match="roster"):
        _build_external_position(json.dumps(capture), setup)


def test_native_control_projects_the_same_opening_choice() -> None:
    deck = {card.name: card.count for card in smoke_fdn_deck()}
    live = Env(seed=21, skip_trivial=False)
    expected, _ = live.reset([PlayerConfig("A", deck), PlayerConfig("B", deck)])
    rebuilt, _, _ = _build_external_position(live, seed=3)
    actual = rebuilt.decision_observation()
    assert [card.registry_key for card in actual.agent_cards] == [
        card.registry_key for card in expected.agent_cards
    ]
    assert [action.description for action in actual.action_space.actions] == [
        action.description for action in expected.action_space.actions
    ]
    assert rebuilt is not live
