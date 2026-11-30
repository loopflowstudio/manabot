"""A real replacement decision stays intact from v11 input to Review."""

from pathlib import Path

import numpy as np
import pytest

from manabot.env.observation import ObservationSpace, column
from manabot.policy.spans import ObservationSelection
from manabot.semantic.text_observation import capture_text_decision, submit_response
import managym
from managym.academy import server
from managym.academy.recording import Recording
from managym.academy.trace import GameConfig, academy_actions
from managym.bots import BotPolicy, passive_policy
from managym.experience import ExperienceFrame
from tests.academy.socket_messages import make_command


def cast_damage(env: managym.Env, obs: managym.Observation) -> int:
    """Develop a Tyrant, then aim one Bolt at the affected player's Lion."""
    board = {card.characteristics.name for card in obs.agent_permanents}
    defenders = {card.characteristics.name for card in obs.opponent_permanents}
    fired = any(
        card.characteristics.name == "Lightning Bolt"
        and card.zone == managym.ZoneEnum.GRAVEYARD
        for card in obs.agent_cards
    )
    labels = ["Keep hand", "Target Savannah Lions", "Play Mountain"]
    if "Twinflame Tyrant" not in board:
        labels.append("Cast Twinflame Tyrant")
    elif (
        {"Crystal Barricade", "Savannah Lions"} <= defenders
        and not obs.stack_objects
        and not fired
    ):
        labels.append("Cast Lightning Bolt")
    actions = academy_actions(obs, 1)
    return next(
        (
            i
            for label in labels
            for i, action in enumerate(actions)
            if action["description"] == label
        ),
        passive_policy(env, obs),
    )


def test_damage_replacement_offers_reach_policy_text_and_academy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scripted_opponent(config: GameConfig, *, seat: int = 1) -> BotPolicy:
        assert config.human_seat == 0 and seat == 1
        return cast_damage

    monkeypatch.setattr(server, "build_villain_policy", scripted_opponent)
    game = server.GameSession(trace_dir=tmp_path)
    frame = game.new_game(
        {
            "hero_deck": {
                "Plains": 32,
                "Crystal Barricade": 4,
                "Savannah Lions": 4,
            },
            "villain_deck": {
                "Mountain": 32,
                "Twinflame Tyrant": 4,
                "Lightning Bolt": 4,
            },
            "villain_type": "passive",
            "auto_pass": False,
            "mana_payment": "auto",
            "seed": 1,
        }
    )["frame"]
    assert game.env is not None and game.trace is not None
    sources = {
        "Crystal Barricade": "Prevent all damage",
        "Twinflame Tyrant": "Double the damage",
    }
    for ordinal in range(64):
        context = frame["projection"].get("decision_context") or {}
        if context.get("stage") == "order_replacement":
            break
        board = {card["name"] for card in frame["projection"]["agent"]["battlefield"]}
        labels = [
            "Keep hand",
            "Play Plains",
        ]
        labels += [
            f"Cast {name}"
            for name in ("Crystal Barricade", "Savannah Lions")
            if name not in board
        ]
        labels += ["Pass priority"]
        labels += [
            offer["label"]
            for offer in frame["offers"]
            if offer["label"].startswith("Do not attack")
        ]
        offer = next(
            (
                offer
                for label in labels
                for offer in frame["offers"]
                if offer["label"] == label
            ),
            None,
        )
        assert offer is not None, frame["offers"]
        result = game.hero_command(make_command(frame, offer, f"prefix.{ordinal}"))
        assert result["status"] == "accepted"
        frame = result["update"]["frame"]
    else:
        raise AssertionError("Lightning Bolt never reached the replacement decision")

    pending = ExperienceFrame.model_validate(frame)
    assert pending.action_space == "MODAL"
    assert pending.prompt is not None and pending.prompt.kind == "modal"
    assert pending.projection.decision_context is not None
    assert pending.projection.decision_context.actor == 0
    instruction = "Choose the next replacement to apply to the proposed event."
    assert pending.projection.decision_context.instruction == instruction
    assert len(pending.offers) == 2
    assert {offer.label for offer in pending.offers} == {
        f"{name}: {effect}" for name, effect in sources.items()
    }

    env = game.env
    obs = game.obs
    assert obs is not None
    space = ObservationSpace()
    batch = managym.encode_observation_batch([env], space.layout)
    assert list(batch.action_counts) == [2]
    selection = ObservationSelection(space, ((batch, 0),))
    actions = selection.project("actions")[0]
    np.testing.assert_array_equal(actions[:2, column("actions", "mode")], [1, 2])
    relations = selection.project("relations")[0]
    assert (
        29
        in relations[
            relations[:, column("relations", "kind")] == 1,
            column("relations", "decision"),
        ]
    )
    focus = selection.project("action_focus")[0]

    text = capture_text_decision(env)
    assert f"Stage: order replacement. {instruction}" in text.text
    assert len(text.actions) == 2
    for i, (offer, action) in enumerate(zip(pending.offers, text.actions, strict=True)):
        (subject,) = offer.subjects
        name = subject.object.label
        assert offer.label == f"{name}: {sources[name]}"
        slot, permanent = next(
            (seat * space.config.max_permanents_per_player + slot, permanent)
            for seat, permanents in enumerate(
                (obs.agent_permanents, obs.opponent_permanents)
            )
            for slot, permanent in enumerate(permanents)
            if permanent.characteristics.name == name
        )
        assert offer.focus == [permanent.id] == [subject.object.display_id]
        assert focus[i].tolist() == [
            2 + 2 * space.config.max_cards_per_player + slot,
            -1,
        ]
        assert action.description.startswith("Choose mode P")
        assert f"({name});" in action.description
        assert action.description.endswith(f"Native description: {offer.label}")

    replay = managym.GameSnapshot.from_replay_json(
        env.snapshot().to_replay_json()
    ).restore()
    assert replay.state_digest() == env.state_digest()
    assert replay.semantic_decision_frame_json() == env.semantic_decision_frame_json()
    pick = next(
        offer
        for offer in frame["offers"]
        if offer["label"].startswith("Twinflame Tyrant:")
    )
    restored_text = capture_text_decision(replay)
    choice = next(
        action
        for action in restored_text.actions
        if action.description.endswith(pick["label"])
    )
    submit_response(replay, restored_text, choice.reference)

    index = len(game.trace.events)
    result = game.hero_command(make_command(frame, pick, "replacement"))
    assert result["status"] == "accepted"
    for event in game.trace.events[index + 1 :]:
        replay.step(event.action)
    assert replay.state_digest() == env.state_digest()
    assert env.semantic_decision_frame_json() == replay.semantic_decision_frame_json()
    (lions,) = [
        permanent
        for permanent in env.observation_for_player(0).agent_permanents
        if permanent.characteristics.name == "Savannah Lions"
    ]
    assert lions.damage == 0

    attempt = game.attempt_store.load_attempt(game.match_id)
    assert attempt is not None
    recording = Recording(game.match_id, attempt.trace, attempt)
    assert recording.read(f"after:{index}")["description"] == (
        "Lightning Bolt: Twinflame Tyrant: Double the damage"
    )
    game.close("test")
