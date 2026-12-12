"""The native decision surface survives Commands, recovery, SQLite and Replay."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from manabot.verify.text_observation import priority_root
import managym
from managym.academy.recording import Recording
from managym.academy.server import GameSession, viewer_view
from managym.academy.trace import GameConfig, Trace, TraceEvent
from managym.bots import BeliefSummary, BotDecision, PolicyFactor
from managym.experience import Command, ExperienceFrame, InteractionOffer
from managym.experience_projection import (
    decision_surface_view,
    label_offers_in_context,
    serialize_observation,
)
from tests.academy.recordings import choices


def _frame(session: GameSession) -> ExperienceFrame:
    return ExperienceFrame.model_validate(
        session.current_recovery("reconnect")["frame"]
    )


def _command(frame: ExperienceFrame, offer: InteractionOffer, identity: str) -> Command:
    assert frame.prompt is not None
    return Command(
        command_id=identity,
        match_id=frame.match_id,
        expected_revision=frame.revision,
        prompt_id=frame.prompt.id,
        offer_id=offer.id,
        answers=[],
    )


def _choose(
    session: GameSession, frame: ExperienceFrame, offer: InteractionOffer
) -> ExperienceFrame:
    command = _command(frame, offer, f"surface.{frame.revision}")
    result = session.hero_command(command.model_dump(mode="json"))
    assert result["status"] == "accepted"
    following = ExperienceFrame.model_validate(result["update"]["frame"])
    digest = session.env.state_digest()
    assert _frame(session) == following
    assert [entry.id for entry in following.projection.stack_objects] == [
        int(entry.stack_object_id)
        for entry in session.env.observation_for_player(0).stack_objects
    ]
    assert session.env.state_digest() == digest
    duplicate = session.hero_command(command.model_dump(mode="json"))
    assert duplicate["status"] == "duplicate"
    assert session.env.state_digest() == digest
    stale = command.model_copy(update={"command_id": f"stale.{frame.revision}"})
    rejected = session.hero_command(stale.model_dump(mode="json"))
    assert rejected["status"] == "rejected"
    assert rejected["rejection"]["code"] == "stale_revision"
    assert _frame(session) == following
    assert session.env.state_digest() == digest
    return following


def _label(frame: ExperienceFrame, label: str) -> InteractionOffer:
    return next(offer for offer in frame.offers if offer.label == label)


def _read_every_boundary(session: GameSession, revisions: list[int]) -> None:
    live_digest = session.env.state_digest()
    session._persist_attempt()
    saved = session.attempt_store.load(session.match_id)
    recording = Recording(session.match_id, saved)
    for revision in revisions:
        position = next(
            p
            for p in recording.positions
            if p.kind == "choice" and recording.metadata(p)["revision"] == revision
        )
        restored = recording.read(position.key)
        event = saved["events"][position.event_index]
        assert restored["decision"]["frame"]["projection"] == event["observation"]
        assert (
            restored["decision"]["offer_id"] == event["decision"]["command"]["offer_id"]
        )
        assert restored["observation"]["opponent"]["hand"] == []
    assert session.env.state_digest() == live_digest


def test_precision_forced_treasure_payment(tmp_path: Path) -> None:
    session = GameSession(tmp_path)
    try:
        initial = session.new_game({"demo": "precision"})
        frame = ExperienceFrame.model_validate(initial["recovery"]["frame"])
        permanents = {
            permanent.name: permanent
            for permanent in frame.projection.agent.battlefield
        }
        assert permanents["Callous Inspector"].types.is_creature
        assert permanents["Swamp"].types.is_land
        assert permanents["Treasure Token"].types.is_artifact
        assert permanents["Treasure Token"].is_token
        assert (
            session.attempt_store.metadata(session.trace_id)["origin"]
            == "automated_validation"
        )
        revisions: list[int] = []
        frame = _choose(session, frame, _label(frame, "Cast Deadly Precision"))
        assert frame.projection.decision_context.stage == "targets"
        targets = [
            offer
            for offer in frame.offers
            if offer.action_type == "CHOOSE_TARGET"
            and offer.subjects[0].object.label == "Callous Inspector"
        ]
        assert len(targets) >= 2
        assert len({offer.subjects[0].object.entity_id for offer in targets}) == len(
            targets
        )
        victim = targets[0].subjects[0].object.entity_id
        frame = _choose(session, frame, targets[0])
        context = frame.projection.decision_context
        assert context.stage == "additional_cost"
        assert context.targets[0].object.entity_id == victim
        sacrifice = next(
            offer
            for offer in frame.offers
            if offer.action_type == "SELECT_CARD"
            and offer.subjects[0].object.entity_id == victim
        )
        assert (
            sacrifice.subjects[0].object.display_id
            == context.targets[0].object.display_id
        )
        revisions.append(frame.revision)
        frame = _choose(session, frame, sacrifice)
        # Treasure is the only mana source left, so its activation, {B} and the
        # final payment are forced; native skipping commits them in order.
        context = frame.projection.decision_context
        assert context.stage not in {"payment", "mana_color"}
        assert not any(
            card.name == "Treasure Token" for card in frame.projection.agent.battlefield
        )
        facts = context.recent_facts
        treasure = next(
            i for i, fact in enumerate(facts) if "sacrificed Treasure" in fact
        )
        assert any(
            "Deadly Precision was cast" in fact for fact in facts[treasure + 1 :]
        )
        assert all(len(row.decision["frame"]["offers"]) > 1 for row in choices(session))
        # The other viewer receives public pools, no pending private context,
        # private hand, or inspection candidates from the acting player.
        other = viewer_view(
            session.env.observation_for_player(1), 1, winner=None, include_details=True
        )
        assert other["opponent"]["hand"] == []
        assert not other["opponent"].get("inspected")
        public_context = json.loads(session.env.decision_context_json(1))
        assert public_context["actor"] == 0
        assert public_context["source"] is None
        assert public_context["targets"] == []
        assert public_context["reserved_sacrifice"] is None
        _read_every_boundary(session, revisions)
    finally:
        session.close("test")


def test_precision_four_mana_branch(tmp_path: Path) -> None:
    """Paying {4} instead of sacrificing is announced as a mode before
    targets (CR 601.2b); the spell then costs five Swamps and sacrifices
    nothing for its cost."""
    session = GameSession(tmp_path)
    try:
        frame = ExperienceFrame.model_validate(
            session.new_game({"demo": "precision-mana"})["recovery"]["frame"]
        )
        revisions = [frame.revision]
        frame = _choose(session, frame, _label(frame, "Cast Deadly Precision"))
        assert frame.projection.decision_context.stage == "additional_cost"
        assert {offer.label for offer in frame.offers} == {
            "Pay {4}",
            "Sacrifice (artifact or creature) a permanent",
        }
        revisions.append(frame.revision)
        frame = _choose(session, frame, _label(frame, "Pay {4}"))
        if frame.action_space == "CHOOSE_TARGET":
            revisions.append(frame.revision)
            frame = _choose(
                session,
                frame,
                next(o for o in frame.offers if o.action_type == "CHOOSE_TARGET"),
            )
        agent = frame.projection.agent
        swamps = [card for card in agent.battlefield if card.name == "Swamp"]
        assert len(swamps) == 5 and all(card.tapped for card in swamps)
        assert "Deadly Precision" in [card.name for card in agent.graveyard]
        # Of the two Inspectors, only the destroyed target died (and
        # investigated); paying {4} sacrificed nothing.
        assert [card.name for card in agent.battlefield].count("Callous Inspector") == 1
        assert [card.name for card in agent.graveyard].count("Callous Inspector") == 1
        assert "Clue Token" in [card.name for card in agent.battlefield]
        _read_every_boundary(session, revisions)
    finally:
        session.close("test")


def test_imported_replay_rejects_private_inspection(tmp_path: Path) -> None:
    session = GameSession(tmp_path)
    try:
        frame = ExperienceFrame.model_validate(
            session.new_game({"demo": "precision"})["recovery"]["frame"]
        )
        _choose(session, frame, _label(frame, "Cast Deadly Precision"))
        payload = deepcopy(session.attempt_store.load(session.match_id))
        event = payload["events"][-1]
        # A retained choice must never supply the other seat's inspection.
        event["observation"]["opponent"]["inspected"] = [
            event["observation"]["agent"]["hand"][0]
        ]
        with pytest.raises(ValueError, match="opponent-private"):
            Recording(session.match_id, payload)
    finally:
        session.close("test")


def test_trace_record_preserves_nested_policy_evidence() -> None:
    trace = Trace(
        config=GameConfig({"Island": 40}, {"Plains": 40}, "random", seed=0),
        events=[
            TraceEvent(
                actor="hero",
                observation={"agent": {"hand": []}},
                actions=[],
                action=0,
                action_description="Pass",
                reward=0.0,
                bot_decision=BotDecision(
                    0,
                    factors=[PolicyFactor(0, [1.0], 0.5)],
                    belief=BeliefSummary("model", "digest", 1.0, 1),
                ),
            )
        ],
        final_observation={},
        winner=None,
        end_reason="active",
        timestamp="fixed",
    )
    expected = asdict(trace)
    expected.pop("frame_identity")
    expected.pop("recording_import")
    expected.pop("played_from")
    expected.pop("seat_swaps")
    for omitted in ("boards", "opponent_hand", "revision", "decision", "digest"):
        expected["events"][0].pop(omitted)
    expected.pop("final_opponent_hand")
    expected.pop("final_digest")
    expected["events"][0].pop("analysis_shown")
    expected["events"][0].pop("open_hands")
    expected["config"].pop("open_hands")
    expected["config"].pop("mana_payment")
    expected["config"].pop("mana_floats")
    expected["config"].pop("hero_deck_pool")
    expected["config"].pop("villain_deck_pool")
    expected["mana_payment"] = ["manual", "manual"]
    expected["mana_floats"] = ["off", "off"]
    assert trace.to_record() == expected
    assert json.loads(json.dumps(trace.to_record())) == json.loads(json.dumps(expected))


def test_permanent_details_in_recovery_after_a_lesson_resolves(tmp_path: Path) -> None:
    env = priority_root(
        ("Firebending Lesson",),
        ("Platypus-Bear", "Mountain", "Fire Nation Cadets"),
        opponent=("Mai, Jaded Edge",),
    )
    session = GameSession(tmp_path)
    try:
        session.env = env
        session.obs = env.observation_for_player(0)
        initial = _frame(session).projection
        bear, _, cadets = initial.agent.battlefield
        assert bear.keyword_grants == {}  # Its Defender comes from its own face.
        assert not bear.attacks_despite_defender
        assert not cadets.keyword_abilities
        assert initial.opponent.battlefield[0].keyword_abilities[0].label == "Prowess"

        cast = next(
            i
            for i, action in enumerate(session.obs.action_space.actions)
            if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
        )
        targets = env.step(cast)[0].action_space.actions
        target = next(
            i for i, action in enumerate(targets) if action.focus == [bear.id]
        )
        session.obs = env.step(target)[0]
        for _ in range(2):
            (action,) = session.obs.action_space.actions
            assert action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
            session.obs = env.step(0)[0]

        # Same public permanent ids and abilities from the other seat on reconnect.
        session.human_seat = 1
        board = _frame(session).projection.opponent.battlefield
        assert board[0].id == bear.id and board[0].attacks_despite_defender
        assert board[2].id == cadets.id
        assert [a.model_dump() for a in board[2].keyword_abilities] == [
            {"label": "Firebending 2"}
        ]

        # Academy adds effective abilities to its view of the native board.
        plain = serialize_observation(env.observation_for_player(0))["agent"][
            "battlefield"
        ]
        assert [permanent["id"] for permanent in plain] == [card.id for card in board]
        assert "attacks_despite_defender" not in plain[0]
        assert "keyword_abilities" not in plain[2]

        details = env.permanent_details_json(0)
        hidden = env.observation_for_player(1).toJSON()
        env.determinize(seed=71, perspective=0)
        assert env.observation_for_player(1).toJSON() != hidden
        assert env.permanent_details_json(0) == details
    finally:
        session.close("session_closed")


def test_decision_surface_keys_same_named_tokens_by_definition() -> None:
    env = priority_root(("Deadly Precision",), ("Swamp",))
    seat = env.current_agent_index()
    assert seat is not None
    keys = ("token.monk_1_1_w_prowess", "token.monk")
    env.edit_game_state([managym.GameStateEdit.create_token(key, seat) for key in keys])

    for viewer, side in ((seat, "agent"), (1 - seat, "opponent")):
        board = decision_surface_view(env, viewer)
        assert {
            permanent["definition_key"]
            for permanent in board[side]["battlefield"]
            if permanent["name"] == "Monk Token"
        } == set(keys)
        plain = serialize_observation(env.observation_for_player(viewer))
        assert all("definition_key" not in p for p in plain[side]["battlefield"])
        assert all("definition_key" not in card for card in plain["agent"]["hand"])
        assert board["opponent"]["hand"] == []

    (spell,) = decision_surface_view(env, seat)["agent"]["hand"]
    assert spell["name"] == "Deadly Precision"
    assert spell["definition_key"] == "tla.deadly_precision"


def test_a_miracle_reveal_is_not_offered_as_a_payment() -> None:
    offers = [{"action_type": "PAY_COST", "verb": "pay"}]
    label_offers_in_context(offers, {"stage": "resolution_payment"})
    assert offers[0]["verb"] == "pay"
    # A client submits a "pay" offer by default; revealing must be asked for.
    label_offers_in_context(offers, {"stage": "miracle"})
    assert offers[0]["verb"] == "choose"
