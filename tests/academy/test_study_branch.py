"""Exact canonical Study fork, structured command, and return proof."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from managym.academy.replay_index import (
    CanonicalReplayV1,
    DecisionNotFoundError,
    InvalidAddressError,
    ReplayDecisionAddress,
    restore_decision,
)
from managym.academy.server import GameSession
from managym.academy.study_branch import (
    StudyBranchUnavailableError,
    StudyExecutionReceipt,
    StudyForkProvider,
)


def _completed_session(tmp_path: Path) -> tuple[GameSession, CanonicalReplayV1]:
    session = GameSession(
        tmp_path,
        id_factory=lambda kind: f"study-fork-{kind}",
        clock=lambda: "2026-07-17T00:00:00+00:00",
        villain_offer_policy=lambda context: int(context.offers[-1]["id"]),
    )
    # Priority automation still records Commands and retains their Study roots.
    # Reuse each returned frame: requesting it again persists the growing replay.
    initial = session.new_game(
        {
            "villain_type": "passive",
            "seed": 7,
            "hero_deck": "ur_lessons",
            "villain_deck": "gw_allies",
            "auto_pass": True,
        }
    )
    frame = initial["frame"]
    for index in range(2_000):
        assert session.obs is not None
        if session.obs.game_over:
            break
        outcome = session.hero_command(
            {
                "command_id": f"study-source-{index}",
                "match_id": frame["match_id"],
                "expected_revision": frame["revision"],
                "prompt_id": frame["prompt"]["id"],
                "offer_id": frame["offers"][0]["id"],
                "answers": [],
            }
        )
        assert outcome["status"] == "accepted"
        frame = outcome["update"]["frame"]
    else:
        pytest.fail("deterministic Study source match did not terminate")

    session.close("game_over")
    assert session.trace is not None
    assert session.trace.canonical_replay is not None
    return session, CanonicalReplayV1.model_validate(session.trace.canonical_replay)


@pytest.fixture(scope="module")
def completed_session(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[GameSession, CanonicalReplayV1]:
    return _completed_session(tmp_path_factory.mktemp("study-branch"))


def _first_cast(
    session: GameSession, replay: CanonicalReplayV1
) -> tuple[object, str, object, object]:
    for row in replay.decisions:
        if row.viewer != 0:
            continue
        address = ReplayDecisionAddress.from_decision(replay, row).serialize()
        branch = session.fork_study(address)
        try:
            decision = branch.decision()
        except StudyBranchUnavailableError:
            branch.return_to_recorded()
            continue
        cast = next(
            (offer for offer in decision.offers if offer.verb == "cast"),
            None,
        )
        branch.return_to_recorded()
        if cast is not None:
            return row, address, decision, cast
    pytest.fail("deterministic Study source has no native cast offer")


def test_historical_address_forks_executes_decision_command_and_returns(
    completed_session: tuple[GameSession, CanonicalReplayV1],
):
    session, replay = completed_session
    row, address, _, _ = _first_cast(session, replay)
    recorded_replay = json.dumps(
        session.trace.canonical_replay, sort_keys=True, separators=(",", ":")
    )
    recorded_events = list(session.trace.events)

    baseline_return = session.fork_study(address).return_to_recorded()
    branch = session.fork_study(address)
    sibling = session.fork_study(address)
    original_decision = branch.decision()
    sibling_decision = sibling.decision()
    assert sibling_decision == original_decision
    assert original_decision.address.viewer == 0
    pass_offer = next(
        offer for offer in original_decision.offers if offer.verb == "pass_priority"
    )
    observation, _, _, _, _ = branch.submit(pass_offer.id)

    assert observation.agent.player_index == 0
    assert observation.opponent.player_index == 1
    assert all(int(card.zone) != 1 for card in observation.opponent_cards)
    assert sibling.decision() == sibling_decision

    returned = branch.return_to_recorded()
    sibling_returned = sibling.return_to_recorded()
    expected = restore_decision(replay, address, authorized_viewer=0)
    assert returned.source_digest == baseline_return.source_digest
    assert sibling_returned.source_digest == baseline_return.source_digest
    assert returned.address == address
    assert returned.frame == expected.frame
    assert returned.offer == expected.offer
    assert returned.command == expected.command
    assert returned.presentation_cursor == expected.presentation_cursor
    assert returned.continuation == expected.continuation
    assert returned.execution.model_dump() == {
        "driver": "full_clone/current_game_v1",
        "command_path": "decision/submit_v1",
        "published_offer_sets": 1,
        "accepted_commands": 1,
        "rejected_commands": 0,
        "committed_engine_actions": 1,
        "fallback_commands": 0,
    }
    assert sibling_returned.execution.published_offer_sets == 2
    assert sibling_returned.execution.accepted_commands == 0
    assert sibling_returned.execution.fallback_commands == 0
    assert returned.frame.projection.agent.player_index == returned.viewer
    assert not returned.frame.projection.opponent.hand
    with pytest.raises(StudyBranchUnavailableError, match="returned to replay"):
        branch.decision()

    fresh = session.fork_study(address)
    assert fresh.decision() == original_decision
    fresh_returned = fresh.return_to_recorded()
    assert fresh_returned.source_digest == baseline_return.source_digest
    assert fresh_returned.frame == returned.frame
    assert fresh_returned.offer == returned.offer
    assert fresh_returned.presentation_cursor == returned.presentation_cursor
    assert fresh_returned.continuation == returned.continuation
    assert session.trace.events == recorded_events
    assert not any(session.authority_fallback_counters.values())
    assert (
        json.dumps(
            session.trace.canonical_replay, sort_keys=True, separators=(",", ":")
        )
        == recorded_replay
    )


def test_study_fork_fails_closed_for_invalid_missing_and_other_viewer(
    completed_session: tuple[GameSession, CanonicalReplayV1],
):
    session, replay = completed_session
    player_zero = next(row for row in replay.decisions if row.viewer == 0)
    player_one = next(row for row in replay.decisions if row.viewer == 1)

    with pytest.raises(InvalidAddressError):
        session.fork_study("erd1.invalid!")

    missing = ReplayDecisionAddress.from_decision(replay, player_zero).model_copy(
        update={"ordinal": len(replay.decisions) + 1}
    )
    with pytest.raises(DecisionNotFoundError, match="decision not found"):
        session.fork_study(missing.serialize())

    other_viewer = ReplayDecisionAddress.from_decision(replay, player_one).serialize()
    with pytest.raises(DecisionNotFoundError, match="decision not found"):
        session.fork_study(other_viewer)


def test_submission_failures_are_typed_one_shot_and_zero_fallback(
    completed_session: tuple[GameSession, CanonicalReplayV1],
):
    session, replay = completed_session
    _, address, original_decision, cast = _first_cast(session, replay)
    baseline = session.fork_study(address).return_to_recorded()
    branch = session.fork_study(address)

    branch.decision()
    with pytest.raises(StudyBranchUnavailableError, match="Study command rejected"):
        branch.submit(2**31 - 1)
    with pytest.raises(StudyBranchUnavailableError, match="Publish a decision"):
        branch.submit(cast.id)

    assert branch.decision() == original_decision
    observation, _, _, _, _ = branch.submit(cast.id)
    returned = branch.return_to_recorded()

    assert all(int(card.zone) != 1 for card in observation.opponent_cards)
    assert returned.source_digest == baseline.source_digest
    assert returned.execution.published_offer_sets == 2
    assert returned.execution.accepted_commands == 1
    assert returned.execution.rejected_commands == 2
    assert returned.execution.committed_engine_actions == 1
    assert returned.execution.fallback_commands == 0


def test_projected_object_incarnation_cannot_replace_native_binding(
    completed_session: tuple[GameSession, CanonicalReplayV1],
):
    session, replay = completed_session
    _, address, _, expected_cast = _first_cast(session, replay)
    branch = session.fork_study(address)
    decision = branch.decision()
    cast = next(offer for offer in decision.offers if offer.verb == "cast")
    assert expected_cast.source is not None and expected_cast.source.id is not None
    expected_ref = expected_cast.source.id.model_dump()

    tampered = cast.model_copy(deep=True)
    assert tampered.source is not None and tampered.source.id is not None
    tampered.source.id.incarnation += 1_000
    observation, _, _, _, _ = branch.submit(tampered.id)
    returned = branch.return_to_recorded()

    moved = next(
        (
            item
            for item in (*observation.stack_objects, *observation.agent_permanents)
            if item.characteristics is not None and item.object_id == expected_ref["entity"]
        ),
        None,
    )
    assert moved is not None
    assert expected_ref["incarnation"] >= 0
    assert returned.execution.accepted_commands == 1
    assert returned.execution.fallback_commands == 0


def test_waiting_on_other_player_is_typed_and_returnable(
    completed_session: tuple[GameSession, CanonicalReplayV1],
):
    session, replay = completed_session
    _, address, _, _ = _first_cast(session, replay)
    branch = session.fork_study(address)
    assert branch._env is not None
    for _ in range(50):
        if branch._env.current_agent_index() != branch.viewer:
            break
        branch._env.step(0)
    assert branch._env.current_agent_index() != branch.viewer

    with pytest.raises(
        StudyBranchUnavailableError, match="waiting on another player"
    ):
        branch.decision()

    returned = branch.return_to_recorded()
    assert returned.execution.published_offer_sets == 0
    assert returned.execution.accepted_commands == 0
    assert returned.execution.rejected_commands == 0
    assert returned.execution.fallback_commands == 0


def test_retained_root_drift_consumes_return_and_blocks_later_forks(
    completed_session: tuple[GameSession, CanonicalReplayV1],
):
    session, replay = completed_session
    row, address, _, _ = _first_cast(session, replay)
    assert session._study_provider is not None
    retained, _ = session._study_provider._roots[int(row.ordinal)]
    isolated_root = retained.clone_env()
    provider = StudyForkProvider(replay, {int(row.ordinal): isolated_root})
    branch = provider.fork(address, authorized_viewer=0)

    isolated_root.step(0)
    with pytest.raises(StudyBranchUnavailableError, match="root drifted"):
        branch.return_to_recorded()
    with pytest.raises(StudyBranchUnavailableError, match="returned to replay"):
        branch.decision()
    with pytest.raises(StudyBranchUnavailableError, match="root drifted"):
        provider.fork(address, authorized_viewer=0)


def test_execution_receipt_schema_rejects_negative_counts_and_fallback() -> None:
    with pytest.raises(ValidationError):
        StudyExecutionReceipt(
            published_offer_sets=-1,
            accepted_commands=0,
            rejected_commands=0,
            committed_engine_actions=0,
        )
    with pytest.raises(ValidationError):
        StudyExecutionReceipt(
            published_offer_sets=0,
            accepted_commands=0,
            rejected_commands=0,
            committed_engine_actions=0,
            fallback_commands=1,
        )
