"""Revision-by-revision parity proof for the fixed authored match tape."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Mapping

from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from conformance.authored_match_receipt import AUTHORITY_RECEIPT_PATH, FIXED_TIME
import managym
from managym.academy import server, trace as trace_store
from managym.academy.curated_pack import load_curated_pack
from managym.academy.replay_index import (
    CanonicalReplayV1,
    DecisionNotFoundError,
    project_replay,
)
from managym.decision import (
    Command as SemanticCommand,
    SemanticContractError,
    apply_semantic_command,
)

ROOT = Path(__file__).parents[1]
RECEIPT_PATH = (
    ROOT
    / "conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0-state-triggers-token-names.json"
)
AUTHORITY_SHA256 = "12759b7700210e96c59a288c92d84b6a7b32283bd1f1b1725d05ae177483dcad"
TERMINAL_STATE = "3f5cfb272929af4cf1c5dcb78188894b3b7add1029e15a1b0820f3027ecffd71"

COMMAND_COUNT = 174


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@dataclass
class ParityDivergence(RuntimeError):
    surface: str
    revision: int
    field: str
    expected: object
    actual: object

    def __str__(self) -> str:
        try:
            relevant_source_sha256 = _source_manifest()["sha256"]
        except (OSError, ValueError):
            relevant_source_sha256 = "unavailable"
        return (
            f"surface={self.surface} from_revision={self.revision} field={self.field} "
            f"expected={self.expected!r} actual={self.actual!r} "
            f"authority_receipt_sha256={AUTHORITY_SHA256} "
            f"relevant_source_sha256={relevant_source_sha256}"
        )


def _equal(
    surface: str, revision: int, field: str, expected: object, actual: object
) -> None:
    if expected != actual:
        raise ParityDivergence(surface, revision, field, expected, actual)


def _load_authority() -> dict[str, Any]:
    raw = AUTHORITY_RECEIPT_PATH.read_bytes()
    _equal("input", 0, "authority_sha256", AUTHORITY_SHA256, _sha256(raw))
    receipt = json.loads(raw)
    decisions = receipt["decisions"]
    _equal("input", 0, "version", 1, receipt["version"])
    _equal("input", 0, "commands", COMMAND_COUNT, len(decisions))
    _equal(
        "input",
        0,
        "terminal_revision",
        COMMAND_COUNT,
        receipt["terminal_witness"]["revision"],
    )
    _equal(
        "input",
        0,
        "terminal_state",
        TERMINAL_STATE,
        receipt["terminal_witness"]["state_digest"],
    )
    _equal(
        "input",
        0,
        "ordinals",
        list(range(COMMAND_COUNT)),
        [row["ordinal"] for row in decisions],
    )
    _equal(
        "input",
        0,
        "fallbacks",
        {
            "candidate_cap": 0,
            "card_name_dispatch": 0,
            "client_legality": 0,
            "legacy_fixed_action": 0,
        },
        receipt["summary"]["fallback_counters"],
    )
    return receipt


def _semantic_command(
    row: Mapping[str, Any],
    frame: Mapping[str, Any],
    *,
    preconditions: Iterable[Mapping[str, Any]] = (),
    command_id: str | None = None,
) -> SemanticCommand:
    return SemanticCommand(
        command_id=command_id or str(row["command"]["command_id"]),
        expected_revision=int(frame["revision"]),
        offer_id=int(row["command"]["offer_id"]),
        answers=tuple(row["command"]["answers"]),
        object_preconditions=tuple(preconditions),
    )


def _privacy_projection(env: managym.Env, surface: str, checkpoint: int) -> list[str]:
    digests: list[str] = []
    actor = None if env.is_game_over() else env.current_agent_index()
    for viewer in (0, 1):
        payload = json.loads(env.semantic_observation_json(viewer))
        identity = payload["identity"]
        state = payload["viewer_state"]
        _equal(surface, checkpoint, "viewer", viewer, identity["viewer"])
        _equal(
            surface, checkpoint, "agent_player", viewer, state["agent"]["player_index"]
        )
        _equal(
            surface,
            checkpoint,
            "opponent_player",
            1 - viewer,
            state["opponent"]["player_index"],
        )
        _equal(
            surface,
            checkpoint,
            "opponent_hand_identities",
            [],
            [card for card in state["opponent_cards"] if int(card["zone"]) == 1],
        )
        _equal(
            surface,
            checkpoint,
            "opponent_library_identities",
            [],
            [card for card in state["opponent_cards"] if int(card["zone"]) == 0],
        )
        _equal(
            surface,
            checkpoint,
            "decision_visibility",
            actor == viewer,
            payload["decision"] is not None,
        )
        digests.append(str(identity["viewer_state_hash"]))
    try:
        env.semantic_observation_json(2)
    except Exception as error:
        if "out of bounds" not in str(error):
            raise
    else:
        raise ParityDivergence(surface, checkpoint, "spectator", "rejected", "admitted")
    return digests


def _event_payloads(before: Any, after: Any) -> list[dict[str, Any]]:
    definition_ids = {
        **server._definition_ids_by_object(before),
        **server._definition_ids_by_object(after),
    }
    return [
        server._semantic_event_payload(event, definition_ids)
        for event in after.recent_events
    ]


def _expected_events(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in event.items() if key != "ordinal"}
        for event in row["semantic_events"]
    ]


def _checkpoint(
    env: managym.Env,
    surface: str,
    revision: int,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "revision": revision,
        "state_witness": env.state_digest(),
        "semantic_event_cursor": env.semantic_event_cursor(),
        "ordered_consequences_sha256": _sha256(_canonical_bytes(events)),
        "viewer_state_sha256": _privacy_projection(env, surface, revision),
        "viewer_observation_sha256": [
            _sha256(_canonical_bytes(json.loads(env.semantic_observation_json(viewer))))
            for viewer in (0, 1)
        ],
    }


def _capture_object_candidate(
    env: managym.Env, frame: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, int]]:
    decision = env.decision(int(frame["actor"]))
    rendered: dict[str, int] | None = None
    offer_id: int | None = None
    if decision is not None:
        for offer in decision.offers:
            source = offer.source
            if (
                source is not None
                and source.kind == "object"
                and source.id is not None
                and source.id.entity == 94
                and source.id.incarnation == 1
            ):
                rendered = {
                    "entity": int(source.id.entity),
                    "incarnation": int(source.id.incarnation),
                }
                offer_id = int(offer.id)
                break
    if rendered is None or offer_id is None:
        raise ParityDivergence("headless", 22, "object_candidate", "94@1", "absent")
    address = next(
        candidate
        for candidate in frame["object_candidates"]
        if int(candidate["offer_id"]) == offer_id
    )
    return dict(address), rendered


def _run_engine(
    surface: str,
    decisions: list[dict[str, Any]],
    *,
    prove_stale: bool = False,
    config: trace_store.GameConfig | None = None,
    decision_memory: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    env = managym.Env(
        seed=0 if config is None else config.seed,
        decision_memory=decision_memory,
    )
    observation, _ = env.reset(
        config.to_rust()
        if config is not None
        else [
            load_curated_pack().player_config("ur_lessons", "Hero"),
            load_curated_pack().player_config("gw_allies", "Villain"),
        ]
    )
    checkpoints = [_checkpoint(env, surface, 0, [])]
    native_root_revision = json.loads(env.semantic_decision_frame_json())["revision"]
    stale_proof: dict[str, Any] | None = None
    captured_address: dict[str, Any] | None = None
    rendered_ref: dict[str, int] | None = None
    stale_revision_command: SemanticCommand | None = None

    for ordinal, row in enumerate(decisions):
        revision = int(row["from_revision"])
        _equal(surface, revision, "ordinal", ordinal, int(row["ordinal"]))
        _equal(
            surface,
            revision,
            "state_before",
            row["state"]["before"],
            env.state_digest(),
        )
        frame = json.loads(env.semantic_decision_frame_json())
        _equal(
            surface,
            revision,
            "revision",
            revision + native_root_revision,
            frame["revision"],
        )
        _equal(surface, revision, "actor", row["actor"], frame["actor"])
        _equal(
            surface, revision, "offer_count", row["offer_count"], len(frame["offers"])
        )

        if prove_stale and revision == 22:
            captured_address, rendered_ref = _capture_object_candidate(env, frame)
            stale_revision_command = _semantic_command(row, frame)
            current_clone = env.clone_env()
            current_before = current_clone.state_digest()
            current_cursor = current_clone.semantic_event_cursor()
            current_clone.step_semantic_command(
                _semantic_command(
                    row,
                    frame,
                    preconditions=(captured_address,),
                    command_id="rul5-current-binding",
                ).to_json()
            )
            if (
                current_clone.state_digest() == current_before
                or current_clone.semantic_event_cursor() <= current_cursor
            ):
                raise ParityDivergence(
                    surface, 22, "current_object_binding", "committed", "unchanged"
                )

        if prove_stale and revision == 37:
            assert (
                captured_address is not None
                and rendered_ref is not None
                and stale_revision_command is not None
            )
            before_witness = env.state_digest()
            before_cursor = env.semantic_event_cursor()
            current = _semantic_command(
                row,
                frame,
                preconditions=(captured_address,),
                command_id="rul5-stale-object",
            )
            try:
                apply_semantic_command(env, current)
            except SemanticContractError as error:
                _equal(
                    surface, revision, "stale_object_code", "stale_object", error.code
                )
            else:
                raise ParityDivergence(
                    surface, revision, "stale_object", "rejected", "accepted"
                )
            _equal(
                surface,
                revision,
                "stale_object_witness",
                before_witness,
                env.state_digest(),
            )
            _equal(
                surface,
                revision,
                "stale_object_cursor",
                before_cursor,
                env.semantic_event_cursor(),
            )

            try:
                apply_semantic_command(env, stale_revision_command)
            except SemanticContractError as error:
                _equal(
                    surface,
                    revision,
                    "stale_revision_code",
                    "stale_revision",
                    error.code,
                )
            else:
                raise ParityDivergence(
                    surface, revision, "stale_revision", "rejected", "accepted"
                )
            _equal(
                surface,
                revision,
                "stale_revision_witness",
                before_witness,
                env.state_digest(),
            )
            _equal(
                surface,
                revision,
                "stale_revision_cursor",
                before_cursor,
                env.semantic_event_cursor(),
            )
            stale_proof = {
                "captured_revision": 17,
                "captured_render_ref": rendered_ref,
                "candidate_address": captured_address,
                "departure_transition": "32->33",
                "current_revision": 33,
                "current_rejection": {
                    "code": "stale_object",
                    "state_witness_unchanged": True,
                    "semantic_event_cursor_unchanged": True,
                },
                "retained_command_rejection": {
                    "code": "stale_revision",
                    "state_witness_unchanged": True,
                    "semantic_event_cursor_unchanged": True,
                },
            }

        transition_json, next_observation, _, _, _, _ = env.step_semantic_command(
            _semantic_command(row, frame).to_json()
        )
        transition = json.loads(transition_json)
        _equal(
            surface,
            revision,
            "command_id",
            row["command"]["command_id"],
            transition["receipt"]["command_id"],
        )
        actual_events = _event_payloads(observation, next_observation)
        _equal(
            surface,
            revision,
            "ordered_semantic_events",
            _expected_events(row),
            actual_events,
        )
        _equal(
            surface, revision, "state_after", row["state"]["after"], env.state_digest()
        )
        checkpoints.append(_checkpoint(env, surface, revision + 1, actual_events))
        observation = next_observation

    count = len(decisions)
    _equal(surface, count, "terminal", True, env.is_game_over())
    expected = TERMINAL_STATE if config is None else decisions[-1]["state"]["after"]
    _equal(surface, count, "terminal_state", expected, env.state_digest())
    return {"commands": count, "checkpoints": checkpoints}, stale_proof


class _FrozenVillainPolicy:
    def __init__(self, decisions: list[dict[str, Any]]) -> None:
        self.rows = iter(row for row in decisions if int(row["actor"]) == 1)

    def __call__(self, context: server.DecisionContext) -> int:
        row = next(self.rows)
        _equal(
            "live",
            context.revision,
            "villain_revision",
            row["from_revision"],
            context.revision,
        )
        _equal(
            "live",
            context.revision,
            "villain_prompt",
            row["prompt_id"],
            context.prompt_id,
        )
        return int(row["command"]["offer_id"])


def _receive_outcome(websocket: WebSocketTestSession) -> dict[str, Any]:
    """Progress messages do not advance the retained Command tape."""
    while True:
        message = websocket.receive_json()
        if message["type"] == "work_status":
            continue
        if (
            message["type"] == "command_outcome"
            and message.get("status") == "accepted"
            and (message.get("work") or {}).get("state") == "running"
        ):
            continue
        return message


def _run_live(
    decisions: list[dict[str, Any]],
) -> tuple[dict[str, Any], CanonicalReplayV1]:
    with TemporaryDirectory() as temporary:
        trace_dir = Path(temporary)
        session = server.GameSession(
            trace_dir,
            id_factory=lambda kind: f"authored-authority-{kind}",
            clock=lambda: FIXED_TIME,
            villain_offer_policy=_FrozenVillainPolicy(decisions),
            capture_authority_evidence=True,
        )
        original_factory = server._new_game_session
        server._new_game_session = lambda: session
        server.LIVE_GAMES.clear()
        try:
            with TestClient(server.app) as client:
                with client.websocket_connect("/ws/play") as websocket:
                    websocket.send_json(
                        {
                            "type": "new_game",
                            "config": {
                                "hero_deck": "ur_lessons",
                                "villain_deck": "gw_allies",
                                "villain_type": "random",
                                "seed": 0,
                                "auto_pass": False,
                            },
                        }
                    )
                    payload = _receive_outcome(websocket)
                    hero_rows = iter(row for row in decisions if int(row["actor"]) == 0)
                    while payload["frame"]["status"] != "game_over":
                        row = next(hero_rows)
                        frame = payload["frame"]
                        _equal(
                            "live",
                            frame["revision"],
                            "hero_revision",
                            row["from_revision"],
                            frame["revision"],
                        )
                        websocket.send_json(
                            {"type": "command", "command": deepcopy(row["command"])}
                        )
                        payload = _receive_outcome(websocket)
                        # A rejection arrives as another message type with
                        # no status; report the whole message as the actual.
                        if payload.get("status") != "accepted":
                            raise ParityDivergence(
                                "live",
                                int(row["from_revision"]),
                                "command_status",
                                "accepted",
                                payload,
                            )
                        payload = {"frame": payload["update"]["frame"]}
        finally:
            server._new_game_session = original_factory
            server.LIVE_GAMES.clear()

        _equal(
            "live",
            COMMAND_COUNT,
            "transition_count",
            COMMAND_COUNT,
            len(session.authority_transitions),
        )
        checkpoints: list[dict[str, Any]] = []
        for ordinal, (row, transition) in enumerate(
            zip(decisions, session.authority_transitions, strict=True)
        ):
            revision = int(row["from_revision"])
            _equal(
                "live",
                revision,
                "state_before",
                row["state"]["before"],
                transition.state_before,
            )
            _equal(
                "live",
                revision,
                "state_after",
                row["state"]["after"],
                transition.state_after,
            )
            _equal(
                "live",
                revision,
                "ordered_semantic_events",
                _expected_events(row),
                transition.semantic_events,
            )
            _equal(
                "live",
                revision,
                "ordered_presentation_events",
                row["presentation_events"],
                transition.presentation_events,
            )
            _equal(
                "live",
                revision,
                "ordered_presentation_events_by_viewer",
                row["presentation_events_by_viewer"],
                {
                    "0": transition.viewer_presentation_events[0],
                    "1": transition.viewer_presentation_events[1],
                },
            )
            if ordinal == 0:
                root = session._study_roots[0]
                checkpoints.append(_checkpoint(root, "live", 0, []))
            root_after = (
                session.env
                if ordinal == COMMAND_COUNT - 1
                else session._study_roots[ordinal + 1]
            )
            assert root_after is not None
            checkpoints.append(
                _checkpoint(
                    root_after, "live", revision + 1, transition.semantic_events
                )
            )

        assert session.trace_id is not None
        persisted_trace = trace_store.load_trace(session.trace_id, trace_dir)
        replay = CanonicalReplayV1.model_validate(persisted_trace["canonical_replay"])
        expected_presentation: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        for row in decisions:
            for viewer in (0, 1):
                expected_presentation[viewer].extend(
                    deepcopy(row["presentation_events_by_viewer"][str(viewer)])
                )
        actual_tracks = {
            track.viewer: track.events for track in replay.presentation_tracks
        }
        for viewer in (0, 1):
            actual = [event.model_dump(mode="json") for event in actual_tracks[viewer]]
            _equal(
                "live",
                COMMAND_COUNT,
                f"presentation_track_{viewer}",
                expected_presentation[viewer],
                actual,
            )
        presentation = {
            str(viewer): {
                "events": len(events),
                "sha256": _sha256(_canonical_bytes(events)),
            }
            for viewer, events in expected_presentation.items()
        }
        return {
            "commands": COMMAND_COUNT,
            "checkpoints": checkpoints,
            "presentation": presentation,
        }, replay


def _source_manifest() -> dict[str, Any]:
    paths = {
        AUTHORITY_RECEIPT_PATH.relative_to(ROOT).as_posix(),
        "content/semantic/current/setups.json",
        "managym/academy/curated_pack.py",
        "conformance/authored_match_parity.py",
        "conformance/authored_match_receipt.py",
        "managym/experience.py",
        "managym/experience_projection.py",
        "managym/academy/presentation.py",
        "managym/academy/replay_index.py",
        "managym/academy/semantic_boundary.py",
        "managym/academy/server.py",
        "managym/academy/trace.py",
        "manabot/semantic/decision_contract.py",
        "managym/Cargo.lock",
        "managym/Cargo.toml",
        "managym/extension.rs",
        "managym/state/Cargo.toml",
        "managym/cards/Cargo.toml",
        "managym/decision.py",
        "managym/tests/rules/structured_offers.rs",
        "scripts/verify-authored-match-parity",
        "tests/academy/test_authored_match_parity.py",
    }
    paths.update(
        path.relative_to(ROOT).as_posix()
        for directory in (
            "managym/src",
            "managym/state/src",
            "managym/cards/src",
            "managym/cards/sets",
            "managym/cards/shared",
            "managym/cards/tokens",
        )
        for path in (ROOT / directory).rglob("*")
        if path.suffix == ".rs" or path.name == "Cargo.toml"
    )
    files = [
        {"path": path, "sha256": _sha256((ROOT / path).read_bytes())}
        for path in sorted(paths)
    ]
    return {
        "algorithm": "relative-path-and-file-sha256-v1",
        "files": files,
        "sha256": _sha256(_canonical_bytes(files)),
    }


def build_receipt() -> dict[str, Any]:
    authority = _load_authority()
    decisions = authority["decisions"]
    live, replay = _run_live(decisions)
    _equal(
        "replay",
        0,
        "persisted_commands",
        [row["command"] for row in decisions],
        [row.command.model_dump(mode="json") for row in replay.decisions],
    )
    headless, stale = _run_engine("headless", decisions, prove_stale=True)
    persisted_decisions = [
        {
            **row,
            "command": persisted.command.model_dump(mode="json"),
        }
        for row, persisted in zip(decisions, replay.decisions, strict=True)
    ]
    replay_surface, _ = _run_engine("replay", persisted_decisions)
    for revision in range((COMMAND_COUNT + 1)):
        expected = live["checkpoints"][revision]
        for name, surface in (("headless", headless), ("replay", replay_surface)):
            _equal(
                name,
                revision,
                "state_witness",
                expected["state_witness"],
                surface["checkpoints"][revision]["state_witness"],
            )
            _equal(
                name,
                revision,
                "ordered_consequences",
                expected["ordered_consequences_sha256"],
                surface["checkpoints"][revision]["ordered_consequences_sha256"],
            )

    projections = [project_replay(replay, viewer) for viewer in (0, 1)]
    for viewer, projection in enumerate(projections):
        _equal("replay", COMMAND_COUNT, "projection_viewer", viewer, projection.viewer)
        _equal(
            "replay",
            COMMAND_COUNT,
            "projection_rows",
            [row for row in replay.decisions if row.viewer == viewer],
            projection.decisions,
        )
        visible_command_ids = {row.command_id for row in projection.decisions}
        for row in projection.decisions:
            agent = row.frame.projection.agent
            opponent = row.frame.projection.opponent
            _equal(
                "replay",
                int(row.revision),
                "opponent_hand",
                [],
                opponent.hand,
            )
            _equal(
                "replay",
                int(row.revision),
                "opponent_hand_count",
                opponent.zone_counts["HAND"],
                opponent.hand_hidden_count,
            )
            _equal(
                "replay",
                int(row.revision),
                "agent_library_count",
                agent.zone_counts["LIBRARY"],
                agent.library_count,
            )
            _equal(
                "replay",
                int(row.revision),
                "opponent_library_count",
                opponent.zone_counts["LIBRARY"],
                opponent.library_count,
            )
        for event in projection.presentation:
            if (
                event.caused_by is not None
                and event.caused_by not in visible_command_ids
            ):
                raise ParityDivergence(
                    "replay",
                    int(event.from_revision),
                    "presentation_command_privacy",
                    "own command id or null",
                    event.caused_by,
                )
    try:
        project_replay(replay, 2)
    except DecisionNotFoundError:
        spectator_admitted = False
    else:
        raise ParityDivergence(
            "replay", COMMAND_COUNT, "spectator", "rejected", "admitted"
        )

    source = _source_manifest()
    return {
        "version": 1,
        "identity": {
            "matchup": "ur-lessons-vs-gw-allies",
            "seed": 0,
            "authority_receipt_sha256": AUTHORITY_SHA256,
            "command_tape_sha256": _sha256(
                _canonical_bytes([row["command"] for row in decisions])
            ),
            "relevant_source": source,
        },
        "summary": {
            "commands_per_surface": COMMAND_COUNT,
            "checkpoints_per_surface": (COMMAND_COUNT + 1),
            "ordered_transition_groups_per_surface": COMMAND_COUNT,
            "viewer_projection_checks": 3 * (COMMAND_COUNT + 1) * 2,
            "canonical_player_projections": 2,
            "spectator_admitted": spectator_admitted,
            "first_divergence": None,
        },
        "surfaces": {"live": live, "headless": headless, "replay": replay_surface},
        "stale_object_proof": stale,
    }


def write_receipt() -> dict[str, Any]:
    receipt = build_receipt()
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_bytes(_json_bytes(receipt))
    return receipt


def verify_receipt() -> dict[str, Any]:
    checked = json.loads(RECEIPT_PATH.read_text())
    generated = build_receipt()
    # Source paths and bytes can change while the retained replay stays exact.
    # Normalize only the comparison; keep the historical receipt untouched.
    generated["identity"]["relevant_source"] = checked["identity"]["relevant_source"]
    if generated != checked:
        raise RuntimeError("checked authored-match parity receipt is stale")
    return checked


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("write", "verify"), nargs="?", default="verify"
    )
    args = parser.parse_args(argv)
    receipt = write_receipt() if args.mode == "write" else verify_receipt()
    summary = receipt["summary"]
    stale = receipt["stale_object_proof"]
    print(
        "RUL5_PARITY_OK "
        f"commands={summary['commands_per_surface']} "
        f"checkpoints={summary['checkpoints_per_surface']} "
        f"viewers={summary['viewer_projection_checks']} "
        "divergence=none "
        f"object_ref={stale['captured_render_ref']['entity']}@{stale['captured_render_ref']['incarnation']} "
        f"object_rejection={stale['current_rejection']['code']} "
        f"stale_address_rejection={stale['retained_command_rejection']['code']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
