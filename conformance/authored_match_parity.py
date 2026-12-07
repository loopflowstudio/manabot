"""Revision-by-revision parity proof for the fixed authored match tape."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Mapping

from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from conformance.authored_match_receipt import (
    AUTHORITY_RECEIPT_PATH,
    FIXED_TIME,
    play_fixed_authored_match,
    write_receipt_bytes,
)
from conformance.authority_probe import (
    ConformanceGameSession,
    definition_key,
    semantic_event_payloads,
)
from manabot.semantic.learning import TOKEN_KINDS
import managym
from managym._managym import _decision_digest
from managym.academy import server, trace as trace_store
from managym.academy.curated_pack import load_curated_pack
from managym.academy.recording import Recording
from managym.decision import (
    Command as SemanticCommand,
    SemanticContractError,
    apply_semantic_command,
)

ROOT = Path(__file__).parents[1]
RECEIPT_PATH = (
    ROOT
    / "conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json"
)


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
            authority_sha256 = _sha256(AUTHORITY_RECEIPT_PATH.read_bytes())
        except OSError:
            authority_sha256 = "unavailable"
        return (
            f"surface={self.surface} from_revision={self.revision} field={self.field} "
            f"expected={self.expected!r} actual={self.actual!r} "
            f"authority_receipt_sha256={authority_sha256}"
        )


def _equal(
    surface: str, revision: int, field: str, expected: object, actual: object
) -> None:
    if expected != actual:
        raise ParityDivergence(surface, revision, field, expected, actual)


def _load_authority() -> tuple[dict[str, Any], str]:
    try:
        raw = AUTHORITY_RECEIPT_PATH.read_bytes()
        receipt = json.loads(raw)
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError(
            f"authored match receipt is missing or unreadable at {AUTHORITY_RECEIPT_PATH}; run `./scripts/record-conformance`"
        ) from error
    decisions = receipt["decisions"]
    count = len(decisions)
    _equal("input", 0, "version", 1, receipt["version"])
    _equal("input", 0, "has_commands", True, count > 0)
    _equal(
        "input",
        0,
        "terminal_revision",
        count,
        receipt["terminal_witness"]["revision"],
    )
    _equal(
        "input",
        0,
        "terminal_state",
        decisions[-1]["state"]["after"],
        receipt["terminal_witness"]["state_digest"],
    )
    _equal(
        "input",
        0,
        "ordinals",
        list(range(count)),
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
    return receipt, _sha256(raw)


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


def _privacy_projection(
    env: managym.Env,
    surface: str,
    checkpoint: int,
    viewer_references: dict[tuple[int, int], str] | None,
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    actor = None if env.is_game_over() else env.current_agent_index()
    for viewer in (0, 1):
        raw = env.semantic_observation_json(viewer)
        payload = json.loads(raw)
        identity = payload["identity"]
        if viewer_references is not None:
            expected = viewer_references[checkpoint, viewer]
            if expected != raw:
                _equal(
                    surface,
                    checkpoint,
                    f"viewer_state_hash[{viewer}]",
                    json.loads(expected)["identity"]["viewer_state_hash"],
                    identity["viewer_state_hash"],
                )
                _equal(
                    surface,
                    checkpoint,
                    f"semantic_observation_json[{viewer}]",
                    expected,
                    raw,
                )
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
        observations.append(payload)
    try:
        env.semantic_observation_json(2)
    except Exception as error:
        if "out of bounds" not in str(error):
            raise
    else:
        raise ParityDivergence(surface, checkpoint, "spectator", "rejected", "admitted")
    return observations


@cache
def _catalog_names() -> tuple[str, ...]:
    return tuple(entry.name for entry in managym.naming_catalog())


def _stable_viewer_state(value: Any) -> Any:
    """Project the numeric catalog joins in the canonical viewer JSON."""
    if isinstance(value, list):
        return [_stable_viewer_state(item) for item in value]
    if not isinstance(value, dict):
        return value

    projected = {}
    for field, item in value.items():
        if item is None:
            projected[field] = None
        elif field in {
            "registry_key",
            "source_card_registry_key",
            "source_registry_key",
            "name_definition",
            "definition",
        }:
            projected[field] = definition_key(item)
        elif field in {
            "main_counts",
            "unseen_counts",
            "known_hand",
            "sideboard_counts",
            "remaining_sideboard_counts",
        }:
            projected[field] = {
                definition_key(int(key)): count for key, count in item.items()
            }
        elif field == "known_library":
            projected[field] = {
                position: definition_key(key) for position, key in item.items()
            }
        elif field == "combat_damage_sources":
            projected[field] = [
                [None if key is None else definition_key(key), legendary]
                for key, legendary in item
            ]
        elif field in {"program", "ward_program"}:
            projected[field] = [
                [
                    kind,
                    definition_key(token)
                    if kind == TOKEN_KINDS["definition_ref"]
                    else token,
                ]
                for kind, token in item
            ]
        elif field in {"name_row", "name_index"}:
            projected[field] = _catalog_names()[item]
        elif field in {"source_id", "target_id"} and value.get(
            field.removesuffix("_id") + "_kind"
        ) == int(managym.EventEntityKindEnum.DEFINITION):
            projected[field] = definition_key(item)
        else:
            projected[field] = _stable_viewer_state(item)
    return projected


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
    viewer_references: dict[tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    state_digests = []
    observation_digests = []
    for payload in _privacy_projection(env, surface, revision, viewer_references):
        payload["viewer_state"] = _stable_viewer_state(payload["viewer_state"])
        viewer_state_hash = _sha256(_canonical_bytes(payload["viewer_state"]))
        payload["identity"]["viewer_state_hash"] = viewer_state_hash
        state_digests.append(viewer_state_hash)
        observation_digests.append(_sha256(_canonical_bytes(payload)))
    return {
        "revision": revision,
        "state_witness": _decision_digest(env),
        "semantic_event_cursor": env.semantic_event_cursor(),
        "ordered_consequences_sha256": _sha256(_canonical_bytes(events)),
        "viewer_state_sha256": state_digests,
        "viewer_observation_sha256": observation_digests,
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
    viewer_references: dict[tuple[int, int], str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    env = managym.Env(
        seed=0 if config is None else config.seed,
        decision_memory=True,
    )
    observation, _ = env.reset(
        config.to_rust()
        if config is not None
        else [
            load_curated_pack().player_config("ur_lessons", "Hero"),
            load_curated_pack().player_config("gw_allies", "Villain"),
        ]
    )
    checkpoints = [_checkpoint(env, surface, 0, [], viewer_references)]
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
            checkpoints[-1]["state_witness"],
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
        actual_events = semantic_event_payloads(observation, next_observation)
        _equal(
            surface,
            revision,
            "ordered_semantic_events",
            _expected_events(row),
            actual_events,
        )
        checkpoint = _checkpoint(
            env, surface, revision + 1, actual_events, viewer_references
        )
        _equal(
            surface,
            revision,
            "state_after",
            row["state"]["after"],
            checkpoint["state_witness"],
        )
        checkpoints.append(checkpoint)
        observation = next_observation

    count = len(decisions)
    _equal(surface, count, "terminal", True, env.is_game_over())
    if prove_stale:
        _equal(surface, count, "stale_object_proof", True, stale_proof is not None)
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
    viewer_references: dict[tuple[int, int], str],
) -> tuple[dict[str, Any], Recording]:
    count = len(decisions)
    with TemporaryDirectory() as temporary:
        trace_dir = Path(temporary)
        session = ConformanceGameSession(
            trace_dir,
            id_factory=lambda kind: f"authored-authority-{kind}",
            clock=lambda: FIXED_TIME,
            villain_offer_policy=_FrozenVillainPolicy(decisions),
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
                    frame = payload["recovery"]["frame"]
                    while frame["status"] != "game_over":
                        row = next(hero_rows)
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
                        _equal(
                            "live",
                            int(row["from_revision"]),
                            "command_status",
                            "accepted",
                            payload["status"],
                        )
                        frame = payload["update"]["frame"]
        finally:
            server._new_game_session = original_factory
            server.LIVE_GAMES.clear()

        _equal(
            "live",
            count,
            "transition_count",
            count,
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
                root = session.checkpoints[0]
                checkpoints.append(_checkpoint(root, "live", 0, [], viewer_references))
            root_after = (
                session.env
                if ordinal == count - 1
                else session.checkpoints[ordinal + 1]
            )
            assert root_after is not None
            checkpoints.append(
                _checkpoint(
                    root_after,
                    "live",
                    revision + 1,
                    transition.semantic_events,
                    viewer_references,
                )
            )

        assert session.trace_id is not None
        persisted_trace = trace_store.load_trace(session.trace_id, trace_dir)
        recording = Recording(session.trace_id, persisted_trace)
        expected_presentation: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        for row in decisions:
            for viewer in (0, 1):
                expected_presentation[viewer].extend(
                    deepcopy(row["presentation_events_by_viewer"][str(viewer)])
                )
        for viewer in (0, 1):
            actual = [
                event.model_dump(mode="json") for event in recording.tracks[viewer]
            ]
            _equal(
                "live",
                count,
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
            "commands": count,
            "checkpoints": checkpoints,
            "presentation": presentation,
        }, recording


def build_receipt() -> dict[str, Any]:
    authority, authority_sha256 = _load_authority()
    decisions = authority["decisions"]
    count = len(decisions)
    session, _ = play_fixed_authored_match(automatic_source_payments=True)
    try:
        _equal("authority", count, "transition_count", count, len(session.checkpoints))
        assert session.env is not None
        viewer_references = {
            (revision, viewer): root.semantic_observation_json(viewer)
            for revision, root in enumerate(
                (*session.checkpoints.values(), session.env)
            )
            for viewer in (0, 1)
        }
    finally:
        session.release()
    live, recording = _run_live(decisions, viewer_references)
    events = recording.payload["events"]
    _equal(
        "replay",
        0,
        "persisted_commands",
        [row["command"] for row in decisions],
        [event["decision"]["command"] for event in events],
    )
    headless, stale = _run_engine(
        "headless", decisions, prove_stale=True, viewer_references=viewer_references
    )
    persisted_decisions = [
        {
            **row,
            "command": persisted["decision"]["command"],
        }
        for row, persisted in zip(decisions, events, strict=True)
    ]
    replay_surface, _ = _run_engine(
        "replay", persisted_decisions, viewer_references=viewer_references
    )
    for revision in range(count + 1):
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

    for viewer, track in recording.tracks.items():
        viewed = [
            event
            for event in events
            if event["observation"]["agent"]["player_index"] == viewer
        ]
        visible_command_ids = {
            event["decision"]["command"]["command_id"] for event in viewed
        }
        for event in viewed:
            projection = event["observation"]
            agent, opponent = projection["agent"], projection["opponent"]
            revision = event["revision"]
            _equal("replay", revision, "opponent_hand", [], opponent["hand"])
            _equal(
                "replay",
                revision,
                "opponent_hand_count",
                opponent["zone_counts"]["HAND"],
                opponent["hand_hidden_count"],
            )
            for side, player in (("agent", agent), ("opponent", opponent)):
                _equal(
                    "replay",
                    revision,
                    f"{side}_library_count",
                    player["zone_counts"]["LIBRARY"],
                    player["library_count"],
                )
        for event in track:
            if (
                event.caused_by is not None
                and event.caused_by not in visible_command_ids
            ):
                raise ParityDivergence(
                    "replay",
                    event.from_revision,
                    "presentation_command_privacy",
                    "own command id or null",
                    event.caused_by,
                )
    _equal("replay", count, "native_tracks", {0, 1}, set(recording.tracks))
    return {
        "version": 1,
        "identity": {
            "matchup": "ur-lessons-vs-gw-allies",
            "seed": 0,
            "authority_receipt_sha256": authority_sha256,
            "command_tape_sha256": _sha256(
                _canonical_bytes([row["command"] for row in decisions])
            ),
        },
        "summary": {
            "commands_per_surface": count,
            "checkpoints_per_surface": count + 1,
            "ordered_transition_groups_per_surface": count,
            "viewer_projection_checks": 3 * (count + 1) * 2,
            "canonical_player_projections": 2,
            "spectator_admitted": False,
            "first_divergence": None,
        },
        "surfaces": {"live": live, "headless": headless, "replay": replay_surface},
        "stale_object_proof": stale,
    }


def write_receipt() -> dict[str, Any]:
    receipt = build_receipt()
    data = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    write_receipt_bytes(RECEIPT_PATH, data)
    return receipt


def verify_receipt() -> dict[str, Any]:
    try:
        checked = json.loads(RECEIPT_PATH.read_bytes())
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError(
            f"authored-match parity receipt is missing or unreadable at {RECEIPT_PATH}; run `./scripts/record-conformance`"
        ) from error
    if build_receipt() != checked:
        raise RuntimeError(
            "checked authored-match parity receipt is stale; inspect the drift and run `./scripts/record-conformance`"
        )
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
