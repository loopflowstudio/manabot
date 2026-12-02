"""Viewer-safe protocol frames and prompt-bound Commands for native games.

Arena games, replay and checkpoint scenarios record the acting player's
redacted protocol-v1 frame and the Command chosen from its offers. Current
records bind the observer's native continuation. Replay uses the projection
recorded with the game. Torch-free: game children import it.
"""

from __future__ import annotations

import json
from typing import Any

from manabot.env.env import Env
from manabot.env.observation import ActionSpaceEnum
from manabot.infra.identity import canonical_sha256
from manabot.infra.provenance import RECORDED_ASSET_MANIFEST_HASH
import managym
from managym.experience import (
    PROTOCOL_VERSION,
    UNVERSIONED_CONTENT_HASH,
    Command,
    ExperienceFrame,
)
from managym.experience_projection import (
    definition_names,
    describe_actions,
    label_target_offers,
    offer_verb,
    redact_observation,
    serialize_observation,
    stack_entries,
)

_VIEWER_FRAME_V1 = "native-decision-context-v1"
VIEWER_FRAME_VERSION = "native-decision-context-v2"


def recorded_viewer_frame(
    game: dict[str, Any],
    raw: managym.Observation,
    engine: managym.Env,
    revision: int,
) -> dict[str, Any]:
    """Rebuild the frame under the projection bound by the game record."""
    version = game.get("viewer_frame_version")
    if version not in (None, _VIEWER_FRAME_V1, VIEWER_FRAME_VERSION):
        raise ValueError(f"unsupported viewer frame version: {version!r}")
    return build_viewer_frame(
        raw,
        match_id=game["match_id"],
        revision=revision,
        content_hash=UNVERSIONED_CONTENT_HASH,
        asset_manifest_hash=RECORDED_ASSET_MANIFEST_HASH,
        engine=engine if version is not None else None,
        viewer_frame_version=version,
    )


def _action_space_name(raw: Any) -> str:
    return ActionSpaceEnum(int(raw.action_space.action_space_type)).name


def build_viewer_frame(
    raw: Any,
    *,
    match_id: str,
    revision: int,
    content_hash: str,
    asset_manifest_hash: str,
    engine: managym.Env | None = None,
    viewer_frame_version: str | None = VIEWER_FRAME_VERSION,
) -> dict[str, Any]:
    """Build the protocol frame for exactly the acting player's observation."""

    projection = serialize_observation(raw)
    actor = int(raw.agent.player_index)
    action_space = _action_space_name(raw)
    context = None
    subjects = []
    if engine is not None:
        context = json.loads(engine.decision_context_json(actor))
        if context is not None:
            if viewer_frame_version == _VIEWER_FRAME_V1:
                context.pop("retarget", None)
            else:
                retarget = context.get("retarget") is not None
                if retarget or (action_space == "CHOOSE_TARGET" and raw.stack_objects):
                    candidates = json.loads(engine.decision_offer_subjects_json(actor))
                    if retarget or any(
                        subject["object"]["subject"]["kind"] == "stack"
                        for offer in candidates
                        for subject in offer
                    ):
                        subjects = candidates
                if (
                    retarget
                    or subjects
                    or any(
                        target["object"]["subject"]["kind"] == "stack"
                        for target in context["targets"]
                    )
                ):
                    projection["stack_objects"] = stack_entries(
                        engine, raw, definition_names(engine)
                    )
            projection["decision_context"] = context
    redact_observation(projection)
    actions = describe_actions(raw)
    offers = [
        {
            "id": int(action["index"]),
            **(
                {"subjects": subjects[action["index"]]}
                if subjects and subjects[action["index"]]
                else {}
            ),
            "actor": actor,
            "verb": offer_verb(str(action["type"])),
            "source": None,
            "label": str(action["description"]),
            "help": None,
            "choices": [],
            "confirm_label": str(action["description"]),
            "action_type": str(action["type"]),
            "focus": [int(value) for value in action["focus"]],
        }
        for action in actions
    ]
    label_target_offers(offers, context)
    prompt = {
        "id": revision,
        "actor": actor,
        "kind": action_space.lower(),
        "title": "Teacher decision",
        "instruction": "Choose an action",
    }
    core = {
        "protocol": PROTOCOL_VERSION,
        "match_id": match_id,
        "revision": revision,
        "content_hash": content_hash,
        "asset_manifest_hash": asset_manifest_hash,
        "status": "ready",
        "prompt": prompt,
        "projection": projection,
        "offers": offers,
    }
    frame = {
        **core,
        "frame_hash": canonical_sha256(core),
        "winner": None,
        "action_space": action_space,
        "stops": {
            "my": [],
            "opponent": [],
            "stop_on_stack": False,
            "auto_pass": False,
        },
    }
    validated = ExperienceFrame.model_validate(frame)
    return validated.model_dump(mode="json", exclude_unset=True)


def build_command(frame: dict[str, Any], action: int) -> dict[str, Any]:
    for offer in frame["offers"]:
        if int(offer["id"]) == action:
            return command_for_offer(frame, offer)
    raise RuntimeError(f"teacher action {action} is absent from legal offers")


def command_for_offer(frame: dict[str, Any], offer: dict[str, Any]) -> dict[str, Any]:
    command = Command(
        command_id=f"{frame['match_id']}:{frame['revision']}",
        match_id=str(frame["match_id"]),
        expected_revision=int(frame["revision"]),
        prompt_id=int(frame["prompt"]["id"]),
        offer_id=int(offer["id"]),
        answers=[],
    )
    return command.model_dump(mode="json")


def offer_evidence(frame: dict[str, Any], offer: dict[str, Any]) -> dict[str, Any]:
    return {
        "actor": frame["prompt"]["actor"],
        "action_space_kind": frame["action_space"],
        "frame_sha256": canonical_sha256(frame),
        "chosen_offer": offer,
    }


def decision_row(env: Env, frame: dict[str, Any], offer_id: int) -> dict[str, Any]:
    """Build pre-command evidence without stepping or acknowledging the Command.

    The caller owns execution and adds post_state_digest only after success.
    Keeping these separate preserves durable evidence of rejected Commands.
    """
    offer = next((o for o in frame["offers"] if int(o["id"]) == offer_id), None)
    if offer is None:
        raise ValueError(f"action not offered: {offer_id}")
    command = command_for_offer(frame, offer)
    return {
        **offer_evidence(frame, offer),
        "command": command,
        "command_sha256": canonical_sha256(command),
        "pre_state_digest": env._engine.state_digest(),
    }
