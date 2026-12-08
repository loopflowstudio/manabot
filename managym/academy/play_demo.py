"""Checked legal prefixes into ordinary GameSession decisions, without injections.

The fixture pins match-scoped decision digests. Every prefix step uses the public
Command path; final recovery is built by GameSession at the resulting revision.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from managym._managym import _decision_digest

if TYPE_CHECKING:
    from .server import GameSession


class DemoStep(BaseModel):
    offer_id: int
    label: str
    before_digest: str


class PlayDemo(BaseModel):
    config: dict[str, Any]
    prefix: list[DemoStep]
    decision_digest: str
    decision_revision: int
    decision_kind: str = "LEARN"


# Each play demo's fixture under `fixtures/`, by the name `?demo=` selects.
DEMO_FILES: dict[str, str] = {
    "learn": "learn-demo-opening-v1.json",
    "precision": "precision-demo-opening-v1.json",
    "precision-mana": "precision-mana-demo-opening-v1.json",
    "convoke": "convoke-demo-opening-v1.json",
}


def load_play_demo(name: str) -> PlayDemo:
    if name not in DEMO_FILES:
        raise ValueError(f"Unknown play demo: {name}")
    return PlayDemo.model_validate_json(
        (Path(__file__).parent / "fixtures" / DEMO_FILES[name]).read_text()
    )


def replay_checked_prefix(
    session: "GameSession", frame: dict[str, Any], demo: PlayDemo, name: str
) -> None:
    for ordinal, step in enumerate(demo.prefix):
        if _decision_digest(session.env) != step.before_digest:
            raise ValueError(f"{name} demo state diverged before Command {ordinal}")
        offer = next(o for o in frame["offers"] if o["id"] == step.offer_id)
        if offer["label"] != step.label:
            raise ValueError(f"{name} demo offer diverged before Command {ordinal}")
        result = session.hero_command(
            {
                "command_id": f"{name}-demo.{ordinal}",
                "match_id": frame["match_id"],
                "expected_revision": frame["revision"],
                "prompt_id": frame["prompt"]["id"],
                "offer_id": offer["id"],
                "answers": [],
            }
        )
        if result["status"] != "accepted":
            raise ValueError(f"{name} demo Command {ordinal} rejected")
        frame = result["update"]["frame"]
    if (
        _decision_digest(session.env) != demo.decision_digest
        or frame["revision"] != demo.decision_revision
        or frame["action_space"] != demo.decision_kind
    ):
        raise ValueError(f"{name} demo did not reach its checked decision")
