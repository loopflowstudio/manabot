"""Refresh the live Academy fixtures after a change to match decisions.

Each fixture pins digests of positions reached by recorded Commands (offer ids
and labels) from an ordinary GameSession. This replays those Commands through
the live server and rewrites the digests, revisions and retained frames.
A label that no longer matches stops the script so the changed offer can
be reviewed.

Run from the repository root after rebuilding the extension:

    uv run --extra dev python scripts/refresh_academy_fixtures.py

Refreshes every play demo in `managym.academy.play_demo.DEMO_FILES`,
and `choice-navigation-v1.json`. Conformance and parity receipts have
their own writers.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import Any

from managym._managym import _decision_digest
from managym.academy.play_demo import DEMO_FILES, load_play_demo
from managym.academy.server import GameSession

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "managym" / "academy" / "fixtures"
NAVIGATION = FIXTURES / "choice-navigation-v1.json"


def frame_local_ids(frame: dict[str, Any]) -> dict[str, Any]:
    """Renumber the fixture's definition joins in registry-name order."""
    names = frame["projection"]["definition_names"]
    ids = {key: index for index, key in enumerate(sorted(names, key=names.__getitem__))}
    count_maps = {
        "known_hand",
        "main_counts",
        "unseen_counts",
        "sideboard_counts",
        "remaining_sideboard_counts",
    }

    def remap(value: Any) -> Any:
        if isinstance(value, list):
            return [remap(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for field, item in value.items():
            if field in {"registry_key", "source_card_registry_key"}:
                # An anonymous source has no row in definition_names.
                result[field] = item if item in (-1, 2**32 - 1) else ids[str(item)]
            elif field in count_maps:
                result[field] = {str(ids[key]): count for key, count in item.items()}
            elif field == "known_library":
                result[field] = {
                    position: ids[str(key)] for position, key in item.items()
                }
            elif field == "definition_names":
                result[field] = {str(index): names[key] for key, index in ids.items()}
            else:
                result[field] = remap(item)
        return result

    return remap(frame)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def _command(
    frame: dict[str, Any], offer_id: int, label: str, ordinal: int
) -> dict[str, Any]:
    offer = next(o for o in frame["offers"] if o["id"] == offer_id)
    if offer["label"] != label:
        raise ValueError(
            f"Command {ordinal}: offer {offer_id} is {offer['label']!r}, fixture says {label!r}"
        )
    return {
        "command_id": f"refresh.{ordinal}",
        "match_id": frame["match_id"],
        "expected_revision": frame["revision"],
        "prompt_id": frame["prompt"]["id"],
        "offer_id": offer["id"],
        "answers": [],
    }


def _replay(
    config: dict[str, Any], prefix: list[dict[str, Any]], trace_dir: Path
) -> tuple[GameSession, dict[str, Any], list[str]]:
    """Play `prefix` from a fresh game; returns the session, its last frame and
    the decision digest before each Command."""
    session = GameSession(trace_dir=trace_dir)
    frame = session.new_game(config)["recovery"]["frame"]
    digests: list[str] = []
    for ordinal, step in enumerate(prefix):
        assert session.env is not None
        digests.append(_decision_digest(session.env))
        result = session.hero_command(
            _command(frame, step["offer_id"], step["label"], ordinal)
        )
        if result["status"] != "accepted":
            raise ValueError(f"Command {ordinal} rejected: {result}")
        frame = result["update"]["frame"]
    return session, frame, digests


def refresh_demo(name: str, trace_dir: Path) -> None:
    path = FIXTURES / DEMO_FILES[name]
    demo = load_play_demo(name)
    fixture = demo.model_dump()
    session, frame, digests = _replay(
        demo.config, [step.model_dump() for step in demo.prefix], trace_dir
    )
    assert session.env is not None
    for step, digest in zip(fixture["prefix"], digests, strict=True):
        step["before_digest"] = digest
    fixture["decision_digest"] = _decision_digest(session.env)
    fixture["decision_revision"] = frame["revision"]
    if frame["action_space"] != fixture["decision_kind"]:
        raise ValueError(
            f"{name}: reached {frame['action_space']}, fixture pins {fixture['decision_kind']}"
        )
    _write(path, fixture)
    print(
        f"{path.name}: {len(digests)} Commands, decision at revision {frame['revision']}"
    )


def refresh_navigation(trace_dir: Path) -> None:
    fixture = json.loads(NAVIGATION.read_text())
    for family, position in fixture["positions"].items():
        session, frame, _ = _replay(position["config"], position["prefix"], trace_dir)
        assert session.env is not None
        if frame["action_space"] != family:
            raise ValueError(f"{family}: reached {frame['action_space']}")
        position["digest"] = _decision_digest(session.env)
        frame = frame_local_ids(frame)
        frame["match_id"] = f"navigation.{family.lower()}"
        del frame["frame_hash"]
        frame["frame_hash"] = sha256(
            json.dumps(frame, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        position["frame"] = frame
        print(f"{NAVIGATION.name}: {family} at revision {frame['revision']}")
    _write(NAVIGATION, fixture)


def main() -> None:
    with tempfile.TemporaryDirectory() as trace_dir:
        for name in DEMO_FILES:
            refresh_demo(name, Path(trace_dir))
        refresh_navigation(Path(trace_dir))


if __name__ == "__main__":
    main()
