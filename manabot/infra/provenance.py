"""Shared runtime fingerprints and replay identity contracts.

Frozen registrations retain their existing field names and digest algorithms.
Source identities bind relative paths as well as bytes; relocating source changes
identity and never grants automatic admission to an older execution.
"""

from collections.abc import Iterable, Mapping
from functools import cache
import hashlib
import json
from pathlib import Path
from typing import Any

from manabot.env.match import Match
from manabot.env.observation import ActionEnum, ObservationSpace
from manabot.infra.config import MatchConfig
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.policy.game_input import GamePolicyInput, PolicySpace
from manabot.scene.rows import SceneSpace
from manabot.verify.games import INTERACTIVE_DECK
import managym
from managym.experience import UNVERSIONED_CONTENT_HASH

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_SCHEMA = REPO_ROOT / "protocol" / "experience-v1.schema.json"
# Recorded protocol-v1 frames name the curated asset pack Academy serves by
# default. manabot records its digest as provenance and never loads the pack;
# tests/academy/test_curated_pack.py checks it equals Academy's served pack.
RECORDED_ASSET_MANIFEST = (
    Path(managym.__file__).parent
    / "academy/packs/tla-ur-lessons-vs-gw-allies/v2/manifest.json"
)


class ContractError(ValueError):
    """The checked-in experiment contract does not match the runtime."""


RECORDED_ASSET_MANIFEST_HASH = file_sha256(RECORDED_ASSET_MANIFEST)


def source_bundle_sha256(paths: Iterable[Path]) -> str:
    """Hash relative names and bytes for a stable, self-contained source ID."""

    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item.relative_to(REPO_ROOT))):
        relative = str(path.relative_to(REPO_ROOT)).encode()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def engine_source_paths() -> list[Path]:
    paths = list((REPO_ROOT / "managym" / "src").rglob("*.rs"))
    paths.extend(
        [
            REPO_ROOT / "managym" / "Cargo.lock",
            REPO_ROOT / "manabot" / "sim" / "search" / "puct.py",
            REPO_ROOT / "manabot" / "sim" / "search" / "flat_mc.py",
        ]
    )
    return paths


def default_matchup() -> MatchConfig:
    return MatchConfig(
        hero="teacher-a",
        villain="teacher-b",
        hero_deck=dict(INTERACTIVE_DECK),
        villain_deck=dict(INTERACTIVE_DECK),
    )


@cache
def process_fingerprints() -> dict[str, str | int]:
    """Fingerprint the loaded engine and its process-wide catalog once."""
    env = managym.Env(seed=197, skip_trivial=True)
    env.reset(Match(default_matchup()).to_rust())
    content = env.content_pack_manifest()
    extension_path = Path(managym._managym.__file__)
    return {
        "engine_source_sha256": source_bundle_sha256(engine_source_paths()),
        "engine_extension_sha256": file_sha256(extension_path),
        "engine_extension_name": extension_path.name,
        "content_schema_version": content["schema_version"],
        "content_digest": content["content_digest"],
        "content_manifest_sha256": canonical_sha256(content),
        "experience_protocol_sha256": file_sha256(PROTOCOL_SCHEMA),
        "experience_content_hash": UNVERSIONED_CONTENT_HASH,
        "asset_manifest_hash": RECORDED_ASSET_MANIFEST_HASH,
    }


@cache
def arena_source_sha256() -> str:
    return source_bundle_sha256((REPO_ROOT / "manabot").rglob("*.py"))


def runtime_fingerprints(
    *,
    match_config: MatchConfig | None = None,
    observation_space: PolicySpace | None = None,
    game: GamePolicyInput | None = None,
) -> dict[str, Any]:
    """Bind the process identity to the requested matchup and input ABI."""
    obs_space = (
        game.v11 if game is not None else observation_space or ObservationSpace()
    )
    matchup = (match_config or default_matchup()).model_dump()
    action_abi: dict[str, object] = {
        "enum": {member.name: int(member.value) for member in ActionEnum},
    }
    if obs_space is None or isinstance(obs_space, SceneSpace):
        from managym._managym import _Scene

        settings = game.settings if game is not None else obs_space.settings
        observation_schema = {
            "policy_input": "scene",
            # Both Scene layouts read prefixes of this projection contract.
            # Checkpoint metadata binds the exact columns each policy reads.
            "columns": _Scene.columns(True),
            "edge_labels": "separate",
            "node_attention": "log_count",
        }
        action_abi["max_actions"] = settings.max_actions
    else:
        shapes = obs_space.shapes
        observation_schema = {
            name: {"shape": list(shape), "dtype": "float32"}
            for name, shape in sorted(shapes.items())
        }
        action_abi.update(
            max_actions=obs_space.config.max_actions,
            actions_shape=list(shapes["actions"]),
            action_focus_shape=list(shapes["action_focus"]),
            actions_valid_shape=list(shapes["actions_valid"]),
        )
    return {
        **process_fingerprints(),
        "observation_abi_sha256": canonical_sha256(observation_schema),
        "action_abi_sha256": canonical_sha256(action_abi),
        "matchup_sha256": canonical_sha256(matchup),
        "matchup": matchup,
    }


def authored_matchup_sha256(identities: Mapping[str, Any], consumer: str) -> str:
    """The authored setup a run trained on, for consumers registered against one.

    A deck run draws from a source (`deck_source_sha256`) and has no single
    matchup; such consumers reject it rather than read a representative pair.
    """
    if "deck_source_sha256" in identities:
        raise ValueError(
            f"{consumer} requires an authored matchup; this run drew decks from "
            f"source {identities['deck_source_sha256']}"
        )
    return identities["matchup_sha256"]


def validate_runtime_fingerprints(
    expected: dict[str, Any], actual: dict[str, Any]
) -> None:
    """Fail closed for every identity explicitly frozen by the contract."""

    mismatches = {
        key: {"expected": value, "actual": actual.get(key)}
        for key, value in expected.items()
        if actual.get(key) != value
    }
    if mismatches:
        raise ContractError(
            "runtime does not match the pre-registration: "
            + json.dumps(mismatches, sort_keys=True)
        )
