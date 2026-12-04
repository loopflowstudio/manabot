"""Checkpoint and anchor registration independent of training or placement.

Portable checkpoint admission owns architecture/world checks. This layer binds
those exact local bytes to arena setup and input identities. Monitoring adds its
producer metadata and restrictions without changing these registration facts.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from manabot.env.match import Match
from manabot.infra.config import MatchConfig
from manabot.infra.identity import file_sha256
from manabot.infra.provenance import runtime_fingerprints, source_bundle_sha256
from manabot.model.world import validate_agent_setup
from manabot.policy.game_input import PolicySpace
from manabot.policy.protocol import Backend
from manabot.scene.checkpoint import scene_family
from manabot.sim import anchors
from manabot.sim.heuristic import (
    HEURISTIC_COMPUTE_CLASS,
    HEURISTIC_VERSION,
    heuristic_source_paths,
)
from manabot.sim.registration import PlayerRegistration

AnchorKind = Literal["scripted_greedy", "heuristic", "random"]
OPPONENT_NAMES: dict[AnchorKind, str] = {
    "scripted_greedy": "Frozen scripted greedy",
    "heuristic": "Rule-of-thumb heuristic",
    "random": "Uniform legal random",
}


@dataclass(frozen=True)
class CheckpointAdmission:
    registration: PlayerRegistration
    identities: dict[str, JsonValue]
    # The checkpoint's own space, which both registered ABI hashes describe.
    space: PolicySpace


def register_checkpoint(
    path: Path,
    *,
    backend: Backend,
    match: MatchConfig,
    content_suite: str,
    player_id: str,
    display_name: str,
    role: Literal["anchor", "incumbent", "challenger"] = "challenger",
    training_seed: int | None = None,
    artifact_prefix: str = "checkpoint",
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    allow_deck_repetition: bool = False,
    blank_decision_memory: bool = False,
) -> CheckpointAdmission:
    """Admit local bytes; a missing producer seed remains unknown, never invented.

    Both ABI hashes describe the checkpoint's own observation space.
    Blanking registers the same bytes as a distinct memory-ablation player.
    """
    digest, size = file_sha256(path), path.stat().st_size
    if (expected_sha256 is not None and digest != expected_sha256) or (
        expected_bytes is not None and size != expected_bytes
    ):
        raise ValueError("checkpoint differs from recorded artifact")
    record = backend.metadata(str(path))
    if scene_family(record):
        if blank_decision_memory:
            raise ValueError("Scene does not support decision-memory ablation")
        agent, space = backend.load_policy(path)
        writer_revision = (record.get("source") or {}).get("commit")
        stored_programs = 0
    else:
        checkpoint = backend.read_policy(str(path))
        agent, space = backend.load_policy(checkpoint)
        writer_revision = checkpoint.writer_revision
        stored_programs = checkpoint.stored_programs
    validate_agent_setup(
        agent, Match(match).to_rust(), allow_deck_repetition=allow_deck_repetition
    )
    runtime = runtime_fingerprints(
        match_config=match,
        observation_space=space,
    )
    registration = PlayerRegistration(
        information_boundary="acting-viewer",
        content_suite=content_suite,
        observation_abi_sha256=runtime["observation_abi_sha256"],
        action_abi_sha256=runtime["action_abi_sha256"],
        matchup_sha256=runtime["matchup_sha256"],
        player_seed_derivation_id="arena-pair-deal-player-v1",
        player_id=player_id,
        display_name=display_name,
        role=role,
        runner_kind="checkpoint",
        player_spec={
            "kind": "checkpoint",
            "deterministic": False,
            "device": "cpu",
            "batch_size": 1,
            **({"allow_deck_repetition": True} if allow_deck_repetition else {}),
            **({"blank_decision_memory": True} if blank_decision_memory else {}),
        },
        compute_class_id="policy-cpu-one-thread-one-pass",
        checkpoint_sha256=digest,
        writer_revision=writer_revision,
        stored_programs=stored_programs,
        checkpoint_bytes=size,
        parameter_count=agent.parameter_count,
        training_seed=training_seed,
        artifact_id=f"{artifact_prefix}/{digest}",
    )
    return CheckpointAdmission(registration, runtime, space)


def register_anchor(
    candidate: PlayerRegistration,
    kind: AnchorKind,
    *,
    player_id: str,
    heuristic_actions: int | None = None,
) -> PlayerRegistration:
    """Keep frozen scripted/random source identities and the heuristic bundle."""
    player_spec: dict[str, str | int] = {"kind": kind}
    if heuristic_actions is not None:
        if kind != "heuristic" or heuristic_actions < 1:
            raise ValueError("an action cap requires a heuristic and a positive count")
        player_spec.update(max_actions=heuristic_actions, action_overflow="first-legal")
    if kind == "heuristic":
        source = source_bundle_sha256(heuristic_source_paths())
        player_spec["version"] = HEURISTIC_VERSION
        compute_class_id = HEURISTIC_COMPUTE_CLASS
    else:
        source = file_sha256(Path(anchors.__file__))
        compute_class_id = kind.replace("_", "-") + "-cpu-v1"
    common = candidate.model_dump(
        include={
            "information_boundary",
            "content_suite",
            "observation_abi_sha256",
            "action_abi_sha256",
            "matchup_sha256",
            "player_seed_derivation_id",
        }
    )
    return PlayerRegistration(
        **common,
        player_id=player_id,
        display_name=OPPONENT_NAMES[kind],
        role="anchor",
        runner_kind="code",
        player_spec=player_spec,
        compute_class_id=compute_class_id,
        source_sha256=source,
    )
