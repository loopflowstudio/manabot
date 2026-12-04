"""Replay the four frozen TLA Scene ledgers and compare native transitions."""

import argparse
from collections import Counter
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path

from etude.records import ArtifactRef
from etude.train.read import read_all

from manabot.env.match import Match
from manabot.infra.artifacts import fetch_etude_checkpoint
from manabot.scene.rows import SceneSpace
from manabot.training.state.game_errors import GameAttempt
import managym
from managym.decision import Command, DecisionFrame
from managym.replay import apply_boundary, interventions_by_offset

LEDGERS = (
    "dcf096d3b95c6069b26ef8b5de7772db9285ea85515d517d68ba179f842c378f",
    "89e9bf65fbc6336445520c5642cf9cccd1ce731a5edde223d90a3ba4fd4f36e2",
    "acfba75262ba1873c0b4005054548dae71d445d966e25cbc7b82f0ae85a5b971",
    "7777e2e97b9fb93cb86b91584c504430ee1d7e38715747b691eb746a2b429506",
)
NEXT_STATES_SHA256 = "b60121ffc85909ea5516b7395b582c798757d5afd95924fe83439a57254a61bd"


def fetch_ledgers(directory: Path, source: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for run in read_all(source, "tla_scene_scale"):
        for member in run.out:
            if member.sha256 in LEDGERS:
                fetch_etude_checkpoint(
                    ArtifactRef(
                        uri=member.uri,
                        sha256=member.sha256,
                        size_bytes=member.size_bytes,
                    ),
                    directory / f"{member.sha256}.jsonl",
                )


def unreadable_attempts(directory: Path) -> Iterator[GameAttempt]:
    for digest in LEDGERS:
        path = directory / f"{digest}.jsonl"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"ledger digest mismatch for {path}")
            stream.seek(0)
            for line in stream:
                payload = json.loads(line)["attempt"]
                if payload["outcome"] == "unreadable":
                    yield GameAttempt.model_validate(payload)


def replay_prefix(attempt: GameAttempt) -> managym.Env:
    env = managym.Env(
        seed=attempt.seed,
        skip_trivial=True,
        decision_memory=(
            attempt.decision_memory
            if attempt.decision_memory is not None
            else bool(attempt.observation and attempt.observation.max_decision_records)
        ),
        decision_memory_include_own=bool(
            attempt.observation and attempt.observation.decision_memory_include_own
        ),
    )
    env.reset(Match(attempt.matchup).to_rust())
    boundaries = interventions_by_offset(attempt)
    remaining_frames = set(attempt.object_candidate_frames)
    for offset, action in enumerate(attempt.actions):
        apply_boundary(env, boundaries.get(offset, ()), remaining_frames)
        if isinstance(action, str):
            env.execute_semantic_command_json(action)
        else:
            env.step(action)
    apply_boundary(env, boundaries.get(len(attempt.actions), ()), remaining_frames)
    assert not remaining_frames and max(boundaries, default=0) <= len(attempt.actions)
    assert env.semantic_decision_frame_json() == attempt.frame_json, attempt.seed
    return env


def verify(directory: Path, *, native_only: bool) -> None:
    digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    for attempt in unreadable_attempts(directory):
        env = replay_prefix(attempt)
        assert attempt.frame_json is not None and attempt.scene_settings is not None
        frame = DecisionFrame.from_json(attempt.frame_json)
        observation = env.observation_for_player(attempt.seat)
        action_count = len(observation.action_space.actions)
        if not native_only:
            rows = SceneSpace(attempt.scene_settings).decision_rows(env, observation)
            expected = managym.policy_action_count(
                action_count,
                attempt.scene_settings.max_actions,
                attempt.scene_settings.action_overflow,
            )
            assert rows.seats == (attempt.seat,)
            assert list(rows.action_counts) == [expected]
            offered = rows.scenes[0].edges["offered"]
            assert offered[offered >= 0].tolist() == list(range(expected))
            assert env.semantic_decision_frame_json() == attempt.frame_json
        for slot in range(action_count):
            branch = env.clone_env()
            branch.step(slot)
            digest.update(branch.state_digest().encode())
        for offer in frame.offers:
            if offer["choices"] or offer["verb"] not in ("cast", "select_card"):
                continue
            branch = env.clone_env()
            branch.execute_semantic_command_json(
                Command(f"replay-{offer['id']}", frame.revision, offer["id"]).to_json()
            )
            digest.update(branch.state_digest().encode())
            counts["Commands"] += 1
        counts["prefixes"] += 1
        counts["native branches"] += action_count
    assert counts == {"prefixes": 26, "native branches": 132, "Commands": 90}, counts
    assert digest.hexdigest() == NEXT_STATES_SHA256, digest.hexdigest()
    print(f"{dict(counts)}. Native next-state SHA-256 {digest.hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ledgers", type=Path, help="Downloaded ledgers named by SHA-256"
    )
    parser.add_argument(
        "--source", help="Etude store to download the frozen ledgers from"
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="Capture baseline on the frozen build",
    )
    args = parser.parse_args()
    if args.source is not None:
        fetch_ledgers(args.ledgers, args.source)
    verify(args.ledgers, native_only=args.native_only)


if __name__ == "__main__":
    main()
