"""Compact Command traces and policy-free simulation replay."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import gzip
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from manabot.env.decision_settings import DecisionSettings
from manabot.env.env import Env
from manabot.env.failures import ScalarCapture
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.model.world import validate_checkpoint_world
from manabot.policy.game_input import GamePolicyInput, game_input
from manabot.scene.rows import SceneSpace
from manabot.sim.evaluation_records import (
    audit_view,
    evaluation_metadata,
    is_record,
    stored_game,
)
from manabot.sim.frames import (
    VIEWER_FRAME_VERSION,
    build_command,
    decision_row,
    recorded_viewer_frame,
)
from manabot.verify.games import INTERACTIVE_DECK
from manabot.verify.scenario_validation import scenario_identity
from manabot.verify.scenarios import SCENARIOS, build_scenario_env
import managym
from managym.card_capture import CapturedCards
from managym.experience import Command
from managym.recording import GameInputs, GameRecord, read_record
from managym.replay import (
    RecordedDecision,
    ReplayAgreement,
    matches_retained_error,
    replay_failure_inputs,
    require_replay_runtime,
    run_bounded_replay,
    walk,
)
from managym.statistics import Reduction


@dataclass(frozen=True)
class ReplayReceipt:
    games: int = 0
    decisions: int = 0
    frame_mismatches: int = 0
    offer_mismatches: int = 0
    command_mismatches: int = 0
    state_mismatches: int = 0
    outcome_mismatches: int = 0
    actor_mismatches: int = 0
    missing_decisions: int = 0
    trace_mismatches: int = 0
    private_exposures: int = 0

    @property
    def passed(self) -> bool:
        return not any(
            (
                self.frame_mismatches,
                self.offer_mismatches,
                self.command_mismatches,
                self.state_mismatches,
                self.outcome_mismatches,
                self.actor_mismatches,
                self.missing_decisions,
                self.trace_mismatches,
                self.private_exposures,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


def record_actions(
    setup: GameInputs,
    actions: Iterable[int],
    *,
    players: tuple[str, str],
    source: dict[str, object],
) -> dict[str, Any]:
    """Reconstruct one complete game, refusing missing or unoffered decisions."""
    if len(setup.players) != 2:
        raise ValueError("a game requires two player setups")
    native = setup.setup()
    first, second = native
    game: dict[str, Any] = {
        "match_id": f"recorded:{canonical_sha256({'setup': setup.model_dump(), 'source': source})}",
        "deal_seed": setup.seed,
        "leg": 0,
        "seat_players": list(players),
        "match_hypers": MatchConfig.from_players(
            first,
            second,
            decklists=native.decklists,
            mana_floats=native.mana_floats,
            mana_payment=native.mana_payment,
        ).model_dump(),
        "observation_hypers": ObservationConfig().model_dump(),
        "world": managym.world_identity(),
        "source": source,
        "decisions": [],
        "viewer_frame_version": VIEWER_FRAME_VERSION,
        "winner": None,
        "terminated": False,
        "truncated": False,
        "failure": None,
    }
    env, _ = replay_environment(game)
    try:
        game["initial_state_digest"] = env._engine.state_digest()
        for revision, action in enumerate(actions):
            if game["terminated"]:
                raise ValueError(
                    f"decision {revision}: actions continue after game ended"
                )
            frame = recorded_viewer_frame(game, env.last_raw_obs, env._engine, revision)
            row = decision_row(env, frame, action)
            row["player_id"] = players[row["actor"]]
            _, _, terminal, truncated, _ = env.step(action)
            row["post_state_digest"] = env._engine.state_digest()
            game["decisions"].append(row)
            if truncated:
                raise ValueError(f"decision {revision}: game truncated")
            game["terminated"] = bool(terminal)
        if not game["terminated"]:
            raise ValueError("game is cut off; export requires a complete game")
        game["winner"] = env._engine.winner_index()
    finally:
        env.close()
    game["game_trace_sha256"] = canonical_sha256(game)
    return game


def write_trace(path: Path, games: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = b"".join(canonical_json(stored_game(game)) + b"\n" for game in games)
    # Replace atomically: a later failed game must not tear earlier evidence.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(
                gzip.compress(payload, compresslevel=9, mtime=0)
                if path.suffix == ".gz"
                else payload
            )
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"path": str(path), "sha256": file_sha256(path), "games": len(games)}


def read_trace(path: Path) -> list[dict[str, Any]]:
    body = path.read_bytes()
    if path.suffix == ".gz":
        body = gzip.decompress(body)
    rows = [json.loads(line) for line in body.splitlines()]
    return [
        audit_view(row, digest=GameRecord.model_validate(row).sha256)
        if is_record(row)
        else row
        for row in rows
    ]


def replay_environment(
    game: dict[str, Any],
    observation_space: ObservationSpace | GamePolicyInput | None = None,
    *,
    capture_cards: bool = False,
    capture: ScalarCapture | None = None,
) -> tuple[Env, managym.Observation]:
    if "scenario_root" in game:
        if capture_cards:
            raise ValueError("card capture requires ordinary deck setup")
        root = game["scenario_root"]
        name = root["name"]
        # A root recorded before the world label was removed carries it.
        if {k: v for k, v in root.items() if k != "world"} != scenario_identity(name):
            raise ValueError("scenario root version/source mismatch")
        space = (
            observation_space.v11
            if isinstance(observation_space, GamePolicyInput)
            else observation_space
        ) or ObservationSpace(
            ObservationConfig.from_checkpoint(game["observation_hypers"])
        )
        env, observation = build_scenario_env(
            SCENARIOS[name], space, int(game["deal_seed"])
        )
        try:
            validate_checkpoint_world(game, space, env.match.to_rust())
        except ValueError as error:
            env.close()
            raise ValueError(f"scenario world/setup/input mismatch: {error}") from error
        return env, observation
    # A game recorded before the world label was removed carries it beside
    # the card digest; only the cards are compared.
    running = managym.world_identity()["card_digest"]
    if "world" in game and game["world"].get("card_digest") != running:
        raise ValueError(
            f"recorded cards {game['world'].get('card_digest')} differ from running {running}"
        )
    names = game["seat_players"]
    match = Match(
        MatchConfig.model_validate(game["match_hypers"])
        if "match_hypers" in game
        else MatchConfig(
            hero=str(names[0]),
            villain=str(names[1]),
            hero_deck=dict(INTERACTIVE_DECK),
            villain_deck=dict(INTERACTIVE_DECK),
        )
    )
    if observation_space is None:
        settings = game.get("observation_hypers", {})
        observation_space = (
            game_input(
                SceneSpace(DecisionSettings.model_validate(settings)), seat_mana=True
            )
            if settings.keys() == DecisionSettings.model_fields.keys()
            else ObservationSpace(ObservationConfig.from_checkpoint(settings))
        )
    env = Env(
        match,
        observation_space,
        Reward(RewardConfig()),
        seed=int(game["deal_seed"]),
        capture=capture,
    )
    if capture_cards:
        env._engine.enable_card_capture()
    observation, _ = env.reset(seed=int(game["deal_seed"]))
    return env, observation


def replay_games(
    games: list[dict[str, Any]], *, require_terminal: bool = True
) -> ReplayReceipt:
    """Verify saved Commands; diagnostics may explicitly request prefix replay.

    A passing prefix receipt proves only the retained trajectory, never game
    completion. Arena callers retain the complete-game requirement by default.
    """
    counts = asdict(ReplayReceipt())
    for game in games:
        receipt, _ = replay_game(game, require_terminal=require_terminal)
        for name, count in asdict(receipt).items():
            counts[name] += count
    return ReplayReceipt(**counts)


def replay_game(
    game: dict[str, Any],
    *,
    require_terminal: bool = True,
    capture_cards: bool = False,
    reduction: Reduction | None = None,
) -> tuple[ReplayReceipt, dict[str, Any] | None]:
    """Verify one game, optionally retaining native facts from the same replay."""
    canonical = game if is_record(game) else game.get("record")
    if canonical is not None:
        record = GameRecord.model_validate(canonical)
        original = audit_view(canonical, digest=record.sha256)
        return _replay_record(
            original if canonical is game else game,
            record,
            original,
            require_terminal=require_terminal,
            capture_cards=capture_cards,
            reduction=reduction,
        )
    if reduction is not None:
        raise ValueError(
            "custom evaluation reducers require an ordinary canonical game record"
        )
    env, _ = replay_environment(game, capture_cards=capture_cards)
    try:
        receipt = _replay_game(game, env, require_terminal=require_terminal)
        captured = (
            json.loads(env._engine.card_capture_json()) if capture_cards else None
        )
        return receipt, captured
    finally:
        env.close()


def verify_record(
    record: GameRecord, *, failed: bool, reduction: Reduction | None = None
) -> tuple[ReplayReceipt, CapturedCards]:
    """Re-execute an in-memory record once, capturing cards and feeding `reduction`.

    `failed` says the runner voided the game; its prefix must still replay,
    but it need not end. Statistics admit only passing, complete, unfailed games.
    """
    counts = asdict(ReplayReceipt(games=1))
    (game,) = record.games
    walker = walk(record, capture_cards=True)
    if reduction is not None:
        reduction.start(walker.game.players)
    for decision in walker.run():
        annotation = (
            game.annotations[decision.index]
            if decision.index < len(game.annotations)
            else None
        )
        expected = (
            annotation.extra.get("evaluation") if annotation is not None else None
        )
        if (
            isinstance(expected, dict)
            and expected.get("actor") != decision.observation.agent.player_index
        ):
            counts["actor_mismatches"] += 1
        counts["decisions"] += 1
        if reduction is not None:
            reduction.decision(decision)
    stop = walker.stop
    assert stop is not None
    if stop.status == "diverged":
        counts["state_mismatches"] += 1
    complete = stop.status == "complete"
    if not complete and not failed:
        counts["missing_decisions"] += 1
    end = game.end
    if not failed and (
        end is None
        or complete != (end.status == "complete")
        or (complete and stop.winner != end.winner)
    ):
        counts["outcome_mismatches"] += 1
    receipt = ReplayReceipt(**counts)
    cards = walker.cards()
    if reduction is not None and receipt.passed and complete and not failed:
        reduction.end(stop, cards)
    return receipt, cards


def _replay_record(
    game: dict[str, Any],
    record: GameRecord,
    original: dict[str, Any],
    *,
    require_terminal: bool,
    capture_cards: bool,
    reduction: Reduction | None = None,
) -> tuple[ReplayReceipt, dict[str, Any] | None]:
    counts = asdict(ReplayReceipt(games=1))
    if evaluation_metadata(game) != record.context.get("evaluation"):
        counts["trace_mismatches"] += 1
    if "match_hypers" in game:
        seats = record.games[0].players
        for field, default in (("mana_payment", "manual"), ("mana_floats", "off")):
            recorded = tuple(getattr(seat, field) for seat in seats)
            if recorded != tuple(game["match_hypers"].get(field, (default, default))):
                counts["trace_mismatches"] += 1
    if game["decisions"] != original["decisions"]:
        counts["trace_mismatches"] += 1
    if game.get("game_trace_sha256") != original["game_trace_sha256"]:
        counts["trace_mismatches"] += 1
    walker = walk(record, capture_cards=capture_cards or reduction is not None)
    if reduction is not None:
        reduction.start(walker.game.players)

    def verify_frame(decision: RecordedDecision) -> None:
        expected = game["decisions"][decision.index]
        if {"frame_sha256", "chosen_offer", "action_space_kind"} & expected.keys():
            frame = recorded_viewer_frame(
                game, decision.observation, walker.env, decision.index
            )
            if (
                "frame_sha256" in expected
                and canonical_sha256(frame) != expected["frame_sha256"]
            ):
                counts["frame_mismatches"] += 1
            if frame["projection"]["opponent"].get("hand"):
                counts["private_exposures"] += 1
            if build_command(frame, decision.chosen) != expected["command"]:
                counts["command_mismatches"] += 1
            if (
                "chosen_offer" in expected
                and frame["offers"][decision.chosen] != expected["chosen_offer"]
            ) or (
                "action_space_kind" in expected
                and frame["action_space"] != expected["action_space_kind"]
            ):
                counts["offer_mismatches"] += 1

    for decision in walker.run(before=verify_frame):
        expected = game["decisions"][decision.index]
        actor = int(decision.observation.agent.player_index)
        if (
            actor != expected["actor"]
            or game["seat_players"][actor] != expected["player_id"]
        ):
            counts["actor_mismatches"] += 1
        counts["decisions"] += 1
        if reduction is not None:
            reduction.decision(decision)
    assert walker.stop is not None
    if walker.stop.status == "diverged":
        counts["state_mismatches"] += 1
    if (
        require_terminal
        and walker.stop.status != "complete"
        and not game.get("failure")
    ):
        counts["missing_decisions"] += 1
    if not game.get("failure") and (
        walker.stop.winner != game["winner"]
        or (walker.stop.status == "complete") != bool(game["terminated"])
    ):
        counts["outcome_mismatches"] += 1
    receipt = ReplayReceipt(**counts)
    cards = walker.cards() if capture_cards or reduction is not None else None
    # Audited statistics admit successful, complete games only. A verified
    # prefix or runner failure must not acquire ordinary win/loss eligibility.
    if (
        reduction is not None
        and receipt.passed
        and walker.stop.status == "complete"
        and not game.get("failure")
    ):
        assert cards is not None
        reduction.end(walker.stop, cards)
    captured = (
        cards.model_dump(mode="json", by_alias=True)
        if capture_cards and cards is not None
        else None
    )
    return receipt, captured


def _replay_game(
    game: dict[str, Any], env: Env, *, require_terminal: bool
) -> ReplayReceipt:
    """Validate once in the caller's environment, leaving it at the prefix end.

    Failure replay can then attempt the pending Command on this same checked
    state. The caller owns closing the environment, including on native errors.
    """
    counts = asdict(ReplayReceipt(games=1))
    unsigned_game = dict(game)
    stored_trace_sha256 = unsigned_game.pop("game_trace_sha256", None)
    if stored_trace_sha256 != canonical_sha256(unsigned_game):
        counts["trace_mismatches"] += 1
    initial_digest = env._engine.state_digest()
    if game.get("initial_state_digest", initial_digest) != initial_digest:
        counts["state_mismatches"] += 1
        return ReplayReceipt(**counts)
    done = False
    for revision, expected in enumerate(game["decisions"]):
        if done:
            counts["command_mismatches"] += 1
            break
        frame = recorded_viewer_frame(game, env.last_raw_obs, env._engine, revision)
        if canonical_sha256(frame) != expected["frame_sha256"]:
            counts["frame_mismatches"] += 1
        if frame["projection"]["opponent"].get("hand"):
            counts["private_exposures"] += 1
        actor = int(env.last_raw_obs.agent.player_index)
        if (
            actor != int(expected["actor"])
            or game["seat_players"][actor] != expected["player_id"]
        ):
            counts["actor_mismatches"] += 1
        if env._engine.state_digest() != expected["pre_state_digest"]:
            counts["state_mismatches"] += 1
        command = Command.model_validate(expected["command"])
        if canonical_sha256(expected["command"]) != expected.get("command_sha256"):
            counts["command_mismatches"] += 1
        offer_ids = {int(offer["id"]) for offer in frame["offers"]}
        if (
            command.match_id != frame["match_id"]
            or command.expected_revision != revision
            or command.prompt_id != frame["prompt"]["id"]
            or command.offer_id not in offer_ids
        ):
            counts["command_mismatches"] += 1
            break
        rebuilt_command = build_command(frame, int(command.offer_id))
        if rebuilt_command != expected["command"]:
            counts["command_mismatches"] += 1
        selected_offer = next(
            (offer for offer in frame["offers"] if offer["id"] == command.offer_id),
            None,
        )
        if (
            selected_offer is None
            or selected_offer != expected.get("chosen_offer")
            or frame["action_space"] != expected.get("action_space_kind")
        ):
            counts["offer_mismatches"] += 1
        _, _, terminated, truncated, _ = env.step(int(command.offer_id))
        done = bool(terminated or truncated)
        if env._engine.state_digest() != expected["post_state_digest"]:
            counts["state_mismatches"] += 1
        counts["decisions"] += 1
    failed = game.get("failure") is not None
    if require_terminal and not done and not failed:
        counts["missing_decisions"] += 1
    winner = env._engine.winner_index() if done else None
    if not failed and (
        winner != game["winner"]
        or bool(game.get("terminated")) != bool(done and not game.get("truncated"))
    ):
        counts["outcome_mismatches"] += 1
    return ReplayReceipt(**counts)


def apply_game_event(
    game: dict[str, Any] | None, kind: str, value: Any
) -> dict[str, Any]:
    """Project worker events identically in the live parent and journal reader.

    Event payloads are private wire data. Pending decisions become completed
    only on a decision event; phase events carry no game-state mutation.
    """
    if kind in {"game", "result", "settled"}:
        return value
    if game is None:
        raise ValueError("journal event precedes game setup")
    if kind == "decision":
        game.pop("pending_decision", None)
        game["decisions"].append(value)
    elif kind == "viewer_frame_version":
        game["viewer_frame_version"] = value
    elif kind == "initial":
        game["initial_state_digest"] = value
    elif kind == "identities":
        game["runtime_identities"] = value
    elif kind == "match":
        game["match_hypers"] = value
    elif kind == "observation":
        game["observation_hypers"] = value
    elif kind == "pending":
        game["pending_decision"] = value
    return game


def read_game_journal(path: Path) -> dict[str, Any]:
    """Recover acknowledged inputs even when the parent never published a trace.

    Torn JSON fails closed. An unobserved outcome is explicitly unknown, never a
    successful evaluation or a claim that the pending Command actually failed.
    """
    with path.open() as source:
        first = json.loads(source.readline())
    if isinstance(first, dict):
        record = read_record(path)
        return audit_view(
            record.model_dump(mode="json", by_alias=True), digest=record.sha256
        )
    game: dict[str, Any] | None = None
    with path.open() as stream:
        for line in stream:
            kind, value = json.loads(line)
            game = apply_game_event(game, kind, value)
    if game is None:
        raise ValueError("journal has no game setup")
    if game.get("pending_decision") is not None and game.get("failure") is None:
        game.update(failure="execution_outcome_unknown", winner=None, terminated=False)
    game["game_trace_sha256"] = canonical_sha256(game)
    return game


def replay_failure(game: dict[str, Any]) -> dict[str, Any]:
    """Replay a rejected offered Command without a policy or outcome credit.

    Run through the CLI for a process wall-time bound. The original trace remains
    immutable; passing the retained action after repair is diagnostic advancement.
    """
    if "record" in game:
        return replay_failure_inputs(GameRecord.model_validate(game["record"]))[0]
    pending = game.get("pending_decision")
    if pending is None or game.get("failure") is None:
        raise ValueError("game has no retained failed Command")
    agreement = ReplayAgreement(game["failure"])
    # Arena's historical error field combines class and message. Worker loss,
    # timeout and unknown journal outcomes supply no comparable native error.
    error_class, separator, message = game["failure"].partition(": ")
    retained_class = error_class if separator else None
    retained_message = message if separator else None
    env: Env | None = None
    try:
        env, _ = replay_environment(game)
        if not _replay_game(game, env, require_terminal=False).passed:
            agreement.matches_binding = False
            return {**asdict(agreement), "status": "prefix_mismatch"}
        frame = recorded_viewer_frame(
            game, env.last_raw_obs, env._engine, len(game["decisions"])
        )
        action = int(pending["command"]["offer_id"])
        offer = next((o for o in frame["offers"] if int(o["id"]) == action), None)
        if offer is None:
            agreement.matches_binding = False
            return {**asdict(agreement), "status": "pending_mismatch"}
        row = decision_row(env, frame, action)
        bindings = {
            key: row[key]
            for key in (
                "frame_sha256",
                "pre_state_digest",
                "chosen_offer",
                "command",
                "command_sha256",
            )
        }
        if any(
            pending[key] != value
            for key, value in bindings.items()
            if pending.get(key) is not None
        ):
            agreement.matches_binding = False
            return {**asdict(agreement), "status": "pending_mismatch"}
        if all(pending.get(key) is not None for key in bindings):
            agreement.matches_binding = True
        agreement.at_retained_failure = True
        _, _, terminated, truncated, _ = env.step(action)
        return {
            **asdict(agreement),
            "status": "completed"
            if terminated
            else "truncated"
            if truncated
            else "advanced",
        }
    except BaseException as error:
        if (
            not isinstance(error, managym.AgentError)
            and type(error).__name__ != "PanicException"
        ):
            raise
        agreement.matches_error = matches_retained_error(
            error, retained_class, retained_message
        )
        # The boundary flag records native execution, so a prefix rejection
        # cannot acquire pending-command status through shared error handling.
        result = {**asdict(agreement), "status": "prefix_failed", "error": str(error)}
        if agreement.at_retained_failure:
            result.update(
                status="failed",
                action_index=len(game["decisions"]),
                error_class=type(error).__name__,
            )
        return result
    finally:
        if env is not None:
            env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bounded policy-free arena failure replay"
    )
    parser.add_argument("trace", type=Path)
    parser.add_argument("--game", type=int, required=True, help="One-based game index")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--allow-changed-runtime", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.game < 1 or not 0 < args.seconds <= 300:
        parser.error("game must be positive and seconds in (0, 300]")
    if not args.worker:
        run_bounded_replay("manabot.sim.replay", args.seconds)
    games = (
        [read_game_journal(args.trace)]
        if args.trace.suffix == ".jsonl"
        else read_trace(args.trace)
    )
    if args.game > len(games):
        parser.error("game is beyond the end of the trace")
    game = games[args.game - 1]
    try:
        if "record" in game:
            require_replay_runtime(
                GameRecord.model_validate(game["record"]).identities,
                allow_changed_runtime=args.allow_changed_runtime,
                require_source=True,
            )
        else:
            require_replay_runtime(
                game["runtime_identities"],
                allow_changed_runtime=args.allow_changed_runtime,
            )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(replay_failure(game)))


if __name__ == "__main__":
    main()
