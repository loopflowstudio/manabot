"""Policy-free replay checks for evaluation games.

`verify_record` re-executes a `GameRecord` the vector runner kept, capturing its
cards and feeding an optional statistics reduction. `replay_games` verifies
historical Command traces (`record_actions`, `write_trace`, `read_trace`), the
envelope Academy still imports. Bounded failure replay of retained records is
`python -m managym.replay`.
"""

from __future__ import annotations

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
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.policy.game_input import GamePolicyInput, game_input
from manabot.scene.rows import SceneSpace
from manabot.sim.frames import (
    VIEWER_FRAME_VERSION,
    build_command,
    decision_row,
    recorded_viewer_frame,
)
from manabot.verify.games import INTERACTIVE_DECK
import managym
from managym.card_capture import CapturedCards
from managym.experience import Command
from managym.recording import GameInputs, GameRecord
from managym.replay import walk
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
    payload = b"".join(canonical_json(game) + b"\n" for game in games)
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
    """Read a Command trace; `GameRecord` files read through `managym.recording`."""
    body = path.read_bytes()
    if path.suffix == ".gz":
        body = gzip.decompress(body)
    rows = [json.loads(line) for line in body.splitlines()]
    if any(row.get("schema") == "managym-game-v1" for row in rows):
        raise ValueError(f"{path} holds game records, not a Command trace")
    return rows


def replay_environment(
    game: dict[str, Any],
    observation_space: ObservationSpace | GamePolicyInput | None = None,
    *,
    capture_cards: bool = False,
) -> tuple[Env, managym.Observation]:
    """Rebuild a Command trace's opening; the caller closes the environment."""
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
    completion. Callers retain the complete-game requirement by default.
    """
    counts = asdict(ReplayReceipt())
    for game in games:
        env, _ = replay_environment(game)
        try:
            receipt = _replay_game(game, env, require_terminal=require_terminal)
        finally:
            env.close()
        for name, count in asdict(receipt).items():
            counts[name] += count
    return ReplayReceipt(**counts)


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


def _replay_game(
    game: dict[str, Any], env: Env, *, require_terminal: bool
) -> ReplayReceipt:
    """Validate once in the caller's environment, leaving it at the prefix end."""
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
