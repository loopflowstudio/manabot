"""One scalar game of registered search and code players into an in-memory record.

Search players (PUCT, local update) are not vector-runner seats. Their tests
play one native game here under `ScalarCapture` and verify the record with
`manabot.sim.replay.verify_record`, the check every evaluation game passes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from manabot.backends.torch.checkpoint import BACKEND as TORCH_BACKEND
from manabot.env.env import Env
from manabot.env.failures import ScalarCapture
from manabot.env.match import Match, Reward
from manabot.infra.config import MatchConfig, RewardConfig
from manabot.policy.game_input import game_input
from manabot.sim.guidance import build_registered_player
from manabot.sim.players import CODE_PLAYER_KINDS, build_code_player
from manabot.sim.registration import PlayerRegistration
from manabot.sim.search.local_update import LocalUpdatePlayer
from manabot.sim.search.puct import DeterminizedPuctPlayer
from managym.decision import Command, DecisionFrame
from managym.recording import GameRecord


@dataclass(frozen=True)
class RegisteredGame:
    record: GameRecord
    # Local-update receipts by decision, in play order.
    receipts: tuple[Any, ...]


def play_registered(
    registrations: Sequence[PlayerRegistration],
    checkpoint: str,
    match: MatchConfig,
    *,
    deal_seed: int,
    player_seed: int,
    max_commands: int = 1000,
) -> RegisteredGame:
    """Play seats in `registrations` order; checkpoint players read `checkpoint`."""
    players: list[Any] = []
    spaces = []
    for registration in registrations:
        if registration.player_spec["kind"] in CODE_PLAYER_KINDS:
            players.append(build_code_player(registration, seed=player_seed))
            continue
        player, space = build_registered_player(
            registration,
            seed=player_seed,
            checkpoint_path=checkpoint,
            backend=TORCH_BACKEND,
        )
        players.append(player)
        spaces.append(space)
    space = game_input(*spaces, seat_mana=False)
    capture = ScalarCapture(
        deal_seed,
        decision_memory=space.decision_memory,
        decision_memory_include_own=space.decision_memory_include_own,
        record_in_memory=True,
    )
    env = Env(
        Match(match.model_copy(update={"hero": "seat-0", "villain": "seat-1"})),
        space,
        Reward(RewardConfig()),
        seed=deal_seed,
        capture=capture,
    )
    receipts = []
    try:
        obs, _ = env.reset(seed=deal_seed)
        for seat, player in enumerate(players):
            if isinstance(player, (LocalUpdatePlayer, DeterminizedPuctPlayer)):
                player.start_game(env, seat)
        observers = [p for p in players if isinstance(p, LocalUpdatePlayer)]
        for _ in range(max_commands):
            actor = int(env.last_raw_obs.agent.player_index)
            player = players[actor]
            if registrations[actor].runner_kind == "checkpoint":
                # Checkpoint-guided search draws from the backend's generator.
                TORCH_BACKEND.seed(player_seed)
            action = int(player.act(env, obs))
            if isinstance(player, LocalUpdatePlayer) and player.last_receipt:
                receipts.append(player.last_receipt)
            if observers:
                for observer in observers:
                    observer.prepare_step(env, actor, action)
                frame = DecisionFrame.from_json(
                    env._engine.semantic_decision_frame_json()
                )
                command = Command(
                    "fixture", frame.revision, int(frame.offers[action]["id"])
                )
                obs, _, terminated, truncated, _, transition = env.step_semantic(
                    command
                )
                for observer in observers:
                    observer.observe_step(env, actor, transition)
            else:
                obs, _, terminated, truncated, _ = env.step(action)
            assert not truncated
            if terminated:
                break
        else:
            raise AssertionError("fixture game exceeded its command cap")
    finally:
        env.close(reason="terminal")
    return RegisteredGame(capture.snapshot(), tuple(receipts))
