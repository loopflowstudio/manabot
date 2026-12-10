"""The game-side player contract, independent of inference and orchestration."""

from collections.abc import Callable
from typing import Protocol

from manabot.env.env import Env
from manabot.infra.config import MatchConfig
from manabot.policy.game_input import PolicySpace
import managym

type GameChoice = Callable[[Env, managym.Observation, int], int]


class GamePlayer(Protocol):
    @property
    def space(self) -> PolicySpace | None: ...

    def admit(self, match: MatchConfig) -> None: ...

    def open_game(self, seed: int) -> GameChoice: ...
