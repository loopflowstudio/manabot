"""Admit a policy once and seat it on native decisions in either referee."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from manabot.env.match import Match
from manabot.eval.agent_loader import EvalTarget, select_device
from manabot.eval.agents import Sampler, local_checkpoint_ref, policy_cache
from manabot.eval.forge.protocol import GameRequest
from manabot.eval.forge.translate import Choose
from manabot.infra.config import MatchConfig
from manabot.policy.game_input import decision_settings, game_input
from manabot.sim.heuristic import HEURISTIC_VERSION
from managym import WORLD_SETUP, Env, GameSetup, Heuristic, Observation, PlayerConfig
from managym.disclosure import DecklistDisclosure

type NativeChoice = Callable[[Env, Observation, int], int]


def heuristic_seat() -> Choose:
    # One heuristic per game. In particular, its combat plan spans every
    # one-creature step that translates to a single Forge declaration.
    heuristic = Heuristic()

    def choose(_env: Env, observation: Observation) -> int:
        return heuristic.select_action(observation)

    return choose


@dataclass(frozen=True)
class EvaluationSeat:
    decklists: DecklistDisclosure = "closed"
    sampler: Sampler | None = None
    device: EvalTarget | None = None

    def open_game(self) -> NativeChoice:
        if self.sampler is not None:
            return self.sampler.choose_native
        heuristic = heuristic_seat()

        def choose(env: Env, observation: Observation, seed: int) -> int:
            return heuristic(env, observation)

        return choose

    def env(self, seed: int) -> Env:
        if self.sampler is None:
            return Env(seed)
        inputs = game_input(self.sampler.space, seat_mana=True)
        return Env(
            seed,
            decision_memory=inputs.decision_memory,
            decision_memory_include_own=inputs.decision_memory_include_own,
        )

    def setup(self, request: GameRequest, *, control: bool) -> GameSetup:
        sampler = self.sampler
        world = (
            WORLD_SETUP
            if sampler and "world_digest" in sampler.policy.inputs.world_binding
            else None
        )
        first, second = (
            PlayerConfig(str(i), {card.name: card.count for card in deck}, world=world)
            for i, deck in enumerate(request.decks)
        )
        settings = decision_settings(sampler.space) if sampler else None
        candidate = settings.mana_payment if settings else "auto"
        floats = settings.mana_floats if settings else "off"
        opponent = "manual" if control else "auto"
        config = MatchConfig.from_players(
            first,
            second,
            decklists=self.decklists,
            mana_payment=(candidate, opponent)
            if request.seat == 0
            else (opponent, candidate),
            mana_floats=(floats, "off") if request.seat == 0 else ("off", floats),
        )
        if sampler:
            sampler.admit(config)
        return Match(config).to_rust()

    def receipt(self) -> dict[str, str | bool | None]:
        sampler = self.sampler
        settings = decision_settings(sampler.space) if sampler else None
        return {
            "decklists": self.decklists,
            "mana_payment": settings.mana_payment if settings else "auto",
            "mana_floats": settings.mana_floats if settings else "off",
            "heuristic_version": None if sampler else HEURISTIC_VERSION,
            "checkpoint_sha256": sampler.policy.inputs.sha256 if sampler else None,
            "device": self.device,
            "precision": sampler.policy.key[1] if sampler else None,
            "compiled": sampler.policy.execution.compiled if sampler else None,
            "sampling": ("deterministic" if sampler.deterministic else "seeded-pcg64")
            if sampler
            else None,
        }


def checkpoint_seat(
    path: Path, *, deterministic: bool, decklists: DecklistDisclosure
) -> EvaluationSeat:
    ref = local_checkpoint_ref(path)
    device = select_device(checkpoints=(ref.path,))
    # Forge's socket deadline also applies to the first decision of a cold worker.
    policy = policy_cache(device, capacity=1, compiled=False).forward(ref, "float32")
    sampler = Sampler(
        ref.key, policy, deterministic=deterministic, allow_deck_repetition=True
    )
    return EvaluationSeat(decklists, sampler, device)
