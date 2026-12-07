"""Policy choices over the live native decisions reconstructed for Forge."""

from manabot.eval.forge.translate import Choose
from managym import Env, Heuristic, Observation


def heuristic_seat() -> Choose:
    # One heuristic per game. In particular, its combat plan spans every
    # one-creature step that translates to a single Forge declaration.
    heuristic = Heuristic()

    def choose(_env: Env, observation: Observation) -> int:
        return heuristic.select_action(observation)

    return choose
