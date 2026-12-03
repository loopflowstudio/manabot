"""Directed casts for comparing two legal bindings of the same printed modes."""

from dataclasses import dataclass

from manabot.semantic.text_observation import capture_text_decision
import managym
from managym._managym import _scene as observe


def choices(env: managym.Env) -> list[str]:
    return [action.description for action in capture_text_decision(env).actions]


def choose(env: managym.Env, description: str) -> int:
    index = next(i for i, label in enumerate(choices(env)) if description in label)
    env.step(index)
    return index


def pay(env: managym.Env) -> None:
    if "Pay the offered cost" in choices(env):
        choose(env, "Pay the offered cost")


@dataclass(frozen=True)
class ModalSpell:
    name: str
    lands: tuple[str, ...]
    modes: tuple[int, int]


AZULA = ModalSpell("Azula Always Lies", ("Swamp",) * 2, (1, 2))
EPIPHANY = ModalSpell("Sublime Epiphany", ("Island",) * 6, (3, 4))


def announce(env: managym.Env, spell: ModalSpell) -> list[list[tuple[int, int]]]:
    """Advance to the first target and return the two offered instructions."""
    choose(env, spell.name)
    bullets = []
    for mode in spell.modes:
        scene = observe(env)
        index = choose(env, f"mode {mode}.")
        bullets.append(
            next(edge.literal for edge in scene.edges if edge.offered == index)
        )
    if any("Finish choosing modes" in label for label in choices(env)):
        choose(env, "Finish choosing modes")
    return bullets
