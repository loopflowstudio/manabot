"""Check a reference win and search for trap escapes and unintended lines."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

from manabot.tactics.choices import HERO, PlayedAction, PositionError
from manabot.tactics.play import (
    Play,
    build_position,
    continuation,
    finish,
    finished,
    matchup,
    play_hero_action,
    play_line,
    solved,
)
from manabot.tactics.position import Position
import managym

NODE_LIMIT = 200_000
ProofCode = Literal[
    "win_failed", "trap_wins", "unintended_line", "adversary_incomplete"
]


@dataclass(frozen=True)
class ProofFailure:
    code: ProofCode
    line: tuple[PlayedAction, ...] = ()
    trap: int | None = None


@dataclass(frozen=True)
class Proof:
    seed: int
    win: tuple[PlayedAction, ...]
    nodes: int
    failures: tuple[ProofFailure, ...]


@dataclass(frozen=True)
class DrawProbe:
    # None means the probe exhausted its budget.
    draws_possible: bool | None
    nodes: int


class NodeLimit(ValueError):
    """The adversary has not exhausted the legal continuations."""


@dataclass
class NodeBudget:
    """Count expanded nodes, including work spent before an error."""

    limit: int
    used: int = field(default=0, init=False)

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def visit(self) -> None:
        if self.remaining <= 0:
            raise NodeLimit(self.limit)
        self.used += 1

    @contextmanager
    def reserve(self, limit: int) -> Iterator["NodeBudget"]:
        """Lend part of the remaining allowance and charge only spent nodes."""
        child = NodeBudget(min(limit, self.remaining))
        try:
            yield child
        finally:
            self.used += child.used


def adversary(
    start: Play,
    position: Position,
    budget: NodeBudget,
    allowed: tuple[tuple[int, ...], ...] = (),
    *,
    find_draw: bool = False,
) -> tuple[PlayedAction, ...] | None:
    """Find a passing line outside allowed prefixes, or exhaust the tree."""

    def children(
        play: Play, prefixes: tuple[tuple[int, ...], ...]
    ) -> Iterator[tuple[Play, tuple[tuple[int, ...], ...]]]:
        for index in range(len(play.obs.action_space.actions)):
            remaining = tuple(prefix[1:] for prefix in prefixes if prefix[0] == index)
            if () in remaining:
                continue
            budget.visit()
            yield play_hero_action(play.fork(), index, position), remaining

    # Keep only the current ancestry, even for wide payment/target prompts.
    budget.visit()
    stack = [iter(((start, allowed),))]
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        play, prefixes = node
        if find_draw and play.drew:
            return play.line
        if finished(play, position):
            if not find_draw and not prefixes and solved(play, position):
                return play.line
        else:
            stack.append(children(play, prefixes))
    return None


def hero_choices(line: tuple[PlayedAction, ...]) -> tuple[int, ...]:
    return tuple(action.index for action in line if action.seat == HERO)


def prove(
    position: Position,
    seed: int,
    *,
    setup: managym.GameSetup | None = None,
    budget: NodeBudget | None = None,
) -> Proof:
    """Check the reference win, traps, and wins outside the allowed openings."""
    if budget is None:
        budget = NodeBudget(NODE_LIMIT)
    start = budget.used
    root = build_position(
        position, seed, setup if setup is not None else matchup(position)
    )
    scripted = play_line(root.fork(), position, position.win)
    win = finish(scripted, position, continuation(position.win_then))
    if not solved(win, position):
        return Proof(seed, win.line, 0, (ProofFailure("win_failed", win.line),))
    if win.villain_choices < len(position.villain.script):
        raise PositionError(f"{position.key}: win ended before the villain script")

    prefixes = [hero_choices(scripted.line)[: position.tactic_steps]]
    for line in position.allow_prefixes:
        play = play_line(root.fork(), position, line)
        prefixes.append(hero_choices(play.line))

    failures: list[ProofFailure] = []
    try:
        for i, trap in enumerate(position.traps):
            trapped = play_line(root.fork(), position, trap)
            witness = adversary(trapped, position, budget)
            if witness is not None:
                failures.append(ProofFailure("trap_wins", witness, trap=i))
        witness = adversary(root, position, budget, tuple(prefixes))
        if witness is not None:
            failures.append(ProofFailure("unintended_line", witness))
    except NodeLimit:
        failures.append(ProofFailure("adversary_incomplete"))
    return Proof(seed, win.line, budget.used - start, tuple(failures))


def probe_draws(
    position: Position, seed: int, setup: managym.GameSetup, budget: NodeBudget
) -> DrawProbe:
    """Look for a draw along any hero opening under the configured opponent."""
    start = budget.used
    draws_possible = None
    if budget.remaining:
        root = build_position(position, seed, setup, track_draws=True)
        try:
            draws_possible = (
                adversary(root, position, budget, find_draw=True) is not None
            )
        except NodeLimit:
            pass
    return DrawProbe(draws_possible, budget.used - start)
