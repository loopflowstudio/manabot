"""Prove a timely game win by searching both seats' native decisions.

The hero needs one winning child and the villain needs one refutation. Each
position gets one node budget across the reference line, traps, and cook check.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

from manabot.tactics.choices import HERO, PlayedAction, PositionError
from manabot.tactics.play import (
    Play,
    build_position,
    commit,
    finished,
    matchup,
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
class Outcome:
    """A representative terminal or deadline variation of a minimax result."""

    won: bool
    line: tuple[PlayedAction, ...]
    turn: int
    winner: int | None


@dataclass(frozen=True)
class Proof:
    seed: int
    win: tuple[PlayedAction, ...]
    nodes: int
    failures: tuple[ProofFailure, ...]
    refutations: dict[int, Outcome] = field(default_factory=dict)


@dataclass(frozen=True)
class DrawProbe:
    # None means the probe exhausted its budget.
    draws_possible: bool | None
    nodes: int


class NodeLimit(ValueError):
    """The decision search used its entire node budget."""


@dataclass
class NodeBudget:
    """Count searched native decision boundaries and lend part of the allowance."""

    limit: int = NODE_LIMIT
    used: int = field(default=0, init=False)

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def visit(self) -> None:
        if self.remaining <= 0:
            raise NodeLimit(f"adversary exceeded {self.limit:,} search nodes")
        self.used += 1

    @contextmanager
    def reserve(self, limit: int) -> Iterator["NodeBudget"]:
        """Lend part of the remaining allowance and charge only spent nodes."""
        child = NodeBudget(min(limit, self.remaining))
        try:
            yield child
        finally:
            self.used += child.used


def children(play: Play, position: Position) -> Iterator[Play]:
    for index in range(len(play.obs.action_space.actions)):
        yield commit(play.fork(), index, position)


def adversary(start: Play, position: Position, budget: NodeBudget) -> Outcome:
    """Return a minimax result and one native variation witnessing it."""
    # Iterators keep only the active ancestry when payment and target prompts
    # have many offers, and avoid relying on the Python recursion limit.
    parents: list[tuple[bool, Iterator[Play]]] = []
    play = start
    while True:
        budget.visit()
        if not finished(play, position):
            replies = children(play, position)
            parents.append((play.obs.agent.player_index == HERO, replies))
            child = next(replies, None)
            if child is None:
                raise PositionError("live position has no legal actions")
            play = child
            continue

        outcome = Outcome(
            solved(play, position),
            play.line,
            play.obs.turn.turn_number,
            play.env.winner_index() if play.obs.game_over else None,
        )
        while parents:
            prefers_win, replies = parents[-1]
            if outcome.won != prefers_win:
                sibling = next(replies, None)
                if sibling is not None:
                    play = sibling
                    break
            parents.pop()
        else:
            return outcome


def refuting_action(play: Play, position: Position, budget: NodeBudget) -> int:
    """Choose the first villain reply that prevents a timely win, if any."""
    outcome = adversary(play, position, budget)
    return 0 if outcome.won else outcome.line[len(play.line)].index


def tested_prefix(
    line: tuple[PlayedAction, ...], hero_steps: int
) -> tuple[PlayedAction, ...]:
    for end, action in enumerate(line, 1):
        hero_steps -= action.seat == HERO
        if hero_steps == 0:
            return line[:end]
    raise PositionError("win must cover the tested hero choices")


def cook(
    root: Play,
    position: Position,
    budget: NodeBudget,
    prefixes: Sequence[tuple[PlayedAction, ...]],
) -> Outcome | None:
    """Find a winning departure at a hero decision on an authored prefix.

    A villain reply cannot itself be a cook. A reply absent from the
    authored paths calls for a hero continuation chosen by the proof.
    A completed allowed prefix exempts every continuation at that boundary.
    """
    pending = [(root, prefixes)]
    while pending:
        play, remaining = pending.pop()
        if any(not line for line in remaining):
            continue
        branches: dict[int, list[tuple[PlayedAction, ...]]] = {}
        for line in remaining:
            branches.setdefault(line[0].index, []).append(line[1:])
        if play.obs.agent.player_index == HERO:
            for index in range(len(play.obs.action_space.actions)):
                if index in branches:
                    continue
                outcome = adversary(
                    commit(play.fork(), index, position), position, budget
                )
                if outcome.won:
                    return outcome
        for index, tails in reversed(branches.items()):
            if all(tails):
                pending.append((commit(play.fork(), index, position), tails))
    return None


def prove(
    position: Position,
    seed: int,
    *,
    setup: managym.GameSetup | None = None,
    node_limit: int = NODE_LIMIT,
    budget: NodeBudget | None = None,
) -> Proof:
    root = build_position(
        position, seed, setup if setup is not None else matchup(position)
    )
    win = play_line(root.fork(), position, position.win)
    if not solved(win, position):
        return Proof(seed, win.line, 0, (ProofFailure("win_failed", win.line),))

    prefixes = [tested_prefix(win.line, position.tactic_steps)]
    for line in position.allow_prefixes:
        allowed = play_line(root.fork(), position, line).line
        if (
            allowed[-1].seat != HERO
            or sum(a.seat == HERO for a in allowed) > position.tactic_steps
        ):
            raise PositionError(
                "allowed prefixes must end with a hero choice within tactic_steps"
            )
        prefixes.append(allowed)

    budget = budget if budget is not None else NodeBudget(node_limit)
    start = budget.used
    failures: list[ProofFailure] = []
    refutations: dict[int, Outcome] = {}
    try:
        # The recorded suffix already wins when the villain stays on the
        # reference. At the first different reply the hero can adapt.
        reference = root.fork()
        for action in win.line:
            if action.seat != HERO:
                for index in range(len(reference.obs.action_space.actions)):
                    if index == action.index:
                        continue
                    outcome = adversary(
                        commit(reference.fork(), index, position), position, budget
                    )
                    if not outcome.won:
                        return Proof(
                            seed,
                            win.line,
                            budget.used - start,
                            (ProofFailure("win_failed", outcome.line),),
                        )
            reference = commit(reference, action.index, position)

        for i, trap in enumerate(position.traps):
            trapped = play_line(root.fork(), position, trap)
            if trapped.line[-1].seat != HERO:
                raise PositionError("each trap must end with the tested hero choice")
            outcome = adversary(trapped, position, budget)
            if outcome.won:
                failures.append(ProofFailure("trap_wins", outcome.line, trap=i))
            else:
                refutations[i] = outcome
        if (outcome := cook(root, position, budget, prefixes)) is not None:
            failures.append(ProofFailure("unintended_line", outcome.line))
    except NodeLimit:
        failures.append(ProofFailure("adversary_incomplete"))
    return Proof(seed, win.line, budget.used - start, tuple(failures), refutations)


def probe_draws(
    position: Position, seed: int, setup: managym.GameSetup, budget: NodeBudget
) -> DrawProbe:
    """Look for a draw before the deadline along either seat's legal choices."""
    start = budget.used
    if not budget.remaining:
        return DrawProbe(None, 0)
    root = build_position(position, seed, setup, track_draws=True)
    stack = [iter((root,))]
    try:
        while stack:
            play = next(stack[-1], None)
            if play is None:
                stack.pop()
                continue
            budget.visit()
            if play.drew:
                return DrawProbe(True, budget.used - start)
            if not finished(play, position):
                stack.append(children(play, position))
    except NodeLimit:
        return DrawProbe(None, budget.used - start)
    return DrawProbe(False, budget.used - start)
