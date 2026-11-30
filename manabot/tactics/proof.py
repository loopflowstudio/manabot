"""Check a reference win and search for trap escapes and unintended lines."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import count
from typing import Literal

from manabot.tactics.choices import HERO, PlayedAction, PositionError
from manabot.tactics.play import (
    Play,
    build_position,
    commit,
    continuation,
    finish,
    finished,
    matchup,
    play_line,
    settle_villain,
    solved,
)
from manabot.tactics.position import Position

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


class NodeLimit(ValueError):
    """The adversary has not exhausted the legal continuations."""


def adversary(
    start: Play,
    position: Position,
    nodes: Iterator[int],
    limit: int,
    allowed: tuple[tuple[int, ...], ...] = (),
) -> tuple[PlayedAction, ...] | None:
    """Find a passing line outside allowed prefixes, or exhaust the tree."""

    def children(
        play: Play, prefixes: tuple[tuple[int, ...], ...]
    ) -> Iterator[tuple[Play, tuple[tuple[int, ...], ...]]]:
        for index in range(len(play.obs.action_space.actions)):
            remaining = tuple(prefix[1:] for prefix in prefixes if prefix[0] == index)
            if () in remaining:
                continue
            branch = replace(play, env=play.env.clone_env())
            yield settle_villain(commit(branch, index, position), position), remaining

    # Keep only the current ancestry, even for wide payment/target prompts.
    stack = [iter(((start, allowed),))]
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        if next(nodes) > limit:
            raise NodeLimit(limit)
        play, prefixes = node
        if finished(play, position):
            if not prefixes and solved(play, position):
                return play.line
        else:
            stack.append(children(play, prefixes))
    return None


def hero_choices(line: tuple[PlayedAction, ...]) -> tuple[int, ...]:
    return tuple(action.index for action in line if action.seat == HERO)


def prove(position: Position, seed: int, *, node_limit: int = NODE_LIMIT) -> Proof:
    """Use one node budget for all searches of a deal."""
    root = build_position(position, seed, matchup(position))
    scripted = play_line(
        replace(root, env=root.env.clone_env()), position, position.win
    )
    win = finish(scripted, position, continuation(position.win_then))
    if not solved(win, position):
        return Proof(seed, win.line, 0, (ProofFailure("win_failed", win.line),))
    if win.villain_choices < len(position.villain.script):
        raise PositionError(f"{position.key}: win ended before the villain script")

    prefixes = [hero_choices(scripted.line)[: position.tactic_steps]]
    for line in position.allow_prefixes:
        play = play_line(replace(root, env=root.env.clone_env()), position, line)
        prefixes.append(hero_choices(play.line))

    nodes = count(1)
    failures: list[ProofFailure] = []
    try:
        for i, trap in enumerate(position.traps):
            trapped = play_line(replace(root, env=root.env.clone_env()), position, trap)
            witness = adversary(trapped, position, nodes, node_limit)
            if witness is not None:
                failures.append(ProofFailure("trap_wins", witness, trap=i))
        witness = adversary(root, position, nodes, node_limit, tuple(prefixes))
        if witness is not None:
            failures.append(ProofFailure("unintended_line", witness))
    except NodeLimit:
        failures.append(ProofFailure("adversary_incomplete"))
        return Proof(seed, win.line, node_limit, tuple(failures))
    return Proof(seed, win.line, next(nodes) - 1, tuple(failures))
