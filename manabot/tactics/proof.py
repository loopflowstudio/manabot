"""Prove a timely game win by searching both seats' native decisions.

The hero needs one winning child and the villain needs one refutation. Each
position gets one node budget and transposition table across the reference
line, allowed prefixes, traps and cook check.
"""

from collections.abc import Iterator, Sequence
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
from managym import ActionEnum as ActionType

NODE_LIMIT = 200_000
ProofCode = Literal[
    "win_failed", "prefix_loses", "trap_wins", "unintended_line", "adversary_incomplete"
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


class NodeLimit(ValueError):
    """The decision search used its entire node budget."""


@dataclass(frozen=True)
class Resolved:
    """A searched decision's minimax value and its witness from that decision."""

    won: bool
    suffix: tuple[PlayedAction, ...]
    turn: int
    winner: int | None


@dataclass
class Search:
    """Node budget and transposition table shared by probes of one position's deal.

    Each visit counts against the budget, including table hits. The table is
    keyed by the native state digest, which covers every mutable match fact,
    the pending decision and its action space; the position's deadline is
    fixed for a search, so a stored value holds wherever the state recurs.
    """

    limit: int = NODE_LIMIT
    nodes: int = 0
    table: dict[str, Resolved] = field(default_factory=dict)

    def visit(self) -> None:
        if self.nodes >= self.limit:
            raise NodeLimit(f"adversary exceeded {self.limit:,} search nodes")
        self.nodes += 1


def children(play: Play) -> Iterator[Play]:
    for index in range(len(play.obs.action_space.actions)):
        yield commit(play.fork(), index)


def adversary(start: Play, position: Position, search: Search) -> Outcome:
    """Return a minimax result and one native variation witnessing it."""
    # Iterators keep only the active ancestry when payment and target prompts
    # have many offers, and avoid relying on the Python recursion limit.
    parents: list[tuple[bool, Iterator[Play], str, int]] = []
    play = start
    while True:
        search.visit()
        key = play.env.state_digest()
        if (known := search.table.get(key)) is not None:
            outcome = Outcome(
                known.won, (*play.line, *known.suffix), known.turn, known.winner
            )
        elif not finished(play, position):
            replies = children(play)
            hero = play.obs.agent.player_index == HERO
            parents.append((hero, replies, key, len(play.line)))
            child = next(replies, None)
            if child is None:
                raise PositionError("live position has no legal actions")
            play = child
            continue
        else:
            outcome = Outcome(
                solved(play, position),
                play.line,
                play.obs.turn.turn_number,
                play.env.winner_index() if play.obs.game_over else None,
            )
        while parents:
            prefers_win, replies, key, depth = parents[-1]
            if outcome.won != prefers_win:
                sibling = next(replies, None)
                if sibling is not None:
                    play = sibling
                    break
            # A preferred child or the last refuted sibling settles the node.
            search.table[key] = Resolved(
                outcome.won, outcome.line[depth:], outcome.turn, outcome.winner
            )
            parents.pop()
        else:
            return outcome


# ---------------------------------------------------------------------------
# Scoring villain


Moves = tuple[int, ...]


def path(line: Sequence[PlayedAction]) -> Moves:
    return tuple(action.index for action in line)


def passive_hero(obs: managym.Observation) -> int:
    """Attack with every creature and pass; never cast, activate or play a land."""
    actions = obs.action_space.actions
    for wanted in (
        lambda a: a.action_type == ActionType.DECLARE_ATTACKER and a.declared is True,
        lambda a: a.action_type == ActionType.PRIORITY_PASS_PRIORITY,
        lambda a: a.action_type == ActionType.DECLINE_CHOICE or a.declared is False,
    ):
        for index, action in enumerate(actions):
            if wanted(action):
                return index
    return 0


def passive_rollout(play: Play, position: Position, search: Search) -> Play:
    """Play a passive hero against the native heuristic villain to the deadline."""
    heuristic = managym.Heuristic()
    while not finished(play, position):
        search.visit()
        choose = (
            passive_hero
            if play.obs.agent.player_index == HERO
            else heuristic.select_action
        )
        play = commit(play, choose(play.obs))
    return play


def villain_reply(
    play: Play, position: Position, search: Search, plans: list[Moves]
) -> int:
    """Choose the scoring villain's reply, appending to `plans` the lines it adopts.

    `plans` starts with the authored win. On a plan the villain plays its next
    move, so a hero on the reference line meets the authored threat without a
    search. Off every plan, a hero without a forced win meets the proved
    refutation, kept as a plan. A hero who still wins meets the first reply
    under which a hero that only attacks and passes misses the deadline, so a
    solve has to answer the threat; failing that, the native heuristic replies.
    """
    here = path(play.line)
    depth = len(here)
    for plan in plans:
        if len(plan) > depth and plan[:depth] == here:
            return plan[depth]
    outcome = adversary(play, position, search)
    if not outcome.won:
        plans.append(path(outcome.line))
        return outcome.line[depth].index
    for index in range(len(play.obs.action_space.actions)):
        rollout = passive_rollout(commit(play.fork(), index), position, search)
        if not solved(rollout, position):
            plans.append(path(rollout.line))
            return index
    return managym.Heuristic().select_action(play.obs)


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
    search: Search,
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
                outcome = adversary(commit(play.fork(), index), position, search)
                if outcome.won:
                    return outcome
        for index, tails in reversed(branches.items()):
            if all(tails):
                pending.append((commit(play.fork(), index), tails))
    return None


def prove(
    position: Position,
    seed: int,
    *,
    setup: managym.GameSetup | None = None,
    node_limit: int = NODE_LIMIT,
) -> Proof:
    root = build_position(
        position, seed, setup if setup is not None else matchup(position)
    )
    win = play_line(root.fork(), position, position.win)
    if not solved(win, position):
        return Proof(seed, win.line, 0, (ProofFailure("win_failed", win.line),))

    prefixes = [tested_prefix(win.line, position.tactic_steps)]
    allowed_plays: list[Play] = []
    for line in position.allow_prefixes:
        allowed = play_line(root.fork(), position, line)
        if (
            allowed.line[-1].seat != HERO
            or sum(a.seat == HERO for a in allowed.line) > position.tactic_steps
        ):
            raise PositionError(
                "allowed prefixes must end with a hero choice within tactic_steps"
            )
        prefixes.append(allowed.line)
        allowed_plays.append(allowed)

    search = Search(node_limit)
    failures: list[ProofFailure] = []
    refutations: dict[int, Outcome] = {}
    try:
        # Check the reference plays, including after villain branches. A
        # cooperative terminal variation alone does not certify a solution.
        reference = root.fork()
        for action in win.line:
            reference = commit(reference, action.index)
            if action.seat == HERO:
                outcome = adversary(reference, position, search)
                if not outcome.won:
                    return Proof(
                        seed,
                        win.line,
                        search.nodes,
                        (ProofFailure("win_failed", outcome.line),),
                    )

        # An allowed prefix is an alternative solution, so it must also win.
        for allowed in allowed_plays:
            outcome = adversary(allowed, position, search)
            if not outcome.won:
                failures.append(ProofFailure("prefix_loses", outcome.line))

        for i, trap in enumerate(position.traps):
            trapped = play_line(root.fork(), position, trap)
            if trapped.line[-1].seat != HERO:
                raise PositionError("each trap must end with the tested hero choice")
            outcome = adversary(trapped, position, search)
            if outcome.won:
                failures.append(ProofFailure("trap_wins", outcome.line, trap=i))
            else:
                refutations[i] = outcome
        if (outcome := cook(root, position, search, prefixes)) is not None:
            failures.append(ProofFailure("unintended_line", outcome.line))
    except NodeLimit:
        failures.append(ProofFailure("adversary_incomplete"))
    return Proof(seed, win.line, search.nodes, tuple(failures), refutations)
