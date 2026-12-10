"""Search native decisions for a forced win or a villain refutation.

`adversary` searches a known world. Across hidden hands, `refute` expands
every villain reply and requires one hero choice per indistinguishable view.
Both draw on the same position's node budget and cache.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace

from manabot.tactics.choices import HERO, PlayedAction, PositionError
from manabot.tactics.play import Play, branch, commit, finished, hero_view_key, solved
from manabot.tactics.position import Hand, Position

NODE_LIMIT = 200_000


@dataclass(frozen=True)
class Outcome:
    """A minimax result and a terminal or deadline variation witnessing it.

    The transposition table stores the variation's suffix from the stored
    decision; `adversary` returns it from the searched start.
    """

    won: bool
    line: tuple[PlayedAction, ...]
    turn: int
    winner: int | None


@dataclass(frozen=True)
class Refutation:
    """Why the hero loses: a losing world's line, and villain's replies reaching it.

    `replies` maps each world to the villain action indices, from the state
    handed to `refute`, that reach the losing hero view. A world absent from
    it is not needed for the refutation. A table hit can return the line of
    another route to the same belief.
    """

    hand: Hand
    outcome: Outcome
    replies: dict[Hand, tuple[int, ...]]


class NodeLimit(ValueError):
    """The decision search used its entire node budget."""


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
    table: dict[str, Outcome] = field(default_factory=dict)
    beliefs: dict[tuple[str, tuple[tuple[Hand, str], ...]], Refutation | None] = field(
        default_factory=dict
    )
    """Belief results keyed by hero view and the members' world and state digests."""

    def visit(self) -> None:
        if self.nodes >= self.limit:
            raise NodeLimit(f"adversary exceeded {self.limit:,} search nodes")
        self.nodes += 1


def children(play: Play) -> Iterator[Play]:
    for index in range(len(play.obs.action_space.actions)):
        yield commit(play.fork(), index)


def terminal_outcome(play: Play, position: Position) -> Outcome:
    return Outcome(
        solved(play, position),
        play.line,
        play.obs.turn.turn_number,
        play.env.winner_index() if play.obs.game_over else None,
    )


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
            outcome = replace(known, line=(*play.line, *known.line))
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
            outcome = terminal_outcome(play, position)
        while parents:
            prefers_win, replies, key, depth = parents[-1]
            if outcome.won != prefers_win:
                sibling = next(replies, None)
                if sibling is not None:
                    play = sibling
                    break
            # A preferred child or the last refuted sibling settles the node.
            search.table[key] = replace(outcome, line=outcome.line[depth:])
            parents.pop()
        else:
            return outcome


def expand(
    members: Sequence[Play], position: Position, search: Search, *, events: bool
) -> Iterator[tuple[Play, tuple[int, ...], str | None]]:
    """Every villain-only continuation of each member to a hero decision or the end.

    Yields reached states in depth-first native order with the villain indices
    and the hero view key (None at the end). A digest alone can merge distinct
    event histories at the same hero decision.
    """
    seen: set[tuple[Hand, str, str | None]] = set()
    pending = [(play, ()) for play in reversed(members)]
    while pending:
        play, path = pending.pop()
        search.visit()
        ended = finished(play, position)
        hero = play.obs.agent.player_index == HERO
        view = hero_view_key(play.obs, events=events) if hero and not ended else None
        key = (play.root_hand, play.env.state_digest(), view)
        if key in seen:
            continue
        seen.add(key)
        if ended or hero:
            yield play, path, view
            continue
        for index in reversed(range(len(play.obs.action_space.actions))):
            pending.append((commit(play.fork(), index), (*path, index)))


def refute(
    members: Sequence[Play],
    position: Position,
    search: Search,
    *,
    events: bool = False,
) -> Refutation | None:
    """Return villain's refutation of the members' states, or None if the hero wins.

    The members are what the hero cannot tell apart after its last action.
    Villain replies in every world are expanded to the next hero decision;
    the reached states are grouped by hero view, and each group must win.
    """
    if len(members) == 1:
        member = members[0]
        outcome = adversary(member, position, search)
        if outcome.won:
            return None
        indices = []
        for action in outcome.line[len(member.line) :]:
            if action.seat == HERO:
                break
            indices.append(action.index)
        return Refutation(member.root_hand, outcome, {member.root_hand: tuple(indices)})

    groups: dict[str, list[tuple[Play, tuple[int, ...]]]] = {}
    for play, path, view in expand(members, position, search, events=events):
        if view is None:
            if not solved(play, position):
                return Refutation(
                    play.root_hand,
                    terminal_outcome(play, position),
                    {play.root_hand: path},
                )
            continue
        groups.setdefault(view, []).append((play, path))
    for view, group in groups.items():
        lost = belief_refutation(
            [member for member, _ in group], position, search, view, events=events
        )
        if lost is not None:
            replies: dict[Hand, tuple[int, ...]] = {}
            for member, path in group:
                replies.setdefault(member.root_hand, path)
            return replace(lost, replies=replies)
    return None


def belief_refutation(
    members: Sequence[Play],
    position: Position,
    search: Search,
    view: str,
    *,
    events: bool,
) -> Refutation | None:
    """Return None if one hero action index wins every member, else a refutation.

    The members share one hero view at a hero decision, so their offered
    actions agree index by index.
    """
    if len(members) == 1:
        return refute(members, position, search, events=events)
    search.visit()
    key = (view, tuple(sorted((m.root_hand, m.env.state_digest()) for m in members)))
    if key in search.beliefs:
        return search.beliefs[key]
    result: Refutation | None = None
    # A world the hero loses with full information loses the belief.
    for member in members:
        outcome = adversary(member, position, search)
        if not outcome.won:
            result = Refutation(member.root_hand, outcome, {})
            break
    else:
        for index in range(len(members[0].obs.action_space.actions)):
            lost = refute(branch(members, index), position, search, events=events)
            if lost is None:
                result = None
                break
            result = result or replace(lost, replies={})
    search.beliefs[key] = result
    return result
