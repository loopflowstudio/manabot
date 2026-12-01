"""Prove a timely game win by searching both seats' native decisions.

The hero needs one winning child and the villain needs one refutation. Each
position gets one node budget and transposition table across the reference
line, allowed prefixes, traps and cook check.

A `playing_around` position adds hidden villain hands, one world each. Its
proof is an information-set search: a `belief` is the world states sharing
one hero view at a hero decision, and the hero must win all of them with one
action index, against every villain reply in every world (`refute`).
"""

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from manabot.tactics.choices import (
    HERO,
    ChoiceError,
    PlayedAction,
    PositionError,
    resolve_choice,
)
from manabot.tactics.play import (
    Play,
    build_worlds,
    commit,
    finished,
    hero_view_key,
    matchup,
    play_line,
    solved,
)
from manabot.tactics.position import Hand, Line, Position, remaining_cards
import managym
from managym import ActionEnum as ActionType

NODE_LIMIT = 200_000
ProofCode = Literal[
    "win_failed",
    "prefix_loses",
    "trap_wins",
    "trap_never_wins",
    "trap_favored_by_unlisted_card",
    "unintended_line",
    "worlds_distinguishable",
    "adversary_incomplete",
]


@dataclass(frozen=True)
class ProofFailure:
    code: ProofCode
    line: tuple[PlayedAction, ...] = ()
    trap: int | None = None
    hand: Hand | None = None
    """`playing_around`: the villain hand of the world the line was played in."""
    card: str | None = None
    """The unlisted format card used in an admission probe."""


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
class TrapHands:
    """A hand the trap beats when known and the hand in its belief refutation."""

    wins: Hand
    loses: Hand


@dataclass(frozen=True)
class Proof:
    seed: int
    win: tuple[PlayedAction, ...]
    nodes: int
    failures: tuple[ProofFailure, ...]
    refutations: dict[int, Outcome] = field(default_factory=dict)
    trap_hands: dict[int, TrapHands] = field(default_factory=dict)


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
    beliefs: dict[tuple[str, tuple[tuple[int, str], ...]], "Refutation | None"] = field(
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


# ---------------------------------------------------------------------------
# Scoring villain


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


def villain_reply(play: Play, position: Position, search: Search) -> int:
    """Choose the scoring villain's reply from the current state alone.

    A hero without a forced win meets the proved refutation; the shared table
    makes the repeat search after each hero move a lookup. A hero who still
    wins meets the first reply under which a hero that only attacks and passes
    misses the deadline, so a solve has to answer the threat; failing that,
    the native heuristic replies. The authored reference line never chooses a
    villain move: `prove` does not require its villain moves to threaten.
    """
    outcome = adversary(play, position, search)
    if not outcome.won:
        return outcome.line[len(play.line)].index
    for index in range(len(play.obs.action_space.actions)):
        rollout = passive_rollout(commit(play.fork(), index), position, search)
        if not solved(rollout, position):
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


def first_losing_step(
    root: Play,
    line: Sequence[PlayedAction],
    position: Position,
    search: Search,
) -> Outcome | None:
    """Return the refutation after the first hero step of `line` that loses."""
    play = root.fork()
    for action in line:
        play = commit(play, action.index)
        if action.seat == HERO:
            outcome = adversary(play, position, search)
            if not outcome.won:
                return outcome
    return None


# ---------------------------------------------------------------------------
# Beliefs over hidden villain hands


@dataclass(frozen=True)
class Member:
    """One world's state inside a belief."""

    world: int
    play: Play


@dataclass(frozen=True)
class Refutation:
    """Why the hero loses: a losing world's line, and villain's replies reaching it.

    `replies` maps each world to the villain action indices, from the state
    handed to `refute`, that reach the losing hero view. A world absent from
    it is not needed for the refutation. A table hit can return the line of
    another route to the same belief.
    """

    world: int
    outcome: Outcome
    replies: dict[int, tuple[int, ...]]


def expand(
    members: Sequence[Member], position: Position, search: Search, *, events: bool
) -> Iterator[tuple[Member, tuple[int, ...], str | None]]:
    """Every villain-only continuation of each member to a hero decision or the end.

    Yields reached states in depth-first native order with the villain indices
    and the hero view key (None at the end). A digest alone can merge distinct
    event histories at the same hero decision.
    """
    seen: set[tuple[int, str, str | None]] = set()
    pending = [(member, ()) for member in reversed(members)]
    while pending:
        member, path = pending.pop()
        play = member.play
        search.visit()
        ended = finished(play, position)
        hero = play.obs.agent.player_index == HERO
        view = hero_view_key(play.obs, events=events) if hero and not ended else None
        key = (member.world, play.env.state_digest(), view)
        if key in seen:
            continue
        seen.add(key)
        if ended or hero:
            yield member, path, view
            continue
        for index in reversed(range(len(play.obs.action_space.actions))):
            child = Member(member.world, commit(play.fork(), index))
            pending.append((child, (*path, index)))


def refute(
    members: Sequence[Member],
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
        outcome = adversary(member.play, position, search)
        if outcome.won:
            return None
        replies = []
        for action in outcome.line[len(member.play.line) :]:
            if action.seat == HERO:
                break
            replies.append(action.index)
        return Refutation(member.world, outcome, {member.world: tuple(replies)})

    groups: dict[str, list[tuple[Member, tuple[int, ...]]]] = {}
    for member, path, view in expand(members, position, search, events=events):
        play = member.play
        if view is None:
            if not solved(play, position):
                return Refutation(
                    member.world, terminal_outcome(play, position), {member.world: path}
                )
            continue
        groups.setdefault(view, []).append((member, path))
    for view, group in groups.items():
        lost = belief_refutation(
            [member for member, _ in group], position, search, view, events=events
        )
        if lost is not None:
            replies: dict[int, tuple[int, ...]] = {}
            for member, path in group:
                replies.setdefault(member.world, path)
            return replace(lost, replies=replies)
    return None


def belief_refutation(
    members: Sequence[Member],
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
    key = (view, tuple(sorted((m.world, m.play.env.state_digest()) for m in members)))
    if key in search.beliefs:
        return search.beliefs[key]
    result: Refutation | None = None
    # A world the hero loses with full information loses the belief.
    for member in members:
        outcome = adversary(member.play, position, search)
        if not outcome.won:
            result = Refutation(member.world, outcome, {})
            break
    else:
        for index in range(len(members[0].play.obs.action_space.actions)):
            lost = refute(
                [
                    Member(member.world, commit(member.play.fork(), index))
                    for member in members
                ],
                position,
                search,
                events=events,
            )
            if lost is None:
                result = None
                break
            result = result or replace(lost, replies={})
    search.beliefs[key] = result
    return result


class WorldsDistinguishable(PositionError):
    """A tested line lets the hero tell the worlds apart before villain acts."""

    def __init__(self, line: tuple[PlayedAction, ...]) -> None:
        super().__init__("the hero view differs between worlds on a tested line")
        self.line = line


def same_view(members: Sequence[Member], position: Position) -> bool:
    """Every member awaits a live hero decision and shows the hero one view."""
    plays = [member.play for member in members]
    return (
        all(
            play.obs.agent.player_index == HERO and not finished(play, position)
            for play in plays
        )
        and len({hero_view_key(play.obs, events=True) for play in plays}) == 1
    )


def replay_window(
    members: Sequence[Member], position: Position, line: Line
) -> list[tuple[Member, ...]]:
    """Replay hero-only choices in every world; return the members after each.

    Each choice resolves in the first world and applies at the same index in
    the others; every decision on the way must show the hero one view.
    """
    steps: list[tuple[Member, ...]] = []
    current = tuple(members)
    for choice in line:
        if not same_view(current, position):
            raise WorldsDistinguishable(current[0].play.line)
        index = resolve_choice(current[0].play.obs, choice)
        current = tuple(Member(m.world, commit(m.play.fork(), index)) for m in current)
        steps.append(current)
    return steps


def belief_cook(
    members: Sequence[Member],
    position: Position,
    search: Search,
    prefixes: Sequence[tuple[PlayedAction, ...]],
) -> Member | None:
    """Find an unlisted hero action on an authored prefix that wins the belief.

    Returns the winning departure's first member (its line names the move).
    """
    pending = [(tuple(members), prefixes)]
    while pending:
        current, remaining = pending.pop()
        if any(not line for line in remaining):
            continue
        branches: dict[int, list[tuple[PlayedAction, ...]]] = {}
        for line in remaining:
            branches.setdefault(line[0].index, []).append(line[1:])
        for index in range(len(current[0].play.obs.action_space.actions)):
            if index in branches:
                continue
            after = [Member(m.world, commit(m.play.fork(), index)) for m in current]
            if refute(after, position, search, events=True) is None:
                return after[0]
        for index, tails in reversed(branches.items()):
            if all(tails):
                after = tuple(
                    Member(m.world, commit(m.play.fork(), index)) for m in current
                )
                pending.append((after, tails))
    return None


def win_window_loses(
    roots: tuple[Member, ...], position: Position, window: Line, search: Search
) -> bool:
    """Test the win prefix while the hero still faces the authored decisions."""
    current = roots
    for choice in window:
        reference = current[0].play
        view = hero_view_key(reference.obs)
        index = resolve_choice(reference.obs, choice)
        current = tuple(
            Member(member.world, commit(member.play.fork(), index))
            for member in current
            if member.play.obs.agent.player_index == HERO
            and not finished(member.play, position)
            and hero_view_key(member.play.obs) == view
        )
        # Once a reply exposes a different decision, the preceding search
        # already required that the hero can win there by adapting.
        if refute(current, position, search) is not None:
            return True
    return False


def unlisted_card_failure(
    position: Position,
    proof: Proof,
    cards: Sequence[str],
    node_limit: int,
) -> ProofFailure | None:
    """Find a trap that beats a single off-deck card that breaks the win proof.

    One library basic becomes the candidate card. Test the win in the
    widened belief and the trap with the new hand known.
    Each candidate gets its own search budget, separate from the stored proof.
    """
    deck = position.decks.villain
    filler = remaining_cards(deck, position.setup.villain) - Counter(
        position.villain_reserve()
    )
    (basic,) = filler
    window = position.win[: len(tested_prefix(proof.win, position.tactic_steps))]
    reference_hand = position.worlds[0]
    for card in sorted(set(cards).difference(deck)):
        widened_deck = {**deck, basic: deck[basic] - 1, card: 1}
        widened = position.model_copy(
            update={
                "decks": position.decks.model_copy(update={"villain": widened_deck})
            }
        )
        hands = widened.worlds
        plays = build_worlds(widened, proof.seed, matchup(widened))
        # Anchor the window to the original reference hand even if replacing
        # a basic changes the ordering of the derived worlds.
        reference = hands.index(reference_hand)
        roots = tuple(
            Member(i, plays[i])
            for i in (reference, *range(reference), *range(reference + 1, len(hands)))
        )
        search = Search(node_limit)
        try:
            if not win_window_loses(roots, widened, window, search):
                continue
            for member in roots:
                hand = hands[member.world]
                if card not in hand:
                    continue
                for i, trap in enumerate(position.traps):
                    try:
                        (after,) = replay_window((member,), widened, trap)[-1]
                    except (ChoiceError, WorldsDistinguishable):
                        # The trap must be playable through its tested steps.
                        continue
                    outcome = adversary(after.play, widened, search)
                    if outcome.won:
                        return ProofFailure(
                            "trap_favored_by_unlisted_card",
                            outcome.line,
                            trap=i,
                            hand=hand,
                            card=card,
                        )
        except NodeLimit:
            return ProofFailure("adversary_incomplete", card=card)
    return None


def prove_worlds(
    position: Position, seed: int, setup: managym.GameSetup, node_limit: int
) -> Proof:
    """Prove a `playing_around` position over its worlds as one information set."""
    hands = position.worlds
    roots = tuple(
        Member(world, play)
        for world, play in enumerate(build_worlds(position, seed, setup))
    )
    reference = play_line(roots[0].play.fork(), position, position.win)
    if not solved(reference, position):
        return Proof(
            seed,
            reference.line,
            0,
            (ProofFailure("win_failed", reference.line, hand=hands[0]),),
        )
    window = position.win[: len(tested_prefix(reference.line, position.tactic_steps))]

    search = Search(node_limit)
    failures: list[ProofFailure] = []
    refutations: dict[int, Outcome] = {}
    trap_hands: dict[int, TrapHands] = {}
    try:
        try:
            win_steps = replay_window(roots, position, window)
            prefix_steps = [
                replay_window(roots, position, line) for line in position.allow_prefixes
            ]
            trap_steps = [
                replay_window(roots, position, trap) for trap in position.traps
            ]
        except WorldsDistinguishable as error:
            return Proof(
                seed,
                reference.line,
                search.nodes,
                (ProofFailure("worlds_distinguishable", error.line),),
            )
        for after in win_steps:
            if (lost := refute(after, position, search)) is not None:
                return Proof(
                    seed,
                    reference.line,
                    search.nodes,
                    (
                        ProofFailure(
                            "win_failed", lost.outcome.line, hand=hands[lost.world]
                        ),
                    ),
                )
        # The reader's variation past the window, in the first world, must
        # not need a cooperative villain reply either.
        loss = first_losing_step(roots[0].play, reference.line, position, search)
        if loss is not None:
            return Proof(
                seed,
                reference.line,
                search.nodes,
                (ProofFailure("win_failed", loss.line, hand=hands[0]),),
            )

        for line, steps in zip(position.allow_prefixes, prefix_steps, strict=True):
            if len(line) > position.tactic_steps:
                raise PositionError("allowed prefixes must stay within tactic_steps")
            for after in steps:
                if (lost := refute(after, position, search)) is not None:
                    failures.append(
                        ProofFailure(
                            "prefix_loses", lost.outcome.line, hand=hands[lost.world]
                        )
                    )
                    break

        for i, steps in enumerate(trap_steps):
            after = steps[-1]
            member = after[0]
            outcome = adversary(member.play, position, search)
            for other in after[1:]:
                if outcome.won:
                    break
                member = other
                outcome = adversary(member.play, position, search)
            hand = hands[member.world]
            if not outcome.won:
                failures.append(
                    ProofFailure("trap_never_wins", outcome.line, trap=i, hand=hand)
                )
            elif (lost := refute(after, position, search, events=True)) is None:
                failures.append(
                    ProofFailure("trap_wins", outcome.line, trap=i, hand=hand)
                )
            else:
                refutations[i] = lost.outcome
                trap_hands[i] = TrapHands(hand, hands[lost.world])

        prefixes = [
            win_steps[-1][0].play.line,
            *(steps[-1][0].play.line for steps in prefix_steps),
        ]
        if (cooked := belief_cook(roots, position, search, prefixes)) is not None:
            failures.append(ProofFailure("unintended_line", cooked.play.line))
    except NodeLimit:
        failures.append(ProofFailure("adversary_incomplete"))
    return Proof(
        seed, reference.line, search.nodes, tuple(failures), refutations, trap_hands
    )


def prove(
    position: Position,
    seed: int,
    *,
    setup: managym.GameSetup | None = None,
    node_limit: int = NODE_LIMIT,
) -> Proof:
    setup = setup if setup is not None else matchup(position)
    if position.villain_hidden_cards is not None:
        return prove_worlds(position, seed, setup, node_limit)
    (root,) = build_worlds(position, seed, setup)
    win = play_line(root.fork(), position, position.win)
    if not solved(win, position):
        return Proof(seed, win.line, 0, (ProofFailure("win_failed", win.line),))

    prefixes = [tested_prefix(win.line, position.tactic_steps)]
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

    search = Search(node_limit)
    failures: list[ProofFailure] = []
    refutations: dict[int, Outcome] = {}
    try:
        # Every hero step of the reference line and of each allowed prefix
        # must keep a forced win, including after villain branches: a
        # cooperative villain reply must not rescue a losing hero move.
        if (loss := first_losing_step(root, win.line, position, search)) is not None:
            return Proof(
                seed, win.line, search.nodes, (ProofFailure("win_failed", loss.line),)
            )
        for allowed_line in prefixes[1:]:
            loss = first_losing_step(root, allowed_line, position, search)
            if loss is not None:
                failures.append(ProofFailure("prefix_loses", loss.line))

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
