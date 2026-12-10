"""Check the authored win, allowed alternatives and traps against adversarial play.

Public positions may script either seat. A hidden-hand position must make
each tested hero choice from a shared view, then force a win across worlds.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from manabot.tactics.adversary import (
    NODE_LIMIT,
    NodeLimit,
    Outcome,
    Search,
    adversary,
    refute,
)
from manabot.tactics.choices import (
    HERO,
    ChoiceError,
    PlayedAction,
    PositionError,
    resolve_choice,
)
from manabot.tactics.play import (
    Play,
    branch,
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


def tested_prefix(
    line: tuple[PlayedAction, ...], hero_steps: int
) -> tuple[PlayedAction, ...]:
    for end, action in enumerate(line, 1):
        hero_steps -= action.seat == HERO
        if hero_steps == 0:
            return line[:end]
    raise PositionError("win must cover the tested hero choices")


def cook(
    roots: tuple[Play, ...],
    position: Position,
    search: Search,
    prefixes: Sequence[tuple[PlayedAction, ...]],
) -> tuple[PlayedAction, ...] | None:
    """Find an unlisted hero move that still forces the win.

    Follow authored villain replies to reach later hero decisions. Completing
    any allowed prefix exempts every continuation at that boundary.
    """
    pending = [(roots, prefixes)]
    while pending:
        plays, remaining = pending.pop()
        branches: dict[int, list[tuple[PlayedAction, ...]]] = {}
        for line in remaining:
            branches.setdefault(line[0].index, []).append(line[1:])
        lead = plays[0]
        if lead.obs.agent.player_index == HERO:
            for index in range(len(lead.obs.action_space.actions)):
                if index in branches:
                    continue
                after = branch(plays, index)
                if len(after) == 1:
                    outcome = adversary(after[0], position, search)
                    if outcome.won:
                        return outcome.line
                elif refute(after, position, search, events=True) is None:
                    # A multi-world cook names the departure from the shared view.
                    return after[0].line
        for index, tails in reversed(branches.items()):
            if all(tails):
                pending.append((branch(plays, index), tails))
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


class WorldsDistinguishable(PositionError):
    """A tested line lets the hero tell the worlds apart before villain acts."""

    def __init__(self, line: tuple[PlayedAction, ...]) -> None:
        super().__init__("the hero view differs between worlds on a tested line")
        self.line = line


def same_view(members: Sequence[Play], position: Position) -> bool:
    """Every member awaits a live hero decision and shows the hero one view."""
    return (
        all(
            play.obs.agent.player_index == HERO and not finished(play, position)
            for play in members
        )
        and len({hero_view_key(play.obs, events=True) for play in members}) == 1
    )


def replay_window(
    members: Sequence[Play], position: Position, line: Line
) -> list[tuple[Play, ...]]:
    """Replay hero-only choices in every world; return the members after each.

    Each choice resolves in the first world and applies at the same index in
    the others; every decision on the way must show the hero one view.
    """
    steps: list[tuple[Play, ...]] = []
    current = tuple(members)
    for choice in line:
        if not same_view(current, position):
            raise WorldsDistinguishable(current[0].line)
        index = resolve_choice(current[0].obs, choice)
        current = branch(current, index)
        steps.append(current)
    return steps


def win_window_loses(
    roots: Sequence[Play], position: Position, window: Line, search: Search
) -> bool:
    """Test the win prefix while the hero still faces the authored decisions."""
    current = roots
    for choice in window:
        reference = current[0]
        view = hero_view_key(reference.obs)
        index = resolve_choice(reference.obs, choice)
        current = tuple(
            commit(member.fork(), index)
            for member in current
            if member.obs.agent.player_index == HERO
            and not finished(member, position)
            and hero_view_key(member.obs) == view
        )
        # Once a reply exposes a different decision, the preceding search
        # already required that the hero can win there by adapting.
        if refute(current, position, search) is not None:
            return True
    return False


def unlisted_card_failure(
    position: Position,
    seed: int,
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
    # The authored proof already established that every tested step is hero-only.
    window = position.win[: position.tactic_steps]
    reference_hand = position.worlds[0]
    for card in sorted(set(cards).difference(deck)):
        widened_deck = {**deck, basic: deck[basic] - 1, card: 1}
        widened = position.model_copy(
            update={
                "decks": position.decks.model_copy(update={"villain": widened_deck})
            }
        )
        plays = build_worlds(widened, seed, matchup(widened))
        # Keep the authored reference first even if the substitution changes hand order.
        roots = sorted(plays, key=lambda play: play.root_hand != reference_hand)
        search = Search(node_limit)
        try:
            if not win_window_loses(roots, widened, window, search):
                continue
            for member in roots:
                hand = member.root_hand
                if card not in hand:
                    continue
                for i, trap in enumerate(position.traps):
                    try:
                        (after,) = replay_window((member,), widened, trap)[-1]
                    except (ChoiceError, WorldsDistinguishable):
                        # The trap must be playable through its tested steps.
                        continue
                    outcome = adversary(after, widened, search)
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
    roots: tuple[Play, ...],
    reference: Play,
    position: Position,
    seed: int,
    search: Search,
) -> Proof:
    """Prove a `playing_around` position over its worlds as one information set."""
    window = position.win[: len(tested_prefix(reference.line, position.tactic_steps))]

    failures: list[ProofFailure] = []
    refutations: dict[int, Outcome] = {}
    trap_hands: dict[int, TrapHands] = {}
    try:
        win_steps = replay_window(roots, position, window)
        prefix_steps = [
            replay_window(roots, position, line) for line in position.allow_prefixes
        ]
        traps = [replay_window(roots, position, trap)[-1] for trap in position.traps]
        for after in win_steps:
            if (lost := refute(after, position, search)) is not None:
                return Proof(
                    seed,
                    reference.line,
                    search.nodes,
                    (ProofFailure("win_failed", lost.outcome.line, hand=lost.hand),),
                )
        # The reader's variation past the window, in the first world, must
        # not need a cooperative villain reply either.
        loss = first_losing_step(roots[0], reference.line, position, search)
        if loss is not None:
            return Proof(
                seed,
                reference.line,
                search.nodes,
                (ProofFailure("win_failed", loss.line, hand=roots[0].root_hand),),
            )

        for steps in prefix_steps:
            if len(steps) > position.tactic_steps:
                raise PositionError("allowed prefixes must stay within tactic_steps")
            for after in steps:
                if (lost := refute(after, position, search)) is not None:
                    failures.append(
                        ProofFailure("prefix_loses", lost.outcome.line, hand=lost.hand)
                    )
                    break

        for i, after in enumerate(traps):
            for play in after:
                hand = play.root_hand
                outcome = adversary(play, position, search)
                if outcome.won:
                    break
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
                trap_hands[i] = TrapHands(hand, lost.hand)

        prefixes = [
            win_steps[-1][0].line,
            *(steps[-1][0].line for steps in prefix_steps),
        ]
        if (departure := cook(roots, position, search, prefixes)) is not None:
            failures.append(ProofFailure("unintended_line", departure))
    except WorldsDistinguishable as error:
        failures.append(ProofFailure("worlds_distinguishable", error.line))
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
    roots = build_worlds(
        position, seed, setup if setup is not None else matchup(position)
    )
    root = roots[0]
    win = play_line(root.fork(), position, position.win)
    if not solved(win, position):
        failure = ProofFailure("win_failed", win.line, hand=root.root_hand or None)
        return Proof(seed, win.line, 0, (failure,))
    search = Search(node_limit)
    if len(roots) > 1:
        return prove_worlds(roots, win, position, seed, search)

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
        if (departure := cook((root,), position, search, prefixes)) is not None:
            failures.append(ProofFailure("unintended_line", departure))
    except NodeLimit:
        failures.append(ProofFailure("adversary_incomplete"))
    return Proof(seed, win.line, search.nodes, tuple(failures), refutations)
