"""Complete a source's hero actions using only ordinary native offers."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

from manabot.tactics.choices import (
    HERO,
    VILLAIN,
    PlayedAction,
    Subject,
    matches,
    subjects,
)
from manabot.tactics.ingest.turn import Recorded, ResponseCheck
from manabot.tactics.play import (
    Play,
    commit,
    finished,
    solved,
    step_position,
)
from manabot.tactics.position import (
    Block,
    CardChoice,
    Choice,
    Decline,
    Line,
    Mode,
    Pass,
    Pay,
    Position,
    Scry,
    Target,
)
from manabot.tactics.proof import NodeBudget, NodeLimit
import managym
from managym import ActionEnum as ActionType

SOURCE_ACTIONS: dict[
    int, Literal["play_land", "cast", "activate", "attack", "select", "discard"]
] = {
    int(ActionType.PRIORITY_PLAY_LAND): "play_land",
    int(ActionType.PRIORITY_CAST_SPELL): "cast",
    int(ActionType.PRIORITY_ACTIVATE_ABILITY): "activate",
    int(ActionType.DECLARE_ATTACKER): "attack",
    int(ActionType.SELECT_CARD): "select",
    int(ActionType.LEARN_DISCARD): "discard",
}
COMPLETION_WINDOW = 512
TacticalKey = tuple[tuple[int, int, int, Choice], ...]


@dataclass(frozen=True)
class RecordedChoices:
    lands: tuple[str, ...]
    casts: tuple[str, ...]
    abilities: tuple[frozenset[str], ...]
    attackers: tuple[str, ...]
    blockers: tuple[str, ...]
    variable_creature_targets: frozenset[str]

    def complete(self) -> bool:
        return not (self.lands or self.casts or self.abilities or self.attackers)


@dataclass(frozen=True)
class Completion:
    line: Line
    traps: tuple[Line, ...]
    trace: tuple[PlayedAction, ...]
    villain_life: int

    def tactical_key(self) -> TacticalKey:
        """Group payment and same-step pass variants, keeping seats and timing."""
        key: list[tuple[int, int, int, Choice]] = []
        for i, (choice, action) in enumerate(zip(self.line, self.trace, strict=True)):
            if isinstance(choice, Pay):
                continue
            if isinstance(choice, Pass) and i + 1 < len(self.trace):
                following = self.trace[i + 1]
                if (action.turn, action.step) == (following.turn, following.step):
                    continue
            key.append((action.seat, action.turn, action.step, choice))
        return tuple(key)

    def agreement(self, recorded: Recorded) -> tuple[bool, bool]:
        blockers = Counter(
            action.subjects[0].removeprefix("villain/")
            for action in self.trace
            if action.seat == VILLAIN
            and action.action_type == ActionType.DECLARE_BLOCKER
            and action.declared
            and action.subjects
        )
        return (
            blockers == Counter(recorded.blockers),
            recorded.eot_life is None or self.villain_life == recorded.eot_life,
        )


def choice_for_offer(
    obs: managym.Observation, index: int, by_id: dict[int, Subject]
) -> Choice | None:
    action = obs.action_space.actions[index]
    kind = action.action_type
    focus = [by_id.get(identity) for identity in action.focus]
    first = focus[0] if focus else None
    name = first.name if first else None
    second = focus[1] if len(focus) > 1 else None
    choice: Choice
    if kind == ActionType.PRIORITY_PASS_PRIORITY:
        return Pass()
    if kind == ActionType.DECLINE_CHOICE or action.declared is False:
        choice = Decline(card=name)
    elif kind == ActionType.PAY_COST:
        choice = Pay()
    elif kind == ActionType.TAP_FOR_COST and name:
        choice = Pay(card=name)
    elif kind == ActionType.CHOOSE_TARGET and first:
        choice = Target(
            side=first.side, card=name, player=True if name is None else None
        )
    elif kind == ActionType.CHOOSE_MODE and action.mode_index is not None:
        return Mode(mode=action.mode_index)
    elif kind == ActionType.DECLARE_BLOCKER and name and second and second.name:
        choice = Block(card=name, attacker=second.name)
    elif kind == ActionType.SCRY_KEEP:
        return Scry(to="keep")
    elif kind == ActionType.SCRY_BOTTOM:
        return Scry(to="bottom")
    elif int(kind) in SOURCE_ACTIONS and name:
        card_kind = SOURCE_ACTIONS[int(kind)]
        if (
            card_kind == "select"
            and obs.action_space.action_space_type == managym.ActionSpaceEnum.DISCARD
        ):
            card_kind = "discard"
        choice = CardChoice(kind=card_kind, card=name)
    else:
        return None

    same = []
    for i, offer in enumerate(obs.action_space.actions):
        if matches(
            choice,
            offer,
            [by_id.get(identity) for identity in offer.focus],
            obs.action_space.action_space_type,
        ):
            same.append(i)
    if index not in same:
        return None
    if len(same) == 1:
        return choice
    if isinstance(choice, (Block, CardChoice, Pay, Target)):
        return choice.model_copy(update={"index": same.index(index)})
    return None


def remove_one[T](remaining: tuple[T, ...], item: T) -> tuple[T, ...] | None:
    if item not in remaining:
        return None
    i = remaining.index(item)
    return remaining[:i] + remaining[i + 1 :]


def consume(
    remaining: RecordedChoices,
    choice: Choice,
    action: managym.Action,
) -> Iterator[RecordedChoices]:
    if not isinstance(choice, CardChoice):
        yield remaining
    elif choice.kind == "play_land":
        if (lands := remove_one(remaining.lands, choice.card)) is not None:
            yield replace(remaining, lands=lands)
    elif choice.kind == "cast":
        if (casts := remove_one(remaining.casts, choice.card)) is not None:
            yield replace(remaining, casts=casts)
    elif choice.kind == "attack":
        if (attackers := remove_one(remaining.attackers, choice.card)) is not None:
            yield replace(remaining, attackers=attackers)
    elif choice.kind == "activate":
        if action.is_mana_ability:
            yield remaining
        else:
            for options in dict.fromkeys(remaining.abilities):
                if choice.card in options:
                    abilities = remove_one(remaining.abilities, options)
                    assert abilities is not None
                    yield replace(remaining, abilities=abilities)
    else:
        yield remaining


def completion(
    root: Play, position: Position, recorded: RecordedChoices, *, node_limit: int
) -> Iterator[Completion]:
    """Search action permutations, targets, and payments within the source envelope."""
    budget = NodeBudget(node_limit)
    first_win: int | None = None

    def visit(
        play: Play,
        remaining: RecordedChoices,
        line: Line,
        traps: tuple[Line, ...],
        defense_history: tuple[managym.Observation, ...],
    ) -> Iterator[Completion]:
        nonlocal first_win
        if finished(play, position):
            if remaining.complete() and solved(play, position):
                if first_win is None:
                    first_win = budget.used
                obs = play.obs
                villain = (
                    obs.agent if obs.agent.player_index == VILLAIN else obs.opponent
                )
                yield Completion(line, traps, play.line, villain.life)
            return

        obs = play.obs
        by_id = subjects(obs)
        offers = obs.action_space.actions
        authored = [
            (i, choice)
            for i in range(len(offers))
            if (choice := choice_for_offer(obs, i, by_id)) is not None
        ]
        source = (
            by_id.get(obs.action_space.focus[0]) if obs.action_space.focus else None
        )
        preferred_x = 0
        if (
            source is not None
            and source.name in recorded.variable_creature_targets
            and any(offer.announces_x for offer in offers)
        ):
            # Aim for as many targets as there are untapped defenders absent
            # from the recorded blocks.
            untapped_creatures = sum(
                not perm.tapped and perm.characteristics.card_types.is_creature
                for perm in obs.opponent_permanents
            )
            preferred_x = max(0, untapped_creatures - len(recorded.blockers))
        # A land can fund more targets. Other turns keep their native
        # cast/land order so they reach the same payment searches.
        prefer_land = not recorded.variable_creature_targets.isdisjoint(remaining.casts)

        def offer_order(
            entry: tuple[int, Choice],
        ) -> tuple[bool, bool, bool, bool, bool, bool, int]:
            index, choice = entry
            offer = offers[index]
            x = offer.mode_index if offer.announces_x else None
            x_rank = 0
            if x is not None:
                x_rank = abs(x - preferred_x) if preferred_x else -x
            return (
                offer.is_mana_ability,
                isinstance(choice, (Pass, Decline)),
                isinstance(choice, Pay) and choice.card is not None,
                prefer_land
                and not (isinstance(choice, CardChoice) and choice.kind == "play_land"),
                isinstance(choice, Target) and choice.side == "hero",
                x == 0,
                x_rank,
            )

        # Prefer the recorded moves over administrative steps. A manual
        # priority mana activation is unnecessary if the engine can auto-pay.
        authored.sort(key=offer_order)
        for i, choice in authored:
            for rest in consume(remaining, choice, offers[i]):
                if (
                    first_win is not None
                    and budget.used - first_win >= COMPLETION_WINDOW
                ):
                    return
                budget.visit()
                child = commit(play.fork(), i, position)
                child_line = (*line, choice)
                history = defense_history
                if (
                    not finished(child, position)
                    and child.obs.agent.player_index == VILLAIN
                ):
                    # The heuristic supplies one reference variation. Proof
                    # independently checks the other legal defenses.
                    heuristic = managym.Heuristic()
                    for prior in history:
                        heuristic.select_action(prior)
                    while (
                        not finished(child, position)
                        and child.obs.agent.player_index == VILLAIN
                    ):
                        response = child.obs
                        index = heuristic.select_action(response)
                        reply = choice_for_offer(response, index, subjects(response))
                        if reply is None:
                            break
                        child_line = (*child_line, reply)
                        history = (*history, response)
                        child = commit(child, index, position)
                    if (
                        not finished(child, position)
                        and child.obs.agent.player_index == VILLAIN
                    ):
                        continue
                if rest.attackers and not finished(child, position):
                    if int(child.obs.turn.phase) > int(managym.PhaseEnum.COMBAT):
                        continue
                alternatives = tuple(
                    (*line, alternative)
                    for j, alternative in authored
                    if i != j and trap_alternative(choice, alternative, offers[j])
                )
                yield from visit(
                    child, rest, child_line, (*traps, *alternatives), history
                )

    budget.visit()
    yield from visit(root, recorded, (), (), ())


def opening_cuts(
    root: Play, position: Position, trace: tuple[PlayedAction, ...]
) -> dict[int, Line]:
    """Locate hero decisions reachable by an authored prelude before blockers."""
    play = root.fork()
    prelude: Line = ()
    cuts: dict[int, Line] = {}
    for index, action in enumerate(trace):
        if action.step >= int(managym.StepEnum.COMBAT_DECLARE_BLOCKERS):
            break
        obs = play.obs
        choice = choice_for_offer(obs, action.index, subjects(obs))
        if choice is None:
            break
        if action.seat == HERO:
            cuts[index] = prelude
        prelude = (*prelude, choice)
        play = commit(play, action.index, position)
    return cuts


def trap_alternative(
    choice: Choice, alternative: Choice, offer: managym.Action
) -> bool:
    if isinstance(choice, Target) and isinstance(alternative, Target):
        return (choice.side, choice.card) != (alternative.side, alternative.card)
    if isinstance(choice, CardChoice) and choice.kind == "attack":
        return isinstance(alternative, Decline)
    if isinstance(choice, Decline) and isinstance(alternative, CardChoice):
        return alternative.kind == "attack"
    if isinstance(choice, CardChoice):
        return isinstance(alternative, Pass) or (
            isinstance(alternative, CardChoice)
            and not offer.is_mana_ability
            and (choice.kind, choice.card) != (alternative.kind, alternative.card)
        )
    return isinstance(choice, Mode) and isinstance(alternative, Mode)


def all_villain_responses(
    root: Play,
    position: Position,
    reference: tuple[PlayedAction, ...],
    *,
    budget: NodeBudget,
) -> ResponseCheck:
    """Keep the reference until the villain deviates, then let the hero adapt."""
    terminals = 0

    def visit(play: Play, reference_step: int | None) -> bool:
        nonlocal terminals
        if finished(play, position):
            terminals += 1
            return solved(play, position)

        hero = play.obs.agent.player_index == HERO
        if reference_step is not None and hero:
            index = reference[reference_step].index
            budget.visit()
            return visit(step_position(play, index, position), reference_step + 1)

        def branches() -> Iterator[bool]:
            for index in range(len(play.obs.action_space.actions)):
                following = (
                    reference_step + 1
                    if reference_step is not None
                    and index == reference[reference_step].index
                    else None
                )
                budget.visit()
                yield visit(step_position(play.fork(), index, position), following)

        return any(branches()) if hero else all(branches())

    try:
        budget.visit()
        outcome = "forced" if visit(root, 0) else "refuted"
    except (NodeLimit, RecursionError):
        outcome = "incomplete"
    return ResponseCheck(outcome=outcome, terminal_branches=terminals)
