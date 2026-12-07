"""Join Forge menu rows to native actions; step only the current Forge decision."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import logging

from manabot.eval.forge.protocol import (
    Announced,
    Decision,
    Ref,
    Reply,
    TargetGroup,
    TriggerPlay,
)
from managym import (
    Action,
    ActionEnum as A,
    ActionSpaceEnum as S,
    AgentError,
    Env,
    GameSetup,
    Observation,
    StackObject,
    StackObjectKindEnum,
    StackTarget,
)
from managym._managym import (
    _build_external_position,
    _external_announced,
    _external_placed_triggers,
)

Choose = Callable[[Env, Observation], int]
PublicIds = dict[str, dict[int, int]]
# Bound local continuation work even when the engines disagree about progress.
MAX_SUBDECISIONS = 256
_PRIORITY = "chooseSpellAbilityToPlay"
_TRIGGER_PLACEMENT = {
    "orderAndPlaySimultaneousSa",
    "orderSimultaneousSa",
    "playTrigger",
    "chooseTargetsFor",
    "chooseModeForAbility",
}
_TRIGGER_CONFIRMATION = "confirmTrigger"
_CAST_ROUTES = {"hand": 1, "flashback": 4}
_COMBAT = {
    "declareAttackers": (S.DECLARE_ATTACKER, A.DECLARE_ATTACKER),
    "declareBlockers": (S.DECLARE_BLOCKER, A.DECLARE_BLOCKER),
}
_SELECTION = {
    "tuckCardsViaMulligan": S.LOOK_AND_SELECT,
    "arrangeForScry": S.SCRY,
    "arrangeForSurveil": S.LOOK_AND_SELECT,
    "chooseCardsToDiscardToMaximumHandSize": S.DISCARD,
    "chooseCardsToDiscardFrom": S.LOOK_AND_SELECT,
    "choosePermanentsToSacrifice": S.LOOK_AND_SELECT,
}


class CannotTranslate(ValueError):
    """The wire cannot express the native decision exactly."""


@dataclass
class Agreement:
    """Micro-average over comparable offers, excluding implicit pass/decline."""

    forge_matched: int = 0
    forge_offers: int = 0
    native_matched: int = 0
    native_offers: int = 0

    def add(self, other: "Agreement") -> None:
        self.forge_matched += other.forge_matched
        self.forge_offers += other.forge_offers
        self.native_matched += other.native_matched
        self.native_offers += other.native_offers

    def fractions(self) -> dict[str, float | None]:
        return {
            "forge_in_managym": self.forge_matched / self.forge_offers
            if self.forge_offers
            else None,
            "managym_in_forge": self.native_matched / self.native_offers
            if self.native_offers
            else None,
        }


@dataclass
class DecisionMetrics:
    agreement: Agreement = field(default_factory=Agreement)
    delegated_payments: int = 0
    native_translation_errors: int = 0
    rebuilt_prompts: int = 0
    opaque_stack_prompts: int = 0
    rebuilt_stack_non_spell_ids: set[int] = field(default_factory=set)
    rebuilt_stack_executable_ids: set[int] = field(default_factory=set)


# A menu key uses native public IDs. The kind keeps plays and targets separate.
Offer = tuple[str, tuple[int, ...]]


def match_offers(
    source: Iterable[tuple[int, tuple | None]],
    target: Iterable[tuple[int, tuple | None]],
) -> dict[int, int]:
    """Map slots only when their semantic key occurs exactly once on each side."""

    def unique(rows: Iterable[tuple[int, tuple | None]]) -> dict[tuple, int | None]:
        slots: dict[tuple, int | None] = {}
        for index, key in rows:
            if key is not None:
                slots[key] = None if key in slots else index
        return slots

    targets = unique(target)
    return {
        index: other
        for key, index in unique(source).items()
        if index is not None and (other := targets.get(key)) is not None
    }


def _public(ref: Ref, ids: PublicIds) -> Iterable[int]:
    if ref.kind == "player":
        if ref.id in ids["player"]:
            yield ids["player"][ref.id]
    elif ref.kind == "card":
        for domain in ("card", "permanent"):
            if ref.id in ids[domain]:
                yield ids[domain][ref.id]
    elif ref.id in ids["stack"]:
        yield ids["stack"][ref.id]


def _forge_menu(prompt: Decision, ids: PublicIds) -> dict[int, Offer | None]:
    menu: dict[int, Offer | None] = {}
    zones = {card.id: card.zone for card in prompt.position.cards}
    for index, option in enumerate(prompt.options):
        menu[index] = None
        if option.source is None or option.source.kind != "card":
            continue
        card = option.source.id
        permanent = ids["permanent"].get(card)
        source = ids["card"].get(card)
        if option.kind in ("ability", "assign") and permanent is not None:
            source = permanent
        if source is None:
            continue
        if option.kind == "assign":
            target = option.target
            if target is None:
                continue
            if (
                prompt.method == "declareAttackers"
                and target.kind == "player"
                and target.id == 1 - prompt.position.viewer
            ):
                menu[index] = (option.kind, (source,))
            elif target.kind == "card" and target.id in ids["permanent"]:
                menu[index] = (option.kind, (source, ids["permanent"][target.id]))
        elif prompt.method == _PRIORITY:
            if option.kind == "ability":
                identity = ids["activation_offer"].get(index)
                if identity is not None:
                    menu[index] = (option.kind, (source, identity))
            elif option.cast_route in _CAST_ROUTES:
                menu[index] = (option.kind, (source, _CAST_ROUTES[option.cast_route]))
            elif option.cast_route is None and zones.get(card) == "Hand":
                menu[index] = (option.kind, (source, _CAST_ROUTES["hand"]))
        else:
            menu[index] = (option.kind, (source,))
    return menu


def _priority_key(action: Action) -> Offer | None:
    if len(action.focus) != 1 or action.spell_profile:
        return None
    if action.action_type in (A.PRIORITY_PLAY_LAND, A.PRIORITY_CAST_SPELL):
        route = action.play_route or _CAST_ROUTES["hand"]
        if route in _CAST_ROUTES.values():
            kind = "land" if action.action_type == A.PRIORITY_PLAY_LAND else "spell"
            return kind, (*action.focus, route)
    if (
        action.action_type == A.PRIORITY_ACTIVATE_ABILITY
        and action.ability_index is not None
    ):
        return "ability", (*action.focus, action.ability_index)
    return None


def _priority_join(
    env: Env, native: dict[int, Offer | None], forge: dict[int, Offer | None]
) -> tuple[dict[int, int], int]:
    direct = match_offers(native.items(), forge.items())
    if len(direct) == len(forge):
        return direct, len(direct)
    # Managym folds interchangeable physical copies into a single policy slot.
    # Use its exact alias proof, not equal card names, when scoring coverage.
    decision = env.decision()
    if decision is None:
        return direct, len(direct)
    owners: dict[Offer, set[int]] = defaultdict(set)
    for index, offer in enumerate(decision.offers):
        key = native.get(index)
        if key is not None:
            owners[key].add(index)
            for alias in offer.aliases:
                if alias.kind == "object":
                    owners[key[0], (alias.id.entity, *key[1][1:])].add(index)

    multiplicity = Counter(forge.values())
    joined: dict[int, int] = {}
    covered = 0
    for forge_index, key in forge.items():
        if key is None or multiplicity[key] != 1 or len(owners[key]) != 1:
            continue
        index = next(iter(owners[key]))
        covered += 1
        if index not in joined or native[index] == key:
            joined[index] = forge_index
    return joined, covered


def _choose(
    choose: Choose, env: Env, observation: Observation, viewer: int
) -> tuple[int, Action]:
    if observation.game_over or observation.agent.player_index != viewer:
        raise CannotTranslate("native_chooser_changed")
    actions = observation.action_space.actions
    index = choose(env, observation)
    if not 0 <= index < len(actions):
        raise ValueError(
            f"Policy chose {index} outside its {len(actions)} native offers"
        )
    return index, actions[index]


def _target(target: StackTarget, menu: list[Ref], ids: PublicIds) -> Ref:
    public_id = next(
        (
            value
            for value in (
                target.player_id,
                target.permanent_id,
                target.card_id,
                target.stack_object_id,
            )
            if value is not None
        ),
        None,
    )
    matches = [ref for ref in menu if public_id in _public(ref, ids)]
    if len(matches) == 1:
        return matches[0]
    raise CannotTranslate("unmatched_target")


def _announced(
    env: Env,
    committed: StackObject,
    menu: list[TargetGroup],
    ids: PublicIds,
) -> Announced:
    count, clauses, modes = _external_announced(env, committed.stack_object_id)
    if len(clauses) != len(committed.targets):
        raise CannotTranslate("unmatched_target")
    groups: list[list[Ref]] = [[] for _ in range(count)]
    visible: list[Ref] | None = None
    for clause, target in zip(clauses, committed.targets):
        if clause >= len(groups):
            raise CannotTranslate("unmatched_target_group")
        if (
            clause == 0
            and menu
            and not modes
            and not committed.kicked
            and committed.announced_x is None
        ):
            candidates = menu[0].candidates
        else:
            # Later clauses and cast choices can introduce new menus. Forge
            # verifies the chosen references after applying the announcements.
            if visible is None:
                visible = [
                    Ref(kind=kind, id=key)
                    for kind in ("player", "card", "stack")
                    for key in ids[kind]
                ]
            candidates = visible
        groups[clause].append(_target(target, candidates, ids))
    return Announced(
        target_groups=groups,
        kicked=committed.kicked,
        x=committed.announced_x,
        modes=modes,
    )


def _step(env: Env, index: int) -> Observation:
    try:
        return env.step(index)[0]
    except AgentError as error:
        logging.getLogger(__name__).debug("Native continuation: %s", error)
        raise CannotTranslate("native_continuation_rejected") from error


def _priority(
    prompt: Decision,
    env: Env,
    root: Observation,
    ids: PublicIds,
    choose: Choose,
    metrics: DecisionMetrics,
    manual: bool,
) -> Reply:
    forge = _forge_menu(prompt, ids)
    observation = root
    viewer = prompt.position.viewer
    paid_mana = False
    for _ in range(MAX_SUBDECISIONS):
        if observation.action_space.action_space_type != S.PRIORITY:
            raise CannotTranslate("priority_changed_during_mana")
        native = {
            i: _priority_key(action)
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type != A.PRIORITY_PASS_PRIORITY
            and not action.is_mana_ability
        }
        joined, covered = _priority_join(env, native, forge)
        if observation is root:
            metrics.agreement.add(
                Agreement(covered, len(forge), len(joined), len(native))
            )
        index, action = _choose(choose, env, observation, viewer)
        if action.is_mana_ability:
            observation = _step(env, index)
            paid_mana = True
            continue
        if action.action_type == A.PRIORITY_PASS_PRIORITY:
            if paid_mana:
                raise CannotTranslate("untransmitted_floated_mana")
            return Reply(action="pass")
        if index not in joined:
            raise CannotTranslate("unmatched_priority_offer")
        option_index = joined[index]
        if action.action_type == A.PRIORITY_PLAY_LAND:
            if paid_mana:
                raise CannotTranslate("untransmitted_floated_mana")
            return Reply(action="play", choices=[option_index], announced=Announced())

        previous_stack = {item.stack_object_id for item in observation.stack_objects}
        stack_kind = (
            StackObjectKindEnum.SPELL
            if action.action_type == A.PRIORITY_CAST_SPELL
            else StackObjectKindEnum.ACTIVATED_ABILITY
        )
        target_groups = prompt.options[option_index].target_groups
        delegated_costs = 0
        for _ in range(MAX_SUBDECISIONS):
            observation = _step(env, index)
            committed = next(
                (
                    item
                    for item in observation.stack_objects
                    if item.stack_object_id not in previous_stack
                    and item.kind == stack_kind
                    and item.controller_id == ids["player"][viewer]
                ),
                None,
            )
            # CR 601.2a puts the spell on the stack *before* targets/payment.
            # Priority or post-cast trigger ordering marks the completed play.
            if committed is not None and observation.action_space.action_space_type in (
                S.PRIORITY,
                S.ORDER_TRIGGERS,
            ):
                announced = _announced(env, committed, target_groups, ids)
                metrics.delegated_payments += delegated_costs
                if manual and (paid_mana or committed.mana_spent):
                    metrics.delegated_payments += 1
                return Reply(action="play", choices=[option_index], announced=announced)
            index, action = _choose(choose, env, observation, viewer)
            kind = observation.action_space.action_space_type
            if action.division_amount is not None:
                raise CannotTranslate("unsupported_cast_continuation")
            if kind in (S.LOOK_AND_SELECT, S.DISCARD) and action.action_type in (
                A.SELECT_CARD,
                A.DECLINE_CHOICE,
            ):
                delegated_costs += action.action_type == A.SELECT_CARD
            elif action.pays_directly:
                delegated_costs += 1
            elif action.action_type == A.TAP_FOR_COST:
                paid_mana = True
            elif (
                action.announces_x
                or (
                    kind == S.CHOOSE_TARGET
                    and action.action_type in (A.CHOOSE_TARGET, A.DECLINE_CHOICE)
                )
                or (
                    kind == S.MODAL
                    and action.action_type in (A.CHOOSE_MODE, A.DECLINE_CHOICE)
                )
                or (
                    kind == S.PAY_OR_NOT
                    and action.action_type in (A.PAY_COST, A.DECLINE_CHOICE)
                )
                or action.action_type == A.PAY_COST
            ):
                pass
            else:
                raise CannotTranslate("unsupported_cast_continuation")
        break
    raise CannotTranslate("continuation_limit")


def _place_triggers(
    prompt: Decision,
    env: Env,
    observation: Observation,
    ids: PublicIds,
    choose: Choose,
) -> Reply:
    waiting = prompt.position.pending_triggers
    for _ in range(MAX_SUBDECISIONS):
        placed = _external_placed_triggers(env)
        if placed is not None:
            if len(placed) != len(waiting):
                raise CannotTranslate("incomplete_trigger_placement")
            stack = {item.stack_object_id: item for item in observation.stack_objects}
            if any(stack_id not in stack for _, stack_id in placed):
                raise CannotTranslate("incomplete_trigger_placement")
            return Reply(
                action="place_triggers",
                triggers=[
                    TriggerPlay(
                        index=occurrence,
                        announced=_announced(
                            env, stack[stack_id], waiting[occurrence].target_groups, ids
                        ),
                    )
                    for occurrence, stack_id in placed
                ],
            )

        kind = observation.action_space.action_space_type
        if kind not in (S.ORDER_TRIGGERS, S.CHOOSE_TARGET, S.MODAL):
            raise CannotTranslate("unsupported_trigger_continuation")
        index, action = _choose(choose, env, observation, prompt.position.viewer)
        if action.division_amount is not None:
            raise CannotTranslate("unsupported_trigger_continuation")
        observation = _step(env, index)
    raise CannotTranslate("continuation_limit")


def _confirm_trigger(
    prompt: Decision, env: Env, observation: Observation, choose: Choose
) -> Reply:
    space = observation.action_space
    confirmation = prompt.trigger_confirmation
    if confirmation is None:
        raise CannotTranslate("unmatched_trigger_confirmation")
    if confirmation.mana is None and space.action_space_type == S.MODAL:
        _, action = _choose(choose, env, observation, prompt.position.viewer)
        if action.action_type == A.CHOOSE_MODE and action.mode_index in (0, 1):
            return Reply(action="select", choices=[int(action.mode_index == 0)])
    elif space.action_space_type == S.PAY_OR_NOT and all(
        action.action_type in (A.PAY_COST, A.DECLINE_CHOICE) for action in space.actions
    ):
        _, action = _choose(choose, env, observation, prompt.position.viewer)
        return Reply(action="select", choices=[int(action.action_type == A.PAY_COST)])
    raise CannotTranslate("unmatched_trigger_confirmation")


def _combat(
    prompt: Decision,
    env: Env,
    observation: Observation,
    ids: PublicIds,
    choose: Choose,
    metrics: DecisionMetrics,
) -> Reply:
    kind, declaration = _COMBAT[prompt.method]
    forge = _forge_menu(prompt, ids)
    choices: list[int] = []
    seen: set[int] = set()
    offered = matched = 0
    try:
        for _ in range(MAX_SUBDECISIONS):
            if (
                observation.game_over
                or observation.action_space.action_space_type != kind
            ):
                return Reply(action="select", choices=choices)
            native = {
                i: ("assign", tuple(action.focus))
                for i, action in enumerate(observation.action_space.actions)
                if action.action_type == declaration and action.declared
            }
            joined = match_offers(native.items(), forge.items())
            offered += len(native)
            matched += len(joined)
            seen.update(joined.values())
            index, action = _choose(choose, env, observation, prompt.position.viewer)
            if action.action_type != declaration:
                raise CannotTranslate("unexpected_combat_action")
            if action.declared:
                if index not in joined or joined[index] in choices:
                    raise CannotTranslate("unmatched_combat_assignment")
                choices.append(joined[index])
            observation = _step(env, index)
        raise CannotTranslate("continuation_limit")
    finally:
        metrics.agreement.add(Agreement(len(seen), len(forge), matched, offered))


def _surveil(
    prompt: Decision,
    env: Env,
    observation: Observation,
    remaining: dict[int, Offer | None],
    choose: Choose,
    metrics: DecisionMetrics,
) -> Reply:
    keeping = False
    top: list[int] = []
    for step in range(len(remaining) + 1):
        if not remaining or (keeping and len(remaining) == 1):
            return Reply(action="select", choices=[*top, *remaining])
        if observation.action_space.action_space_type != S.LOOK_AND_SELECT:
            break
        native = {
            i: ("card", tuple(action.focus))
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type == A.SELECT_CARD
        }
        joined = match_offers(native.items(), remaining.items())
        if step == 0:
            metrics.agreement.add(
                Agreement(len(joined), len(remaining), len(joined), len(native))
            )
        index, action = _choose(choose, env, observation, prompt.position.viewer)
        if action.action_type == A.DECLINE_CHOICE and not keeping:
            # Native surveil now orders the kept cards, first to draw first.
            keeping = True
        else:
            item = joined.get(index)
            if item is None:
                raise CannotTranslate("unmatched_selection")
            del remaining[item]
            if keeping:
                top.append(item)
        if remaining and (not keeping or len(remaining) > 1):
            observation = _step(env, index)
    raise CannotTranslate("incomplete_selection")


def _selection(
    prompt: Decision,
    env: Env,
    observation: Observation,
    ids: PublicIds,
    choose: Choose,
    metrics: DecisionMetrics,
) -> Reply:
    kind = _SELECTION[prompt.method]
    # SelectCard focuses the object even when it is on the battlefield.
    forge = {
        i: ("card", (ids["card"][option.source.id],))
        if option.source is not None
        and option.source.kind == "card"
        and option.source.id in ids["card"]
        else None
        for i, option in enumerate(prompt.options)
    }
    if prompt.method == "arrangeForSurveil":
        return _surveil(prompt, env, observation, forge, choose, metrics)
    scry = prompt.method == "arrangeForScry"
    london_bottom = prompt.method == "tuckCardsViaMulligan"
    choices: list[int] = []
    bottom: list[int] = []
    seen: set[int] = set()
    declined = False
    for _ in range(prompt.max + 1):
        if (
            declined
            or len(seen) == prompt.max
            or observation.action_space.action_space_type != kind
        ):
            # Forge appends the omitted cards in menu order. Native scry and
            # London bottom both announce the deepest card first.
            if scry and bottom != sorted(bottom, reverse=True):
                raise CannotTranslate("untransmitted_scry_bottom_order")
            if prompt.min <= len(choices) <= prompt.max and (
                not scry or len(seen) == prompt.max
            ):
                return Reply(
                    action="select", choices=choices[::-1] if london_bottom else choices
                )
            raise CannotTranslate("incomplete_selection")
        native = {
            i: ("card", tuple(action.focus))
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type == (A.SCRY_KEEP if scry else A.SELECT_CARD)
        }
        joined = match_offers(native.items(), forge.items())
        if not seen:
            metrics.agreement.add(
                Agreement(len(joined), len(forge), len(joined), len(native))
            )
        index, action = _choose(choose, env, observation, prompt.position.viewer)
        if action.action_type == A.DECLINE_CHOICE and not scry:
            declined = True
            continue
        if scry and action.action_type == A.SCRY_BOTTOM:
            item = next(
                (
                    i
                    for i in joined.values()
                    if forge[i] == ("card", tuple(action.focus))
                ),
                None,
            )
        else:
            item = joined.get(index)
        if item is None or item in seen:
            raise CannotTranslate("unmatched_selection")
        seen.add(item)
        if action.action_type == A.SCRY_BOTTOM:
            bottom.append(item)
        else:
            choices.append(item)
        if len(seen) < prompt.max:
            observation = _step(env, index)
    raise CannotTranslate("continuation_limit")


def translate(
    prompt: Decision,
    setup: GameSetup,
    choose: Choose,
    metrics: DecisionMetrics,
    *,
    seed: int,
) -> Reply:
    """Only translation failures delegate. A broken policy or bad channel fails the game."""
    if (
        not prompt.options
        and (prompt.method in _SELECTION or prompt.method in _COMBAT)
        and prompt.min == 0
    ):
        return Reply(action="select")
    if prompt.method not in {
        _PRIORITY,
        "mulliganKeepHand",
        *_COMBAT,
        *_SELECTION,
        *_TRIGGER_PLACEMENT,
        _TRIGGER_CONFIRMATION,
    }:
        return Reply(action="fallback", reason="unsupported_prompt")
    try:
        env, ids, loss = _build_external_position(
            prompt.model_dump_json(), setup, seed=seed
        )
        observation = env.decision_observation()
    except AgentError as error:
        logging.getLogger(__name__).debug("%s: %s", prompt.method, error)
        if prompt.method in _TRIGGER_PLACEMENT and str(error) in {
            "external position: unmatched pending trigger",
            "external position: no pending trigger decision",
        }:
            return Reply(
                action="fallback", reason=str(error).split(": ", 1)[1].replace(" ", "_")
            )
        if (
            prompt.method == _TRIGGER_CONFIRMATION
            and str(error) == "external position: unmatched trigger confirmation"
        ):
            return Reply(action="fallback", reason="unmatched_trigger_confirmation")
        metrics.native_translation_errors += 1
        return Reply(action="fallback", reason="position_rejected")
    metrics.rebuilt_prompts += 1
    metrics.opaque_stack_prompts += bool(loss.opaque_stack_ids)
    abilities = {item.id for item in prompt.position.stack if item.kind != "spell"}
    metrics.rebuilt_stack_non_spell_ids.update(abilities)
    metrics.rebuilt_stack_executable_ids.update(
        abilities.difference(loss.opaque_stack_ids)
    )
    ids["player"] = {
        p.player_index: p.id for p in (observation.agent, observation.opponent)
    }
    try:
        if prompt.method == _PRIORITY:
            return _priority(
                prompt,
                env,
                observation,
                ids,
                choose,
                metrics,
                setup.mana_payment[prompt.position.viewer] == "manual",
            )
        if prompt.method in _TRIGGER_PLACEMENT:
            return _place_triggers(prompt, env, observation, ids, choose)
        if prompt.method == _TRIGGER_CONFIRMATION:
            return _confirm_trigger(prompt, env, observation, choose)
        if prompt.method in _COMBAT:
            return _combat(prompt, env, observation, ids, choose, metrics)
        if prompt.method == "mulliganKeepHand":
            _, action = _choose(choose, env, observation, prompt.position.viewer)
            if action.action_type == A.CHOOSE_MODE and action.mode_index in (0, 1):
                return Reply(action="keep" if action.mode_index == 0 else "mulligan")
            raise CannotTranslate("unexpected_opening_choice")
        return _selection(prompt, env, observation, ids, choose, metrics)
    except CannotTranslate as error:
        if isinstance(error.__cause__, AgentError):
            metrics.native_translation_errors += 1
        return Reply(action="fallback", reason=str(error))
