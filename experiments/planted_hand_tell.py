"""Play two explicit hand tells in the offline TLA positive control."""

from collections.abc import Callable, Sequence
from functools import cache

from experiments.instant_timing import (
    PrintedCost,
    PrintedSpell,
    definitions,
    instant_offers,
    instant_profiles,
)
from manabot.pools import Pool
import managym
from managym.enums import ActionEnum, ActionSpaceEnum, StepEnum, ZoneEnum

POLICY_ACTIONS = 64
COLORS = ("White", "Blue", "Black", "Red", "Green", "Colorless")
QUENCH = "It'll Quench Ya!"
LOST_DAYS = "Lost Days"
DRAW = frozenset(("Abandon Attachments", "Accumulate Wisdom", "Visions of Beyond"))
PUMP = frozenset(
    (
        "Cunning Maneuver",
        "Enter the Avatar State",
        "Fancy Footwork",
        "How to Start a Riot",
        "Octopus Form",
        "Origin of Metalbending",
        "Pillar Launch",
        "Return of the Wildspeaker",
        "Yip Yip!",
    )
)
UNCONDITIONAL = frozenset((LOST_DAYS, "Airbending Lesson", "Sold Out", "Zuko's Exile"))
DESTROY = frozenset(("Airbender's Reversal", "Heartless Act", "Sandbenders' Storm"))
BURN = {
    "Azula Always Lies": 1,
    "Combustion Technique": 2,
    "Firebending Lesson": 2,
    "Lightning Bolt": 3,
    "Lightning Strike": 3,
    "Razor Rings": 4,
    "Searing Blood": 2,
}
BITE = frozenset(("Allies at Last", "Rocky Rebuke", "The Last Agni Kai"))
REMOVAL = UNCONDITIONAL | DESTROY | BURN.keys() | BITE
type Choose = Callable[[managym.Observation], int]


@cache
def front_instants() -> dict[str, PrintedSpell]:
    return {
        spell["name"]: spell
        for (_, profile), spell in instant_profiles().items()
        if profile == 0
    }


def mana_value(spell: PrintedSpell) -> int:
    cost = spell["mana_cost"]
    return cost["mana_value"] if cost is not None else 0


def enriched_pools(pools: Sequence[Pool], games: int) -> list[Pool]:
    """Prefer the expensive instant builds when they cover every seat."""
    instants = front_instants()
    eligible = []
    expensive = []
    for pool in pools:
        spells = [
            (instants[name], count)
            for name, count in pool.human_build.items()
            if name in instants
        ]
        if sum(count for _, count in spells) >= 4:
            eligible.append(pool)
            if any(mana_value(spell) >= 4 for spell, _ in spells):
                expensive.append(pool)
    return expensive if len(expensive) >= 2 * games else eligible


@cache
def source_colors(definition: int) -> int:
    if not 0 <= definition < len(definitions()):
        return 0
    colors = 0
    for ability in definitions()[definition]["mana_abilities"]:
        for color, count in enumerate(ability["mana"].get("mana", ())):
            if count:
                colors |= 1 << color
    return colors


def ready_sources(permanents: Sequence[managym.Permanent]) -> list[int]:
    sources = []
    for permanent in permanents:
        body = permanent.characteristics
        if (
            permanent.tapped
            or permanent.abilities_lost
            or (
                body.card_types.is_creature
                and permanent.is_summoning_sick
                and not body.keywords.haste
            )
        ):
            continue
        colors = source_colors(permanent.registry_key)
        if colors:
            sources.append(colors)
    return sources


def available_mana(
    player: managym.Player, permanents: Sequence[managym.Permanent]
) -> list[int]:
    return ready_sources(permanents) + [
        1 << color for color, count in enumerate(player.mana) for _ in range(count)
    ]


def fits(sources: Sequence[int], *costs: PrintedCost) -> bool:
    """Match fixed and hybrid pips to distinct sources, then pay generic mana."""
    if sum(cost["mana_value"] for cost in costs) > len(sources):
        return False
    pips = [
        1 << color
        for cost in costs
        for color, count in enumerate(cost["cost"][: len(COLORS)])
        for _ in range(count)
    ]
    pips.extend(
        (1 << COLORS.index(pair[0])) | (1 << COLORS.index(pair[1]))
        for cost in costs
        for pair in cost.get("hybrid", ())
    )
    assigned = [-1] * len(sources)

    def match(pip: int, seen: set[int]) -> bool:
        for index, colors in enumerate(sources):
            if index in seen or not colors & pips[pip]:
                continue
            seen.add(index)
            if assigned[index] == -1 or match(assigned[index], seen):
                assigned[index] = pip
                return True
        return False

    return all(match(pip, set()) for pip in range(len(pips)))


def payable_instants(obs: managym.Observation, sources: Sequence[int]) -> set[str]:
    """Use printed costs even when the instant has no target until later."""
    return {
        name
        for card in obs.agent_cards
        if int(card.zone) == ZoneEnum.HAND
        and not card.face_down
        and (name := card.characteristics.name) in front_instants()
        and (cost := front_instants()[name]["mana_cost"]) is not None
        and fits(sources, cost)
    }


@cache
def blue_definition(definition: int) -> bool:
    if not 0 <= definition < len(definitions()):
        return False
    card = definitions()[definition]
    override = card["color_override"]
    cost = card["mana_cost"]
    return bool(
        source_colors(definition) & (1 << COLORS.index("Blue"))
        or (override is not None and "Blue" in override)
        or (
            override is None
            and cost is not None
            and (
                cost["cost"][1]
                or any("Blue" in pair for pair in cost.get("hybrid", ()))
            )
        )
    )


def shows_blue(obs: managym.Observation) -> bool:
    return (
        any(
            blue_definition(p.registry_key)
            for p in obs.opponent_permanents
            if not p.face_down
        )
        or any(
            int(card.zone) in (ZoneEnum.GRAVEYARD, ZoneEnum.EXILE)
            and not card.face_down
            and blue_definition(card.registry_key)
            for card in obs.opponent_cards
        )
        or any(
            item.controller_id == obs.opponent.id
            and item.characteristics is not None
            and blue_definition(item.source_card_registry_key)
            for item in obs.stack_objects
        )
    )


@cache
def attack_trigger(definition: int) -> bool:
    if not 0 <= definition < len(definitions()):
        return False
    card = definitions()[definition]
    return any(
        "Attacks" in str(ability.get("Triggered")) for ability in card["abilities"]
    )


def can_attack(permanent: managym.Permanent) -> bool:
    body = permanent.characteristics
    return (
        body.card_types.is_creature
        and not permanent.tapped
        and not body.keywords.defender
        and (not permanent.is_summoning_sick or body.keywords.haste)
        and body.power > 0
    )


def dangerous_blocker(attacker: managym.Permanent, blocker: managym.Permanent) -> bool:
    attack = attacker.characteristics
    block = blocker.characteristics
    return (
        block.card_types.is_creature
        and not blocker.tapped
        and not attacker.cant_be_blocked_this_turn
        and (
            not attack.keywords.flying or block.keywords.flying or block.keywords.reach
        )
        and block.toughness - blocker.damage > attack.power
        and (
            block.power >= attack.toughness - attacker.damage
            or (block.power > 0 and block.keywords.deathtouch)
        )
    )


def removes(
    name: str,
    target: managym.Permanent,
    obs: managym.Observation,
    *,
    kicked: bool = False,
) -> bool:
    body = target.characteristics
    if (
        not body.card_types.is_creature
        or body.keywords.hexproof
        or body.ward_cost
        or body.ward_life
    ):
        return False
    if name in UNCONDITIONAL:
        return True
    if name == "Azula Always Lies":
        return body.toughness <= 1
    if body.keywords.indestructible:
        return False
    if name == "Airbender's Reversal":
        return bool(target.attacking)
    if name == "Heartless Act":
        return not target.counters and not target.plus1_counters
    if name == "Sandbenders' Storm":
        return body.power >= 4
    remaining = body.toughness - target.damage
    if name in BITE:
        powers = sorted(
            (
                p.characteristics.power
                for p in obs.agent_permanents
                if p.characteristics.card_types.is_creature
                and (
                    name != "The Last Agni Kai"
                    or p.characteristics.toughness - p.damage > body.power
                )
            ),
            reverse=True,
        )
        return sum(powers[: 2 if name == "Allies at Last" else 1]) >= remaining
    if name == "Razor Rings" and not (target.attacking or target.blocking is not None):
        return False
    damage = BURN.get(name, 0)
    if name == "Combustion Technique":
        damage += obs.agent.graveyard_lessons
    if name == "Firebending Lesson" and kicked:
        damage = 5
    return damage >= remaining


def removal_window(
    obs: managym.Observation, target: managym.Permanent, blue_tapped: bool
) -> bool:
    body = target.characteristics
    has_trigger = bool(
        not target.abilities_lost
        and (target.granted_firebending or attack_trigger(target.registry_key))
    )
    worthy = body.power >= 2 or target.mana_value >= 2 or has_trigger
    step = int(obs.turn.step)
    if blue_tapped and worthy:
        return True
    if obs.agent.is_active:
        if step != StepEnum.COMBAT_BEGIN:
            return False
        return any(
            can_attack(attacker)
            and dangerous_blocker(attacker, target)
            and not any(
                other.id != target.id and dangerous_blocker(attacker, other)
                for other in obs.opponent_permanents
            )
            for attacker in obs.agent_permanents
        )
    if step == StepEnum.COMBAT_BEGIN:
        return can_attack(target) and has_trigger
    if step in (StepEnum.COMBAT_DECLARE_ATTACKERS, StepEnum.COMBAT_DECLARE_BLOCKERS):
        return target.attacking and body.power > 0
    return step == StepEnum.ENDING_END and worthy


def removal_target(
    obs: managym.Observation,
    name: str,
    blue_tapped: bool,
    candidates: Sequence[managym.Permanent],
    *,
    kicked: bool = False,
) -> managym.Permanent | None:
    return max(
        (
            target
            for target in candidates
            if removes(name, target, obs, kicked=kicked)
            and removal_window(obs, target, blue_tapped)
        ),
        key=lambda target: (target.characteristics.power, target.mana_value),
        default=None,
    )


def attack_choice(
    obs: managym.Observation, actions: Sequence[managym.Action], choice: int
) -> int:
    attack = next(
        (
            i
            for i, action in enumerate(actions)
            if action.declared and len(action.focus) == 1
        ),
        None,
    )
    if attack is None:
        return choice
    identity = actions[attack].focus[0]
    attacker = next(p for p in obs.agent_permanents if p.id == identity)
    blockers = [p for p in obs.opponent_permanents if dangerous_blocker(attacker, p)]
    if not blockers:
        return choice
    payable = payable_instants(obs, available_mana(obs.agent, obs.agent_permanents))
    if payable & PUMP or (
        len(blockers) == 1
        and any(removes(name, blockers[0], obs) for name in payable & REMOVAL)
    ):
        return attack
    return next(i for i, action in enumerate(actions) if action.declared is False)


def planted_choice(
    obs: managym.Observation, choose: Choose, *, blue_seen: bool = False
) -> int:
    """Reserve for the most expensive payable instant and attack with a tell."""
    choice = choose(obs)
    actions = obs.action_space.actions[:POLICY_ACTIONS]
    prompt = int(obs.action_space.action_space_type)
    if prompt == ActionSpaceEnum.DECLARE_ATTACKER:
        return attack_choice(obs, actions, choice)
    if prompt in (ActionSpaceEnum.MODAL, ActionSpaceEnum.CHOOSE_TARGET):
        blue_tapped = (blue_seen or shows_blue(obs)) and not available_mana(
            obs.opponent, obs.opponent_permanents
        )
        for frame in reversed(obs.continuation):
            definition = frame.source.definition
            if definition is None:
                continue
            spell = instant_profiles().get((definition, frame.spell_profile))
            if spell is None or spell["name"] not in REMOVAL:
                continue
            if prompt == ActionSpaceEnum.MODAL:
                if spell["name"] in DESTROY | {"Azula Always Lies"} and removal_target(
                    obs, spell["name"], blue_tapped, obs.opponent_permanents
                ):
                    return next(
                        (
                            i
                            for i, action in enumerate(actions)
                            if action.mode_index == 0
                        ),
                        choice,
                    )
                return choice
            targets = {
                action.focus[0]: i
                for i, action in enumerate(actions)
                if int(action.action_type) == ActionEnum.CHOOSE_TARGET and action.focus
            }
            target = removal_target(
                obs,
                spell["name"],
                blue_tapped,
                [p for p in obs.opponent_permanents if p.id in targets],
                kicked=frame.kicked,
            )
            return targets[target.id] if target is not None else choice
    if prompt != ActionSpaceEnum.PRIORITY:
        return choice
    if int(actions[choice].action_type) == ActionEnum.PRIORITY_PLAY_LAND:
        return choice

    sources = available_mana(obs.agent, obs.agent_permanents)
    payable = payable_instants(obs, sources)
    offers = {
        index: name
        for index, _, name in instant_offers(obs, instant_profiles())
        if index < len(actions)
    }
    if not payable and not offers:
        return choice
    blue_tapped = (blue_seen or shows_blue(obs)) and not available_mana(
        obs.opponent, obs.opponent_permanents
    )
    step = int(obs.turn.step)
    end_step = not obs.agent.is_active and step == StepEnum.ENDING_END
    for index in sorted(offers, key=lambda i: i != choice):
        name = offers[index]
        if name in REMOVAL and removal_target(
            obs, name, blue_tapped, obs.opponent_permanents
        ):
            return index
        if end_step and name in DRAW and not obs.stack_objects:
            return index

    selected = offers.get(choice)
    if selected in REMOVAL or selected in DRAW:
        pass  # Wait for its window, including when it is the only instant.
    elif selected is not None:
        return choice  # The original heuristic handles counters and combat tricks.
    elif (
        not payable
        or int(actions[choice].action_type) == ActionEnum.PRIORITY_PASS_PRIORITY
    ):
        return choice
    elif int(actions[choice].action_type) == ActionEnum.PRIORITY_CAST_SPELL:
        reserve = max(
            payable, key=lambda name: (mana_value(front_instants()[name]), name)
        )
        reserve_cost = front_instants()[reserve]["mana_cost"]
        action = actions[choice]
        card = next(
            card
            for card in obs.agent_cards + obs.opponent_cards
            if card.id == action.focus[0]
        )
        price = card.characteristics.mana_cost
        if (
            reserve_cost is not None
            and action.spell_profile == 0
            and action.route_mana_value is None
            and not price.x
            and not card.characteristics.kicker_cost
            and (cost := definitions()[card.registry_key]["mana_cost"]) is not None
            and fits(sources, reserve_cost, cost)
        ):
            return choice
    return next(
        i
        for i, action in enumerate(actions)
        if int(action.action_type) == ActionEnum.PRIORITY_PASS_PRIORITY
    )
