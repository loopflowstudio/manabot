"""Deterministic English projection and exact action-reference binding.

`render_decision` consumes only an atomic native capture (or retained JSON).
`capture_text_decision` retains the opaque live origin handle; `submit_response`
uses it for atomic origin/digest/staleness validation. No tokenizer, model,
recovery policy, private state, or writable model memory lives here.
"""

from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import groupby
import json
import re
from typing import Callable

from pydantic import ValidationError

import managym
from managym.decision import Command, SemanticContractError, SemanticTransition
from managym.decision_capture import (
    CardReference,
    CastOption,
    DecisionInput,
    DecisionObject,
    HistoryReference,
    Keywords,
    ManaCost,
    ObjectRenderId,
    PlayerReference,
    UnavailableReference,
)
from managym.decision_memory import (
    DecisionRecord,
    DecisionReference,
    read_records,
)
from managym.enums import ZoneEnum

REPRESENTATION_VERSION = "manabot-text-11"
_ZONES = ("library", "hand", "battlefield", "graveyard", "stack", "exile", "command")
_SOURCE_CARD_TYPES = frozenset(
    (
        "artifact",
        "battle",
        "creature",
        "enchantment",
        "instant",
        "kindred",
        "land",
        "planeswalker",
        "sorcery",
    )
)
_PHASES = ("beginning", "first main", "combat", "second main", "ending")
_STEPS = (
    "untap",
    "upkeep",
    "draw",
    "main",
    "beginning of combat",
    "declare attackers",
    "declare blockers",
    "first-strike combat damage",
    "combat damage",
    "end of combat",
    "second main",
    "end",
    "cleanup",
)
_SPACES = (
    "game over",
    "priority",
    "declare attacker",
    "declare blocker",
    "choose target",
    "scry",
    "look and select",
    "pay or decline",
    "mode",
    "learn",
    "waterbend",
    "discard",
    "legend rule",
    "order triggers",
)
_VERBS = (
    "play_land",
    "cast",
    "pass_priority",
    "declare_attacker",
    "declare_blocker",
    "choose_target",
    "activate_ability",
    "scry_keep",
    "scry_bottom",
    "select_card",
    "decline",
    "pay_cost",
    "choose_mode",
    "waterbend_tap",
    "learn_take_lesson",
    "learn_discard",
    "choose_trigger",
)
_STAGES = frozenset(
    (
        "opening_hand",
        "opening_bottom",
        "opening_entry",
        "opening_exile",
        "priority",
        "targets",
        "divide",
        "announcement",
        "additional_cost",
        "payment",
        "mode",
        "declare_attackers",
        "declare_blockers",
        "mana_payment",
        "tap_payment",
        "mana_color",
        "mana_spend",
        "resolution_choice",
        "private_search",
        "learn",
        "private_inspection",
        "scry",
        "resolution_payment",
        "resolution_mode",
        "optional_effect",
        "name_card",
        "choose_creature_type",
        "discard",
        "select_milled",
        "select_cards",
        "as_enters_exile",
        "as_enters_sacrifice",
        "entry_choice",
        "order_entry_choices",
        "order_replacement",
        "order_melded_cards",
        "manifest_dread",
        "assign_combat_damage",
        "legend_rule",
        "order_triggers",
        "trigger_targets",
        "trigger_mode",
        "revealed_hand",
        "choose_revealed",
        "split_revealed",
        "partition_piles",
        "choose_pile",
        "free_cast",
        "behold",
        "miracle",
        "proliferate",
        "attach_on_entry",
        "each_player_may",
        "linked_exile",
        "distribute_counters",
        "keep_creatures",
        "keep_permanents",
        "each_player_chooses",
        "retarget",
        "resolution_cast",
        "surveil",
        "order_library_bottom",
        "order_library_top",
        "order_spell_copies",
        "choose_conniver",
        "choose_damage_source",
    )
)


class TextEncodingError(ValueError):
    """Unsupported or inconsistent representation input; never a protocol retry."""


class RepresentationOverflow(TextEncodingError):
    """The complete prompt exceeds a declared byte or tokenizer budget."""


class ResponseProtocolError(ValueError):
    """Response is not exactly one of the listed action references."""


@dataclass(frozen=True, slots=True)
class TextAction:
    reference: str
    description: str
    command: Command


@dataclass(frozen=True, slots=True)
class TextDecision:
    representation_version: str
    text: str
    actions: tuple[TextAction, ...]
    capture_json: str
    capture_digest: str
    native_capture: managym.DecisionCapture | None = field(
        default=None, repr=False, compare=False
    )

    def check_token_budget(
        self, count_tokens: Callable[[str], int], maximum: int
    ) -> int:
        """Count the whole prompt; the harness must also budget its chat template."""
        count = count_tokens(self.text)
        if maximum < 1 or count < 0 or count > maximum:
            raise RepresentationOverflow(
                f"complete prompt has {count} tokens; budget {maximum}"
            )
        return count


def _enum(values: tuple[str, ...], index: int) -> str:
    index = int(index)
    if not 0 <= index < len(values):
        raise TextEncodingError(f"unsupported enum value {index}")
    return values[index]


# `ContinuationFrame.decision` by frame kind: an obligation's
# `continuation::decision_code` (kind 6), a waiting or placing trigger's
# ordering class (kinds 7 and 8), or the placement cursor's group (kind 9).
_OBLIGATIONS = (
    "none",
    "resolving payment",
    "mana activation cost",
    "mana output",
    "sacrifice",
    "select milled",
    "search",
    "optional discard and draw",
    "scry",
    "inspect and select",
    "mode",
    "Learn",
    "discard",
    "legend rule",
    "search lands with different names",
    "split revealed cards",
    "discard from revealed hand",
    "cast during resolution",
    "exile linked card",
    "distribute counters",
    "keep creatures",
    "retarget",
    "surveil",
    "order library bottom",
    "choose optional payment X",
    "search named cards",
    "choose a permanent to exile",
    "order library top",
    "select cards",
    "order replacements",
    "enter as a copy",
    "spend mana",
    "assign combat damage",
    "manifest dread",
    "order melded cards",
    "order entry choices",
    "choose as a permanent enters",
    "partition piles",
    "choose a pile",
    "choose what an entering attacker attacks",
    "order spell copies",
    "announce hybrid mana",
    "proliferate",
    "each player may",
    "attach as it enters",
    "each player chooses",
    "behold",
    "choose next conniver",
)
_TRIGGER_CLASSES = ("none", "ordinary trigger", "ability-triggered trigger")
_PLACEMENT_GROUPS = (
    "none",
    "placing active player's ordinary triggers",
    "placing nonactive player's ordinary triggers",
    "placing active player's ability-triggered triggers",
    "placing nonactive player's ability-triggered triggers",
)
_DELAYED_EVENTS = (
    "none",
    "the watched object to die",
    "the watched object to die or be exiled",
    "a creature to die",
    "the end step",
    "its controller's matching spell",
    "the upkeep",
    "its controller's end step",
    "creatures to attack",
    "its controller to tap a matching permanent for mana",
    "its controller's end step on their next turn",
)


def _frame_decision(kind: int, decision: int) -> str:
    if kind in (4, 6):
        return _enum(_OBLIGATIONS, decision)
    if kind in (7, 8):
        return _enum(_TRIGGER_CLASSES, decision)
    if kind == 9:
        return _enum(_PLACEMENT_GROUPS, decision)
    if kind == 10:
        return "waits for " + _enum(_DELAYED_EVENTS, decision)
    raise TextEncodingError(f"frame kind {kind} carries no decision")


def _keywords(value: Keywords | managym.Keywords) -> str:
    return ", ".join(
        key.replace("_", " ") for key in Keywords.model_fields if getattr(value, key)
    )


_TYPE_FLAGS = (
    "is_castable",
    "is_permanent",
    "is_non_land_permanent",
    "is_non_creature_permanent",
    "is_spell",
    "is_creature",
    "is_land",
    "is_planeswalker",
    "is_enchantment",
    "is_artifact",
    "is_kindred",
    "is_battle",
)


def _type_flags(types: managym.CardTypes) -> str:
    """`; type flags ...` for the set flags, or nothing."""
    flags = ", ".join(
        key.removeprefix("is_").replace("_", " ")
        for key in _TYPE_FLAGS
        if getattr(types, key)
    )
    return f"; type flags {flags}" if flags else ""


def _ward_life(characteristics: managym.ObservationCharacteristics) -> str:
    """A ward paid in life, which the ward mana value cannot state."""
    if characteristics.ward_life <= 0:
        return ""
    return f"; ward: pay {characteristics.ward_life} life"


def _yes(value: bool) -> str:
    return "yes" if value else "no"


# Native `spell_profile_code`: the printed spell an offer or announcement casts.
_SPELL_PROFILES = {
    1: "Adventure",
    2: "Omen",
    3: "back face",
    4: "cleaved text",
    5: "face-down spell",
}


def _selectors(mode: int | None, ability: int | None) -> list[str]:
    return [
        f"{label} {value + 1}"
        for label, value in (("mode", mode), ("ability", ability))
        if value is not None
    ]


def _turn_history(player: managym.Player) -> str:
    """What a player has done this turn, or empty when nothing yet."""
    history = player.turn_history
    parts = []
    if history.attacked:
        parts.append("attacked")
    if count := history.permanents_sacrificed:
        parts.append(f"sacrificed {count} permanent{'' if count == 1 else 's'}")
    if history.land_entered:
        parts.append("had a land enter under their control")
    if count := history.cards_drawn:
        parts.append(f"drew {count} card{'' if count == 1 else 's'}")
    if history.bent:
        kinds = ("water", "earth", "fire", "air")
        bent = ", ".join(
            kind for index, kind in enumerate(kinds) if history.bent & (1 << index)
        )
        parts.append(f"bent {bent}")
    if count := history.life_gains:
        parts.append(f"gained life {count} time{'s' if count != 1 else ''}")
    if amount := history.life_gained:
        parts.append(f"gained {amount} life")
    if count := history.creatures_died:
        parts.append(
            f"had {count} creature{'' if count == 1 else 's'} they controlled die"
        )
    if count := history.permanents_left:
        parts.append(
            f"had {count} permanent{'' if count == 1 else 's'} they controlled leave "
            f"the battlefield ({history.nonland_permanents_left} nonland)"
        )
    if history.warped_this_turn:
        parts.append("cast a spell for warp")
    if count := history.exhaust_abilities_activated:
        parts.append(
            f"began {count} exhaust {'activation' if count == 1 else 'activations'}"
        )
    if history.speed_trigger_fired:
        parts.append("already had their speed trigger fire")
    if count := history.equip_abilities_activated:
        parts.append(f"activated {count} equip abilit{'y' if count == 1 else 'ies'}")
    if power := history.max_attack_batch_power:
        parts.append(f"attacked with up to {power} total power at once")
    if count := history.combat_phases:
        parts.append(f"began {count} combat phase{'' if count == 1 else 's'}")
    if count := history.end_steps:
        parts.append(f"began {count} end step{'' if count == 1 else 's'}")
    if count := history.loyalty_abilities_activated:
        parts.append(f"activated {count} loyalty abilit{'y' if count == 1 else 'ies'}")
    if count := history.cards_discarded:
        parts.append(f"discarded {count} card{'' if count == 1 else 's'}")
    if count := history.cards_from_library_to_graveyard:
        parts.append(
            f"put {count} card{'' if count == 1 else 's'} into their graveyard from their library"
        )
    if history.scried:
        parts.append("scried")
    if history.surveilled:
        parts.append("surveilled")
    if history.proliferated:
        parts.append("proliferated")
    if history.flipped_coin:
        parts.append("flipped a coin")
    if count := history.plays_outside_hand:
        parts.append(
            f"played {count} land{'' if count == 1 else 's'} or spell{'' if count == 1 else 's'} from outside their hand"
        )
    if count := history.cards_left_graveyard:
        parts.append(
            f"had {count} card{'' if count == 1 else 's'} leave their graveyard"
        )
    if count := history.cards_put_into_exile:
        parts.append(f"had {count} card{'' if count == 1 else 's'} put into exile")
    if count := history.tokens_created:
        parts.append(f"created {count} token{'' if count == 1 else 's'}")
    if count := history.dilemmas_faced:
        parts.append(f"faced {count} dilemma{'' if count == 1 else 's'}")
    if count := history.permanents_returned_to_hand:
        parts.append(
            f"had {count} permanent{'' if count == 1 else 's'} returned to their hand"
        )
    if count := history.plus_one_counters_put_on_creatures:
        parts.append(
            f"put {count} +1/+1 counter{'' if count == 1 else 's'} on creatures"
        )
    if count := history.counters_put_on_creatures:
        parts.append(f"put {count} counter{'' if count == 1 else 's'} on creatures")
    if history.searched_library:
        parts.append("searched their library")
    if amount := history.noncombat_damage_taken:
        parts.append(f"took {amount} noncombat damage")
    if amount := history.combat_damage_taken:
        parts.append(f"took {amount} combat damage")
    if amount := history.life_lost:
        parts.append(f"lost {amount} life")
    if amount := history.mana_spent_casting:
        parts.append(f"spent {amount} mana casting spells")
    if count := player.spells_cast:
        parts.append(f"cast {count} spell{'' if count == 1 else 's'}")
    return "; ".join(parts)


def _spending(restricted: managym.RestrictedMana) -> str:
    """ "Lesson or Shrine spells", "Ally spells or abilities of Ally sources"."""
    if restricted.except_nonartifact_spells:
        return "anything but nonartifact spells"
    parts = []
    if restricted.spells:
        parts.append(" or ".join(restricted.spells) + " spells")
    if restricted.abilities:
        parts.append("abilities of " + " or ".join(restricted.abilities) + " sources")
    return " or ".join(parts)


def spend_phrase(spending: str) -> str:
    """ "only for Lesson spells", but "for anything but spells from hand"."""
    if spending.startswith("anything but "):
        return f"for {spending}"
    return f"only for {spending}"


def _mana(cost: ManaCost | managym.ManaCost, *, include_x: bool = True) -> str:
    if len(cost.cost) not in (6, 7) or any(value < 0 for value in cost.cost):
        raise TextEncodingError("unsupported mana cost")
    generic = (
        cost.cost[6]
        if len(cost.cost) == 7
        else (
            cost.mana_value
            - sum(cost.cost)
            - len(cost.hybrid)
            - 2 * len(cost.monocolored_hybrid)
            - sum(cost.phyrexian)
            - cost.phyrexian_any
        )
    )
    if generic < 0:
        raise TextEncodingError("inconsistent mana value")
    if cost.x < 0:
        raise TextEncodingError("unsupported mana cost")
    symbols = (
        ("{X}" * cost.x if include_x else "")
        + (f"{{{generic}}}" if generic else "")
        + "".join(
            f"{{{symbol}}}" * count
            for symbol, count in zip("WUBRGC", cost.cost[:6], strict=True)
        )
    )
    colors = {
        name: symbol
        for name, symbol in zip(
            ("White", "Blue", "Black", "Red", "Green", "Colorless"),
            "WUBRGC",
            strict=True,
        )
    }

    def symbol(value: int | str) -> str:
        if isinstance(value, int):
            return _enum(tuple("WUBRGC2"), value)
        return colors[value]

    for color in cost.monocolored_hybrid:
        symbols += "{2/" + symbol(color) + "}"
    for pair in cost.hybrid:
        if len(pair) != 2:
            raise TextEncodingError("unsupported hybrid cost")
        symbols += "{" + "/".join(symbol(value) for value in pair) + "}"
    symbols += (
        "".join(
            f"{{{symbol}/P}}" * count
            for symbol, count in zip("WUBRG", cost.phyrexian, strict=True)
        )
        + "{P}" * cost.phyrexian_any
    )
    return (symbols or "{0}") + (
        " (restricted spending)" if getattr(cost, "spend_on_lesson", False) else ""
    )


def effect_phrase(effect: managym.ContinuousEffect) -> str:
    """What one continuous-effect record does, in the words Academy shows."""
    if effect.description:
        return effect.description
    modification = effect.modification
    if modification == "ModifyPt":
        return f"{effect.power:+d}/{effect.toughness:+d}"
    if modification == "SetBasePt":
        power = "unchanged" if effect.power is None else effect.power
        toughness = "unchanged" if effect.toughness is None else effect.toughness
        return f"base power/toughness {power}/{toughness}"
    if modification == "AddKeywords":
        return ", ".join(keyword.replace("_", " ") for keyword in effect.keywords)
    if modification == "LoseKeywords":
        return "loses " + ", ".join(
            keyword.replace("_", " ") for keyword in effect.keywords
        )
    if modification == "LoseNonManaAbilities":
        return "loses all abilities except mana abilities"
    if modification == "SetCreatureTypes":
        return f"creature types become {', '.join(effect.subtypes)}"
    if modification == "SwitchPt":
        return "power and toughness switched"
    if modification == "AddSubtypes":
        return "is also " + ", ".join(effect.subtypes)
    phrases = {
        "BecomeCreature": "is also a creature",
        "AllCreatureTypes": "has all creature types",
        "Nonlegendary": "isn't legendary",
        "Legendary": "is legendary",
        "LoseAllAbilities": "loses all abilities",
        "Firebending": f"firebending {effect.amount}",
        "ClassLevel": f"level {effect.amount}",
        "CantBeBlocked": "can't be blocked",
        "CantBeBlockedByMoreThanOne": "can't be blocked by more than one creature",
        "MinBlockers": f"can't be blocked except by {effect.amount} or more creatures",
        "CantBeAttackedByMoreThanOne": "can't be attacked by more than one creature",
        "CantAttackOrBlock": "can't attack or block",
        "CantBeAttacked": "can't be attacked",
        "CantAttack": "can't attack",
        "CantAttackAlone": "can't attack alone",
        "AttacksEachCombat": "attacks each combat if able",
        "BlocksEachCombat": "blocks each combat if able",
        "CantBeCountered": "can't be countered",
        "CantBlock": "can't block",
        "CantBecomeUntapped": "can't become untapped",
        "CantHaveCountersPutOnIt": "can't have counters put on it",
        "CantBeSacrificed": "can't be sacrificed",
        "CantBeBeamedUp": "can't be beamed up",
        "DoesntUntap": "doesn't untap during its controller's untap step",
        "Saddled": "saddled",
        "Prepared": "prepared",
        "Harnessed": "harnessed",
        "Suspected": "suspected (menace, can't block)",
        "NothingCanBeCountered": "spells and abilities can't be countered",
        "EachCreatureAttacksAndAvoidsController": (
            "each creature attacks a player other than the effect's controller if able"
        ),
        "CantActivateAbilities": "its activated abilities can't be activated",
        "CantActivateNonmanaAbilities": "its nonmana abilities can't be activated",
        "MustBeBlocked": "must be blocked if able",
        "MustBeBlockedByAllAble": "all creatures able to block it do so",
        "ExileIfWouldDie": "exiled instead if it would die",
        "PreventCombatDamage": "combat damage dealt to it is prevented",
        "PreventDamageDealtBy": "damage it would deal is prevented",
        "ExileInstead": "exiled instead if it would leave the battlefield",
        "KeepUnspentMana": f"keeps unspent {(effect.color or '').lower()} mana",
        "NoMaximumHandSize": "no maximum hand size",
        "NoManaCost": "has no mana cost",
        "NextCreatureCastFlash": (
            "the next creature card played can be played as though it had flash"
        ),
        "NextSpellFree": "the next matching spell it casts can be cast without paying its mana cost",
        "CreatureRule": "creatures it controls follow a creature rule exception",
        "BlockRestriction": "blocking is restricted for creatures that match",
        "SpellCost": "spells it casts cost a different amount",
        "NextSpellCost": "the next matching spell it casts costs a different amount",
        "Skip": "skips part of a turn",
        "LifeTotalCantChange": "life total can't change",
        "CantGainLife": "can't gain life",
        "DamageCantBePrevented": "damage can't be prevented",
        "AdditionalLandPlay": "may play an additional land each turn",
        "CantDraw": "can't draw cards",
        "FirstCoinFlipWins": "wins the first coin flip each turn",
        "ReuseExhaustOnceEachTurn": "may reuse an exhaust ability during their turn",
        "ExtraPowerUpActivation": "may activate each power-up ability one more time",
        "SeesOpponentsHands": "sees their opponents' hands",
        "PayLifeForMana": f"may pay 2 life for each {(effect.color or '').lower()} mana",
        "SpendAnyManaToCast": "may spend mana as though it were any type to cast certain spells",
        "CastOnlyFromHand": "can cast spells only from their hand",
        "CastOnlyAsSorcery": "can cast spells only any time they could cast a sorcery",
        "CantCastOrActivateNonmana": "can't cast spells or activate nonmana abilities",
        "CantCastOrActivate": "can't cast spells or activate abilities",
        "HandRevealed": "plays with their hand revealed",
        "CantLoseAndOpponentsCantWin": "can't lose the game and their opponents can't win the game",
        "CantActivatePowerUp": "can't activate power-up abilities",
        "DamageLifeFloor": (
            "damage that would reduce life total below 1 reduces it to 1 instead"
        ),
        "Hexproof": "has hexproof",
        "ProtectionFromEverything": "protection from everything",
        "ProtectionFromOpponents": "protection from opponents",
        "DoubleDamageReceived": "damage it would be dealt is doubled",
        "CantAttackYou": "can't attack the effect's controller",
        "CantBlockYourCreatures": (
            "can't block creatures the effect's controller controls"
        ),
        "LoseLandTypes": "loses all land types",
        "PhasedOut": "phased out (treated as though it doesn't exist)",
        "Control": "controlled by the effect’s controller",
        "ControlChanged": f"control changed from seat {(effect.amount or 0) + 1}",
        "ModeChosen": f"mode {(effect.amount or 0) + 1} already chosen",
        "HasAbilitiesOfSource": (
            f"has the activated and triggered abilities of {effect.source_name}"
        ),
    }
    try:
        return phrases[modification]
    except KeyError as error:
        raise TextEncodingError(f"unknown modification {modification}") from error


class _Renderer:
    def __init__(self, capture: DecisionInput) -> None:
        self.capture = capture
        self.state = managym.Observation.from_json(
            json.dumps(capture.observation.viewer_state)
        )
        timestamps = {
            p.id if p.timestamp is None else p.timestamp
            for p in self.state.agent_permanents + self.state.opponent_permanents
        }
        timestamps.update(r.effect.timestamp for r in self.state.shared_effects or [])
        self.timestamp_ranks = {
            stamp: index + 1 for index, stamp in enumerate(sorted(timestamps))
        }
        self.names: dict[int, str] = {}
        self.seats: dict[int, str] = {}
        self.objects: dict[tuple[int, int], str] = {}
        self.definitions = {
            int(key): f"D{index + 1}"
            for index, key in enumerate(sorted(capture.definitions, key=int))
        }
        for player, label in (
            (self.state.agent, "You"),
            (self.state.opponent, "Opponent"),
        ):
            self.names[player.id] = label
            self.seats[player.player_index] = label
        # One alias per game thing: a listed card, a permanent (its object
        # and permanent ids) or a stack object (a spell's object id too).
        cards = self.state.agent_cards + self.state.opponent_cards
        for index, card in enumerate(cards):
            self._alias(f"C{index + 1} ({card.characteristics.name})", card.id)
        # Older captures list battlefield cards in permanent order.
        historical_ids = (card.id for card in cards if int(card.zone) == 2)
        for index, permanent in enumerate(
            self.state.agent_permanents + self.state.opponent_permanents
        ):
            object_id = permanent.object_id
            if object_id is None:
                object_id = next(historical_ids)
            name = permanent.characteristics.name or (
                "face-down permanent" if permanent.face_down else "nameless permanent"
            )
            label = f"P{index + 1} ({name})"
            self._alias(label, object_id, permanent.id)
        for index, item in enumerate(self.state.stack_objects):
            label = f"S{index + 1}" + (
                f" ({item.characteristics.name})" if item.characteristics else ""
            )
            self.names[item.stack_object_id] = label
            if item.object_id is not None:
                # A spell's effects name it by stack id, as permanents do theirs.
                self._alias(label, item.object_id, item.stack_object_id)
        for index, card in enumerate(self.state.agent_sideboard):
            self.names[card.candidate_id] = f"O{index + 1} ({card.name})"

    def _alias(self, label: str, object_id: int, *others: int) -> None:
        """Name `object_id`, and its current incarnation, plus any `others`."""
        link = self.capture.objects[str(object_id)]
        for identity in (object_id, *others):
            self.names[identity] = label
            self.objects[identity, link.incarnation] = label

    def name(self, identity: int) -> str:
        try:
            return self.names[identity]
        except KeyError as error:
            raise TextEncodingError("unresolved visible object reference") from error

    def definition(self, identity: int) -> str:
        try:
            return self.definitions[identity]
        except KeyError as error:
            raise TextEncodingError("unbound definition") from error

    def _occurrence_cost(
        self, cost: managym.ManaCost, key: int, *, spell_name: str | None = None
    ) -> str:
        """State a cost on the occurrence when its definition cannot state it."""
        symbols = _mana(cost)
        # A zero-filled occurrence also represents an absent cost. Only the
        # bound printing can establish an explicit {0}.
        if symbols == "{0}":
            return ""
        bound = self.capture.definitions.get(str(key))
        if (
            bound is not None
            and bound.mana_cost is not None
            # An inset spell can link to the card's main face.
            and (spell_name is None or spell_name == bound.name)
            # Older stack entries omitted X symbols from observation JSON.
            and symbols == _mana(bound.mana_cost, include_x=cost.x > 0)
        ):
            return ""
        return f"; cost {symbols}"

    def taken_cost(self, definition: int | None) -> CastOption:
        """The words for a set `kicked` flag on a spell of `definition`.

        The flag records every optional cast cost; the bound definition names
        the ones that are not kicker.
        """
        bound = self.capture.definitions.get(str(definition))
        return (bound and bound.cast_option) or _KICKER

    def decision_object(self, value: DecisionObject) -> str:
        if value.subject.kind == "player" and isinstance(value.subject.id, int):
            return self.seats[value.subject.id]
        if value.subject.kind == "stack" and isinstance(value.subject.id, int):
            return self.name(value.subject.id)
        if value.subject.kind != "object" or not isinstance(
            value.subject.id, ObjectRenderId
        ):
            raise TextEncodingError("unsupported continuation subject")
        # An expired incarnation must not inherit the alias of a returned card.
        return self.objects.get(
            (value.subject.id.entity, value.subject.id.incarnation),
            f"{value.label} (expired object; no current link)",
        )

    def history_reference(self, value: HistoryReference) -> str:
        if isinstance(value, UnavailableReference):
            return "unavailable"
        if isinstance(value, PlayerReference):
            return self.seats[value.seat]
        assert isinstance(value, CardReference)
        definition = (
            self.definition(value.definition)
            if value.definition is not None
            else "nameless permanent"
        )
        zone = "unavailable zone" if value.zone is None else _enum(_ZONES, value.zone)
        link = (
            "no current object link (expired or unavailable)"
            if value.context_id is None
            else self.name(value.context_id)
        )
        return f"{definition}, owner {self.seats[value.owner]}, {zone}, {link}"

    def fact_reference(self, reference: managym.VisibleReference) -> str:
        if reference.player is not None:
            if reference.object is not None or reference.definition is not None:
                raise TextEncodingError("player reference carries object fields")
            return self.seats[reference.player]
        if reference.object is not None:
            return self.name(reference.object)
        if reference.definition is not None:
            return self.definition(reference.definition) + " (no current object link)"
        return "unavailable or expired object"

    def action_verb(self, action: managym.Action) -> str:
        # One action type covers both taps; the native flag says which.
        if action.action_type == managym.ActionEnum.TAP_FOR_COST:
            return "waterbend_tap" if action.pays_directly else "tap_for_mana"
        return _enum(_VERBS, int(action.action_type))

    def action(self, action: managym.Action) -> str:
        kind = self.action_verb(action)
        retarget = self.capture.continuation.retarget
        if kind == "decline" and retarget is not None and retarget.keep is not None:
            target = retarget.keep.target
            return f"Keep {self.decision_object(target) if target else 'unavailable target'}"
        focus = [self.name(identity) for identity in action.focus]
        first = focus[0] if focus else ""
        if (
            kind
            in (
                "play_land",
                "cast",
                "activate_ability",
                "choose_target",
                "scry_keep",
                "scry_bottom",
                "select_card",
                "waterbend_tap",
                "tap_for_mana",
                "learn_take_lesson",
                "learn_discard",
            )
            and not first
        ):
            raise TextEncodingError("action missing required visible focus")
        # A simple choice-of-color mana tap is the same act as tapping a fixed
        # source, and reads like one: the native description ("Tap Kyoshi
        # Village for {G}/{W}") marks it and already names its ability.
        simple_choice_tap = bool(
            kind == "activate_ability"
            and action.description
            and action.description.startswith("Tap ")
            and len(focus) == 1
        )
        if simple_choice_tap:
            kind = "tap_for_mana"
        if kind == "declare_attacker":
            if action.declared is None or len(focus) not in (1, 2):
                raise TextEncodingError("attack declaration missing")
            label = (
                "Attack with " if action.declared else "Do not attack with "
            ) + first
            if len(focus) == 2:
                label = f"Attack {focus[1]} with {first}"
        elif kind == "declare_blocker":
            if len(focus) not in (1, 2):
                raise TextEncodingError("unsupported blocker focus")
            label = (
                f"Block {focus[1]} with {first}"
                if len(focus) == 2
                else f"Do not block with {first}"
            )
        elif kind == "activate_ability":
            label = f"Activate ability of {first}"
            if len(focus) == 2:
                label += f"; exile {focus[1]} as the cost"
        else:
            verb = {
                "play_land": "Play land",
                "cast": "Cast",
                "pass_priority": "Pass priority",
                "choose_target": "Target",
                "scry_keep": "Keep on top",
                "scry_bottom": "Put on bottom",
                "select_card": "Select",
                "decline": "Decline / finish the offered choice",
                "pay_cost": "Pay the offered cost",
                "choose_mode": "Choose mode",
                "choose_trigger": "Put the triggered ability on the stack next",
                "waterbend_tap": "Tap for cost",
                "tap_for_mana": "Tap for mana",
                "learn_take_lesson": "Take Lesson",
                "learn_discard": "Discard for Learn",
            }[kind]
            label = verb + (" " + ", ".join(focus) if focus else "")
        # Attack/block verbs already express participation. Keep other declared
        # values and every present selector; omit absent optional metadata.
        details = _selectors(
            action.mode_index, None if simple_choice_tap else action.ability_index
        )
        if action.declared is not None and kind not in (
            "declare_attacker",
            "declare_blocker",
        ):
            details.insert(0, f"declaration {_yes(action.declared)}")
        if action.continuation_index is not None:
            details.append(f"trigger context R{action.continuation_index + 1}")
        if details:
            label += "; " + "; ".join(details)
        if action.description:
            label += f". Native description: {action.description}"
        return label

    def relation(self, index: int, relation: managym.ContinuationFrame) -> str:
        source = self.fact_reference(relation.source)
        details = [
            f"R{index + 1}: {_enum(('unused', 'stack spell', 'stack activated ability', 'stack triggered ability', 'announcement', 'resolution', 'suspended decision', 'waiting trigger', 'trigger being placed', 'trigger placement round', 'waiting delayed trigger', 'scheduled turn', 'additional combat', 'player control', 'delegated decision', 'opening hand'), relation.kind)}",
            f"controller {self.seats[relation.controller]}",
            f"source {source}",
        ]
        if relation.parent is not None:
            details.append(f"parent R{relation.parent + 1}")
        if relation.kind == 6 and relation.decision == 2 and relation.mode:
            details.append(f"{relation.mode} tap selections still required")
            details += _selectors(None, relation.ability)
        elif relation.kind == 6 and relation.decision == 25:
            details.append(f"may exile up to {relation.mode} more cards")
        elif relation.kind == 6 and relation.decision == 27:
            details.append(f"{relation.mode or 0} kept cards already ordered on top")
        elif relation.kind == 6 and relation.decision == 28:
            details.append(f"may select up to {relation.mode or 0} more cards")
        elif relation.kind == 6 and relation.decision == 29:
            details.append("choose the next event replacement")
        elif relation.kind == 15:
            stage = _enum(
                (
                    "unused",
                    "choosing keep or mulligan",
                    "kept",
                    "waiting",
                    "bottoming",
                    "taking opening actions",
                    "exiling a card for an opening action",
                ),
                relation.decision,
            )
            details.append(f"{stage}, {relation.mode or 0} mulligans")
            if relation.active_clause is not None:
                remaining = relation.active_clause
                noun = "card" if remaining == 1 else "cards"
                details.append(f"{remaining} {noun} left to bottom")
        elif relation.kind == 11:
            details.append(f"scheduled turn {(relation.mode or 0) + 1}")
        elif relation.kind in (13, 14):
            player = (
                self.fact_reference(relation.context)
                if relation.context is not None
                else "unavailable player"
            )
            if relation.kind == 13:
                duration = "combat phase" if relation.decision == 1 else "turn"
                interval = "this" if relation.mode == 1 else "their next"
                details.append(f"controls {player} during {interval} {duration}")
            else:
                details.append(f"chooses for {player} using that player's resources")
        elif relation.kind == 12:
            details.append(
                "current combat"
                if relation.mode == 0
                else f"queued combat {relation.mode}"
            )
        else:
            details += _selectors(relation.mode, relation.ability)
        if relation.spell_profile:
            details.append(f"casting its {_SPELL_PROFILES[relation.spell_profile]}")
        if relation.x:
            details.append(f"X = {relation.x}")
        if relation.kicked:
            details.append(
                f"{self.taken_cost(relation.source.definition).cost} included"
            )
        if relation.kind != 15 and relation.active_clause is not None:
            details.append(f"active target clause {relation.active_clause + 1}")
        if relation.decision and relation.kind not in (12, 13, 15):
            details.append(_frame_decision(relation.kind, relation.decision))
        if relation.kind == 10:
            if relation.delayed_frequency is not None:
                details.append(
                    "fires once; consumed on matching event"
                    if relation.delayed_frequency == 1
                    else "fires on each matching event"
                )
            details.append(
                "waiting ends at this turn's cleanup"
                if relation.this_turn
                else "waiting ends at your next turn"
                if getattr(relation, "until_next_turn", False)
                else "no stated expiry"
            )
        if relation.cost is not None:
            details.append(
                "remaining cost "
                + _mana(
                    ManaCost(
                        cost=list(relation.cost),
                        mana_value=(
                            sum(relation.cost)
                            + len(relation.hybrid)
                            + sum(relation.phyrexian)
                            + relation.phyrexian_any
                        ),
                        hybrid=[list(pair) for pair in relation.hybrid],
                        phyrexian=list(relation.phyrexian),
                        phyrexian_any=relation.phyrexian_any,
                        spend_on_lesson=relation.lesson,
                    )
                )
            )
            details.append(
                f"waterbend {_yes(relation.waterbend)}; may decline {_yes(relation.can_decline)}"
            )
        for ordinal, target in enumerate(relation.targets, 1):
            legal = target.legal_at_resolution_start
            eligibility = "unknown" if legal is None else _yes(legal)
            division = getattr(target, "division", 0)
            share = f"; assigned {division}" if division else ""
            details.append(
                f"target {ordinal}, clause {target.clause + 1}: {self.fact_reference(target.reference)}{share}; "
                f"Legal when resolution began: {eligibility}"
            )
        if relation.context is not None:
            label = "watching" if relation.kind == 10 else "trigger context"
            details.append(f"{label} {self.fact_reference(relation.context)}")
        for reference in relation.remembered:
            details.append(f"remembered {self.fact_reference(reference)}")
        if relation.sacrifice is not None:
            details.append(
                "reserved sacrifice " + self.fact_reference(relation.sacrifice)
            )
        if relation.inherited_from is not None:
            details.append(
                f"source inherits abilities from {self.fact_reference(relation.inherited_from)}"
            )
        if relation.program_description is not None:
            details.append(f"captured program: {relation.program_description}")
        if relation.effect_execution_description is not None:
            details.append(f"effect execution: {relation.effect_execution_description}")
        for slot, reference in enumerate(relation.effect_execution_references, 1):
            # A card already placed in a pending library order is no longer
            # listed anywhere, so only its definition can name it.
            if reference.object not in self.names and reference.definition is not None:
                name = (
                    self.definition(reference.definition) + " (no current object link)"
                )
            else:
                name = self.fact_reference(reference)
            details.append(f"E{slot}: {name}")
        if relation.attackers is not None:
            details.append(f"only {relation.attackers} may attack")
        if relation.kind == 12:
            # `continuation.rs` packs the two schedule facts into bits.
            if relation.decision & 1:
                details.append("followed by an additional main phase")
            if relation.decision & 2:
                details.append("after this main phase (no intervening main phase)")
        if relation.trigger_damage:
            details.append(f"triggering event dealt {relation.trigger_damage} damage")
        if relation.source_transforms:
            details.append(
                f"source transform count at activation/trigger {relation.source_transforms}"
            )
        if relation.triggering_amount and not relation.trigger_damage:
            details.append(f"triggering amount {relation.triggering_amount}")
        division_remaining = getattr(relation, "division_remaining", 0)
        if division_remaining:
            details.append(f"remaining division {division_remaining}")
        if relation.resolutions_this_turn:
            details.append(
                f"ability resolutions this turn {relation.resolutions_this_turn}"
            )
        for output in relation.mana_outputs:
            for restricted, amounts in (
                (False, output.mana),
                (True, output.lesson),
            ):
                if any(amounts):
                    cost = ManaCost(
                        cost=[*amounts, 0],
                        mana_value=sum(amounts),
                        spend_on_lesson=restricted,
                    )
                    details.append(f"output mode {output.mode + 1}: {_mana(cost)}")
        return "; ".join(details) + "."

    def _players_lines(self) -> list[str]:
        state = self.state
        lines: list[str] = []
        for player in (state.agent, state.opponent):
            if (
                len(player.zone_counts) != 7
                or len(player.mana) != 6
                or len(player.lesson_mana) != 6
            ):
                raise TextEncodingError("unsupported player quantities")
            counts = "; ".join(
                f"{zone} {count}"
                for zone, count in zip(_ZONES, player.zone_counts, strict=True)
            )
            counter_text = ", ".join(
                f"{n} {kind}" for kind, n in player.counters.items()
            )
            counters = f"counters {counter_text}; " if counter_text else ""
            lines += [
                f"{self.name(player.id)}: life {player.life}; {counters}active {_yes(player.is_active)}; viewer {_yes(player.is_agent)}; {counts}.",
                "Mana pool: "
                + ", ".join(
                    f"{symbol} {count}"
                    for symbol, count in zip("WUBRGC", player.mana, strict=True)
                )
                + ".",
                "Restricted mana: "
                + ", ".join(
                    f"{symbol} {count}"
                    for symbol, count in zip("WUBRGC", player.lesson_mana, strict=True)
                )
                + f". Until-end-of-combat mana total: {player.combat_mana}.",
                f"Lessons in graveyard: {player.graveyard_lessons}.",
            ]
            for restricted in player.restricted_mana:
                lines.append(
                    f"Restricted mana for {_spending(restricted)}: "
                    + ", ".join(
                        f"{symbol} {count}"
                        for symbol, count in zip("WUBRGC", restricted.mana, strict=True)
                        if count
                    )
                    + "."
                )
            for pooled in player.pooled_mana_classes:
                if pooled.expiry == "end_of_turn":
                    expiry_text = "; expires at end of turn."
                elif pooled.expiry == "end_of_combat" or pooled.combat:
                    expiry_text = "; expires at end of combat."
                else:
                    expiry_text = "; expires at step end."
                lines.append(
                    "Of the mana above: "
                    + ", ".join(
                        f"{symbol} {count}"
                        for symbol, count in zip("WUBRGC", pooled.mana, strict=True)
                        if count
                    )
                    + (
                        f"; {spend_phrase(pooled.restriction)}"
                        if pooled.restriction
                        else ""
                    )
                    + (f"; puts {pooled.effect}" if pooled.effect else "")
                    + expiry_text
                )
            for source, kind in player.spent_graveyard_types:
                grantor = self.names.get(source, f"departed permanent {source}")
                lines.append(f"Used {grantor}'s {kind} graveyard play this turn.")
            for definition, legendary in player.combat_damage_sources:
                source = (
                    self.definition(definition)
                    if definition is not None
                    else "a face-down creature"
                )
                lines.append(
                    f"Dealt combat damage this turn by {source}"
                    f" ({'legendary' if legendary else 'nonlegendary'} then)."
                )
            if player.hand_only_until is not None:
                lines.append(
                    "Can cast spells only from hand, overriding permissions to cast "
                    f"from elsewhere, until {self.name(player.hand_only_until)} "
                    "begins a turn."
                )
            if player.hexproof:
                lines.append("Has hexproof.")
            if player.no_maximum_hand_size:
                lines.append("Has no maximum hand size for the rest of the game.")
            if player.enduring_story:
                lines.append("Has an enduring story for the rest of the game.")
            if player.speed:
                lines.append(f"Has speed {player.speed}.")
            if player.keeps_red_mana:
                lines.append("Keeps unspent red mana until end of turn.")
            if damage := player.noncombat_damage_taken_last_turn:
                lines.append(f"Took {damage} noncombat damage last turn.")
            if history := _turn_history(player):
                lines.append(f"This turn: {history}.")
            if count := player.spells_cast_last_turn:
                lines.append(
                    f"Last turn: cast {count} spell{'' if count == 1 else 's'}."
                )
            if player.extra_turns:
                lines.append(
                    f"Will take {player.extra_turns} extra turn(s) after this one."
                )
            if player.extra_turns_begun:
                lines.append(
                    f"Has begun {player.extra_turns_begun} extra turn(s) this game."
                )
            if player.cast_in_earlier_turn:
                lines.append("Has cast a spell in an earlier turn of this game.")
            if player.additional_combats:
                lines.append(
                    f"Has {player.additional_combats} additional combat phase(s) "
                    "still to come this turn."
                )
            if player.additional_upkeep_steps:
                lines.append(
                    f"Has {player.additional_upkeep_steps} additional upkeep step(s) "
                    "to take."
                )
            if player.additional_end_steps:
                lines.append(
                    f"Has {player.additional_end_steps} additional end step(s) "
                    "still to come this turn."
                )
            if state.shared_effects is None:
                for effect in player.effects:
                    lines.append(f"Effect: {self._effect(effect)}.")
            for position, definition in sorted(player.known_library.items()):
                lines.append(
                    f"Known library position {int(position) + 1} from top: {self.definition(int(definition))}."
                )
            counts: list[tuple[str, dict[int, int]]] = [
                ("Publicly known hand minima", player.known_hand)
            ]
            if player.main_counts is None:
                lines.append("Decklist: closed.")
            else:
                counts += [
                    ("Main deck", player.main_counts),
                    ("Unseen cards", player.unseen_counts or {}),
                    ("Initial sideboard", player.sideboard_counts or {}),
                    ("Remaining sideboard", player.remaining_sideboard_counts or {}),
                ]
            for label, quantities in counts:
                lines.append(
                    label
                    + ": "
                    + (
                        ", ".join(
                            f"{self.definition(int(key))} × {count}"
                            for key, count in sorted(
                                quantities.items(), key=lambda item: int(item[0])
                            )
                        )
                        or "empty"
                    )
                    + "."
                )
        return lines

    def _cards_lines(self) -> list[str]:
        state = self.state
        lines: list[str] = []
        for card in state.agent_cards + state.opponent_cards:
            characteristics = card.characteristics
            if card.zone == ZoneEnum.COMMAND:
                lines.append(
                    f"{self.name(card.id)} [command zone], controlled by {self.name(card.owner_id)}. {characteristics.text_box}"
                )
                continue
            optional = _type_flags(characteristics.card_types)
            if keywords := _keywords(characteristics.keywords):
                optional += f"; keywords {keywords}"
            if characteristics.printed_loyalty is not None:
                optional += f"; printed loyalty {characteristics.printed_loyalty}"
            if card.face_down:
                optional += (
                    "; foretold, face down (hidden from other players)"
                    if any(permission.foretold for permission in card.cast_permissions)
                    else "; face down in exile (hidden from players who cannot look at it)"
                )
            if card.x is not None:
                optional += f"; announced X {card.x}"
            if card.from_battlefield_this_turn:
                optional += "; put into the graveyard from the battlefield this turn"
            elif card.put_into_graveyard_this_turn:
                optional += "; put into the graveyard this turn"
            if card.discarded_this_turn:
                optional += "; discarded this turn"
            if card.drawn_this_turn:
                optional += "; drawn this turn"
            for kind, count in sorted(card.counters.items()):
                optional += f"; {kind.replace('_', ' ')} counters {count}"
            for permission in card.cast_permissions:
                optional += "; " + self._cast_permission(permission, int(card.zone))
            if card.chosen_creature_type:
                optional += f"; chosen {card.chosen_creature_type}"
            if card.colors:
                optional += f"; colors {', '.join(card.colors)}"
            mana_cost = characteristics.mana_cost
            cost = self._occurrence_cost(mana_cost, card.registry_key)
            lines.append(
                f"{self.name(card.id)} [{self.definition(card.registry_key)}]: owner {self.name(card.owner_id)}; zone {_enum(_ZONES, int(card.zone))}; card power/toughness {characteristics.power}/{characteristics.toughness}{cost}; mana value {mana_cost.mana_value}{optional}; unlisted type and keyword flags false; token {_yes(card.is_token)}; legendary {_yes(characteristics.is_legendary)}; Ally {_yes(characteristics.is_ally)}; Lesson {_yes(characteristics.is_lesson)}; ward mana value {characteristics.ward_cost}{_ward_life(characteristics)}; kicker mana value {characteristics.kicker_cost}. Rules: {characteristics.text_box or '(empty)'}"
            )
        if not state.agent_cards and not state.opponent_cards:
            lines.append("Empty.")
        return lines

    def _cast_permission(self, permission: managym.CastPermission, zone: int) -> str:
        # A cast-only grant never plays a land face (CR 305.9), so it has no
        # land-play term; a land under it shows no cost.
        terms = []
        if permission.cost is not None:
            terms.append(f"cast for {_mana(permission.cost)}")
        elif permission.play_lands:
            terms.append("as a land play")
        if permission.cost_increase is not None:
            terms.append(f"which costs {_mana(permission.cost_increase)} more to cast")
        if permission.lands_enter_tapped:
            terms.append("a land played this way enters tapped")
        if permission.pay_life:
            terms.append("paying life equal to mana value instead of the mana cost")
        if permission.put_lore_counter_on_source:
            terms.append("they put a lore counter on its source this turn")
        if permission.flashback:
            terms.append("with flashback, exiling the spell when it leaves the stack")
        if permission.harmonize:
            terms.append(
                "with harmonize, optionally tapping a creature to reduce it, "
                "exiling the spell when it leaves the stack"
            )
        if permission.on_adventure:
            terms.append("permanent spell only")
        if permission.this_turn:
            terms.append("this turn only")
        if permission.through_next_turn:
            terms.append("until the end of their next turn")
        if permission.until_your_next_end_step:
            terms.append("until their next end step")
        if permission.one_of:
            terms.append("only one of its group")
        if permission.own_turn_only:
            terms.append("during their own turn only")
        if permission.after_turn is not None:
            terms.append(f"only after turn {permission.after_turn}")
        if permission.source_permanent_id is not None:
            terms.append(
                f"permission follows the controller of {self.name(permission.source_permanent_id)}"
                if permission.follows_source_controller
                else f"while they control {self.name(permission.source_permanent_id)}"
            )
        if permission.flash:
            terms.append("as though it had flash")
        if permission.any_mana:
            terms.append("spending mana of any type")
        if permission.waterbend:
            terms.append("generic may be paid by waterbending")
        if permission.prepared:
            terms.append("prepared copy, kept while linked to its source")
        if permission.warped:
            terms.append("warped")
        if permission.condition is not None:
            terms.append(f"only if {permission.condition}")
        verb = "played" if permission.play_lands else "cast"
        return (
            f"may be {verb} from {_enum(_ZONES, zone)} by {self.name(permission.player_id)}"
            + (": " + ", ".join(terms) if terms else "")
        )

    def _permanents_lines(self) -> list[str]:
        state = self.state
        lines: list[str] = []
        for permanent in state.agent_permanents + state.opponent_permanents:
            characteristics = permanent.characteristics
            optional = ""
            if permanent.blocked:
                optional += "; blocked"
            if (
                permanent.entry_controller_id is not None
                and permanent.entry_controller_id != permanent.controller_id
            ):
                entered_under = (
                    "your"
                    if permanent.entry_controller_id == state.agent.id
                    else f"{self.name(permanent.entry_controller_id)}'s"
                )
                optional += f"; entered under {entered_under} control"
            if permanent.first_strike_participant:
                optional += "; participated in the first-strike damage step"
            if permanent.dealt_combat_damage:
                optional += "; has dealt combat damage since entering"
            if permanent.attacking:
                optional += "; attacking"
            if permanent.colors is not None:
                optional += f"; colors {', '.join(permanent.colors) or 'colorless'}"
            if permanent.keyword_counter_timestamps:
                optional += f"; keyword counter timestamps {permanent.keyword_counter_timestamps}"
            if permanent.chosen:
                optional += f"; chosen {permanent.chosen}"
            if permanent.temp_subtypes:
                optional += f"; temporary subtypes {', '.join(permanent.temp_subtypes)}"
            if permanent.exhausted_abilities:
                optional += f"; exhaust abilities used {permanent.exhausted_abilities}"
            if permanent.power_up_activations:
                optional += (
                    f"; power-up abilities activated {permanent.power_up_activations}"
                )
            if permanent.phased_out:
                optional += "; phased out"
            for designation in permanent.designations:
                optional += f"; {designation}"
            if permanent.class_level:
                optional += f"; class level {permanent.class_level}"
            if permanent.chosen_modes:
                optional += f"; modes already chosen {sorted(permanent.chosen_modes)}"
            if permanent.counters_put_this_turn:
                kinds = ", ".join(
                    kind.replace("_", " ") for kind in permanent.counters_put_this_turn
                )
                optional += f"; controller put counters on it this turn: {kinds}"
            if characteristics.printed_loyalty is not None:
                optional += f"; printed loyalty {characteristics.printed_loyalty}"
            if permanent.loyalty_activated_this_turn:
                optional += "; activated a loyalty ability this turn"
            if permanent.once_each_turn_used:
                optional += (
                    "; once-each-turn abilities used this turn "
                    f"{permanent.once_each_turn_used}"
                )
            if permanent.granted_firebending:
                optional += (
                    f"; firebending {permanent.granted_firebending} until end of turn"
                )
            if keywords := _keywords(characteristics.keywords):
                optional += f"; effective keywords {keywords}"
            optional += self._characteristics(permanent)
            if state.shared_effects is not None:
                optional += f"; timestamp rank {self.timestamp_ranks[permanent.id if permanent.timestamp is None else permanent.timestamp]}"
            printing = (
                f" [{self.definition(permanent.registry_key)}]"
                if permanent.registry_key >= 0
                else ""
            )
            cost = self._occurrence_cost(
                characteristics.mana_cost,
                -1 if permanent.face_down else permanent.registry_key,
            )
            lines.append(
                f"{self.name(permanent.id)}{printing}: owner {self.name(permanent.owner_id)}; controller {self.name(permanent.controller_id)}; power/toughness {characteristics.power}/{characteristics.toughness}; damage {permanent.damage}; tapped {_yes(permanent.tapped)}; summoning sick {_yes(permanent.is_summoning_sick)}; +1/+1 counters {permanent.plus1_counters}; animated {_yes(permanent.is_animated)}; holds exile link {_yes(permanent.has_exile_link)}; cannot be blocked this turn {_yes(permanent.cant_be_blocked_this_turn)}; exile if dies this turn {_yes(permanent.exile_if_dies_this_turn)}{optional}; unlisted effective keywords false{cost}; mana value {permanent.mana_value}{_type_flags(characteristics.card_types)}; unlisted type flags false; token {_yes(permanent.is_token)}; legendary {_yes(characteristics.is_legendary)}; Ally {_yes(characteristics.is_ally)}; Lesson {_yes(characteristics.is_lesson)}; ward mana value {characteristics.ward_cost}{_ward_life(characteristics)}. Rules: {characteristics.text_box or '(empty)'}"
            )
        if not state.agent_permanents and not state.opponent_permanents:
            lines.append("Empty.")
        return lines

    def _characteristics(self, permanent: managym.Permanent) -> str:
        """Effect-derived state, rendered only when present so other text is unchanged."""
        parts = [
            f"{kind.replace('_', ' ')} counters {count}"
            for kind, count in sorted(permanent.counters.items())
            if count
        ]
        if permanent.face_down:
            parts.append("face down")
        if permanent.attached_to is not None:
            parts.append(f"attached to {self.name(permanent.attached_to)}")
        if permanent.name is not None:
            parts.append(f"name set to {permanent.name}")
        if permanent.creature_types is not None:
            types = ", ".join(permanent.creature_types) or "none"
            parts.append(f"creature types set to {types}")
        if permanent.is_granted_land:
            parts.append("land through an effect")
        if permanent.attacked_permanent is not None:
            parts.append(f"attacking {self.name(permanent.attacked_permanent)}")
        if permanent.blocking is not None:
            parts.append(f"blocking {self.name(permanent.blocking)}")
        for ability, qualities in (
            ("hexproof", permanent.hexproof_from),
            ("protection", permanent.protection_from),
        ):
            for quality in qualities:
                label = (
                    f"{quality} sources" if quality in _SOURCE_CARD_TYPES else quality
                )
                parts.append(f"{ability} from {label}")
        if permanent.abilities_lost:
            if remaining := permanent.remaining_activated_abilities:
                noun = "ability" if len(remaining) == 1 else "abilities"
                parts.append(
                    "has lost base abilities; "
                    f"remaining activated {noun} {' | '.join(remaining)}"
                )
            else:
                parts.append("has lost all abilities")
        if permanent.back_face_up is not None:
            face = "back" if permanent.back_face_up else "front"
            parts.append(f"double-faced with {face} face up")
        if permanent.transforms:
            parts.append(f"transformed {permanent.transforms} times")
        for index, count in permanent.ability_resolutions:
            parts.append(
                f"ability {index + 1} resolved {count} time{'s' if count != 1 else ''} this turn"
            )
        for index, count in permanent.activation_resolutions:
            parts.append(
                f"activated ability {index + 1} resolved {count} time{'s' if count != 1 else ''} this turn"
            )
        if permanent.used_abilities:
            used = ", ".join(str(index + 1) for index in permanent.used_abilities)
            parts.append(f"used-up abilities {used}")
        if permanent.attacked_this_turn:
            parts.append("attacked this turn")
        if permanent.kicked:
            parts.append(self.taken_cost(permanent.registry_key).taken)
        if permanent.cast_with:
            parts.append(f"cast with {permanent.cast_with.lower()}")
        if permanent.entered_this_turn:
            parts.append("entered this turn")
        for seat in permanent.combat_damage_to_players:
            parts.append(f"dealt combat damage to seat {seat} this turn")
        for target in permanent.damaged_permanents:
            parts.append(f"dealt damage to {self.name(target)} this turn")
        for vehicle in permanent.crewed_vehicles:
            parts.append(f"crewed {self.name(vehicle)} this turn")
        for chosen in permanent.chosen_permanents:
            parts.append(f"chose {self.name(chosen)}")
        if permanent.dealt_damage_this_turn:
            parts.append("dealt damage this turn")
        if permanent.copy is not None:
            parts.append(self._copy(permanent.copy))
        if self.state.shared_effects is None:
            parts.extend(
                f"effect {self._effect(effect)}" for effect in permanent.effects
            )
        return "".join(f"; {part}" for part in parts)

    def _copy(self, copy: managym.CopyEffect) -> str:
        """A copy effect: what it copies, and the exceptions in its copiable values."""
        exceptions = " and ".join(effect_phrase(effect) for effect in copy.exceptions)
        source = (
            self.definition(copy.registry_key)
            if copy.registry_key >= 0
            else "a nameless permanent"
        )
        return f"copy of {source}" + (f", except {exceptions}" if exceptions else "")

    def _effect_object(self, reference: managym.EffectObject) -> str:
        if reference.object_id is None:
            raise TextEncodingError("unavailable shared-effect object")
        if reference.incarnation is None:
            return self.name(reference.object_id)
        try:
            return self.objects[reference.object_id, reference.incarnation]
        except KeyError as error:
            if any(named == reference.object_id for named, _ in self.objects):
                reason = "stale shared-effect incarnation"
            else:
                reason = "unresolved shared-effect object"
            raise TextEncodingError(reason) from error

    def _shared_effect_lines(self) -> list[str]:
        lines: list[str] = []
        for index, record in enumerate(self.state.shared_effects or [], 1):
            # A source that left the public board joins to nothing; the effect
            # still names its definition.
            source = (
                f"; exact source {self._effect_object(record.source)}"
                if record.source is not None and record.source.object_id is not None
                else ""
            )
            members = ", ".join(
                f"{self._effect_object(member.target)} (record {member.order + 1})"
                for member in record.members
            )
            lines.append(
                f"Effect {index}: {self._effect(record.effect)}; timestamp rank "
                f"{self.timestamp_ranks[record.effect.timestamp]}; controller "
                f"{self.name(record.controller_id)}{source}; affects {members}."
            )
        return lines

    def _effect(self, effect: managym.ContinuousEffect) -> str:
        """One continuous-effect record: how long, what, and its source."""
        until = {
            "EndOfTurn": "until end of turn: ",
            "WhileYouControlSource": "while its source's controller controls it: ",
            "UntilYourNextTurn": "until its controller's next turn: ",
            "UntilEndOfYourNextTurn": "until the end of its controller's next turn: ",
            "UntilSourceCastFromExile": "until its source card is cast from exile: ",
            "ControllersNextUntapStep": "through its controller's next untap step: ",
            "YourNextUntapStep": "through its record controller's next untap step: ",
            "WhileSourceOnBattlefield": "while its source remains on the battlefield: ",
            "EndOfCombat": "until end of combat: ",
            "WhileYouControlAffected": "until its record controller loses control of it: ",
        }.get(effect.duration, "")
        if effect.duration.startswith("WhileAffectedHasCounter("):
            until = "while it has the counter: "
        source = (
            f" (from {self.definition(effect.source_registry_key)})"
            if effect.source_registry_key is not None
            else ""
        )
        phrase = effect_phrase(effect)
        # A player's grant is described as "You…" for the holder's own plate.
        # Here "you" is the viewer, and the line already names who it affects.
        if effect.modification == "GrantStatic":
            phrase = phrase.removeprefix("You: ").removeprefix("You ")
        return f"{until}{phrase}{source}"

    def _definitions_lines(self) -> list[str]:
        capture = self.capture
        lines: list[str] = []
        for key in sorted(capture.definitions, key=int):
            definition = capture.definitions[key]
            types = " ".join(definition.supertypes + definition.types.types)
            optional = ""
            if definition.power is not None and definition.toughness is not None:
                optional += (
                    f"; power/toughness {definition.power}/{definition.toughness}"
                )
            elif definition.power is not None:
                optional += f"; power {definition.power}"
            elif definition.toughness is not None:
                optional += f"; toughness {definition.toughness}"
            if definition.printed_loyalty is not None:
                optional += f"; printed loyalty {definition.printed_loyalty}"
            if definition.subtypes:
                optional += f"; subtypes {', '.join(definition.subtypes)}"
            if keywords := _keywords(definition.keywords):
                optional += f"; keywords {keywords}"
            if definition.kicker is not None:
                optional += f"; kicker {_mana(definition.kicker)}"
            if definition.ward is not None:
                optional += f"; ward {_mana(definition.ward)}"
            if definition.ward_life is not None:
                optional += f"; ward: pay {definition.ward_life} life"
            cost = (
                "no mana cost"
                if definition.mana_cost is None
                else f"cost {_mana(definition.mana_cost)}"
            )
            lines.append(
                f"{self.definition(int(key))} — {definition.name}. {types}; {cost}{optional}; unlisted keywords false; token {_yes(definition.is_token)}. Rules: {definition.text_box or '(empty)'}"
            )
        return lines

    def _check_opponent_hand(self) -> None:
        capture, state = self.capture, self.state
        hand = {card.id for card in state.opponent_cards if card.zone == ZoneEnum.HAND}
        if capture.opponent_hand is not None:
            if hand != set(capture.opponent_hand):
                raise TextEncodingError("opponent hand identity in capture")
            return
        # Historical captures have no explicit hand references.
        controls_opponent = (
            next(
                (
                    relation.controller
                    for relation in reversed(capture.frames)
                    if relation.kind == 13
                    and relation.mode == 1
                    and relation.context is not None
                    and relation.context.player == state.opponent.player_index
                ),
                state.opponent.player_index,
            )
            == state.agent.player_index
        )
        searching_opponent = any(
            relation.kind == 6
            and relation.decision == 25
            and relation.controller == state.agent.player_index
            and relation.context is not None
            and relation.context.player == state.opponent.player_index
            for relation in capture.frames
        )
        if hand and not (searching_opponent or controls_opponent):
            raise TextEncodingError("opponent hand identity in capture")

    def render(self) -> tuple[str, tuple[TextAction, ...]]:
        capture, state = self.capture, self.state
        identity, frame = capture.observation, capture.observation.decision
        if frame is None:
            raise TextEncodingError("no acting decision")
        if (
            frame.revision != identity.revision
            or frame.actor != identity.viewer
            or state.agent.player_index != identity.viewer
            or capture.continuation.actor != frame.actor
            or state.game_over
            or state.recent_events
            or capture.observation.events
            or capture.continuation.recent_facts
        ):
            raise TextEncodingError(
                "inconsistent acting decision or unsupported event increment"
            )
        if capture.continuation.stage not in _STAGES:
            raise TextEncodingError("unsupported continuation stage")
        if (
            not 0 <= capture.history.capacity <= 32
            or len(capture.history.rows) > capture.history.capacity
        ):
            raise TextEncodingError("invalid public history bound")
        if len(frame.offers) != len(state.action_space.actions) or not frame.offers:
            raise TextEncodingError("incomplete action/offer binding")
        if len({offer["id"] for offer in frame.offers}) != len(frame.offers):
            raise TextEncodingError("duplicate offer identity")
        self._check_opponent_hand()
        lines = [
            "You are choosing one legal action in the current game.",
            "Return only one listed action reference, such as A0. No other text.",
            "All legal alternatives are listed. Further choices occur only when offered.",
            "Optional details are shown when provided; unavailable facts are marked explicitly.",
            "",
            *(
                ["A creature died this turn."]
                if state.turn.creature_died_this_turn
                else []
            ),
            *([f"It is {state.turn.day_night}."] if state.turn.day_night else []),
            f"Turn {state.turn.turn_number}. Phase: {_enum(_PHASES, int(state.turn.phase))}. Step: {_enum(_STEPS, int(state.turn.step))}.",
            f"Active player: {self.name(state.turn.active_player_id)}. Acting player: {self.name(state.turn.agent_player_id)}.",
            *(
                [f"Previous turn's active player: {self.name(last_turn_player_id)}."]
                if (last_turn_player_id := state.turn.last_turn_player_id) is not None
                else []
            ),
            f"Decision: {_enum(_SPACES, int(state.action_space.action_space_type))}. Game over: {_yes(state.game_over)}. Won: {_yes(state.won)}.",
            "",
            f"Decklists: {'closed (neither player knows the opponent list)' if state.decklists_closed else 'open (both players know both lists)'}.",
            "Players:",
        ]
        lines.extend(self._players_lines())
        lines += [
            "Opponent's other hand identities and both library orders are unavailable.",
            "",
            "Visible cards outside the battlefield and stack (separate aliases for separate copies):",
        ]
        lines.extend(self._cards_lines())
        lines += ["", "Visible outside-game candidates:"]
        for card in state.agent_sideboard:
            lines.append(
                f"{self.name(card.candidate_id)} [{self.definition(card.registry_key)}]: owner {self.name(card.owner_id)}. Rules: {card.text_box or '(empty)'}"
            )
        if not state.agent_sideboard:
            lines.append("Empty.")
        lines += ["", "Battlefield effective state:"]
        lines.extend(self._permanents_lines())
        if self.state.shared_effects:
            lines.extend(("", "SHARED CONTINUOUS EFFECTS"))
            lines.extend(self._shared_effect_lines())
        lines += ["", "Stack (native order, top to bottom):"]
        for index, item in enumerate(state.stack_objects):
            stack_frame = capture.frames[index]
            if stack_frame.kind != int(item.kind) + 1:
                raise TextEncodingError("stack/continuation order mismatch")
            # Shared native frames own exact target incarnations and clauses.
            targets = [
                f"clause {target.clause + 1}: {self.fact_reference(target.reference)}"
                for target in stack_frame.targets
            ]
            source = self.fact_reference(stack_frame.source)
            details = [
                f"controller {self.name(item.controller_id)}",
                f"source {source}",
            ]
            if item.ability_resolutions:
                details.append(
                    f"prior resolutions this turn: {item.ability_resolutions}"
                )
            for seat in item.combat_damage_to_players:
                details.append(f"source dealt combat damage to seat {seat} this turn")
            if item.description:
                details.append(item.description)
            details.extend(_selectors(item.chosen_mode, item.ability_index))
            if item.x:
                details.append(f"X = {item.x}")
            if item.granted_keywords is not None and (
                granted := _keywords(item.granted_keywords)
            ):
                details.append(f"granted keywords {granted}")
            if item.cast_from_graveyard:
                details.append("cast from graveyard")
            if item.mana_spent:
                details.append(f"spent {item.mana_spent} mana to cast")
            if item.kicked:
                details.append(self.taken_cost(item.source_card_registry_key).taken)
            beamed = item.cast_with == "BeamMeUp"
            if item.cast_with:
                keyword = "beam me up" if beamed else item.cast_with.lower()
                details.append(f"cast with {keyword}")
            if item.sneak_defender is not None:
                details.append(
                    f"enters attacking {self.name(item.sneak_defender)} if still legal"
                )
            if item.from_prepared:
                details.append("prepare spell")
            if item.flashback:
                exiled = "exiled as it leaves the stack"
                details.append(exiled if beamed else f"cast with flashback ({exiled})")
            if item.chosen_creature_type:
                details.append(f"chosen {item.chosen_creature_type}")
            if item.colors:
                details.append(f"colors {', '.join(item.colors)}")
            if targets:
                details.append("targets " + ", ".join(targets))
            spell = ""
            if (card := item.characteristics) is not None:
                keywords = _keywords(card.keywords)
                if card.printed_loyalty is not None:
                    details.append(f"printed loyalty {card.printed_loyalty}")
                cost = self._occurrence_cost(
                    card.mana_cost, item.source_card_registry_key, spell_name=card.name
                )
                spell = (
                    f" Spell: owner {self.name(item.owner_id)}; copy {_yes(item.is_copy)}; "
                    f"power/toughness {card.power}/{card.toughness}{cost}; "
                    f"mana value {item.effective_mana_value}{_type_flags(card.card_types)}"
                    f"{f'; keywords {keywords}' if keywords else ''}; unlisted type and keyword flags false; "
                    f"legendary {_yes(card.is_legendary)}. Rules: {card.text_box or '(empty)'}"
                )
            source = (
                f" [{self.definition(item.source_card_registry_key)}]"
                if item.source_card_registry_key >= 0
                else ""
            )
            lines.append(
                f"{self.name(item.stack_object_id)}: {_enum(('spell', 'activated ability', 'triggered ability'), item.kind)}{source}; {'; '.join(details)}.{spell}"
            )
        if not state.stack_objects:
            lines.append("Empty.")
        context = capture.continuation
        lines += [
            "",
            "Current continuation:",
            f"Stage: {context.stage.replace('_', ' ')}. {context.instruction}",
        ]
        if context.source is not None:
            lines.append(f"Source: {self.decision_object(context.source)}.")
        if context.announcing is not None:
            lines.append(
                f"Announcing this {context.announcing.replace('_', ' ')}: "
                "it is on the stack until its costs are paid."
            )
        if context.stage in {
            "partition_piles",
            "choose_pile",
            "divide",
            "retarget",
            "additional_cost",
        }:
            # Older captures carry the retarget prefix only as a summary.
            lines.extend(
                fact
                for fact in context.pending
                if context.retarget is None
                or not fact.startswith("New targets chosen so far: ")
            )
        if context.retarget is not None:
            chosen = context.retarget.chosen
            subject = context.retarget.subject
            if subject.kind == "stack":
                label = self.name(subject.id)
                if "(" not in label:
                    label = f"{label} ({subject.label})"
            else:
                label = f"a copy of {subject.label}"
                if subject.original is not None:
                    label += f" (original {self.name(subject.original)})"
            lines.append(f"Choose target {len(chosen) + 1} for {label}.")
            if chosen:
                lines.append(
                    "New targets chosen so far: "
                    + ", ".join(
                        self.decision_object(target) if target else "unavailable"
                        for target in chosen
                    )
                    + "."
                )
        if context.chosen_mode is not None:
            lines.append(f"Chosen mode: {context.chosen_mode + 1}.")
        if context.targets:
            lines.append(
                "Selected targets in order: "
                + "; ".join(
                    f"clause {target.clause + 1}: {self.decision_object(target.object)}"
                    for target in context.targets
                )
                + "."
            )
        if context.copy_order:
            lines.append(
                "Ordered copy recipients: "
                + ", ".join(
                    self.decision_object(target) for target in context.copy_order
                )
                + "."
            )
        if context.paid:
            lines.append(
                "Committed to this cost: "
                + "; ".join(paid.phrase for paid in context.paid)
                + "."
            )
        elif context.reserved_sacrifice is not None:
            # Frames recorded before `paid` name the chosen sacrifice only here.
            lines.append(
                f"Reserved sacrifice: {self.decision_object(context.reserved_sacrifice)}."
            )
        if context.mana_cost is not None:
            lines.append(f"Outstanding mana cost: {context.mana_cost}.")
        if context.mana_progress is not None:
            progress = context.mana_progress
            lines.append(
                f"Mana to produce: {progress.remaining} left · {progress.floating} floating."
            )
        lines += ["", "Bound public card definitions:"]
        lines.extend(self._definitions_lines())
        lines += [
            "",
            f"Public policy history v1: chronological suffix, capacity {capture.history.capacity} records; no writable model memory.",
        ]
        for row in capture.history.rows:
            lines.append(
                f"{_enum(('Arrival', 'Damage', 'Life change', 'Cast', 'Resolved', 'Countered'), row.kind)}: amount {row.amount}; source {self.history_reference(row.source)}; target {self.history_reference(row.target)}."
            )
        if not capture.history.rows:
            lines.append("Empty." if capture.history.capacity else "History disabled.")
        lines.extend(_memory_lines(read_records(state.decision_memory_json())))
        if capture.frames:
            lines += ["", "Current stack and continuation relations:"]
            lines.extend(
                self.relation(index, relation)
                for index, relation in enumerate(capture.frames)
            )
        lines += ["", "Legal actions:"]
        actions: list[TextAction] = []
        for index, (offer, descriptor) in enumerate(
            zip(frame.offers, state.action_space.actions, strict=True)
        ):
            if (
                offer["actor"] != frame.actor
                or offer["choices"]
                or offer["source"] is not None
                or offer["help"] is not None
                or offer["verb"] != self.action_verb(descriptor)
            ):
                raise TextEncodingError("unsupported or inconsistent native offer")
            description = self.action(descriptor)
            reference = f"A{index}"
            command = Command(
                f"text:{capture.digest}:{reference}", frame.revision, offer["id"]
            )
            actions.append(TextAction(reference, description, command))
            lines.append(f"{reference} — {description}.")
        return "\n".join(lines) + "\n", tuple(actions)


_MEMORY_ROLES = ("none", "You", "Opponent")
_KICKER = CastOption(taken="kicked", cost="kicker")


def _production(alternative: tuple[int, int, int, int, int, int]) -> str:
    symbols = "".join(
        f"{{{symbol}}}" * count for symbol, count in zip("WUBRGC", alternative)
    )
    return symbols or "nothing"


def _memory_reference(reference: DecisionReference, snapshot: str) -> str:
    status = ", ".join(
        label
        for label, value in (
            ("tapped", reference.tapped),
            ("ready", reference.ready),
            ("attacking", reference.attacking),
            ("blocking", reference.blocking),
        )
        if value
    )
    mana = " or ".join(_production(m) for m in reference.mana) or "none"
    return (
        f"{reference.name or 'unavailable'} ({snapshot}; role "
        f"{_MEMORY_ROLES[reference.role]}; P/T {reference.power}/"
        f"{reference.toughness}; status {status or 'none'}; untapped mana {mana})"
    )


def _memory_lines(memory: list[DecisionRecord]) -> list[str]:
    """Whole-game opponent records with each historical snapshot printed once.

    A log repeats the same untapped sources at many choices; printing each
    snapshot beside every reference grew a prompt by kilobytes per record.
    Aliases keep every snapshot exactly while context changes avoid repeating
    unchanged turn, board and mana-source values between adjacent records.
    """
    if not memory:
        return []
    snapshots: dict[str, str] = {}
    references_seen: dict[str, str] = {}

    def reference_alias(reference: DecisionReference) -> str:
        rules = (
            snapshots.setdefault(reference.description, f"H{len(snapshots) + 1}")
            if reference.description
            else "rules snapshot unavailable"
        )
        snapshot = _memory_reference(reference, rules)
        return references_seen.setdefault(snapshot, f"M{len(references_seen) + 1}")

    def reference_group(references: list[DecisionReference]) -> str:
        # Compress adjacent equals only: order and multiplicity remain exact.
        groups = groupby(reference_alias(reference) for reference in references)
        parts: list[str] = []
        for key, group in groups:
            count = sum(1 for _ in group)
            parts.append(key if count == 1 else f"{count}× {key}")
        return ", ".join(parts) or "none"

    records: list[str] = []
    previous: dict[str, str] = {}
    for record in memory:
        context, choice = record.context, record.choice
        # Only context is inherited. Empty response/choice groups are explicit,
        # so a disappearing source or target cannot survive by omission.
        fields = {
            "turn": str(context.turn),
            "phase": str(context.phase),
            "step": str(context.step),
            "life": "/".join(map(str, context.life)),
            "hand": "/".join(map(str, context.hand)),
            "board": " | ".join(
                "/".join(map(str, counts)) for counts in context.board_counts
            ),
            "mana": reference_group(context.mana_sources),
        }
        changes = [
            f"{label}: {value}"
            for label, value in fields.items()
            if previous.get(label) != value
        ]
        previous = fields
        selectors = [
            f"{label}: {value}"
            for label, value in (
                ("mode", choice.mode),
                ("ability", choice.ability),
                ("named", choice.named),
                ("declared", choice.declared),
            )
            if value is not None
        ]
        records.append(
            f"{record.ordinal + 1}. {record.kind}/{choice.kind or 'unavailable'}; "
            f"actor: {'You' if record.actor == 1 else 'Opponent'}; count: {record.count}; span: {record.first_position}..{record.last_position}; "
            + "; ".join(
                [
                    *changes,
                    *selectors,
                    f"Response: {reference_group(record.response)}",
                    f"Chosen subjects: {reference_group(choice.references)}",
                ]
            )
        )
    return [
        "",
        "Decision history, chronological whole-game public signals "
        "(decision/choice; paired life/hand values and board rows are You/Opponent; "
        "board counts are total/tapped/land/creature/artifact/enchantment/"
        "planeswalker/battle; role is the viewer-relative controller, or owner "
        "off the battlefield; P/T is effective on the battlefield and 0/0 "
        "elsewhere; M aliases name complete historical reference snapshots, "
        "H aliases name effective rules snapshots at that choice; "
        "context fields turn, phase, step, life, hand, board and mana are printed "
        "in full on the first record, then only when changed from the previous "
        "record; omitted context fields keep their previous values; none clears "
        "a reference group; mana lists untapped mana sources; choice selectors, "
        "Response and Chosen subjects apply only to their own record):",
        *records,
        "",
        "Historical reference snapshots:",
        *(f"{key} — {description}" for description, key in references_seen.items()),
        "",
        "Historical rules snapshots:",
        *(f"{key} — {description}" for description, key in snapshots.items()),
    ]


def render_decision(capture_json: str, *, max_bytes: int = 262_144) -> TextDecision:
    """Pure projection of retained capture JSON; unknown fields fail closed."""
    try:
        capture = DecisionInput.model_validate_json(capture_json)
        payload = json.loads(capture_json)
        del payload["digest"]
        digest = sha256(
            json.dumps(
                payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        if digest != capture.digest:
            raise TextEncodingError("capture digest mismatch")
        text, actions = _Renderer(capture).render()
    except (
        ValidationError,
        KeyError,
        TypeError,
        IndexError,
        json.JSONDecodeError,
    ) as error:
        raise TextEncodingError(f"unsupported capture: {error}") from error
    size = len(text.encode())
    if max_bytes < 1 or size > max_bytes:
        raise RepresentationOverflow(
            f"complete prompt has {size} bytes; budget {max_bytes}"
        )
    return TextDecision(
        REPRESENTATION_VERSION, text, actions, capture_json, capture.digest
    )


def capture_text_decision(
    env: managym.Env, *, history_capacity: int = 0, max_bytes: int = 262_144
) -> TextDecision:
    actor = env.current_agent_index()
    if actor is None:
        raise TextEncodingError("no acting decision")
    try:
        capture = env.capture_decision(actor, history_capacity)
    except Exception as error:  # Native capture admission fails before mutation.
        raise TextEncodingError(str(error)) from error
    return replace(
        render_decision(capture.to_json(), max_bytes=max_bytes), native_capture=capture
    )


def resolve_action(decision: TextDecision, response: str) -> Command:
    reference = response.strip()
    if not re.fullmatch(r"A(?:0|[1-9][0-9]*)", reference):
        raise ResponseProtocolError("return exactly one listed action reference")
    for action in decision.actions:
        if action.reference == reference:
            return action.command
    raise ResponseProtocolError("unknown action reference")


def submit_response(
    env: managym.Env, decision: TextDecision, response: str
) -> SemanticTransition:
    """Parse first, then submit once through the originating native authority."""
    command = resolve_action(decision, response)
    if decision.native_capture is None:
        raise SemanticContractError(
            "offline capture has no live origin", code="wrong_origin"
        )
    try:
        result = env.execute_captured_command_json(
            decision.native_capture, command.to_json()
        )
    except Exception as error:  # PyO3 errors are normalized at the native boundary.
        message = str(error)
        raise SemanticContractError(message, code=message.split(":", 1)[0]) from error
    return SemanticTransition.from_json(result)
