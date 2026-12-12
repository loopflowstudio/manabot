"""Protocol-v1 viewer projection of a native managym ``Observation``.

``serialize_observation`` turns an engine observation into the JSON
``projection`` carried by an experience frame, ``redact_observation`` removes
the opponent's hidden hand so the projection is viewer-safe, and
``describe_actions`` / ``offer_verb`` name the legal actions as protocol-v1
offers. Academy uses this to render live tables and traces; manabot uses the
same functions to record replay and teacher evidence, so recorded frame hashes
depend on the default projection byte for byte. ``include_details`` adds current
Academy's existing native pools and chooser-visible inspection cards; default
serialization remains byte-identical for frozen evidence readers.
"""

from __future__ import annotations

from enum import IntEnum
import json
from typing import Any

import managym
from managym.decision_capture import KEYWORD_NAMES
from managym.enums import (
    ActionEnum,
    ActionSpaceEnum,
    PhaseEnum,
    StepEnum,
    ZoneEnum,
)
from managym.experience import LegacyHeroObservation

# The protocol-v1 projection labels seat 0 "Hero" and seat 1 "Villain".
HERO_PLAYER_INDEX = 0
ACTION_LABELS = {
    "PRIORITY_PLAY_LAND": "Play land",
    "PRIORITY_CAST_SPELL": "Cast spell",
    "PRIORITY_ACTIVATE_ABILITY": "Activate ability",
    "DECLARE_ATTACKER": "Declare attacker",
    "DECLARE_BLOCKER": "Declare blocker",
    "CHOOSE_TARGET": "Choose target",
}


def enum_name(enum_type: type[IntEnum], value: Any) -> str:
    """Name a native enum value, or its integer when the mirror lacks it."""
    try:
        return enum_type(int(value)).name
    except Exception:
        return str(int(value))


def _mana_symbols(cost: managym.ManaCost) -> str:
    colored = "".join(
        f"{{{symbol}}}" * int(count)
        for symbol, count in zip("WUBRGC", cost.cost, strict=True)
    )
    hybrid = "".join(f"{{{'WUBRG'[a]}/{'WUBRG'[b]}}}" for a, b in cost.hybrid)
    phyrexian = (
        "".join(
            f"{{{symbol}/P}}" * count
            for symbol, count in zip("WUBRG", cost.phyrexian, strict=True)
        )
        + "{P}" * cost.phyrexian_any
    )
    generic = (
        int(cost.mana_value)
        - sum(cost.cost)
        - len(cost.hybrid)
        - sum(cost.phyrexian)
        - cost.phyrexian_any
    )
    return (f"{{{generic}}}" if generic else "") + colored + hybrid + phyrexian or "{0}"


def _serialize_cast_permission(permission: managym.CastPermission) -> dict[str, Any]:
    """Only set terms are written, matching the protocol's omissions."""
    terms: dict[str, Any] = {"player_id": int(permission.player_id)}
    if permission.cost is not None:
        terms["cost"] = _mana_symbols(permission.cost)
    if permission.cost_increase is not None:
        terms["cost_increase"] = _mana_symbols(permission.cost_increase)
    for key in (
        "this_turn",
        "through_next_turn",
        "own_turn_only",
        "flash",
        "any_mana",
        "waterbend",
        "foretold",
        "flashback",
        "follows_source_controller",
        "harmonize",
        "on_adventure",
        "prepared",
        "face_down",
        "play_lands",
        "pay_life",
        "put_lore_counter_on_source",
        "until_your_next_end_step",
        "one_of",
        "lands_enter_tapped",
        "warped",
    ):
        if getattr(permission, key):
            terms[key] = True
    if permission.condition is not None:
        terms["condition"] = str(permission.condition)
    for key in ("after_turn", "source_permanent_id"):
        if (value := getattr(permission, key)) is not None:
            terms[key] = int(value)
    return terms


def _serialize_types(types: managym.CardTypes) -> dict[str, bool]:
    """The effective type flags shared by card, permanent and spell frames."""
    return {
        name: bool(getattr(types, name))
        for name in (
            "is_creature",
            "is_land",
            "is_spell",
            "is_artifact",
            "is_enchantment",
            "is_planeswalker",
            "is_battle",
        )
    }


def _serialize_object(card: managym.Card | managym.StackObject) -> dict[str, Any]:
    characteristics = card.characteristics
    assert characteristics is not None
    details: dict[str, Any] = {}
    if isinstance(card, managym.StackObject):
        identity, owner = card.object_id, card.owner_id
        assert identity is not None and owner is not None
        definition = card.source_card_registry_key
        zone = "STACK"
        announced_x = card.announced_x
    else:
        identity, owner = card.id, card.owner_id
        definition = card.registry_key
        zone = enum_name(ZoneEnum, card.zone)
        announced_x = card.x
        if card.face_down:
            details["face_down"] = True
        if card.drawn_this_turn:
            details["drawn_this_turn"] = True
        if card.put_into_graveyard_this_turn:
            details["put_into_graveyard_this_turn"] = True
        if card.from_battlefield_this_turn:
            details["from_battlefield_this_turn"] = True
        if card.discarded_this_turn:
            details["discarded_this_turn"] = True
        permissions = [
            _serialize_cast_permission(grant) for grant in card.cast_permissions
        ]
        # Retained boards use the singular field for a single grant.
        if len(permissions) == 1:
            details["cast_permission"] = permissions[0]
        elif permissions:
            details["cast_permissions"] = permissions
        if card.counters:
            details["counters"] = {kind: int(n) for kind, n in card.counters.items()}
        if card.chosen_creature_type:
            details["chosen_creature_type"] = card.chosen_creature_type
        if card.colors:
            details["colors"] = list(card.colors)
    if characteristics.printed_loyalty is not None:
        details["printed_loyalty"] = characteristics.printed_loyalty
    if announced_x is not None:
        details["x"] = int(announced_x)
    return {
        **details,
        "id": int(identity),
        "registry_key": int(definition),
        "name": characteristics.name,
        "text_box": characteristics.text_box,
        "zone": zone,
        "owner_id": int(owner),
        "power": int(characteristics.power),
        "toughness": int(characteristics.toughness),
        "mana_value": int(characteristics.mana_cost.mana_value),
        "types": _serialize_types(characteristics.card_types),
    }


def _serialize_permanent(
    permanent: managym.Permanent,
    *,
    include_details: bool = False,
) -> dict[str, Any]:
    characteristics = permanent.characteristics
    details: dict[str, Any] = {}
    if include_details:
        types = _serialize_types(characteristics.card_types)
        details = {"types": types, "is_token": bool(permanent.is_token)}
    if characteristics.printed_loyalty is not None:
        details["printed_loyalty"] = characteristics.printed_loyalty
    if permanent.loyalty_activated_this_turn:
        details["loyalty_activated_this_turn"] = True
    return {
        **details,
        "id": int(permanent.id),
        "name": characteristics.name,
        "text_box": characteristics.text_box,
        "exile_if_dies_this_turn": bool(permanent.exile_if_dies_this_turn),
        **{
            field: int(getattr(permanent, field))
            for field in (
                "transforms",
                "exhausted_abilities",
                "power_up_activations",
                "once_each_turn_used",
                "granted_firebending",
                "class_level",
            )
            if getattr(permanent, field)
        },
        **{
            field: list(getattr(permanent, field))
            for field in ("designations", "chosen_modes")
            if getattr(permanent, field)
        },
        **({"phased_out": True} if permanent.phased_out else {}),
        **(
            {"temp_subtypes": list(permanent.temp_subtypes)}
            if permanent.temp_subtypes
            else {}
        ),
        "controller_id": int(permanent.controller_id),
        "tapped": bool(permanent.tapped),
        "damage": int(permanent.damage),
        "summoning_sick": bool(permanent.is_summoning_sick),
        # The retained base_* wire labels have always meant effective P/T.
        # Derive both labels from the same projection; printed/layer-7 base
        # P/T is not in this observation.
        "power": int(characteristics.power),
        "toughness": int(characteristics.toughness),
        "base_power": int(characteristics.power),
        "base_toughness": int(characteristics.toughness),
        "plus1_counters": int(permanent.plus1_counters),
        **_characteristics(permanent),
    }


def _characteristics(permanent: managym.Permanent) -> dict[str, Any]:
    """Effect-derived state, present only when an effect applies."""
    counters = {kind: int(count) for kind, count in permanent.counters.items() if count}
    values: dict[str, Any] = {
        "counters": counters or None,
        "counters_put_this_turn": list(permanent.counters_put_this_turn) or None,
        "attached_to": permanent.attached_to,
        "chosen": permanent.chosen,
        "colors": permanent.colors,
        "creature_types": permanent.creature_types,
        "is_granted_land": bool(permanent.is_granted_land) or None,
        "blocked": bool(permanent.blocked) or None,
        "entry_controller_id": permanent.entry_controller_id,
        "first_strike_participant": bool(permanent.first_strike_participant) or None,
        "dealt_combat_damage": bool(permanent.dealt_combat_damage) or None,
        "attacking": bool(permanent.attacking) or None,
        "blocking": permanent.blocking,
        "attacked_permanent": permanent.attacked_permanent,
        "hexproof_from": list(permanent.hexproof_from) or None,
        "protection_from": list(permanent.protection_from) or None,
        "abilities_lost": bool(permanent.abilities_lost) or None,
        "face_down": bool(permanent.face_down) or None,
        "back_face_up": permanent.back_face_up,
        "keywords": _keywords(permanent.characteristics.keywords) or None,
        "combat_damage_to_players": list(permanent.combat_damage_to_players) or None,
        "damaged_permanents": list(permanent.damaged_permanents) or None,
        "crewed_vehicles": list(permanent.crewed_vehicles) or None,
        "chosen_permanents": list(permanent.chosen_permanents) or None,
        "ability_resolutions": list(permanent.ability_resolutions) or None,
        "activation_resolutions": list(permanent.activation_resolutions) or None,
        "used_abilities": list(permanent.used_abilities) or None,
        "attacked_this_turn": bool(permanent.attacked_this_turn) or None,
        "kicked": bool(permanent.kicked) or None,
        "cast_with": permanent.cast_with,
        "entered_this_turn": bool(permanent.entered_this_turn) or None,
        "dealt_damage_this_turn": bool(permanent.dealt_damage_this_turn) or None,
        "effects": _effects(permanent.effects) or None,
        "copy_of": _copy(permanent.copy),
    }
    return {key: value for key, value in values.items() if value is not None}


def _keywords(keywords: managym.Keywords) -> list[str]:
    """Effective keyword names after continuous effects, in declaration order."""
    return [name for name in KEYWORD_NAMES if getattr(keywords, name)]


def _turn_history(history: managym.PlayerTurnHistory) -> dict[str, Any]:
    """What a player has done this turn, absent facts omitted."""
    values = {
        "attacked": history.attacked,
        "permanents_sacrificed": history.permanents_sacrificed,
        "land_entered": history.land_entered,
        "cards_drawn": history.cards_drawn,
        "bent": history.bent,
        "life_gains": history.life_gains,
        "mana_spent_casting": history.mana_spent_casting,
        "life_gained": history.life_gained,
        "creatures_died": history.creatures_died,
        "permanents_left": history.permanents_left,
        "nonland_permanents_left": history.nonland_permanents_left,
        "warped_this_turn": history.warped_this_turn,
        "loyalty_abilities_activated": history.loyalty_abilities_activated,
        "exhaust_abilities_activated": history.exhaust_abilities_activated,
        "speed_trigger_fired": history.speed_trigger_fired,
        "cards_discarded": history.cards_discarded,
        "cards_from_library_to_graveyard": history.cards_from_library_to_graveyard,
        "scried": history.scried,
        "surveilled": history.surveilled,
        "proliferated": history.proliferated,
        "flipped_coin": history.flipped_coin,
        "plays_outside_hand": history.plays_outside_hand,
        "cards_left_graveyard": history.cards_left_graveyard,
        "cards_put_into_exile": history.cards_put_into_exile,
        "tokens_created": history.tokens_created,
        "dilemmas_faced": history.dilemmas_faced,
        "permanents_returned_to_hand": history.permanents_returned_to_hand,
        "plus_one_counters_put_on_creatures": history.plus_one_counters_put_on_creatures,
        "counters_put_on_creatures": history.counters_put_on_creatures,
        "searched_library": history.searched_library,
        "noncombat_damage_taken": history.noncombat_damage_taken,
        "combat_damage_taken": history.combat_damage_taken,
        "equip_abilities_activated": history.equip_abilities_activated,
        "max_attack_batch_power": history.max_attack_batch_power,
        "combat_phases": history.combat_phases,
        "end_steps": history.end_steps,
        "life_lost": history.life_lost,
    }
    return {key: value for key, value in values.items() if value}


def _copy(copy: managym.CopyEffect | None) -> dict[str, Any] | None:
    """The copy effect that made a permanent a copy, or None for an original."""
    if copy is None:
        return None
    exceptions = _effects(copy.exceptions)
    return {"name": copy.name, **({"exceptions": exceptions} if exceptions else {})}


def _effects(effects: list[managym.ContinuousEffect]) -> list[dict[str, Any]]:
    """Continuous-effect records in timestamp order, absent values omitted."""
    out = []
    for effect in effects:
        values: dict[str, Any] = {
            "modification": effect.modification,
            "description": effect.description,
            "power": effect.power,
            "toughness": effect.toughness,
            "amount": effect.amount,
            "keywords": list(effect.keywords) or None,
            "subtypes": list(effect.subtypes) or None,
            "color": effect.color,
            "duration": effect.duration,
            "source": effect.source_name,
            "timestamp": int(effect.timestamp),
        }
        out.append({key: value for key, value in values.items() if value is not None})
    return out


def _attach_card_effects(data: dict[str, Any], obs: managym.Observation) -> None:
    """Show public effects that follow a card outside the battlefield, such as
    suspend granted to an exiled spell, on that card's own view."""
    by_card: dict[int, list[tuple[int, managym.ContinuousEffect]]] = {}
    for shared in obs.shared_effects or []:
        for member in shared.members:
            if member.target.object_id is not None:
                by_card.setdefault(int(member.target.object_id), []).append(
                    (int(member.order), shared.effect)
                )
    if not by_card:
        return
    for side in ("agent", "opponent"):
        for zone in ("graveyard", "exile", "command"):
            for card in data[side].get(zone, []):
                if ordered := by_card.get(card["id"]):
                    ordered.sort(key=lambda item: item[0])
                    card["effects"] = _effects([effect for _, effect in ordered])


def object_records(
    obs: managym.Observation,
) -> list[managym.Card | managym.Permanent | managym.StackObject]:
    """Every visible game thing, preserving distinct object identities."""
    return [
        *obs.agent_cards,
        *obs.opponent_cards,
        *obs.agent_permanents,
        *obs.opponent_permanents,
        *(item for item in obs.stack_objects if item.characteristics is not None),
    ]


def observation_object_id(
    item: managym.Card | managym.Permanent | managym.StackObject,
) -> int:
    identity = item.id if isinstance(item, managym.Card) else item.object_id
    assert identity is not None
    return int(identity)


def observation_definition_id(
    item: managym.Card | managym.Permanent | managym.StackObject,
) -> int:
    return int(
        item.source_card_registry_key
        if isinstance(item, managym.StackObject)
        else item.registry_key
    )


def _serialize_player(
    player: managym.Player,
    cards: list[managym.Card],
    permanents: list[managym.Permanent],
    stack: list[managym.StackObject],
    *,
    include_details: bool = False,
) -> dict[str, Any]:
    grouped_cards: dict[str, list[dict[str, Any]]] = {
        "LIBRARY": [],
        "HAND": [],
        "GRAVEYARD": [],
        "EXILE": [],
        "COMMAND": [],
        "STACK": [],
    }
    for card in cards:
        zone_name = enum_name(ZoneEnum, card.zone)
        if zone_name in grouped_cards:
            grouped_cards[zone_name].append(_serialize_object(card))
    # The spells this player owns, top first.
    grouped_cards["STACK"].extend(
        _serialize_object(item)
        for item in stack
        if item.characteristics is not None and int(item.owner_id) == int(player.id)
    )
    serialized_permanents = [
        _serialize_permanent(permanent, include_details=include_details)
        for permanent in permanents
    ]

    zone_counts = {
        enum_name(ZoneEnum, index): int(count)
        for index, count in enumerate(player.zone_counts)
    }

    details = (
        {
            "mana": list(player.mana),
            "lesson_mana": list(player.lesson_mana),
            "restricted_mana": [
                {
                    **({"spells": list(r.spells)} if r.spells else {}),
                    **({"abilities": list(r.abilities)} if r.abilities else {}),
                    **(
                        {"except_nonartifact_spells": True}
                        if r.except_nonartifact_spells
                        else {}
                    ),
                    "mana": list(r.mana),
                }
                for r in player.restricted_mana
            ],
            "pooled_mana_classes": [
                {
                    "mana": list(p.mana),
                    **({"effect": p.effect} if p.effect is not None else {}),
                    **(
                        {"restriction": p.restriction}
                        if p.restriction is not None
                        else {}
                    ),
                    "combat": p.combat,
                    **({"expiry": p.expiry} if p.expiry != "step" else {}),
                }
                for p in player.pooled_mana_classes
            ],
            "combat_mana": int(player.combat_mana),
            "inspected": grouped_cards["LIBRARY"],
        }
        if include_details
        else {}
    )
    return {
        **details,
        "player_index": int(player.player_index),
        "id": int(player.id),
        "is_active": bool(player.is_active),
        "is_agent": bool(player.is_agent),
        "life": int(player.life),
        **({"counters": dict(player.counters)} if player.counters else {}),
        **(
            {"hand_only_until": int(player.hand_only_until)}
            if player.hand_only_until is not None
            else {}
        ),
        "zone_counts": zone_counts,
        "library_count": zone_counts.get("LIBRARY", 0),
        "known_hand": {
            str(key): int(count) for key, count in player.known_hand.items()
        },
        **(
            {
                "known_library": {
                    str(position): int(definition)
                    for position, definition in player.known_library.items()
                }
            }
            if player.known_library
            else {}
        ),
        **{
            name: {str(key): int(count) for key, count in counts.items()}
            for name in (
                "main_counts",
                "unseen_counts",
                "sideboard_counts",
                "remaining_sideboard_counts",
            )
            if (counts := getattr(player, name)) is not None
        },
        **({"keeps_red_mana": True} if player.keeps_red_mana else {}),
        **({"spells_cast": player.spells_cast} if player.spells_cast else {}),
        **(
            {"spells_cast_last_turn": player.spells_cast_last_turn}
            if player.spells_cast_last_turn
            else {}
        ),
        **({"extra_turns": player.extra_turns} if player.extra_turns else {}),
        **(
            {"extra_turns_begun": player.extra_turns_begun}
            if player.extra_turns_begun
            else {}
        ),
        **(
            {"cast_in_earlier_turn": True}
            if player.cast_in_earlier_turn
            else {}
        ),
        **(
            {"additional_combats": player.additional_combats}
            if player.additional_combats
            else {}
        ),
        **(
            {"additional_upkeep_steps": player.additional_upkeep_steps}
            if player.additional_upkeep_steps
            else {}
        ),
        **(
            {"additional_end_steps": player.additional_end_steps}
            if player.additional_end_steps
            else {}
        ),
        **(
            {"turn_history": turn_history}
            if (turn_history := _turn_history(player.turn_history))
            else {}
        ),
        **(
            {
                "noncombat_damage_taken_last_turn": player.noncombat_damage_taken_last_turn
            }
            if player.noncombat_damage_taken_last_turn
            else {}
        ),
        **(
            {"spent_graveyard_types": spent}
            if (spent := player.spent_graveyard_types)
            else {}
        ),
        **(
            {"combat_damage_sources": sources}
            if (sources := player.combat_damage_sources)
            else {}
        ),
        **({"hexproof": True} if player.hexproof else {}),
        **({"no_maximum_hand_size": True} if player.no_maximum_hand_size else {}),
        **({"enduring_story": True} if player.enduring_story else {}),
        **({"speed": player.speed} if player.speed else {}),
        **({"effects": _effects(player.effects)} if player.effects else {}),
        "hand": grouped_cards["HAND"],
        "graveyard": grouped_cards["GRAVEYARD"],
        "exile": grouped_cards["EXILE"],
        **({"command": grouped_cards["COMMAND"]} if grouped_cards["COMMAND"] else {}),
        "stack": grouped_cards["STACK"],
        "battlefield": serialized_permanents,
    }


def serialize_observation(
    obs: managym.Observation, *, include_details: bool = False
) -> dict[str, Any]:
    last_turn_player_id = obs.turn.last_turn_player_id
    data = {
        "game_over": bool(obs.game_over),
        "won": bool(obs.won),
        "turn": {
            "turn_number": int(obs.turn.turn_number),
            "creature_died_this_turn": obs.turn.creature_died_this_turn,
            "phase": enum_name(PhaseEnum, obs.turn.phase),
            "step": enum_name(StepEnum, obs.turn.step),
            "active_player_id": int(obs.turn.active_player_id),
            "agent_player_id": int(obs.turn.agent_player_id),
            **(
                {"last_turn_player_id": last_turn_player_id}
                if last_turn_player_id is not None
                else {}
            ),
        },
        "agent": _serialize_player(
            obs.agent,
            obs.agent_cards,
            obs.agent_permanents,
            obs.stack_objects,
            include_details=include_details,
        ),
        "opponent": _serialize_player(
            obs.opponent,
            obs.opponent_cards,
            obs.opponent_permanents,
            obs.stack_objects,
            include_details=include_details,
        ),
    }
    # Absent while it is neither day nor night, as in native observation JSON.
    if obs.turn.day_night is not None:
        data["turn"]["day_night"] = obs.turn.day_night

    # Native visibility already authorizes these cards. Carry them through the
    # existing chooser-inspection surface; opponent.hand remains redacted in
    # portable replay/Study projections. Ownership and original zone stay intact.
    inspected = [
        _serialize_object(card)
        for card in obs.opponent_cards
        if int(card.zone) in (int(ZoneEnum.HAND), int(ZoneEnum.LIBRARY))
        or card.face_down
    ]
    if inspected:
        data["agent"].setdefault("inspected", []).extend(inspected)
    _attach_card_effects(data, obs)
    # Native projection supplies the viewer’s own copies and any public choices.
    data["agent"]["sideboard"] = [
        {
            "candidate_id": int(card.candidate_id),
            "owner_id": int(card.owner_id),
            "registry_key": int(card.registry_key),
            "name": card.name,
            "text_box": card.text_box,
        }
        for card in obs.agent_sideboard
    ]
    return data


def _definitions_known_to_viewer(observation: managym.Observation) -> set[int]:
    """Definitions this viewer's observation names: its own lists, cards it can
    see, publicly known hand cards and the stack."""
    return {
        *(observation.agent.main_counts or {}),
        *(observation.agent.sideboard_counts or {}),
        *observation.agent.known_hand,
        *observation.opponent.known_hand,
        *observation.agent.known_library.values(),
        *observation.opponent.known_library.values(),
        *(observation_definition_id(card) for card in object_records(observation)),
        *(card.registry_key for card in observation.agent_sideboard),
        *(entry.source_card_registry_key for entry in observation.stack_objects),
    }


def decision_surface_view(env: managym.Env, viewer: int) -> dict[str, Any]:
    """Current viewer projection for play and recorded decisions.

    The native decision view owns inspection visibility and explanatory
    context. Its board carries no continuation frames or history. Default
    historical serialization is deliberately separate and unchanged.
    """
    observation = env._decision_board(viewer)
    data = serialize_observation(observation, include_details=True)
    details = json.loads(env.permanent_details_json(viewer))
    definitions = env.content_pack_manifest()["definitions"]
    keys = {row["card_def_id"]: row["key"] for row in definitions if row["key"]}
    for side, permanents in (
        ("agent", observation.agent_permanents),
        ("opponent", observation.opponent_permanents),
    ):
        for permanent, observed in zip(
            data[side]["battlefield"], permanents, strict=True
        ):
            permanent.update(details[str(permanent["id"])])
            if not observed.face_down and (key := keys.get(observed.registry_key)):
                permanent["definition_key"] = key
    data["player_controls"] = json.loads(env.player_controls_json())
    data["schedule"] = json.loads(env.public_schedule_json())
    context = json.loads(env.decision_context_json(viewer))
    if context is not None:
        data["decision_context"] = context
    names = {row["card_def_id"]: row["registry_name"] for row in definitions}
    data["stack_objects"] = stack_entries(env, observation, names)
    visible = _definitions_known_to_viewer(observation)
    visible.update(observation.opponent.main_counts or {})
    visible.update(observation.opponent.sideboard_counts or {})
    data["definition_names"] = {str(key): names[key] for key in visible if key in names}
    redact_observation(data)
    for side in ("agent", "opponent"):
        for zone in ("hand", "graveyard", "exile", "command", "stack", "inspected"):
            _attach_card_definition_keys(data[side].get(zone, []), keys)
    return LegacyHeroObservation.model_validate(data).model_dump(mode="json")


def _attach_card_definition_keys(
    cards: list[dict[str, Any]], keys: dict[int, str]
) -> list[dict[str, Any]]:
    for card in cards:
        if not card.get("face_down") and (key := keys.get(card["registry_key"])):
            card["definition_key"] = key
    return cards


def seat_hand_view(env: managym.Env, seat: int) -> list[dict[str, Any]]:
    """`seat`'s face-up hand rows with catalog `definition_key` attached."""
    definitions = env.content_pack_manifest()["definitions"]
    keys = {row["card_def_id"]: row["key"] for row in definitions if row["key"]}
    hand = serialize_observation(env.observation_for_player(seat))["agent"]["hand"]
    return _attach_card_definition_keys(hand, keys)


def stack_entries(
    env: managym.Env, observation: managym.Observation, names: dict[int, str]
) -> list[dict[str, Any]]:
    """Public stack rows with the native IDs used in decision references."""
    entries = observation.stack_objects
    if not entries:
        return []
    subjects = json.loads(env.presentation_subjects_json())
    # Players and visible objects share the observation's public ID space.
    by_id: dict[int, dict[str, Any]] = {}
    for subject in subjects.values():
        if subject["kind"] == "object":
            by_id[subject["id"]["entity"]] = subject
        elif subject["kind"] == "player":
            by_id[subject["id"]] = subject
    return [
        {
            "combat_damage_to_players": list(entry.combat_damage_to_players),
            "ability_resolutions": entry.ability_resolutions,
            "id": int(entry.stack_object_id),
            "kind": {0: "spell", 1: "activated_ability", 2: "triggered_ability"}[
                int(entry.kind)
            ],
            "controller": int(entry.controller_id),
            "mana_spent": entry.mana_spent,
            "label": entry.description
            or (
                entry.characteristics.name
                if entry.characteristics is not None
                else names[entry.source_card_registry_key]
            ),
            "object_id": (
                entry.object_id if entry.characteristics is not None else None
            ),
            "source_permanent": entry.source_permanent_id,
            "source_object": stack_source(entry, subjects),
            "ability_index": entry.ability_index,
            "chosen_mode": entry.chosen_mode,
            "targets": stack_target_subjects(entry, by_id),
            "x": int(entry.x) or None,
            "sneak_defender": by_id.get(entry.sneak_defender)
            if entry.sneak_defender is not None
            else None,
            "from_prepared": entry.from_prepared,
            "flashback": entry.flashback and entry.cast_with != "BeamMeUp",
            "cast_with": entry.cast_with,
            "chosen_creature_type": entry.chosen_creature_type,
            "colors": list(entry.colors) if entry.colors else None,
        }
        for entry in entries
    ]


def label_offers_in_context(
    offers: list[dict[str, Any]], context: dict[str, Any] | None
) -> None:
    """Name exact stack choices and inherited targets from native offer subjects,
    and keep a miracle reveal from reading as a payment (CR 702.94a)."""
    assignment = context.get("retarget") if context is not None else None
    miracle = context is not None and context.get("stage") == "miracle"
    for offer in offers:
        # The reveal is a zero-mana PAY_COST. A "pay" verb would make it the
        # offer a client submits by default, showing the card unasked.
        if miracle and offer["action_type"] == "PAY_COST":
            offer["verb"] = "choose"
        keep = (
            offer["action_type"] == "DECLINE_CHOICE"
            and assignment is not None
            and assignment.get("keep") is not None
        )
        if not keep and offer["action_type"] != "CHOOSE_TARGET":
            continue
        target = next(
            (
                subject["object"]
                for subject in offer.get("subjects", ())
                if subject["role"] == "target"
            ),
            None,
        )
        if keep:
            offer["focus"] = [] if target is None else [target["display_id"]]
            verb = "Keep"
        elif target is not None and target["subject"]["kind"] == "stack":
            verb = "Target"
        else:
            continue
        label = "unavailable target" if target is None else target["label"]
        if target is not None and target["subject"]["kind"] != "player":
            label += f" · #{target['display_id']}"
        offer["label"] = offer["confirm_label"] = f"{verb} {label}"


def stack_source(
    entry: managym.StackObject, subjects: dict[str, dict[str, Any]]
) -> int | None:
    """The drawn id of an ability's exact source, while it is in a public zone.

    The native ``stack_source:<id>`` subject exists only while the source
    appearance the ability recorded has not changed zones (CR 400.7), so a
    card that left and returned is never named as the source.
    """
    subject = subjects.get(f"stack_source:{int(entry.stack_object_id)}")
    return None if subject is None else int(subject["id"]["entity"])


def stack_target_subjects(
    entry: managym.StackObject, by_id: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """The entry's targets that have a subject on the viewer's board."""
    found: list[dict[str, Any]] = []
    for target in entry.targets:
        if target.stack_object_id is not None:
            found.append({"kind": "stack", "id": int(target.stack_object_id)})
        else:
            seen = target.player_id
            if seen is None:
                seen = (
                    target.permanent_id
                    if target.permanent_id is not None
                    else target.card_id
                )
            if seen is not None and seen in by_id:
                found.append(by_id[seen])
    return found


def definition_names(env: managym.Env) -> dict[int, str]:
    """Every card definition of the game's content pack, by id, by name."""
    return {
        int(row["card_def_id"]): row["registry_name"]
        for row in env.content_pack_manifest()["definitions"]
    }


def _player_label(player: managym.Player) -> str:
    return "Hero" if int(player.player_index) == HERO_PLAYER_INDEX else "Villain"


def _build_id_to_name(obs: managym.Observation) -> dict[int, str]:
    """Map object ids (players, cards, permanents) to display names."""
    names: dict[int, str] = {
        int(obs.agent.id): _player_label(obs.agent),
        int(obs.opponent.id): _player_label(obs.opponent),
    }
    names.update(
        {
            observation_object_id(card): card.characteristics.name
            for card in object_records(obs)
        }
    )
    names.update({int(card.candidate_id): card.name for card in obs.agent_sideboard})
    names.update(
        {
            int(permanent.id): permanent.characteristics.name
            for permanent in (*obs.agent_permanents, *obs.opponent_permanents)
            if permanent.object_id is not None
        }
    )
    return names


def format_action(
    action: managym.Action,
    names: dict[int, str],
    space_kind: str = "",
    declared: bool | None = None,
) -> str:
    """Render a legal action in Magic terms with card names.

    Focus semantics (managym observation.rs action_focus):
      PLAY_LAND / CAST_SPELL: [card_id]
      DECLARE_ATTACKER:       [attacker_permanent_id, attacked_permanent_id?]
      DECLARE_BLOCKER:        [blocker_permanent_id, attacker_permanent_id?]
                              (one entry means "this creature does not block")
      CHOOSE_TARGET:          [player_id or permanent_id]
      SCRY_* / SELECT_CARD:   [card_id] (library cards revealed by the
                              pending decision are in the observation)
      TAP_FOR_COST:           [permanent_id]
      DECLINE/PAY/MODE:       [resolving or cast card_id]
      PASS_PRIORITY:          []
    """
    if description := getattr(action, "description", None):
        return str(description)
    action_name = enum_name(ActionEnum, action.action_type)
    if declared is None:
        declared = getattr(action, "declared", None)
    focus_names = [names.get(int(value)) for value in action.focus]
    first = focus_names[0] if focus_names else None

    if action_name == "PRIORITY_PASS_PRIORITY":
        return "Pass priority"
    if action_name == "PRIORITY_PLAY_LAND" and first:
        return f"Play {first}"
    if action_name == "PRIORITY_CAST_SPELL" and first:
        return f"Cast {first}"
    if action_name == "DECLARE_ATTACKER" and first:
        if len(focus_names) == 2:
            return f"Attack {focus_names[1]} with {first}"
        return (
            f"Do not attack with {first}"
            if declared is False
            else f"Attack with {first}"
        )
    if action_name == "DECLARE_BLOCKER" and first:
        if len(focus_names) >= 2 and focus_names[1]:
            return f"Block {focus_names[1]} with {first}"
        return f"{first}: do not block"
    if action_name == "CHOOSE_TARGET" and first:
        return f"Target {first}"
    # Mid-resolution decision actions (scry / look-and-select / learn /
    # pay-or-not / modal / waterbend) in Magic terms.
    if action_name == "SCRY_KEEP" and first:
        return f"Keep {first} on top"
    if action_name == "SCRY_BOTTOM" and first:
        return f"Put {first} on the bottom"
    if action_name == "LEARN_TAKE_LESSON" and first:
        return f"Take {first}"
    if action_name == "LEARN_DISCARD" and first:
        return f"Discard {first}, then draw a card"
    if action_name == "SELECT_CARD" and first:
        if space_kind == "DISCARD":
            return f"Discard {first}"
        if space_kind == "LEGEND_RULE":
            return f"Keep {first} (legend rule)"
        return f"Put {first} into your hand"
    if action_name == "DECLINE_CHOICE":
        if space_kind == "LEARN":
            return "Decline Learn"
        return "Decline"
    if action_name == "PAY_COST":
        return f"Pay the cost ({first})" if first else "Pay the cost"
    if action_name == "CHOOSE_MODE":
        return f"Choose a mode ({first})" if first else "Choose a mode"
    if action_name == "TAP_FOR_COST" and first:
        if space_kind == "PRIORITY":
            return f"Tap {first} for mana"
        return f"Tap {first} to help pay"

    label = ACTION_LABELS.get(action_name, action_name)
    if first:
        return f"{label}: {first}"
    return label


def describe_actions(obs: managym.Observation) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    names = _build_id_to_name(obs)
    space_kind = enum_name(ActionSpaceEnum, int(obs.action_space.action_space_type))
    for index, action in enumerate(obs.action_space.actions):
        focus = [int(value) for value in action.focus]
        results.append(
            {
                "index": index,
                "type": enum_name(ActionEnum, action.action_type),
                "focus": focus,
                "declared": action.declared,
                "description": format_action(
                    action, names, space_kind, action.declared
                ),
            }
        )
    return results


def offer_verb(action_type: str) -> str:
    return {
        "PRIORITY_CAST_SPELL": "cast",
        "PRIORITY_PLAY_LAND": "play_land",
        "PRIORITY_ACTIVATE_ABILITY": "activate",
        "PRIORITY_PASS_PRIORITY": "pass_priority",
        "DECLARE_ATTACKER": "declare_attackers",
        "DECLARE_BLOCKER": "declare_blockers",
        "PAY_COST": "pay",
    }.get(action_type, "choose")


def _redact_hand(player_state: dict[str, Any]) -> None:
    hand = player_state.get("hand")
    if not isinstance(hand, list):
        return
    zone_counts = player_state.get("zone_counts")
    if isinstance(zone_counts, dict) and "HAND" in zone_counts:
        player_state["hand_hidden_count"] = int(zone_counts["HAND"])
    else:
        player_state["hand_hidden_count"] = len(hand)
    player_state["hand"] = []


def _redact_face_down_exile(player_state: dict[str, Any]) -> None:
    """Remove face-down exiled cards: only the players allowed to look see them."""
    exile = player_state.get("exile")
    if isinstance(exile, list):
        player_state["exile"] = [
            card
            for card in exile
            if not (isinstance(card, dict) and card.get("face_down"))
        ]


def redact_observation(observation: dict[str, Any]) -> None:
    """Strip the opponent's hidden information from a serialized observation.

    Mutates in place. Only chooser-visible library candidates can be projected;
    opponent hands, face-down exiled cards, inspection cards and private
    continuation details are removed.
    """
    if not isinstance(observation, dict):
        return

    context = observation.get("decision_context")
    agent = observation.get("agent", {})
    if isinstance(context, dict) and context.get("actor") != agent.get("player_index"):
        observation["decision_context"] = {
            **{
                key: value
                for key, value in context.items()
                if key not in {"paid", "copy_order", "retarget", "life_cost"}
            },
            "source": None,
            "targets": [],
            "reserved_sacrifice": None,
            "mana_cost": None,
            "chosen_mode": None,
        }
    opponent = observation.get("opponent")
    if isinstance(opponent, dict):
        _redact_hand(opponent)
        _redact_face_down_exile(opponent)
        opponent.pop("sideboard", None)
        opponent.pop("inspected", None)
