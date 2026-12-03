"""Project Arena's observed GRE states into Academy's recorded Watch boards."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any

from managym.arena_card_table import ArenaCard, ArenaCardCatalog
from managym.arena_log_reader import ArenaLogGame, ArenaLogState
from managym.experience import (
    LegacyCardTypesView,
    LegacyCardView,
    LegacyHeroObservation,
    LegacyPermanentView,
    LegacyPlayerView,
    LegacyTurnView,
    PresentationEvent,
    StackEntryView,
)

from .attempts import MTG_ARENA_LOG, AttemptStore, RecordedPlayer
from .card_faces import CardFace, NameMatch, definitions_by_label, save_imported_faces

MAIN_PHASES = {"Main1": "PRECOMBAT_MAIN", "Main2": "POSTCOMBAT_MAIN"}
TURN_STEPS = {
    "Untap": "BEGINNING_UNTAP",
    "Upkeep": "BEGINNING_UPKEEP",
    "Draw": "BEGINNING_DRAW",
    "Main1": "PRECOMBAT_MAIN_STEP",
    "Main2": "POSTCOMBAT_MAIN_STEP",
    "BeginCombat": "COMBAT_BEGIN",
    "DeclareAttack": "COMBAT_DECLARE_ATTACKERS",
    "DeclareBlock": "COMBAT_DECLARE_BLOCKERS",
    "FirstStrikeDamage": "COMBAT_FIRST_STRIKE_DAMAGE",
    "CombatDamage": "COMBAT_DAMAGE",
    "EndCombat": "COMBAT_END",
    "End": "ENDING_END",
    "Cleanup": "ENDING_CLEANUP",
}
ZONES = ("Hand", "Library", "Battlefield", "Graveyard", "Exile", "Command", "Stack")
# GRE numbers observed in the client and 17Lands fixtures.
COUNTER_NAMES = {1: "+1/+1", 2: "-1/-1", 7: "Loyalty", 156: "Void"}
CARD_TYPES = {
    "is_creature": {"Creature"},
    "is_land": {"Land"},
    "is_spell": {"Instant", "Sorcery"},
    "is_artifact": {"Artifact"},
    "is_enchantment": {"Enchantment"},
    "is_planeswalker": {"Planeswalker"},
    "is_battle": {"Battle"},
}


def card_match(card: ArenaCard) -> NameMatch:
    return NameMatch(
        CardFace(
            cost=card.cost,
            colors=card.colors,
            type_line=card.type_line,
            keywords=card.keywords,
            power=card.power,
            toughness=card.toughness,
        ),
        card.scryfall_id,
    )


def game_digest(game: ArenaLogGame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([game.players, game.complete, game.winner]).encode())
    for state in game.states:
        digest.update(
            json.dumps(
                [state.timestamp, state.viewer_seats, state.message], sort_keys=True
            ).encode()
        )
    return digest.hexdigest()


def number(obj: dict[str, Any], key: str) -> int | None:
    value = obj.get(key)
    if isinstance(value, dict):
        return value.get("value", 0)
    return value if type(value) is int else None


def card_types(obj: dict[str, Any], card: ArenaCard) -> LegacyCardTypesView:
    kinds = {kind.removeprefix("CardType_") for kind in obj.get("cardTypes", ())}
    if not kinds and card.type_line:
        kinds = set(re.split(r" [—–-] ", card.type_line, maxsplit=1)[0].split())
    return LegacyCardTypesView(
        **{flag: bool(types & kinds) for flag, types in CARD_TYPES.items()}
    )


def counter_and_attachment_records(
    message: dict[str, Any],
) -> tuple[dict[int, dict[str, int]], dict[int, int]]:
    counters: dict[int, dict[str, int]] = defaultdict(dict)
    attached: dict[int, int] = {}
    for row in message.get("persistentAnnotations", ()):
        affected = row.get("affectedIds", ())
        types = row.get("type", ())
        if "AnnotationType_Attachment" in types and affected:
            attached[row["affectorId"]] = affected[0]
        if "AnnotationType_Counter" in types:
            details = {
                detail["key"]: detail.get("valueInt32", ())
                for detail in row.get("details", ())
            }
            count = details.get("count", ())
            kind = details.get("counter_type", ())
            if count and kind and count[0] > 0:
                name = COUNTER_NAMES.get(kind[0], f"Counter #{kind[0]}")
                for instance in affected:
                    counters[instance][name] = count[0]
    return counters, attached


def visible_to(obj: dict[str, Any], viewer: int) -> bool:
    """GRE visibility: Private objects are seen by their owner and listed viewers.

    The client lists the owner in `viewers`; 17Lands exports omit the list.
    """
    visibility = obj.get("visibility")
    if viewer in obj.get("viewers", ()):
        return True
    if visibility == "Visibility_Private":
        return obj.get("ownerSeatId") == viewer
    return visibility != "Visibility_Hidden"


def hand_visible_to(obj: dict[str, Any], owner: int | None, viewer: int) -> bool:
    """An opposing hand needs an explicit reveal even when the log shows both."""
    if owner == viewer:
        return visible_to(obj, viewer)
    return obj.get("visibility") == "Visibility_Public" or viewer in obj.get(
        "viewers", ()
    )


def zone_counts(zones: list[dict[str, Any]], seat: int) -> dict[str, int]:
    """Owned zones record their size. Shared zones are counted as visible objects are assigned."""
    counts: dict[str, int] = {}
    for zone in zones:
        name = zone["type"].removeprefix("ZoneType_")
        if name not in ZONES:
            continue
        owner = zone.get("ownerSeatId")
        key = name.upper()
        if owner == seat:
            size = zone.get("objectCount", len(zone.get("objectInstanceIds", ())))
            counts[key] = counts.get(key, 0) + size
        elif owner not in (1, 2):
            counts.setdefault(key, 0)
    return counts


def permanent_view(
    obj: dict[str, Any],
    printed: ArenaCard,
    controller: int,
    counters: dict[str, int],
    attached_to: int | None,
    objects: dict[int, dict[str, Any]],
) -> LegacyPermanentView:
    types = card_types(obj, printed)
    blocking = obj.get("blockInfo", {}).get("attackerIds", ())
    target = obj.get("attackInfo", {}).get("targetId")
    marks = counters.copy()
    plus1 = marks.pop("+1/+1", 0)
    if (loyalty := number(obj, "loyalty")) is not None:
        marks["Loyalty"] = loyalty
    return LegacyPermanentView(
        id=obj["instanceId"],
        name=printed.name,
        text_box=printed.oracle_text,
        controller_id=controller - 1,
        tapped=bool(obj.get("isTapped")),
        damage=number(obj, "damage") or 0,
        summoning_sick=bool(obj.get("hasSummoningSickness")),
        power=number(obj, "power"),
        toughness=number(obj, "toughness"),
        base_power=None,
        base_toughness=None,
        plus1_counters=plus1,
        counters=marks,
        attached_to=attached_to,
        types=types,
        is_token=obj.get("type") == "GameObjectType_Token",
        creature_types=[
            kind.removeprefix("SubType_") for kind in obj.get("subtypes", ())
        ]
        if types.is_creature
        else None,
        attacking=obj.get("attackState") == "AttackState_Attacking",
        attacked_permanent=target if target in objects else None,
        blocking=blocking[0] if blocking else None,
        blocked=obj.get("blockState") == "BlockState_Blocked",
    )


def project_state(
    state: ArenaLogState, viewer: int, cards: ArenaCardCatalog
) -> tuple[LegacyHeroObservation, LegacyHeroObservation | None]:
    """Project the recorded board once. A broadcast also retains the opposing hand."""
    message = state.message
    seats = state.viewer_seats if state.viewer_seats is not None else (viewer,)
    hand_seats = seats if viewer in seats else ()
    zones = message.get("zones", [])
    turn = message.get("turnInfo", {})
    active = turn.get("activePlayer") or 0
    phase = turn.get("phase", "Phase_Setup").removeprefix("Phase_")
    step = turn.get("step", f"Step_{phase}").removeprefix("Step_")
    players = {
        seat: LegacyPlayerView(
            player_index=seat - 1,
            id=seat - 1,
            is_active=seat == active,
            is_agent=seat == viewer,
            life=20,
            zone_counts=zone_counts(zones, seat),
            library_count=0,
            hand=[],
            graveyard=[],
            exile=[],
            stack=[],
            battlefield=[],
        )
        for seat in (1, 2)
    }
    for player in message.get("players", ()):
        if (seat := player["systemSeatNumber"]) in players:
            players[seat].life = player.get("lifeTotal", players[seat].life)
    objects = {obj["instanceId"]: obj for obj in message.get("gameObjects", ())}
    opponent = players[3 - viewer]
    recorded_hand_size = opponent.zone_counts.get("HAND")
    private_sources: set[int] = set()
    for zone in zones:
        ids = zone.get("objectInstanceIds", ())
        if zone["type"] == "ZoneType_Library":
            private_sources.update(ids)
        elif zone["type"] == "ZoneType_Hand":
            for instance in ids:
                obj = objects.get(instance, {})
                owner = obj.get("ownerSeatId") or zone.get("ownerSeatId")
                if viewer not in hand_seats or not hand_visible_to(obj, owner, viewer):
                    private_sources.add(instance)
    counters, attached = counter_and_attachment_records(message)
    stack: list[StackEntryView] = []
    for zone in zones:
        name = zone["type"].removeprefix("ZoneType_")
        if name not in ZONES:
            continue
        key = name.upper()
        ids = zone.get("objectInstanceIds", ())
        zone_owner = zone.get("ownerSeatId")
        if name == "Library":
            continue
        for instance in ids:
            obj = objects.get(instance)
            if not obj:
                continue
            owner = obj.get("ownerSeatId") or zone_owner
            controller = obj.get("controllerSeatId") or owner
            seat = controller if name in ("Battlefield", "Stack") else owner
            if seat not in players:
                continue
            if name == "Hand":
                if instance in private_sources and (
                    len(hand_seats) != 2 or seat == viewer or not visible_to(obj, seat)
                ):
                    continue
            elif not visible_to(obj, viewer):
                continue
            player = players[seat]
            if zone_owner not in players:
                player.zone_counts[key] += 1
            if name == "Stack" and obj.get("type") == "GameObjectType_Ability":
                source = obj.get("parentId")
                source_card = objects.get(source)
                if source in private_sources or (
                    source_card and not visible_to(source_card, viewer)
                ):
                    source_card = None
                stack.append(
                    StackEntryView(
                        id=instance,
                        kind="triggered_ability",
                        controller=seat - 1,
                        label=f"{cards.identify(source_card).name} — Ability"
                        if source_card
                        else "Ability",
                        source_object=source if source_card else None,
                    )
                )
                continue
            printed = cards.identify(obj)
            marks = counters.get(instance, {})
            if name == "Battlefield":
                player.battlefield.append(
                    permanent_view(
                        obj, printed, seat, marks, attached.get(instance), objects
                    )
                )
                continue
            card = LegacyCardView(
                id=instance,
                registry_key=0,
                name=printed.name,
                text_box=printed.oracle_text,
                zone=key,
                owner_id=(owner or seat) - 1,
                power=number(obj, "power") or 0,
                toughness=number(obj, "toughness") or 0,
                mana_value=0,
                types=card_types(obj, printed),
                counters=marks,
                face_down=obj.get("visibility")
                in ("Visibility_Hidden", "Visibility_Private")
                and name == "Exile",
            )
            getattr(player, name.lower()).append(card)
            if name == "Stack":
                stack.append(
                    StackEntryView(
                        id=instance,
                        kind="spell",
                        controller=seat - 1,
                        label=printed.name,
                        object_id=instance,
                    )
                )
    for player in players.values():
        # The legacy board keeps a numeric library_count. The zone map
        # distinguishes an empty library from an unobserved one.
        player.library_count = player.zone_counts.get("LIBRARY", 0)
        hidden = player.zone_counts.get("HAND", 0) - len(player.hand)
        if hidden > 0:
            player.hand_hidden_count = hidden
    board = LegacyHeroObservation(
        game_over=False,
        won=False,
        turn=LegacyTurnView(
            turn_number=turn.get("turnNumber", 0),
            phase=MAIN_PHASES.get(phase, phase.upper()),
            step=TURN_STEPS.get(step, step.upper()),
            active_player_id=active - 1 if active else viewer - 1,
            agent_player_id=viewer - 1,
        ),
        agent=players[viewer],
        opponent=opponent,
        stack_objects=list(reversed(stack)),
    )

    if len(hand_seats) != 2:
        return board, None
    # Spectator-only cards in a shared zone cannot supply the viewer's count.
    hand = [card for card in opponent.hand if card.id not in private_sources]
    counts = opponent.zone_counts.copy()
    if "HAND" in counts:
        counts["HAND"] = len(hand) if recorded_hand_size is None else recorded_hand_size
    hidden_count = counts.get("HAND", len(hand)) - len(hand)
    hidden = opponent.model_copy(
        update={
            "hand": hand,
            "zone_counts": counts,
            "hand_hidden_count": hidden_count if hidden_count > 0 else None,
        }
    )
    return board.model_copy(update={"opponent": hidden}), board


def presentation(
    before: LegacyHeroObservation,
    after: LegacyHeroObservation,
    revision: int,
    sequence: int,
    player_names: tuple[str, str],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Narrate observable changes without assigning causes to unrecorded acts."""
    events: list[dict[str, Any]] = []
    phrases: list[str] = []

    def emit(kind: str, **data: Any) -> None:
        events.append(
            PresentationEvent.model_validate(
                {
                    "seq": sequence + len(events),
                    "from_revision": revision,
                    "to_revision": revision + 1,
                    "caused_by": None,
                    "group": revision + 1,
                    "importance": "normal",
                    "suggested_ms": 0,
                    "sound": None,
                    "labels": {"objects": labels, "stacks": stack_labels},
                    "kind": {"kind": kind, **data},
                }
            ).model_dump(mode="json")
        )

    def identity(instance: int) -> dict[str, int]:
        return {"entity": instance, "incarnation": 0}

    labels = {
        f"{card.id}:0": card.name
        for board in (before, after)
        for player in (board.agent, board.opponent)
        for zone in ("hand", "battlefield", "graveyard", "exile", "stack", "command")
        for card in getattr(player, zone)
        if card.name and not getattr(card, "face_down", False)
    }
    stack_labels = {
        str(entry.id): entry.label
        for board in (before, after)
        for entry in board.stack_objects or ()
    }
    if after.turn.turn_number != before.turn.turn_number:
        emit(
            "turn_started",
            player=after.turn.active_player_id,
            turn_number=after.turn.turn_number,
        )
        phrases.append(f"Turn {after.turn.turn_number}")
    previous_stack = {entry.id for entry in before.stack_objects or ()}
    for entry in after.stack_objects or ():
        if entry.id not in previous_stack:
            phrases.append(f"{entry.label} went on the stack")
            if entry.object_id is not None and entry.kind == "spell":
                emit(
                    "cast",
                    object=identity(entry.object_id),
                    controller=entry.controller,
                    stack=entry.id,
                )
    for old, new in ((before.agent, after.agent), (before.opponent, after.opponent)):
        if old.life != new.life:
            change = new.life - old.life
            emit("life", player=new.player_index, amount=change, total=new.life)
            phrases.append(f"{player_names[new.player_index]} {change:+} life")
        old_cards = {card.id: card for card in old.battlefield}
        for card in new.battlefield:
            previous = old_cards.get(card.id)
            ref = identity(card.id)
            if previous is None:
                phrases.append(f"{card.name} entered the battlefield")
                if card.is_token:
                    emit("token_created", objects=[ref], player=new.player_index)
                elif card.types and card.types.is_land:
                    emit("land_played", object=ref, player=new.player_index)
                continue
            if previous.tapped != card.tapped:
                phrases.append(f"{card.name} {'tapped' if card.tapped else 'untapped'}")
            if card.damage > previous.damage:
                emit(
                    "damage",
                    source=None,
                    target={"kind": "object", "id": ref},
                    amount=card.damage - previous.damage,
                )
            previous_counters = {**previous.counters, "+1/+1": previous.plus1_counters}
            counters = {**card.counters, "+1/+1": card.plus1_counters}
            for kind in sorted(previous_counters.keys() | counters.keys()):
                total = counters.get(kind, 0)
                delta = total - previous_counters.get(kind, 0)
                if delta:
                    emit("counters", object=ref, counter=kind, count=delta, total=total)
            if card.attacking and not previous.attacking:
                target = (
                    {"kind": "object", "id": identity(card.attacked_permanent)}
                    if card.attacked_permanent is not None
                    else {"kind": "player", "id": 1 - new.player_index}
                )
                emit("attack_group", attackers=[ref], defender=target)
                phrases.append(f"{card.name} attacked")
            if card.blocking is not None and card.blocking != previous.blocking:
                emit("blocked", attacker=identity(card.blocking), blockers=[ref])
                phrases.append(f"{card.name} blocked")
        for field, kind in (("graveyard", "died"), ("exile", "exiled")):
            existing = {card.id for card in getattr(old, field)}
            for card in getattr(new, field):
                if card.id not in existing and not card.face_down:
                    phrases.append(f"{card.name} went to {field}")
                    if (
                        kind == "exiled"
                        or card.id in old_cards
                        and card.types.is_creature
                    ):
                        emit(kind, objects=[identity(card.id)])
    return " · ".join(phrases) or None, events


def recorded_time(timestamp: str | None) -> str | None:
    if timestamp:
        try:
            return datetime.fromisoformat(timestamp).isoformat()
        except ValueError:
            pass
        for pattern in (
            "%m/%d/%Y %I:%M:%S %p",
            "%m/%d/%Y %I:%M:%S.%f %p",
            "%m/%d/%Y %H:%M:%S",
            "%m/%d/%Y %H:%M:%S.%f",
        ):
            try:
                return datetime.strptime(timestamp, pattern).isoformat()
            except ValueError:
                continue
    return None


def persist_game(
    store: AttemptStore,
    game: ArenaLogGame,
    *,
    cards: ArenaCardCatalog | None = None,
) -> str:
    """Save a finished or interrupted recording with no legal decisions."""
    cards = cards or ArenaCardCatalog()
    digest = game_digest(game)
    used_cards = cards.imported_for(game)
    faces = {
        card.name: card_match(card)
        for _, card in sorted(used_cards.items())
        if card.name not in definitions_by_label()
    }
    if cards.imported is not None:
        source = json.dumps(
            {key: card.model_dump(mode="json") for key, card in used_cards.items()},
            sort_keys=True,
        )
        digest = hashlib.sha256((digest + source).encode()).hexdigest()
    attempt = f"arena-log-{digest}"
    if faces:
        with store.connect() as db:
            save_imported_faces(db, faces)
    if store.has_attempt(attempt):
        return attempt
    seat = game.viewer
    viewer = seat - 1
    winner = None if game.winner is None else game.winner - 1
    events: list[dict[str, Any]] = []
    sequence = 0
    state = game.states[0]
    before, analysis = project_state(state, seat, cards)
    for next_state in game.states[1:]:
        after, next_analysis = project_state(next_state, seat, cards)
        if before == after and analysis == next_analysis:
            continue
        description, history = presentation(
            before, after, len(events), sequence, game.players
        )
        events.append(
            {
                "observation": before.model_dump(mode="json"),
                "presentation": history,
                "action_description": description,
                "committed_at": next_state.timestamp,
            }
        )
        if analysis is not None:
            events[-1]["analysis_observation"] = analysis.model_dump(mode="json")
        sequence += len(history)
        before, analysis = after, next_analysis
    before.game_over = game.complete
    before.won = winner == viewer
    trace = {
        "source_kind": MTG_ARENA_LOG,
        "config": {
            "human_seat": viewer,
            "watch_players": list(game.players),
            "seed": None,
        },
        "timestamp": recorded_time(state.timestamp)
        or datetime.now(timezone.utc).isoformat(),
        "events": events,
        "final_observation": before.model_dump(mode="json"),
        "winner": winner,
        "end_reason": "game_over" if game.complete else "record_interrupted",
    }
    if analysis is not None:
        trace["final_opponent_hand"] = [
            card.model_dump(mode="json") for card in analysis.opponent.hand
        ]
    store.save(
        attempt,
        len(events),
        {},
        trace,
        trace_json=json.dumps(trace, ensure_ascii=False),
        finished=True,
        origin=MTG_ARENA_LOG,
        ended_at=recorded_time(game.states[-1].timestamp),
        players=[
            RecordedPlayer(i, f"arena-log:{name}", "human", name, "")
            for i, name in enumerate(game.players)
        ],
    )
    return attempt
