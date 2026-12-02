"""Project Arena's observed GRE states into Academy's recorded Watch boards."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from uuid import UUID

from pydantic import BaseModel, TypeAdapter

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

from .attempts import AttemptStore, RecordedPlayer
from .card_faces import CardFace, NameMatch, definitions_by_label

SOURCE_KIND = "mtg_arena_log"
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
CARD_TYPES = {
    "is_creature": {"Creature"},
    "is_land": {"Land"},
    "is_spell": {"Instant", "Sorcery"},
    "is_artifact": {"Artifact"},
    "is_enchantment": {"Enchantment"},
    "is_planeswalker": {"Planeswalker"},
    "is_battle": {"Battle"},
}


class ArenaCard(BaseModel):
    name: str
    cost: str | None = None
    colors: list[str] | None = None
    type_line: str | None = None
    keywords: list[str] | None = None
    power: int | None = None
    toughness: int | None = None
    oracle_text: str = ""
    scryfall_id: str | None = None

    def match(self) -> NameMatch:
        face = CardFace(
            cost=self.cost,
            colors=self.colors,
            type_line=self.type_line,
            keywords=self.keywords,
            power=self.power,
            toughness=self.toughness,
        )
        try:
            printing = str(UUID(self.scryfall_id)) if self.scryfall_id else None
        except ValueError:
            printing = None
        return NameMatch(face, printing)


@cache
def arena_cards() -> dict[int, ArenaCard]:
    rows = json.loads(Path(__file__).parents[1].joinpath("arena_ids.json").read_text())
    return {
        row["arena_id"]: ArenaCard(name=row["name"])
        for row in rows.values()
        if row["arena_id"]
    }


@dataclass(frozen=True)
class ArenaCardCatalog:
    imported: dict[int, ArenaCard] | None = None

    def identify(self, obj: dict[str, Any]) -> ArenaCard:
        group = obj.get("overlayGrpId") or obj.get("grpId") or 0
        identities = (group, obj.get("grpId") or group) if group > 0 else (group,)
        for table in (self.imported or {}, arena_cards()):
            for identity in identities:
                if identity in table:
                    return table[identity]
        # Zero is the Arena exporter's explicit placeholder for an unmapped printing.
        if group < 0 or (self.imported is not None and group != 0):
            raise ValueError(
                f"Card #{group} is missing from cards.json and the bundled Arena ids"
            )
        return ArenaCard(name=f"Card #{group}")


def read_card_table(source: str | bytes) -> ArenaCardCatalog:
    return ArenaCardCatalog(TypeAdapter(dict[int, ArenaCard]).validate_json(source))


def find_card_table(log: Path) -> Path | None:
    return next(
        (
            path
            for parent in log.expanduser().resolve().parents
            if (path := parent / "cards.json").is_file()
        ),
        None,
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


def number(obj: dict[str, Any], key: str, default: int | None = None) -> int | None:
    value = obj.get(key)
    return (
        value.get("value", 0)
        if isinstance(value, dict)
        else value
        if type(value) is int
        else default
    )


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
                for instance in affected:
                    counters[instance][f"Counter #{kind[0]}"] = count[0]
    return counters, attached


def visible_to(obj: dict[str, Any], viewer: int) -> bool:
    return obj.get("visibility") not in (
        "Visibility_Hidden",
        "Visibility_Private",
    ) or viewer in obj.get("viewers", ())


def project_board(
    message: dict[str, Any],
    viewer: int,
    cards: ArenaCardCatalog,
    *,
    hand_seats: tuple[int, ...] | None = None,
) -> LegacyHeroObservation:
    """Use GRE's zone membership and visibility, including unrepresented cards."""
    hand_seats = (viewer,) if hand_seats is None else hand_seats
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
            zone_counts={zone.upper(): 0 for zone in ZONES},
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
    zones = message.get("zones", ())
    private_sources = {
        instance
        for zone in zones
        if zone["type"] == "ZoneType_Library"
        or (
            zone["type"] == "ZoneType_Hand"
            and (zone.get("ownerSeatId") != viewer or viewer not in hand_seats)
        )
        for instance in zone.get("objectInstanceIds", ())
    }
    counters, attached = counter_and_attachment_records(message)
    stack: list[StackEntryView] = []
    for zone in zones:
        name = zone["type"].removeprefix("ZoneType_")
        if name not in ZONES:
            continue
        ids = zone.get("objectInstanceIds", ())
        zone_owner = zone.get("ownerSeatId")
        if zone_owner in players:
            count = zone.get("objectCount", len(ids))
            players[zone_owner].zone_counts[name.upper()] += count
            if name == "Library":
                players[zone_owner].library_count += count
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
            if name == "Hand" and (seat not in hand_seats or not visible_to(obj, seat)):
                continue
            if name != "Hand" and not visible_to(obj, viewer):
                continue
            player = players[seat]
            if zone_owner not in players:
                player.zone_counts[name.upper()] += 1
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
            title = printed.name
            power, toughness = number(obj, "power"), number(obj, "toughness")
            types = card_types(obj, printed)
            marks = counters.get(instance, {})
            if name == "Battlefield":
                blocking = obj.get("blockInfo", {}).get("attackerIds", ())
                target = obj.get("attackInfo", {}).get("targetId")
                loyalty = number(obj, "loyalty")
                player.battlefield.append(
                    LegacyPermanentView(
                        id=instance,
                        name=title,
                        text_box=printed.oracle_text,
                        controller_id=seat - 1,
                        tapped=bool(obj.get("isTapped")),
                        damage=number(obj, "damage") or 0,
                        summoning_sick=bool(obj.get("hasSummoningSickness")),
                        power=power,
                        toughness=toughness,
                        base_power=None,
                        base_toughness=None,
                        plus1_counters=0,
                        counters=marks
                        if loyalty is None
                        else {**marks, "Loyalty": loyalty},
                        attached_to=attached.get(instance),
                        types=types,
                        is_token=obj.get("type") == "GameObjectType_Token",
                        creature_types=[
                            kind.removeprefix("SubType_")
                            for kind in obj.get("subtypes", ())
                        ]
                        if types.is_creature
                        else None,
                        attacking=obj.get("attackState") == "AttackState_Attacking",
                        attacked_permanent=target if target in objects else None,
                        blocking=blocking[0] if blocking else None,
                        blocked=obj.get("blockState") == "BlockState_Blocked",
                    )
                )
                continue
            card = LegacyCardView(
                id=instance,
                registry_key=0,
                name=title,
                text_box=printed.oracle_text,
                zone=name.upper(),
                owner_id=(owner or seat) - 1,
                power=power or 0,
                toughness=toughness or 0,
                mana_value=0,
                types=types,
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
                        label=title,
                        object_id=instance,
                    )
                )
    for player in players.values():
        hidden = player.zone_counts["HAND"] - len(player.hand)
        if hidden > 0:
            player.hand_hidden_count = hidden
    return LegacyHeroObservation(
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
        opponent=players[3 - viewer],
        stack_objects=list(reversed(stack)),
    )


def presentation(
    before: LegacyHeroObservation,
    after: LegacyHeroObservation,
    revision: int,
    sequence: int,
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
            phrases.append(f"Seat {new.player_index + 1} {change:+} life")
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
            for kind in previous.counters.keys() | card.counters.keys():
                total = card.counters.get(kind, 0)
                delta = total - previous.counters.get(kind, 0)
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


def project_state(
    state: ArenaLogState, viewer: int, cards: ArenaCardCatalog
) -> tuple[LegacyHeroObservation, LegacyHeroObservation | None]:
    seats = (viewer,) if state.viewer_seats is None else state.viewer_seats
    board = project_board(
        state.message, viewer, cards, hand_seats=(viewer,) if viewer in seats else ()
    )
    analysis = (
        project_board(state.message, viewer, cards, hand_seats=seats)
        if len(seats) == 2
        else None
    )
    return board, analysis


def persist_game(
    store: AttemptStore,
    game: ArenaLogGame,
    digest: str,
    *,
    cards: ArenaCardCatalog | None = None,
) -> str:
    """Save a finished or interrupted recording with no legal decisions."""
    cards = cards or ArenaCardCatalog()
    definitions = definitions_by_label()
    faces = {
        card.name: card.match()
        for card in (cards.imported or {}).values()
        if card.name not in definitions
    }
    if cards.imported is not None:
        # A bare import and any corpus-specific projections can coexist.
        source = json.dumps(
            {key: card.model_dump(mode="json") for key, card in cards.imported.items()},
            sort_keys=True,
        )
        digest = hashlib.sha256((digest + source).encode()).hexdigest()
    attempt = f"arena-log-{digest}"
    if not faces and store.has_attempt(attempt):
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
        description, history = presentation(before, after, len(events), sequence)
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
        "source_kind": SOURCE_KIND,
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
        ended_at=recorded_time(game.states[-1].timestamp),
        players=[
            RecordedPlayer(i, f"arena-log:seat:{i}", "bot", name, "Unknown")
            for i, name in enumerate(game.players)
        ],
        imported_faces=faces,
    )
    return attempt
