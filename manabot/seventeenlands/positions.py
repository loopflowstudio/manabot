"""Read analysis fields from the positions already reconstructed by managym.

The viewer's hand can supply card identities. The other hand and both
libraries supply counts only. Public zones respect GRE object visibility.
"""

from dataclasses import dataclass
from typing import Any

from managym.arena_log_reader import ArenaLogState


@dataclass(frozen=True)
class Card:
    instance: int
    printing: int | None
    seat: int
    kind: str
    land: bool
    source_printing: int | None
    attacker: bool
    blocking: tuple[int, ...]


@dataclass(frozen=True)
class Position:
    turn: int
    active: int | None
    phase: str
    step: str
    life: dict[int, int]
    hand_sizes: dict[int, int]
    hand: tuple[Card, ...]
    stack: tuple[Card, ...]
    battlefield: tuple[Card, ...]
    graveyard: tuple[Card, ...]
    exile: tuple[Card, ...]
    command: tuple[Card, ...]
    nonland_mana: frozenset[int]


def visible_card(obj: dict[str, Any], viewer: int, owner: int) -> Card:
    visible = obj.get("visibility") not in (
        "Visibility_Hidden",
        "Visibility_Private",
    ) or viewer in obj.get("viewers", ())
    return Card(
        instance=obj["instanceId"],
        printing=(obj.get("overlayGrpId") or obj.get("grpId")) if visible else None,
        seat=obj.get("controllerSeatId") or obj.get("ownerSeatId") or owner,
        kind=obj.get("type", ""),
        land="CardType_Land" in obj.get("cardTypes", ()),
        source_printing=obj.get("objectSourceGrpId") if visible else None,
        attacker=obj.get("attackState")
        in ("AttackState_Declared", "AttackState_Attacking"),
        blocking=tuple(obj.get("blockInfo", {}).get("attackerIds", ())),
    )


def position(state: ArenaLogState, viewer: int) -> Position:
    message = state.message
    turn = message.get("turnInfo", {})
    life = {
        player["systemSeatNumber"]: player["lifeTotal"]
        for player in message.get("players", ())
        if "lifeTotal" in player
    }
    objects = {obj["instanceId"]: obj for obj in message.get("gameObjects", ())}
    cards: dict[str, list[Card]] = {
        kind: []
        for kind in ("Hand", "Stack", "Battlefield", "Graveyard", "Exile", "Command")
    }
    hand_sizes: dict[int, int] = {}
    for zone in message.get("zones", ()):
        kind = zone["type"].removeprefix("ZoneType_")
        if kind not in cards:
            continue
        owner = zone.get("ownerSeatId", 0)
        ids = zone.get("objectInstanceIds", ())
        if kind == "Hand":
            hand_sizes[owner] = zone.get("objectCount", len(ids))
            if owner != viewer:
                continue
        cards[kind].extend(
            visible_card(objects[i], viewer, owner) for i in ids if i in objects
        )

    battlefield = {card.instance: card for card in cards["Battlefield"]}
    nonland_mana = set()
    for annotation in message.get("annotations", ()):
        if "AnnotationType_ManaPaid" in annotation.get("type", ()):
            source = battlefield.get(annotation.get("affectorId"))
            if source is not None and source.printing and not source.land:
                nonland_mana.add(source.seat)
    return Position(
        turn=turn.get("turnNumber", 0),
        active=turn.get("activePlayer"),
        phase=turn.get("phase", "").removeprefix("Phase_"),
        step=turn.get("step", "").removeprefix("Step_"),
        life=life,
        hand_sizes=hand_sizes,
        hand=tuple(cards["Hand"]),
        stack=tuple(cards["Stack"]),
        battlefield=tuple(cards["Battlefield"]),
        graveyard=tuple(cards["Graveyard"]),
        exile=tuple(cards["Exile"]),
        command=tuple(cards["Command"]),
        nonland_mana=frozenset(nonland_mana),
    )
