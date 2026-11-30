"""Bind verbatim snapshot names to the catalog and build an editable root."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re

from pydantic import BaseModel, TypeAdapter

from manabot.tactics.ingest.turn import Ability, Board, ExtractedTurn, Gap
from manabot.tactics.position import (
    Decks,
    Pass,
    PermanentSetup,
    Position,
    SeatSetup,
    Setup,
    TurnGoal,
)
import managym


class CardTypes(BaseModel):
    types: list[str]


class TargetRequirement(BaseModel):
    spec: str | dict[str, object]
    max_x: bool = False


class PrintedCard(BaseModel):
    name: str
    types: CardTypes
    subtypes: list[str]
    keywords: list[str]
    text_box: str | None = None
    is_token: bool
    targeting: list[TargetRequirement]


@dataclass(frozen=True)
class Catalog:
    cards: Mapping[str, PrintedCard]
    tokens: Mapping[str, tuple[str, ...]]
    token_definitions: Mapping[str, "managym.TokenDefinition"]
    back_faces: frozenset[str]


def catalog() -> Catalog:
    cards = TypeAdapter(list[PrintedCard]).validate_json(
        managym.card_definitions_json()
    )
    tokens: dict[str, list[str]] = defaultdict(list)
    definitions = {row["key"]: row for row in managym.token_definitions()}
    for key, row in definitions.items():
        tokens[row["name"]].append(key)
    back_faces = frozenset(
        row["registry_name"]
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if row["reason"] == "The back face of a double-faced card; not a deck entry"
    )
    return Catalog(
        {card.name: card for card in cards if not card.is_token},
        {name: tuple(keys) for name, keys in tokens.items()},
        definitions,
        back_faces,
    )


def board_cards(board: Board) -> Iterable[str]:
    return (*board.lands, *board.creatures, *board.noncreatures)


def observed_names(turn: ExtractedTurn) -> set[str]:
    return {
        *turn.hero_deck,
        *turn.villain_deck,
        *turn.hero.hand,
        *turn.villain.hand,
        *board_cards(turn.hero),
        *board_cards(turn.villain),
        *turn.recorded.lands,
        *turn.recorded.casts,
        *turn.recorded.opponent_casts,
        *turn.recorded.attackers,
        *turn.recorded.blockers,
        *turn.previous_attacks,
    }


def normalize(text: str) -> str:
    # Arena writes a sequence of mana symbols as {o2oW}; engine rules
    # text spells the same cost {2}{W}.
    def mana(match: re.Match[str]) -> str:
        return match[1].replace("o", "")

    return re.sub(r"[^a-z0-9#+/-]", "", re.sub(r"\{(o[^}]*)\}", mana, text.lower()))


def ability_cost(text: str) -> str | None:
    rules = text.strip("()").split(" — ")[-1]
    cost, sep, effect = rules.partition(":")
    if rules.startswith(
        (
            "Equip ",
            "Crew ",
            "Plainscycling ",
            "Islandcycling ",
            "Swampcycling ",
            "Mountaincycling ",
            "Forestcycling ",
            "Cycling ",
        )
    ):
        return normalize(rules)
    if not sep or cost.startswith(("When ", "Whenever ", "At ", "As ")):
        return None
    if effect.lstrip().startswith("Add ") and "target " not in effect.lower():
        return None
    return normalize(cost)


def self_references(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<!\w)(?:{re.escape(name)}|CARDNAME|"
        r"this (?:token|creature|artifact|land|permanent|enchantment|vehicle|card|spell))(?!\w)",
        re.IGNORECASE,
    )


def ability_sources(
    turn: ExtractedTurn, cards: Catalog, abilities: tuple[Ability, ...]
) -> tuple[tuple[frozenset[str], ...], tuple[Gap, ...]]:
    """Map costed activations to possible sources using published rules text."""
    signatures: dict[str, tuple[re.Pattern[str], tuple[str, ...]]] = {}
    for name in sorted(
        {
            *board_cards(turn.hero),
            *turn.hero.hand,
            *turn.recorded.casts,
            *turn.recorded.lands,
        }
    ):
        card = cards.cards.get(name)
        keys = cards.tokens.get(name, ())
        if card:
            rules = card.text_box or ""
        elif len(keys) == 1:
            rules = cards.token_definitions[keys[0]]["text_box"] or ""
        else:
            continue
        pattern = self_references(name)
        signatures[name] = (
            pattern,
            tuple(
                normalize(pattern.sub("CARDNAME", line))
                for line in rules.splitlines()
                if ability_cost(line) is not None
            ),
        )
    matches: list[frozenset[str]] = []
    gaps: list[Gap] = []
    for ability in abilities:
        detail = (
            f"arena_ability:{ability.arena_id}"
            if ability.arena_id is not None
            else f"reported_ability:{ability.text}"
        )
        if ability.text is None:
            gaps.append(
                Gap(
                    kind="missing_mechanic",
                    detail=detail,
                    blocking=True,
                )
            )
            continue
        if ability_cost(ability.text) is None:
            continue
        sources = set()
        for name, (pattern, lines) in signatures.items():
            signature = normalize(pattern.sub("CARDNAME", ability.text))
            if any(line.startswith(signature) for line in lines):
                sources.add(name)
        if not sources:
            gaps.append(
                Gap(
                    kind="missing_mechanic",
                    detail=detail,
                    blocking=True,
                )
            )
        else:
            matches.append(frozenset(sources))
    return tuple(matches), tuple(gaps)


def reconstruct(
    turn: ExtractedTurn, cards: Catalog
) -> tuple[Position | None, tuple[Gap, ...]]:
    gaps = list(turn.gaps)
    for name in sorted(observed_names(turn)):
        if name == "[Face-Down Card]":
            gaps.append(Gap(kind="ambiguous", detail="face_down", blocking=True))
        elif name in cards.back_faces:
            gaps.append(
                Gap(kind="injection", detail=f"transformed_face:{name}", blocking=True)
            )
        elif name not in cards.cards and name not in cards.tokens:
            gaps.append(Gap(kind="missing_card", detail=name, blocking=True))

    def battlefield(board: Board, *, villain: bool) -> tuple[PermanentSetup, ...]:
        lands = board.lands
        for name in sorted(set(board.creatures) - cards.back_faces):
            card = cards.cards.get(name)
            keys = cards.tokens.get(name, ())
            if card is not None:
                types = card.types.types
            elif len(keys) == 1:
                types = cards.token_definitions[keys[0]]["types"]
            else:
                continue
            if "Creature" not in types:
                gaps.append(
                    Gap(
                        kind="injection",
                        detail=f"animated_permanent:{name}",
                        blocking=True,
                    )
                )
        attacks = Counter(turn.previous_attacks) if villain else Counter()
        tapped_lands = min(len(lands), turn.previous_mana_spent or 0) if villain else 0
        if villain and lands and (turn.previous_mana_spent or attacks):
            gaps.append(Gap(kind="ambiguous", detail="tapped"))
        if (
            villain
            and (turn.previous_mana_spent or 0)
            and (len(set(lands)) > 1 or (turn.previous_mana_spent or 0) > len(lands))
        ):
            gaps.append(Gap(kind="ambiguous", detail="opponent_mana"))
        result: list[PermanentSetup] = []
        for index, name in enumerate(board_cards(board)):
            printed = cards.cards.get(name)
            if printed is not None:
                if "Aura" in printed.subtypes:
                    gaps.append(
                        Gap(
                            kind="ambiguous", detail=f"attachment:{name}", blocking=True
                        )
                    )
                if "Equipment" in printed.subtypes:
                    gaps.append(Gap(kind="ambiguous", detail=f"attachment:{name}"))
                tapped = index < tapped_lands
                if attacks[name] and "vigilance" not in printed.keywords:
                    attacks[name] -= 1
                    tapped = True
                result.append(PermanentSetup(name=name, tapped=tapped))
            elif len(keys := cards.tokens.get(name, ())) == 1:
                tapped = bool(attacks[name])
                if tapped:
                    attacks[name] -= 1
                result.append(PermanentSetup(token=keys[0], tapped=tapped))
            elif keys:
                gaps.append(
                    Gap(kind="ambiguous", detail=f"token_variant:{name}", blocking=True)
                )
        return tuple(result)

    hero = battlefield(turn.hero, villain=False)
    villain = battlefield(turn.villain, villain=True)
    if turn.recorded.opponent_casts:
        gaps.append(
            Gap(
                kind="ambiguous", detail="opponent_cast_from_hidden_zone", blocking=True
            )
        )
    if any(
        ability.text is None or ability_cost(ability.text) is not None
        for ability in turn.recorded.opponent_abilities
    ):
        gaps.append(Gap(kind="ambiguous", detail="opponent_ability", blocking=True))

    if any(gap.blocking for gap in gaps):
        return None, tuple(gaps)
    if (
        turn.hero.life is None
        or turn.hero.life <= 0
        or turn.villain.life is None
        or turn.villain.life <= 0
        or turn.villain.hand_count is None
    ):
        return None, (
            *gaps,
            Gap(kind="source", detail="missing_entry_snapshot", blocking=True),
        )

    hero_board = Counter(p.name for p in hero if p.name)
    missing = (hero_board + Counter(turn.hero.hand)) - Counter(turn.hero_deck)
    for name in sorted(missing):
        card = cards.cards.get(name)
        printed = (card.text_box or "") if card else ""
        if hero_board[name] and "a token that's a copy of cardname" in (
            self_references(name).sub("CARDNAME", printed).lower()
        ):
            gaps.append(
                Gap(kind="injection", detail=f"token_copy:{name}", blocking=True)
            )
        else:
            gaps.append(
                Gap(kind="source", detail="hero_cards_outside_deck", blocking=True)
            )
    if missing:
        return None, tuple(gaps)
    villain_deck = Counter(
        {
            name: count
            for name, count in turn.villain_deck.items()
            if name in cards.cards
        }
    )
    villain_deck |= Counter(p.name for p in villain if p.name)
    villain_deck["Forest"] += max(turn.villain.hand_count, 40 - villain_deck.total())
    if not villain_deck["Forest"]:
        del villain_deck["Forest"]

    # The source's turn starts at native turn one. The deck fillers preserve
    # the hidden count without giving the opponent an invented response spell.
    return Position(
        name=turn.key,
        family="lethal",
        note=f"Turn {turn.turn} from {turn.provenance.locator}",
        limited_set=turn.limited_set,
        decks=Decks(hero=turn.hero_deck, villain=dict(villain_deck)),
        setup=Setup(
            hero=SeatSetup(hand=turn.hero.hand, battlefield=hero, life=turn.hero.life),
            villain=SeatSetup(
                hand=("Forest",) * turn.villain.hand_count,
                battlefield=villain,
                life=turn.villain.life,
            ),
        ),
        win=(Pass(),),
        traps=((Pass(),),),
        goal=TurnGoal(kind="win_by", turn=1),
        horizon_turns=1,
    ), tuple(gaps)
