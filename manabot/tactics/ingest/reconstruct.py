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


class PrintedCard(BaseModel):
    name: str
    types: CardTypes
    subtypes: list[str]
    keywords: list[str]
    text_box: str | None = None
    is_token: bool


@dataclass(frozen=True)
class Catalog:
    cards: Mapping[str, PrintedCard]
    tokens: Mapping[str, tuple[str, ...]]
    token_text: Mapping[str, str]


def catalog() -> Catalog:
    cards = TypeAdapter(list[PrintedCard]).validate_json(
        managym.card_definitions_json()
    )
    tokens: dict[str, list[str]] = defaultdict(list)
    token_text: dict[str, str] = {}
    for row in managym.token_definitions():
        tokens[row["name"]].append(row["key"])
        token_text[row["name"]] = row["text_box"] or ""
    return Catalog(
        {card.name: card for card in cards if not card.is_token},
        {name: tuple(keys) for name, keys in tokens.items()},
        token_text,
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
    if normalize(cost) == "t" and effect.lstrip().startswith("Add "):
        return None
    return normalize(cost)


def ability_sources(
    turn: ExtractedTurn, cards: Catalog, abilities: tuple[Ability, ...]
) -> tuple[tuple[frozenset[str], ...], tuple[Gap, ...]]:
    """Map costed activations to possible sources using published rules text."""
    names = sorted(
        {
            *board_cards(turn.hero),
            *turn.hero.hand,
            *turn.recorded.casts,
            *turn.recorded.lands,
        }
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
        cost = ability_cost(ability.text)
        if cost is None:
            continue
        sources = set()
        for name in names:
            card = cards.cards.get(name)
            rules = (card.text_box or "") if card else cards.token_text.get(name, "")
            expected = ability.text.replace("CARDNAME", name)
            signature = normalize(expected)
            for line in rules.splitlines():
                if ability_cost(line) is not None and normalize(line).startswith(
                    signature
                ):
                    sources.add(name)
                    break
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
        elif name not in cards.cards and name not in cards.tokens:
            gaps.append(Gap(kind="missing_card", detail=name, blocking=True))

    def battlefield(board: Board, *, villain: bool) -> tuple[PermanentSetup, ...]:
        lands = board.lands
        creatures = Counter(board.creatures)
        for name in sorted(creatures.keys() & set(lands)):
            gaps.append(
                Gap(
                    kind="injection", detail=f"animated_permanent:{name}", blocking=True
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

    hero_required = Counter((*turn.hero.hand, *(p.name for p in hero if p.name)))
    if hero_required - Counter(turn.hero_deck):
        return None, (
            *gaps,
            Gap(kind="source", detail="hero_cards_outside_deck", blocking=True),
        )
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
