"""Measure when frozen replay producers use their instants."""

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

from manabot.belief.deck_gameplay import (
    InvalidClosedGame,
    JournalCursor,
    replay_closed_game,
)
import managym
from managym.enums import ActionEnum, StepEnum, ZoneEnum
from managym.recording import GameInputs


class PrintedSpell(TypedDict):
    name: str
    types: dict[str, list[str]]


class Definition(PrintedSpell):
    adventure: NotRequired[PrintedSpell]
    omen: NotRequired[PrintedSpell]
    back_face: NotRequired[str]


type InstantProfiles = dict[tuple[int, int], str]
type TurnSide = Literal["own", "opponent"]


def instant_profiles() -> InstantProfiles:
    """Index native spell profiles by their definition and offer profile."""
    definitions = cast(list[Definition], json.loads(managym.card_definitions_json()))
    by_name = {card["name"]: card for card in definitions}
    return {
        (key, profile): spell["name"]
        for key, card in enumerate(definitions)
        for profile, spell in enumerate(
            (
                card,
                card.get("adventure"),
                card.get("omen"),
                by_name.get(card.get("back_face", "")),
            )
        )
        if spell is not None and "Instant" in spell["types"]["types"]
    }


def instant_offers(
    obs: managym.Observation, profiles: InstantProfiles
) -> Iterator[tuple[int, managym.Card, str]]:
    cards = {card.id: card for card in obs.agent_cards + obs.opponent_cards}
    for index, action in enumerate(obs.action_space.actions):
        if int(action.action_type) != ActionEnum.PRIORITY_CAST_SPELL:
            continue
        card = cards[action.focus[0]]
        name = profiles.get((card.registry_key, action.spell_profile))
        if name is not None:
            yield index, card, name


@dataclass(frozen=True, slots=True)
class InstantCast:
    name: str
    turn: TurnSide
    step: StepEnum
    responding: bool


@dataclass(slots=True)
class InstantTiming:
    casts: Counter[InstantCast]
    offered_turns: int = 0
    held_turns: int = 0
    games: int = 0
    divergent: int = 0


def game_timing(
    game: GameInputs, skip_trivial: bool, profiles: InstantProfiles
) -> InstantTiming:
    """Count casts and completed off-turns with a retained opening instant.

    A hold requires an instant in hand at the turn's first recorded position,
    a legal offer for that copy during the turn and the same copy still in hand
    at the next recorded turn. Trivial priority passes can be absent from a
    journal, so the boundaries are the first recorded positions of each turn.
    """
    counts = InstantTiming(Counter(), games=1)
    turn = -1
    nonactive_seat = 0
    opening_hand: set[int] = set()
    offered: set[int] = set()
    for _, env, obs, chosen in replay_closed_game(game, skip_trivial=skip_trivial):
        own = obs.turn.active_player_id == obs.agent.id
        if obs.turn.turn_number != turn:
            if offered:
                hand = env.observation_for_player(nonactive_seat).agent_cards
                counts.offered_turns += 1
                counts.held_turns += any(
                    card.id in offered and int(card.zone) == ZoneEnum.HAND
                    for card in hand
                )
            nonactive_seat = (
                obs.opponent.player_index if own else obs.agent.player_index
            )
            hand = (
                env.observation_for_player(nonactive_seat).agent_cards
                if own
                else obs.agent_cards
            )
            opening_hand = {card.id for card in hand if int(card.zone) == ZoneEnum.HAND}
            offered.clear()
            turn = obs.turn.turn_number
        for index, card, name in instant_offers(obs, profiles):
            if not own and card.id in opening_hand and int(card.zone) == ZoneEnum.HAND:
                offered.add(card.id)
            if index == chosen:
                step = StepEnum(int(obs.turn.step))
                counts.casts[
                    InstantCast(
                        name,
                        "own" if own else "opponent",
                        step,
                        bool(obs.stack_objects),
                    )
                ] += 1
    return counts


def instant_timing(path: Path) -> InstantTiming:
    profiles = instant_profiles()
    _, games = JournalCursor().read_new_games(path)
    if not games:
        raise ValueError(f"no closed game journals in {path}")
    counts = InstantTiming(Counter())
    for _, game, skip_trivial in games:
        try:
            game_counts = game_timing(game, skip_trivial, profiles)
        except InvalidClosedGame:
            counts.divergent += 1
            continue
        counts.games += 1
        counts.casts.update(game_counts.casts)
        counts.offered_turns += game_counts.offered_turns
        counts.held_turns += game_counts.held_turns
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("held_out", type=Path, nargs="+")
    for path in parser.parse_args().held_out:
        counts = instant_timing(path)
        print(
            f"{path} ({counts.games} verified games, {counts.divergent} divergent, "
            f"{counts.held_turns}/{counts.offered_turns} completed off-turns held)"
        )
        totals: Counter[InstantCast] = Counter()
        for entry, count in counts.casts.items():
            totals[
                InstantCast("All instants", entry.turn, entry.step, entry.responding)
            ] += count
            if entry.name in ("It'll Quench Ya!", "Lost Days"):
                totals[entry] += count
        for entry, count in sorted(
            totals.items(),
            key=lambda item: (
                item[0].name,
                item[0].turn,
                item[0].step,
                item[0].responding,
            ),
        ):
            print(
                entry.name,
                entry.turn,
                entry.step.name,
                entry.responding,
                count,
                sep="\t",
            )


if __name__ == "__main__":
    main()
