"""Measure visible interaction and resource patterns in a reconstructed game.

These are replay observations. Stack entries and multi-blocks are counted
once per entry/combat, however many GRE updates describe the same position.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import mean

from manabot.seventeenlands.positions import Position


@dataclass(frozen=True)
class GameFeatures:
    turns: int
    life_lead_changes: int
    winner_lowest_life: int | None
    stack_responses: int
    off_turn_spells: int
    multi_block_combats: int
    viewer_mean_own_turn_hand_size: float | None
    spells_per_turn: float
    lands_by_own_turn_five: dict[int, int]
    early_nonland_mana_seats: tuple[int, ...]


def measure(
    positions: Iterable[Position], *, viewer: int, winner: int | None, cube: bool
) -> tuple[GameFeatures, tuple[str, ...]]:
    turn = 0
    own_turns: dict[int, set[int]] = {1: set(), 2: set()}
    start_hands: dict[int, int] = {}
    minimum_life: dict[int, int] = {}
    lead = 0
    changes = responses = off_turn = spells = multi_blocks = 0
    five_lands: dict[int, int] = {}
    early_mana: set[int] = set()
    early_spells = 0
    early_nonlands = 0
    flood = False
    previous_stack: set[int] = set()
    combat: tuple[int, str] | None = None
    counted_combat = False
    for frame in positions:
        if frame.turn <= 0:
            continue
        active = frame.active
        turn = max(turn, frame.turn)
        turn_in_seat = 0
        if active in own_turns:
            own_turns[active].add(frame.turn)
            turn_in_seat = len(own_turns[active])
        if active == viewer:
            if frame.phase == "Main1" and viewer in frame.hand_sizes:
                start_hands.setdefault(frame.turn, frame.hand_sizes[viewer])
            known = [card for card in frame.hand if card.printing]
            nonlands = sum(not card.land for card in known)
            lands = sum(card.land and card.seat == viewer for card in frame.battlefield)
            if turn_in_seat == 5:
                early_nonlands = max(early_nonlands, nonlands)
            if (
                turn_in_seat >= 7
                and lands >= 7
                and len(known) == frame.hand_sizes.get(viewer)
            ):
                flood |= sum(card.land for card in known) >= 3 and nonlands <= 1
        if active is not None and turn_in_seat == 5:
            five_lands[active] = sum(
                card.seat == active and card.land for card in frame.battlefield
            )
        early_mana.update(
            seat for seat in frame.nonland_mana if len(own_turns[seat]) <= 5
        )
        for seat, life in frame.life.items():
            minimum_life[seat] = min(life, minimum_life.get(seat, life))
        if 1 in frame.life and 2 in frame.life:
            difference = frame.life[1] - frame.life[2]
            if difference:
                new_lead = 1 if difference > 0 else 2
                changes += int(bool(lead) and lead != new_lead)
                lead = new_lead

        stack_ids = {card.instance for card in frame.stack}
        depth = len(previous_stack & stack_ids)
        for card in frame.stack:
            if card.instance in previous_stack:
                continue
            is_spell = card.kind not in ("", "GameObjectType_Ability")
            # An auto-trigger can add to the stack without a player response.
            # Count visible spell entries over a still-pending object.
            responses += int(is_spell and depth > 0)
            if is_spell:
                spells += 1
                off_turn += int(
                    active in (1, 2) and card.seat in (1, 2) and card.seat != active
                )
                early_spells += int(card.seat == viewer and len(own_turns[viewer]) <= 5)
            depth += 1
        previous_stack = stack_ids

        if frame.phase != "Combat":
            combat = None
            continue
        next_combat = (frame.turn, frame.step)
        if (
            combat is None
            or frame.turn != combat[0]
            or (frame.step == "BeginCombat" and combat[1] != frame.step)
        ):
            counted_combat = False
        combat = next_combat
        blockers = Counter(
            attacker for card in frame.battlefield for attacker in card.blocking
        )
        if not counted_combat and any(count >= 2 for count in blockers.values()):
            multi_blocks += 1
            counted_combat = True

    winner_low = minimum_life.get(winner) if winner is not None else None
    flags = []
    if (
        viewer in five_lands
        and five_lands[viewer] <= 2
        and early_nonlands >= 3
        and early_spells <= 2
        and not (cube and viewer in early_mana)
    ):
        flags.append("mana_screw")
    if flood:
        flags.append("mana_flood")
    if winner is not None and winner_low is not None and winner_low >= 15:
        if turn <= 10 and minimum_life.get(3 - winner, 20) <= 5:
            flags.append("one_sided_stomp")
    return GameFeatures(
        turns=turn,
        life_lead_changes=changes,
        winner_lowest_life=winner_low,
        stack_responses=responses,
        off_turn_spells=off_turn,
        multi_block_combats=multi_blocks,
        viewer_mean_own_turn_hand_size=round(mean(start_hands.values()), 2)
        if start_hands
        else None,
        spells_per_turn=round(spells / turn, 3) if turn else 0.0,
        lands_by_own_turn_five=five_lands,
        early_nonland_mana_seats=tuple(sorted(early_mana)),
    ), tuple(flags)


def rank_key(
    features: GameFeatures, flags: tuple[str, ...]
) -> tuple[bool, float, int, int, float, float]:
    """Compare interaction per turn first, then back-and-forth and tight games."""
    interactions = (
        features.stack_responses
        + features.off_turn_spells
        + features.multi_block_combats
    )
    return (
        not flags,
        interactions / max(features.turns, 1),
        features.life_lead_changes,
        -features.winner_lowest_life
        if features.winner_lowest_life is not None
        else -99,
        features.viewer_mean_own_turn_hand_size or 0,
        features.spells_per_turn,
    )
