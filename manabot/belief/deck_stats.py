"""Format-independent color, card-type and curve coordinates for main decks."""

from dataclasses import dataclass
from functools import cache
import json

import numpy as np

from manabot.belief.deck_belief import FormatCards
import managym

STATS_NAMES = (
    "pip_w",
    "pip_u",
    "pip_b",
    "pip_r",
    "pip_g",
    "land",
    "creature",
    "spell",
    "mv_1",
    "mv_2",
    "mv_3",
    "mv_4",
    "mv_5p",
)
COLOR_DIM = 5
NUM_COLOR_CHANNELS = COLOR_DIM + 1
SPELL_TYPE_MV_BINS = 3 * 6
NUM_TYPE_MV_BINS = SPELL_TYPE_MV_BINS + 1
NUM_SLOTS = NUM_COLOR_CHANNELS * SPELL_TYPE_MV_BINS + 1
# Keep land in complete-deck profiles, not in the supervised macro targets.
MACRO_START = COLOR_DIM + 1
MACRO_SCALES = (0.06, 0.06, 0.075, 0.075, 0.075, 0.075, 0.075)
_PIP_INDEX = {
    color: i for i, color in enumerate(("White", "Blue", "Black", "Red", "Green"))
}


@dataclass(frozen=True, slots=True, eq=False)
class DeckStats:
    names: tuple[str, ...]
    table: np.ndarray  # float32 [format cards, stats]


@dataclass(frozen=True, slots=True, eq=False)
class CardSlots:
    """Nonbasic card mass on color × spell type × mana value, plus lands."""

    slot_table: np.ndarray  # float32 [format cards, 109]
    color_channel_table: np.ndarray  # float32 [format cards, 6]
    type_mv_table: np.ndarray  # float32 [format cards, 19]


def _colored_pips(cost: dict, pips: np.ndarray) -> None:
    if cost:
        pips[:] = cost["cost"][:COLOR_DIM]
        for pair in cost.get("hybrid", ()):
            for color in pair:
                if color in _PIP_INDEX:
                    pips[_PIP_INDEX[color]] += 0.5
        for color in cost.get("monocolored_hybrid") or ():
            if color in _PIP_INDEX:
                pips[_PIP_INDEX[color]] += 0.5


@cache
def _catalog_stats() -> np.ndarray:
    definitions = json.loads(managym.card_definitions_json())
    table = np.zeros((len(definitions), len(STATS_NAMES)), dtype=np.float32)
    for row, definition in zip(table, definitions, strict=True):
        types = definition["types"].get("types", ())
        is_land = "Land" in types
        row[COLOR_DIM] = is_land
        row[COLOR_DIM + 1] = "Creature" in types
        row[COLOR_DIM + 2] = "Instant" in types or "Sorcery" in types
        if is_land:
            continue
        cost = definition.get("mana_cost") or {}
        bucket = min(5, max(1, cost.get("mana_value", 0))) - 1
        row[COLOR_DIM + 3 + bucket] = 1
        pips = row[:COLOR_DIM]
        _colored_pips(cost, pips)
        if not pips.any():
            for color in definition.get("color_override") or ():
                if color in _PIP_INDEX:
                    pips[_PIP_INDEX[color]] = 1
    return table


def deck_stats(cards: FormatCards) -> DeckStats:
    table = _catalog_stats()[cards.columns]
    table.flags.writeable = False
    return DeckStats(STATS_NAMES, table)


@cache
def _catalog_slot_axes() -> tuple[np.ndarray, np.ndarray]:
    definitions = json.loads(managym.card_definitions_json())
    color = np.zeros((len(definitions), NUM_COLOR_CHANNELS), dtype=np.float32)
    type_mv = np.full(len(definitions), SPELL_TYPE_MV_BINS, dtype=np.intp)
    for i, definition in enumerate(definitions):
        types = definition["types"].get("types", ())
        if "Land" in types:
            continue
        cost = definition.get("mana_cost") or {}
        _colored_pips(cost, color[i, :COLOR_DIM])
        total = color[i].sum()
        if total:
            color[i] /= total
        else:
            color[i, COLOR_DIM] = 1
        kind = (
            0
            if "Creature" in types
            else 1
            if {"Instant", "Sorcery"}.intersection(types)
            else 2
        )
        mana_value = min(6, max(1, cost.get("mana_value", 0)))
        type_mv[i] = kind * 6 + mana_value - 1
    return color, type_mv


def card_slots(cards: FormatCards) -> CardSlots:
    catalog_colors, bins = _catalog_slot_axes()
    colors = catalog_colors[cards.columns]
    colors[cards.basics] = 0
    type_mv = np.eye(NUM_TYPE_MV_BINS, dtype=np.float32)[bins[cards.columns]]
    type_mv[cards.basics] = 0
    slot_table = np.empty((len(cards.keys), NUM_SLOTS), dtype=np.float32)
    slot_table[:, :-1] = (colors[:, :, None] * type_mv[:, None, :-1]).reshape(
        len(cards.keys), NUM_SLOTS - 1
    )
    slot_table[:, -1] = type_mv[:, -1]
    for table in (slot_table, colors, type_mv):
        table.flags.writeable = False
    return CardSlots(slot_table, colors, type_mv)


def summarize(stats: DeckStats, decks: np.ndarray) -> np.ndarray:
    """Normalize pips, types and mana curve by their respective copy totals."""
    if decks.ndim == 0 or decks.shape[-1] != len(stats.table):
        raise ValueError("deck counts do not match the stats card axis")
    full = decks.astype(np.float32, copy=False)
    summary = full @ stats.table
    pips = summary[..., :COLOR_DIM]
    pip_total = pips.sum(axis=-1, keepdims=True)
    pips[:] = np.divide(
        pips, pip_total, out=np.full_like(pips, 1 / COLOR_DIM), where=pip_total > 0
    )
    total = full.sum(axis=-1, keepdims=True)
    nonland = total - summary[..., COLOR_DIM : COLOR_DIM + 1]
    summary[..., COLOR_DIM : COLOR_DIM + 3] /= total.clip(min=1)
    summary[..., COLOR_DIM + 3 :] /= nonland.clip(min=1)
    return summary
