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
        if cost:
            pips[:] = cost["cost"][:COLOR_DIM]
            for pair in cost.get("hybrid", ()):
                for color in pair:
                    if color in _PIP_INDEX:
                        pips[_PIP_INDEX[color]] += 0.5
            for color in cost.get("monocolored_hybrid", ()):
                if color in _PIP_INDEX:
                    pips[_PIP_INDEX[color]] += 0.5
        if not pips.any():
            for color in definition.get("color_override") or ():
                if color in _PIP_INDEX:
                    pips[_PIP_INDEX[color]] = 1
    return table


def deck_stats(cards: FormatCards) -> DeckStats:
    table = _catalog_stats()[cards.columns]
    table.flags.writeable = False
    return DeckStats(STATS_NAMES, table)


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
