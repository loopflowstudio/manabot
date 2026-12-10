"""Zero-17Lands 40-card Limited deck synthesizer and quality validator.

Builds reproducible, legality-checked `PoolCorpus` archives directly from
`managym` card definitions and native Play Booster collations (when present),
without 17Lands trophy dumps. Stays Torch-free so training, evaluation, and
corpus scripts can import it directly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
from typing import Literal

import numpy as np
from pydantic import Field

from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_stats import COLOR_DIM, deck_stats, summarize
from manabot.infra.identity import StrictModel, canonical_sha256
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids
from manabot.recipes.limited_pools import limited_format
from manabot.recipes.tla_trophy_pools import (
    ROOT,
    deck as pool_to_deck,
    unsupported_pool_cards,
)
from manabot.sim.replay import verify_record
from manabot.training.guild_curriculum import guild_labels
import managym
from managym.recording import ScalarCapture

COLORS: tuple[str, ...] = ("W", "U", "B", "R", "G")
COLOR_INDEX: dict[str, int] = {color: i for i, color in enumerate(COLORS)}
COLOR_LETTERS: dict[str, str] = {
    "White": "W",
    "Blue": "U",
    "Black": "B",
    "Red": "R",
    "Green": "G",
}
BASIC_BY_COLOR: dict[str, str] = {
    "W": "Plains",
    "U": "Island",
    "B": "Swamp",
    "R": "Mountain",
    "G": "Forest",
}
LAND_SUBTYPE_COLOR: dict[str, str] = {
    "Plains": "W",
    "Island": "U",
    "Swamp": "B",
    "Mountain": "R",
    "Forest": "G",
}
GUILDS: tuple[str, ...] = ("UW", "BU", "BR", "GR", "GW", "WB", "UR", "BG", "RW", "GU")

# Hand-set Limited mana-curve targets (not fitted to data) over MV buckets 1..6+ (total = 1.0).
_CURVE_BY_LANDS: dict[int, tuple[float, ...]] = {
    16: (0.16, 0.38, 0.24, 0.13, 0.06, 0.03),
    17: (0.12, 0.34, 0.25, 0.15, 0.09, 0.05),
    18: (0.08, 0.28, 0.25, 0.18, 0.13, 0.08),
}
_LAND_CHOICES: tuple[int, ...] = (16, 17, 18)
_LAND_PROBS: tuple[float, ...] = (0.22, 0.73, 0.05)

# Soft copy-count weights for uncollated pool sampling (copies 1..4).
_COPY_DECAY: tuple[float, ...] = (1.0, 0.45, 0.15, 0.03)
SYNTHESIS_VERSION = "v1"


class SynthesisConfig(StrictModel):
    """Deterministic configuration for synthesizing one set's Limited corpus."""

    set_code: str = Field(min_length=2)
    seed: int = 0
    count: int = Field(default=4000, ge=20)
    held_out_count: int = Field(default=400, ge=10)
    packs_per_pool: int = Field(default=8, ge=3)
    pool_size: int = Field(default=42, ge=24)
    splash_rate: float = Field(default=0.20, ge=0.0, le=0.5)
    five_color_rate: float = Field(default=0.02, ge=0.0, le=0.2)
    use_booster_collation: bool = True


@dataclass(frozen=True, slots=True)
class CardSpec:
    """Deck-building metadata extracted from one catalog card definition."""

    name: str
    key: str
    category: Literal["land", "creature", "instant_sorcery", "other_spell"]
    mana_value: int
    mv_bucket: int  # 1..6
    required_colors: frozenset[str]
    hybrid_pairs: tuple[tuple[str, str], ...]
    pips: tuple[float, float, float, float, float]
    basic: bool
    legendary: bool
    land_colors: frozenset[str]
    power: int | None
    toughness: int | None

    @property
    def is_land(self) -> bool:
        return self.category == "land"

    @property
    def is_creature(self) -> bool:
        return self.category == "creature"

    def castable_in(self, colors: frozenset[str]) -> bool:
        if not self.required_colors <= colors:
            return False
        return all(a in colors or b in colors for a, b in self.hybrid_pairs)

    def splashable_with(self, primary: frozenset[str], splash: str) -> bool:
        if splash in primary:
            return False
        extended = primary | {splash}
        if not self.castable_in(extended):
            return False
        # Require at least one pip of the splash color and at most one pip (single-pip rule).
        splash_pips = self.pips[COLOR_INDEX[splash]]
        return 0.0 < splash_pips <= 1.0 and self.mana_value >= 2


@dataclass(frozen=True, slots=True)
class DeckQualityReport:
    """Automatic structural and coverage diagnostics for a Limited corpus."""

    set_code: str
    total_pools: int
    train_pools: int
    held_out_pools: int
    legality_issues: int
    unsupported_pools: int
    min_deck_size: int
    max_deck_size: int
    exact_40_rate: float
    land_histogram: dict[int, int]
    mean_lands: float
    in_16_18_land_rate: float
    mean_nonbasic_lands: float
    mean_creatures: float
    creature_share_of_spells: float
    mv_curve: dict[int, float]
    mean_mv: float
    uncastable_spell_decks: int
    guild_counts_train: dict[str, int]
    guild_counts_held_out: dict[str, int]
    min_guild_train: int
    min_guild_held_out: int
    playable_set_nonbasics: int
    covered_main_cards: int
    covered_pool_cards: int
    main_coverage_rate: float
    pool_coverage_rate: float
    uncovered_main_cards: tuple[str, ...]
    copy_multiplicity: dict[int, float]


@dataclass(frozen=True, slots=True)
class GameSmokeSummary:
    """Sequential CPU native-v4 vs native-v4 validation summary."""

    set_code: str
    deals: int
    games: int
    completed: int
    engine_errors: int
    truncations: int
    decisive_games: int
    draws: int
    on_play_wins: int
    on_play_win_rate: float
    mean_turns: float
    p10_turns: float
    p50_turns: float
    p90_turns: float
    max_turns: int
    mean_decisions: float
    replay_checked: int
    replay_passed: int
    elapsed_seconds: float
    error_samples: tuple[str, ...]


def _land_mana_colors(
    text: str, subtypes: Sequence[str] | tuple[str, ...]
) -> frozenset[str]:
    """Infer potential colored mana production for a land from text and basic subtypes."""
    colors: set[str] = {
        LAND_SUBTYPE_COLOR[sub] for sub in subtypes if sub in LAND_SUBTYPE_COLOR
    }
    lower = text.lower()
    outputs = re.findall(r"\badd ([^.;\n]+)", lower)
    for output in outputs:
        for symbol in re.findall(r"\{([WUBRG])\}", output.upper()):
            colors.add(symbol)
    if (
        any(
            "mana of any color" in output or "any one color" in output
            for output in outputs
        )
        or "search your library for a basic land" in lower
        or "of the chosen color" in lower
    ):
        colors.update(COLORS)
    return frozenset(colors)


def _int_stat(value: object) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, dict) and isinstance(value.get("Fixed"), int):
        return int(value["Fixed"])
    return None


def extract_card_specs(
    set_code: str,
) -> tuple[managym.format.Limited, dict[str, CardSpec]]:
    """Load `CardSpec` records for every legal card in `set_code`."""
    fmt = limited_format(set_code)
    cards = format_cards(fmt)
    definitions = json.loads(managym.card_definitions_json())
    specs: dict[str, CardSpec] = {}
    for column, name, key in zip(cards.columns, cards.names, cards.keys, strict=True):
        row = definitions[int(column)]
        types_info = row.get("types") or {}
        types = tuple(types_info.get("types", ()))
        subtypes = tuple(types_info.get("subtypes", ()))
        supertypes = tuple(row.get("supertypes", ()))
        basic = "basic" in supertypes or "Basic" in supertypes
        legendary = "legendary" in supertypes or "Legendary" in supertypes

        if "Land" in types:
            category: Literal["land", "creature", "instant_sorcery", "other_spell"] = (
                "land"
            )
        elif "Creature" in types:
            category = "creature"
        elif "Instant" in types or "Sorcery" in types:
            category = "instant_sorcery"
        else:
            category = "other_spell"

        cost = row.get("mana_cost") or {}
        pips = [0.0] * COLOR_DIM
        required: set[str] = set()
        hybrid_pairs: list[tuple[str, str]] = []
        if cost and category != "land":
            raw_cost = cost.get("cost") or (0,) * COLOR_DIM
            for i in range(COLOR_DIM):
                if raw_cost[i] > 0:
                    pips[i] += float(raw_cost[i])
                    required.add(COLORS[i])
            for pair in cost.get("hybrid") or ():
                letters = tuple(COLOR_LETTERS[c] for c in pair if c in COLOR_LETTERS)
                if len(letters) == 2:
                    hybrid_pairs.append((letters[0], letters[1]))
                    pips[COLOR_INDEX[letters[0]]] += 0.5
                    pips[COLOR_INDEX[letters[1]]] += 0.5
                elif len(letters) == 1:
                    pips[COLOR_INDEX[letters[0]]] += 0.5
            for color_name in cost.get("monocolored_hybrid") or ():
                if color_name in COLOR_LETTERS:
                    pips[COLOR_INDEX[COLOR_LETTERS[color_name]]] += 0.5
            for color_name in cost.get("phyrexian") or ():
                if color_name in COLOR_LETTERS:
                    pips[COLOR_INDEX[COLOR_LETTERS[color_name]]] += 0.5
        if not any(pips) and category != "land":
            for color_name in row.get("color_override") or ():
                if color_name in COLOR_LETTERS:
                    pips[COLOR_INDEX[COLOR_LETTERS[color_name]]] = 1.0

        mv = int(cost.get("mana_value", 0)) if cost and category != "land" else 0
        if cost and cost.get("has_x") and mv <= 2:
            effective_mv = mv + 2
        else:
            effective_mv = mv
        mv_bucket = min(6, max(1, effective_mv)) if category != "land" else 0

        land_colors = (
            _land_mana_colors(row.get("text_box") or "", subtypes)
            if category == "land"
            else frozenset()
        )
        specs[name] = CardSpec(
            name=name,
            key=key,
            category=category,
            mana_value=mv,
            mv_bucket=mv_bucket,
            required_colors=frozenset(required),
            hybrid_pairs=tuple(hybrid_pairs),
            pips=(pips[0], pips[1], pips[2], pips[3], pips[4]),
            basic=basic,
            legendary=legendary,
            land_colors=land_colors,
            power=_int_stat(row.get("power")),
            toughness=_int_stat(row.get("toughness")),
        )
    return fmt, specs


def _collation_card_weights(set_code: str) -> dict[str, float]:
    """Expected per-pack appearance weights from a checked-in collation JSON, if present.

    Used when a set has a Play Booster collation table (`managym/cards/src/collation/`)
    but is not yet in `BoosterCollation.sets()` because some bonus-sheet printings
    are unauthored (e.g., FIN's FCA bonus sheet).
    """
    path = ROOT / "managym" / "cards" / "src" / "collation" / f"{set_code.lower()}.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    cards = data["cards"]
    boosters = data["boosters"]
    arena = boosters["arena"]
    if isinstance(arena, str):
        arena = boosters[arena]
    sheets = arena["sheets"]
    variants = arena["variants"]
    total_variant_weight = sum(int(v["weight"]) for v in variants)
    if total_variant_weight <= 0:
        return {}

    sheet_probs: dict[str, list[tuple[int, float]]] = {}
    for sheet_name, sheet in sheets.items():
        entries = sheet["cards"]
        total_w = sum(int(w) for _, w in entries)
        if total_w > 0:
            sheet_probs[sheet_name] = [
                (int(idx), int(w) / total_w) for idx, w in entries
            ]

    expected: Counter[str] = Counter()
    for variant in variants:
        v_prob = int(variant["weight"]) / total_variant_weight
        for sheet_name, draws in variant["draws"]:
            for idx, c_prob in sheet_probs.get(sheet_name, ()):
                expected[cards[idx]["name"]] += v_prob * int(draws) * c_prob
    return dict(expected)


def _sample_uncollated_pool(
    nonbasic_specs: tuple[CardSpec, ...],
    primary: frozenset[str],
    allow_splash: bool,
    five_color: bool,
    pool_size: int,
    rng: np.random.Generator,
    card_weights: Mapping[str, float],
) -> Counter[str]:
    """Sample a draft-like nonbasic pool when native pack opening is unavailable.

    Draws on-color spells separately from lands so every pool has plenty of
    castable spells (guaranteeing 16-18 land decks) plus realistic sideboard cards.
    When checked-in collation sheet weights are provided, draws match authentic
    Play Booster rarity frequencies across the authored subset.
    """
    on_spells: list[CardSpec] = []
    on_lands: list[CardSpec] = []
    off_color: list[CardSpec] = []
    for spec in nonbasic_specs:
        if spec.is_land:
            if five_color or not spec.land_colors or (spec.land_colors & primary):
                on_lands.append(spec)
            else:
                off_color.append(spec)
        elif five_color or spec.castable_in(primary):
            on_spells.append(spec)
        elif allow_splash and (
            (len(spec.required_colors) == 3 and primary < spec.required_colors)
            or any(spec.splashable_with(primary, c) for c in COLORS if c not in primary)
        ):
            on_spells.append(spec)
        else:
            off_color.append(spec)

    # Guarantee 34-40 on-color spell candidates + 2-4 on-color lands + sideboard.
    n_on_spells = max(34, pool_size - 6)
    n_on_lands = min(4, len(on_lands) * 2) if on_lands else 0
    n_off = max(8, pool_size // 3)
    counts: Counter[str] = Counter()
    has_weights = bool(card_weights)
    fallback_weight = (
        float(np.median(list(card_weights.values()))) if has_weights else 1.0
    )

    def draw_from(
        candidates: list[CardSpec], target: int, *, is_land_slot: bool = False
    ) -> None:
        if not candidates or target <= 0:
            return
        for _ in range(target):
            weights = np.empty(len(candidates), dtype=np.float64)
            for i, spec in enumerate(candidates):
                have = counts[spec.name]
                if have >= 4:
                    weights[i] = 0.0
                    continue
                if has_weights:
                    base = float(card_weights.get(spec.name, fallback_weight))
                    # Gentle floor so rare bonus-sheet cards still reach full coverage.
                    base = max(base, 0.004)
                else:
                    base = 0.65 if spec.legendary else 1.0
                if not is_land_slot:
                    if len(spec.required_colors) >= 4:
                        base *= 4.0 if five_color else 0.0
                    elif len(spec.required_colors) == 3:
                        base *= 2.5 if (allow_splash or five_color) else 0.0
                    elif not five_color and not spec.castable_in(primary):
                        # Splash candidates appear at a modest rate relative to main colors.
                        base *= 0.25
                weights[i] = base * _COPY_DECAY[have]
            total = float(weights.sum())
            if total <= 0.0:
                break
            weights /= total
            picked = candidates[int(rng.choice(len(candidates), p=weights))]
            counts[picked.name] += 1

    draw_from(on_spells, n_on_spells)
    draw_from(on_lands, n_on_lands, is_land_slot=True)
    draw_from(off_color, n_off)
    return counts


def _open_collated_pool(
    collation: managym.format.BoosterCollation,
    specs: Mapping[str, CardSpec],
    basics: frozenset[str],
    seed: int,
    packs: int,
) -> Counter[str]:
    """Open `packs` Arena Play Boosters and strip basic lands."""
    opened = collation.open_sealed(seed, packs=packs).cards
    return Counter(
        {
            name: count
            for name, count in opened.items()
            if name not in basics and name in specs
        }
    )


def _select_nonbasic_lands(
    pool: Counter[str],
    specs: Mapping[str, CardSpec],
    primary: frozenset[str],
    splash: str | None,
    five_color: bool,
    max_nonbasic_lands: int,
    rng: np.random.Generator,
) -> Counter[str]:
    """Select on-color fixing and utility nonbasic lands from the pool."""
    active = (
        frozenset(COLORS) if five_color else (primary | ({splash} if splash else set()))
    )
    candidates: list[tuple[float, str]] = []
    for name, count in pool.items():
        spec = specs[name]
        if not spec.is_land:
            continue
        overlap = len(spec.land_colors & active)
        hits_splash = splash is not None and splash in spec.land_colors
        if five_color:
            if overlap < 2:
                continue
            score = float(overlap) + (2.0 if len(spec.land_colors) >= 5 else 0.0)
        elif hits_splash and (spec.land_colors & primary):
            score = 3.5 + 0.5 * overlap
        elif len(spec.land_colors & primary) >= 2:
            score = 3.0
        elif len(spec.land_colors) >= 5:
            score = 2.6 if splash else 1.4
        elif overlap == 1 and len(spec.land_colors) <= 2:
            # Single-color or partial-overlap utility land: include occasionally.
            score = 0.6 if rng.random() < 0.45 else -1.0
        elif not spec.land_colors:
            # Colorless utility land: include sparingly.
            score = 0.3 if rng.random() < 0.20 else -1.0
        else:
            continue
        if score <= 0.0:
            continue
        for copy_idx in range(count):
            candidates.append(
                (score - 0.3 * copy_idx + float(rng.normal(0.0, 0.25)), name)
            )

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: Counter[str] = Counter()
    for _, name in candidates[:max_nonbasic_lands]:
        chosen[name] += 1
    return chosen


def _allocate_basics(
    selected_spells: Counter[str],
    selected_lands: Counter[str],
    specs: Mapping[str, CardSpec],
    primary: tuple[str, str],
    splash: str | None,
    five_color: bool,
    remaining_basics: int,
) -> Counter[str]:
    """Balance basic lands to match colored pip demand and minimum source floors."""
    active = (
        frozenset(COLORS)
        if five_color
        else (frozenset(primary) | ({splash} if splash else set()))
    )
    pip_demand = {color: 0.0 for color in COLORS}
    required_present: set[str] = set()
    for name, count in selected_spells.items():
        spec = specs[name]
        required_present.update(spec.required_colors)
        for color in COLORS:
            p = spec.pips[COLOR_INDEX[color]]
            if p <= 0.0:
                continue
            # Double-pip early spells demand extra colored sources (Karsten rule).
            mult = 1.25 if (spec.mana_value <= 3 and p >= 2.0) else 1.0
            pip_demand[color] += p * mult * count
        # Hybrid pips where only one half is in active colors act as full demand for it.
        for a, b in spec.hybrid_pairs:
            a_in, b_in = a in active, b in active
            if a_in and not b_in:
                pip_demand[a] += 0.5 * count
                pip_demand[b] = max(0.0, pip_demand[b] - 0.5 * count)
            elif b_in and not a_in:
                pip_demand[b] += 0.5 * count
                pip_demand[a] = max(0.0, pip_demand[a] - 0.5 * count)

    nonbasic_sources = {color: 0.0 for color in COLORS}
    for name, count in selected_lands.items():
        lc = specs[name].land_colors
        if not lc:
            continue
        contrib = 0.5 if len(lc) >= 5 else (0.75 if len(lc) >= 2 else 1.0)
        for color in lc:
            nonbasic_sources[color] += contrib * count

    # Determine which colors should receive basics.
    colors_needed = sorted(
        c
        for c in active
        if pip_demand[c] > 0.0 or c in primary or c in required_present
    )
    if not colors_needed:
        colors_needed = list(primary)

    allocated: dict[str, int] = {color: 0 for color in colors_needed}

    # Step 1: Enforce minimum floors so no required color is uncastable or starved.
    floors: dict[str, int] = {}
    for color in colors_needed:
        if color in primary:
            floors[color] = min(
                5, max(1, remaining_basics // max(2, len(colors_needed)))
            )
        elif color in required_present or pip_demand[color] > 0.0:
            needed_total = 3 if not five_color else 2
            min_basic = max(1, needed_total - int(math.floor(nonbasic_sources[color])))
            floors[color] = min(min_basic, 3)
        else:
            floors[color] = 0

    # Shrink floors proportionally if their sum exceeds remaining_basics.
    while sum(floors.values()) > remaining_basics:
        largest = max(floors, key=lambda c: (floors[c], c))
        if floors[largest] <= 1:
            break
        floors[largest] -= 1

    for color, count in floors.items():
        allocated[color] = count

    leftover = remaining_basics - sum(allocated.values())
    if leftover > 0:
        residual = {
            color: max(
                0.15 if color in primary else 0.0,
                pip_demand[color] - 0.85 * (nonbasic_sources[color] + allocated[color]),
            )
            for color in colors_needed
        }
        total_res = sum(residual.values())
        if total_res <= 0.0:
            residual = {
                color: (1.0 if color in primary else 0.25) for color in colors_needed
            }
            total_res = sum(residual.values())
        raw = {color: leftover * residual[color] / total_res for color in colors_needed}
        base_add = {color: int(math.floor(val)) for color, val in raw.items()}
        for color, add in base_add.items():
            allocated[color] += add
        rem = remaining_basics - sum(allocated.values())
        for color in sorted(colors_needed, key=lambda c: (-(raw[c] - base_add[c]), c))[
            :rem
        ]:
            allocated[color] += 1

    # Final castability guard: every required color on any selected spell must have >=1 source.
    for color in sorted(required_present):
        if allocated.get(color, 0) == 0 and nonbasic_sources[color] < 1.0:
            donor = max(allocated, key=lambda c: (allocated[c], c))
            if allocated[donor] > 1:
                allocated[donor] -= 1
                allocated[color] = allocated.get(color, 0) + 1

    return Counter({BASIC_BY_COLOR[c]: n for c, n in allocated.items() if n > 0})


def _build_deck_from_pool(
    pool: Counter[str],
    specs: Mapping[str, CardSpec],
    guild: str,
    *,
    allow_splash: bool,
    five_color: bool,
    pool_size: int,
    rng: np.random.Generator,
) -> tuple[dict[str, int], dict[str, int]]:
    """Build one 40-card main deck and matching nonbasic pool."""
    primary = (guild[0], guild[1])
    primary_set = frozenset(primary)

    # Choose land count (16/17/18) and macro spell targets.
    total_lands = int(rng.choice(_LAND_CHOICES, p=_LAND_PROBS))
    if five_color:
        total_lands = max(17, total_lands)
    total_spells = 40 - total_lands
    target_creatures = int(round(total_spells * float(rng.uniform(0.56, 0.70))))
    target_noncreatures = total_spells - target_creatures
    curve_shares = _CURVE_BY_LANDS[total_lands]
    target_mv = {
        bucket: curve_shares[bucket - 1] * total_spells for bucket in range(1, 7)
    }

    # Decide splash color (prefer a 3rd color that unlocks a 3-color card in the pool,
    # or a color supported by fixing lands in the pool).
    splash: str | None = None
    if allow_splash and not five_color:
        splash_scores: Counter[str] = Counter()
        for name, count in pool.items():
            spec = specs[name]
            if spec.is_land and (spec.land_colors & primary_set):
                for c in spec.land_colors - primary_set:
                    splash_scores[c] += 2 * count
            elif (
                not spec.is_land
                and len(spec.required_colors) == 3
                and primary_set < spec.required_colors
            ):
                third = next(iter(spec.required_colors - primary_set))
                splash_scores[third] += 3 * count
        if splash_scores:
            best_c = max(splash_scores, key=lambda c: (splash_scores[c], c))
            splash = best_c
        else:
            others = [c for c in COLORS if c not in primary_set]
            splash = others[int(rng.integers(len(others)))]

    if five_color:
        max_nonbasic_lands = min(5, total_lands - 10)
    elif splash is not None:
        max_nonbasic_lands = min(3, total_lands - 10)
    else:
        max_nonbasic_lands = int(rng.choice((1, 2, 3), p=(0.45, 0.35, 0.20)))
    selected_lands = _select_nonbasic_lands(
        pool, specs, primary_set, splash, five_color, max_nonbasic_lands, rng
    )

    # Gather castable spell copies in pool.
    available_spells: Counter[str] = Counter()
    splash_names: set[str] = set()
    for name, count in pool.items():
        spec = specs[name]
        if spec.is_land:
            continue
        if five_color:
            available_spells[name] = count
        elif spec.castable_in(primary_set):
            available_spells[name] = count
        elif splash is not None and spec.splashable_with(primary_set, splash):
            available_spells[name] = count
            splash_names.add(name)

    selected_spells: Counter[str] = Counter()
    mv_counts: Counter[int] = Counter()
    creature_count = 0
    noncreature_count = 0
    splash_count = 0
    max_splash_spells = 2 if (splash is not None and not five_color) else 0

    for _ in range(total_spells):
        best_name: str | None = None
        best_score = -1e9
        for name, remaining in available_spells.items():
            if remaining <= 0:
                continue
            is_splash_card = name in splash_names
            if is_splash_card and splash_count >= max_splash_spells:
                continue
            spec = specs[name]
            # Curve need: reward under-filled buckets, penalize over-filled buckets.
            bucket = spec.mv_bucket
            deficit = target_mv[bucket] - mv_counts[bucket]
            score = 1.15 * deficit if deficit > 0 else 0.70 * deficit

            # Creature / noncreature balance.
            if spec.is_creature:
                c_def = target_creatures - creature_count
                score += 0.55 if c_def > 0 else -0.65
            else:
                nc_def = target_noncreatures - noncreature_count
                score += 0.45 if nc_def > 0 else -0.55

            # Signpost gold / archetype coherence bonus.
            if spec.required_colors == primary_set:
                score += 0.40
            elif five_color and len(spec.required_colors) >= 4:
                score += 2.20
            elif is_splash_card:
                score += 0.55 if len(spec.required_colors) == 3 else -0.25

            # Mild copy decay to avoid 4-of piles unless curve requires it.
            score -= 0.30 * selected_spells[name]
            # Organic variety noise.
            score += float(rng.gumbel(0.0, 0.42))

            if score > best_score:
                best_score = score
                best_name = name

        if best_name is None:
            break
        selected_spells[best_name] += 1
        available_spells[best_name] -= 1
        picked = specs[best_name]
        mv_counts[picked.mv_bucket] += 1
        if picked.is_creature:
            creature_count += 1
        else:
            noncreature_count += 1
        if best_name in splash_names:
            splash_count += 1

    # Keep total deck size at exactly 40 (if pool was slightly short on spells, add lands).
    actual_spells = sum(selected_spells.values())
    remaining_basics = 40 - actual_spells - sum(selected_lands.values())
    basics_alloc = _allocate_basics(
        selected_spells,
        selected_lands,
        specs,
        primary,
        splash,
        five_color,
        remaining_basics,
    )

    main: Counter[str] = Counter()
    main.update(selected_spells)
    main.update(selected_lands)
    main.update(basics_alloc)

    # Assemble Pool.cards: all main nonbasics + sideboard cards up to `pool_size`.
    pool_cards: Counter[str] = Counter()
    pool_cards.update(selected_spells)
    pool_cards.update(selected_lands)
    leftover = pool - pool_cards
    leftover_flat = [name for name, cnt in sorted(leftover.items()) for _ in range(cnt)]
    need_side = max(0, pool_size - sum(pool_cards.values()))
    if leftover_flat and need_side > 0:
        if len(leftover_flat) > need_side:
            chosen_idx = rng.choice(len(leftover_flat), size=need_side, replace=False)
            for idx in chosen_idx:
                pool_cards[leftover_flat[int(idx)]] += 1
        else:
            for name in leftover_flat:
                pool_cards[name] += 1

    return dict(sorted(pool_cards.items())), dict(sorted(main.items()))


def synthesize_corpus(config: SynthesisConfig) -> PoolCorpus:
    """Deterministically synthesize a frozen 40-card Limited `PoolCorpus` for a set."""
    code = config.set_code.lower()
    fmt, specs = extract_card_specs(code)
    basics = frozenset(managym.format.Limited.basic_cards())
    nonbasic_specs = tuple(
        spec for name, spec in sorted(specs.items()) if name not in basics
    )
    if not nonbasic_specs:
        raise ValueError(
            f"no playable nonbasic cards found for set {config.set_code!r}"
        )

    has_four_plus = any(
        not spec.is_land and len(spec.required_colors) >= 4 for spec in nonbasic_specs
    )
    collation: managym.format.BoosterCollation | None = None
    collation_weights: dict[str, float] = {}
    if config.use_booster_collation:
        if code in managym.format.BoosterCollation.sets():
            collation = managym.format.BoosterCollation.of_set(code, arena=True)
        else:
            collation_weights = _collation_card_weights(code)

    seed_digest = canonical_sha256(
        {"version": SYNTHESIS_VERSION, "config": config.model_dump(mode="json")}
    )
    rng = np.random.default_rng(int(seed_digest[:16], 16))

    # Balance all 10 guilds evenly across the corpus, then shuffle deterministically.
    guild_schedule = [GUILDS[i % len(GUILDS)] for i in range(config.count)]
    rng.shuffle(guild_schedule)

    ids = [f"synth-{code}-{SYNTHESIS_VERSION}-{i:05d}" for i in range(config.count)]
    evaluation_ids = held_out_ids(ids, config.held_out_count)

    pools: list[Pool] = []
    for index, (pool_id, guild) in enumerate(zip(ids, guild_schedule, strict=True)):
        five_color = has_four_plus and float(rng.random()) < config.five_color_rate
        allow_splash = (not five_color) and float(rng.random()) < config.splash_rate
        primary_set = frozenset((guild[0], guild[1]))

        if collation is not None:
            raw_pool = _open_collated_pool(
                collation,
                specs,
                basics,
                seed=config.seed * 1_000_003 + index,
                packs=config.packs_per_pool,
            )
            # Ensure at least 24 on-color spell candidates so curve sculpting never starves.
            on_color_spells = sum(
                cnt
                for name, cnt in raw_pool.items()
                if not specs[name].is_land
                and (five_color or specs[name].castable_in(primary_set))
            )
            extra_round = 1
            while on_color_spells < 24 and extra_round <= 4:
                extra = _open_collated_pool(
                    collation,
                    specs,
                    basics,
                    seed=config.seed * 1_000_003 + index + extra_round * 100_003,
                    packs=2,
                )
                raw_pool.update(extra)
                on_color_spells = sum(
                    cnt
                    for name, cnt in raw_pool.items()
                    if not specs[name].is_land
                    and (five_color or specs[name].castable_in(primary_set))
                )
                extra_round += 1
        else:
            raw_pool = _sample_uncollated_pool(
                nonbasic_specs,
                primary_set,
                allow_splash,
                five_color,
                config.pool_size,
                rng,
                card_weights=collation_weights,
            )

        pool_cards, main = _build_deck_from_pool(
            raw_pool,
            specs,
            guild,
            allow_splash=allow_splash,
            five_color=five_color,
            pool_size=config.pool_size,
            rng=rng,
        )
        side = {
            name: cnt - main.get(name, 0)
            for name, cnt in pool_cards.items()
            if cnt > main.get(name, 0)
        }
        issues = fmt.issues(managym.Deck(main, side))
        if issues:
            messages = "; ".join(issue.message for issue in issues)
            raise ValueError(
                f"synthesized deck {pool_id} failed format legality: {messages}"
            )
        if sum(main.values()) != 40:
            raise ValueError(
                f"synthesized deck {pool_id} has {sum(main.values())} cards, expected 40"
            )

        pools.append(
            Pool(
                id=pool_id,
                cards=pool_cards,
                human_build=main,
                split="held_out" if pool_id in evaluation_ids else "train",
            )
        )

    card_digest = managym.world_identity()["card_digest"]
    source_corpus_sha256 = canonical_sha256(
        {
            "version": SYNTHESIS_VERSION,
            "config": config.model_dump(mode="json"),
            "collated": collation is not None,
            "card_keys": [spec.key for spec in nonbasic_specs],
        }
    )
    source_mode = (
        "booster-collated"
        if collation is not None
        else "collation-weighted"
        if collation_weights
        else "set-catalog"
    )
    return PoolCorpus(
        provenance=PoolProvenance(
            source_corpus_sha256=source_corpus_sha256,
            source_dump_sha256=card_digest,
            url=f"synthetic://manabot/limited-synthesis/{SYNTHESIS_VERSION}/{code}",
            attribution=(
                f"Manabot zero-17Lands Limited deck synthesizer ({SYNTHESIS_VERSION}; "
                f"{source_mode})"
            ),
            license="MIT",
            held_out_count=config.held_out_count,
            basic_lands=tuple(sorted(basics)),
            human_build_indexes={pool.id: 0 for pool in pools},
        ),
        pools=tuple(pools),
    )


def evaluate_corpus_quality(corpus: PoolCorpus, set_code: str) -> DeckQualityReport:
    """Compute legality, curve, color coherence, guild balance, and coverage metrics."""
    code = set_code.lower()
    fmt, specs = extract_card_specs(code)
    cards = format_cards(fmt)
    basics = frozenset(managym.format.Limited.basic_cards())
    playable_nonbasics = {name for name in specs if name not in basics}

    legality_issues = 0
    unsupported_pools = 0
    sizes: list[int] = []
    land_hist: Counter[int] = Counter()
    nonbasic_lands_list: list[int] = []
    creatures_list: list[int] = []
    nonlands_list: list[int] = []
    mv_counts: Counter[int] = Counter()
    mv_sum = 0
    mv_total = 0
    uncastable_decks = 0
    main_seen: set[str] = set()
    pool_seen: set[str] = set()
    copy_mult: Counter[int] = Counter()

    train_pools = [pool for pool in corpus.pools if pool.split == "train"]
    held_out_pools = [pool for pool in corpus.pools if pool.split == "held_out"]

    for pool in corpus.pools:
        if unsupported_pool_cards(pool):
            unsupported_pools += 1
        built = pool_to_deck(pool)
        legality_issues += len(fmt.issues(built))
        main = pool.human_build
        sizes.append(sum(main.values()))
        pool_seen.update(name for name in pool.cards if name in playable_nonbasics)

        lands = 0
        nonbasic_lands = 0
        creatures = 0
        nonlands = 0
        land_sources: set[str] = set()
        deck_spells: list[CardSpec] = []

        for name, cnt in main.items():
            if name in basics:
                lands += cnt
                for color, basic_name in BASIC_BY_COLOR.items():
                    if name == basic_name:
                        land_sources.add(color)
                continue
            spec = specs.get(name)
            if spec is None:
                continue
            main_seen.add(name)
            copy_mult[min(4, cnt)] += 1
            if spec.is_land:
                lands += cnt
                nonbasic_lands += cnt
                land_sources.update(spec.land_colors)
            else:
                nonlands += cnt
                if spec.is_creature:
                    creatures += cnt
                mv_counts[spec.mv_bucket] += cnt
                mv_sum += spec.mana_value * cnt
                mv_total += cnt
                deck_spells.append(spec)

        if any(not spec.castable_in(frozenset(land_sources)) for spec in deck_spells):
            uncastable_decks += 1

        land_hist[lands] += 1
        nonbasic_lands_list.append(nonbasic_lands)
        creatures_list.append(creatures)
        nonlands_list.append(nonlands)

    # Guild balance via the exact same `guild_labels` used by E3 (`curriculum_2x2`).
    stats_table = deck_stats(cards)

    def _guild_counts(rows: list[Pool]) -> dict[str, int]:
        counts = np.stack([cards.counts(pool.human_build) for pool in rows]).astype(
            np.float32
        )
        labels = guild_labels(summarize(stats_table, counts))
        hist = Counter(labels)
        return {guild: hist.get(guild, 0) for guild in GUILDS}

    guilds_train = _guild_counts(train_pools)
    guilds_held_out = _guild_counts(held_out_pools)

    total_pools = len(corpus.pools)
    total_mult = sum(copy_mult.values())
    uncovered = tuple(sorted(playable_nonbasics - main_seen))

    return DeckQualityReport(
        set_code=set_code.upper(),
        total_pools=total_pools,
        train_pools=len(train_pools),
        held_out_pools=len(held_out_pools),
        legality_issues=legality_issues,
        unsupported_pools=unsupported_pools,
        min_deck_size=min(sizes),
        max_deck_size=max(sizes),
        exact_40_rate=sum(s == 40 for s in sizes) / total_pools,
        land_histogram=dict(sorted(land_hist.items())),
        mean_lands=sum(k * v for k, v in land_hist.items()) / total_pools,
        in_16_18_land_rate=sum(v for k, v in land_hist.items() if 16 <= k <= 18)
        / total_pools,
        mean_nonbasic_lands=sum(nonbasic_lands_list) / total_pools,
        mean_creatures=sum(creatures_list) / total_pools,
        creature_share_of_spells=sum(creatures_list) / max(1, sum(nonlands_list)),
        mv_curve={
            bucket: mv_counts[bucket] / max(1, mv_total) for bucket in range(1, 7)
        },
        mean_mv=mv_sum / max(1, mv_total),
        uncastable_spell_decks=uncastable_decks,
        guild_counts_train=guilds_train,
        guild_counts_held_out=guilds_held_out,
        min_guild_train=min(guilds_train.values()),
        min_guild_held_out=min(guilds_held_out.values()),
        playable_set_nonbasics=len(playable_nonbasics),
        covered_main_cards=len(main_seen & playable_nonbasics),
        covered_pool_cards=len(pool_seen & playable_nonbasics),
        main_coverage_rate=len(main_seen & playable_nonbasics)
        / max(1, len(playable_nonbasics)),
        pool_coverage_rate=len(pool_seen & playable_nonbasics)
        / max(1, len(playable_nonbasics)),
        uncovered_main_cards=uncovered,
        copy_multiplicity={
            copies: copy_mult[copies] / max(1, total_mult) for copies in (1, 2, 3, 4)
        },
    )


def run_heuristic_smoke(
    corpus: PoolCorpus,
    set_code: str,
    *,
    deals: int = 32,
    seed: int = 0,
    replay_sample: int = 4,
    max_choices: int = 10_000,
) -> GameSmokeSummary:
    """Run local sequential CPU native-v4 vs native-v4 smoke games on held-out pairs."""
    from time import perf_counter

    held_out = [pool for pool in corpus.pools if pool.split == "held_out"]
    if len(held_out) < 2 * deals:
        raise ValueError(
            f"{set_code}: need at least {2 * deals} held-out pools, have {len(held_out)}"
        )

    started = perf_counter()
    completed = 0
    engine_errors = 0
    truncations = 0
    decisive = 0
    draws = 0
    on_play_wins = 0
    turns_list: list[int] = []
    decisions_list: list[int] = []
    replay_checked = 0
    replay_passed = 0
    errors: list[str] = []

    game_idx = 0
    for deal_idx in range(deals):
        deck_a = pool_to_deck(held_out[2 * deal_idx])
        deck_b = pool_to_deck(held_out[2 * deal_idx + 1])
        for swap in (False, True):
            first_deck, second_deck = (deck_b, deck_a) if swap else (deck_a, deck_b)
            setup = [
                managym.PlayerConfig(
                    name=f"p0-{deal_idx}",
                    decklist=first_deck.main,
                    sideboard=first_deck.sideboard,
                    world=managym.WORLD_SETUP,
                ),
                managym.PlayerConfig(
                    name=f"p1-{deal_idx}",
                    decklist=second_deck.main,
                    sideboard=second_deck.sideboard,
                    world=managym.WORLD_SETUP,
                ),
            ]
            game_seed = seed + deal_idx * 2 + int(swap)
            should_record = replay_checked < replay_sample
            env = managym.Env(seed=game_seed)
            capture = (
                ScalarCapture(
                    seed=game_seed,
                    record_in_memory=True,
                    record_fraction=1.0,
                )
                if should_record
                else None
            )
            selectors = [
                managym.Heuristic(max_actions=64),
                managym.Heuristic(max_actions=64),
            ]
            try:
                if capture is not None:
                    obs, info = capture.reset(env, setup)
                else:
                    obs, info = env.reset(setup)
                steps = 0
                for _ in range(max_choices):
                    if obs.game_over:
                        break
                    chooser = obs.agent.player_index
                    action = selectors[chooser].select_action(obs)
                    if capture is not None:
                        obs, _, done, truncated, info = capture.step(env, action)
                    else:
                        obs, _, done, truncated, info = env.step(action)
                    steps += 1
                    if truncated:
                        truncations += 1
                        errors.append(
                            f"deal={deal_idx} swap={int(swap)} seed={game_seed}: truncated"
                        )
                        break
                    if done:
                        break
                else:
                    truncations += 1
                    errors.append(
                        f"deal={deal_idx} swap={int(swap)} seed={game_seed}: exceeded {max_choices} choices"
                    )
                    game_idx += 1
                    continue

                if obs.game_over:
                    completed += 1
                    turns_list.append(int(obs.turn.turn_number))
                    decisions_list.append(steps)
                    winner = info.get("winner_index")
                    if winner is None:
                        draws += 1
                    else:
                        decisive += 1
                        if int(winner) == 0:
                            on_play_wins += 1
                    if capture is not None:
                        record = capture.snapshot()
                        receipt, _ = verify_record(record, failed=False)
                        replay_checked += 1
                        if receipt.passed:
                            replay_passed += 1
                        else:
                            errors.append(
                                f"deal={deal_idx} swap={int(swap)}: replay mismatch"
                            )
            except Exception as exc:  # noqa: BLE001 - capture native engine failures for diagnostics
                engine_errors += 1
                if len(errors) < 10:
                    errors.append(
                        f"deal={deal_idx} swap={int(swap)} seed={game_seed}: {type(exc).__name__}: {exc}"
                    )
            finally:
                if capture is not None:
                    capture.close()
            game_idx += 1

    elapsed = perf_counter() - started
    turns_arr = np.asarray(turns_list, dtype=np.float64) if turns_list else np.zeros(1)
    return GameSmokeSummary(
        set_code=set_code.upper(),
        deals=deals,
        games=game_idx,
        completed=completed,
        engine_errors=engine_errors,
        truncations=truncations,
        decisive_games=decisive,
        draws=draws,
        on_play_wins=on_play_wins,
        on_play_win_rate=on_play_wins / max(1, decisive),
        mean_turns=float(turns_arr.mean()) if turns_list else 0.0,
        p10_turns=float(np.percentile(turns_arr, 10)) if turns_list else 0.0,
        p50_turns=float(np.percentile(turns_arr, 50)) if turns_list else 0.0,
        p90_turns=float(np.percentile(turns_arr, 90)) if turns_list else 0.0,
        max_turns=int(max(turns_list)) if turns_list else 0,
        mean_decisions=float(np.mean(decisions_list)) if decisions_list else 0.0,
        replay_checked=replay_checked,
        replay_passed=replay_passed,
        elapsed_seconds=elapsed,
        error_samples=tuple(errors),
    )
