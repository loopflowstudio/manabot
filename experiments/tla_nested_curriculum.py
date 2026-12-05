"""E2: three continuous self-play arms on TLA.

Hold out the same unchanged human builds in every arm. The nested projections
use train information only. Their first two stages train on synthetic builds no
person submitted, moving card-pool size, card power, copies and deck coherence
together. Read out/deck-pool-audit.json beside score and exposure.

To isolate early diversity, run a separate deck-count control on 90, 900, then
all real human builds. Draw those as deterministic nested prefixes of a seeded
train-pool ordering, with zero replacements and the same 100/100/400 schedule.
This screen keeps three arms. Train on packed colab-g4-s8, score on mini-r2.
"""

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
import json
import re
from typing import Literal

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report
from etude.train.tracking import track

from experiments.deck_schedule_eval import (
    CHECKPOINT_EVERY,
    SEEDS,
    held_out_jobs,
    screen_report,
)
from manabot.backends.torch.runtime import admit_execution
from manabot.infra.files import atomic_json
from manabot.pools import Pool
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck, playable
from manabot.training.deck_schedule import DeckSchedule, DeckStage
from manabot.training.decks import UniformDecks
from manabot.training.loops.self_play import CLOCKS, self_play
import managym

type Arm = Literal["flat-full", "jace-nested-pool", "color-pair-ramp"]
ARMS: tuple[Arm, ...] = ("flat-full", "jace-nested-pool", "color-pair-ramp")
UPDATES = 600
COLORS = "WUBRG"
COLOR_LETTERS = dict(
    zip(("White", "Blue", "Black", "Red", "Green"), COLORS, strict=True)
)
CARD_COLOR_CYCLE = "WUBRGWUBRGMC"
GUILDS = {
    frozenset(guild): guild
    for guild in ("UW", "BU", "BR", "GR", "GW", "WB", "UR", "BG", "RW", "GU")
}


@dataclass(frozen=True, slots=True)
class DraftCard:
    colors: frozenset[str]
    category: Literal["land", "creature", "spell"]
    mana_value: int
    basic: bool
    land_mana_colors: frozenset[str]


def _land_mana_colors(text: str) -> frozenset[str]:
    """Printed potential color access, including conditional fixing and basic fetches."""
    outputs = re.findall(r"\badd ([^.;\n]+)", text.lower())
    colors = {
        color
        for output in outputs
        for color in re.findall(r"\{([WUBRGC])\}", output.upper())
    }
    if any("mana of any color" in output for output in outputs) or (
        "search your library for a basic land" in text.lower()
    ):
        colors.update(COLORS)
    return frozenset(colors)


def draft_cards(pools: Sequence[Pool]) -> dict[str, DraftCard]:
    names = {name for pool in pools for name in pool.cards | pool.human_build}
    eligible = {
        row["registry_name"]
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if row["eligibility"] == "eligible"
    }
    cards: dict[str, DraftCard] = {}
    for row in json.loads(managym.card_definitions_json()):
        name = row["name"]
        if name not in names or name not in eligible or row["is_token"]:
            continue
        types = row["types"]["types"]
        cost = row["mana_cost"]
        if row["color_override"] is not None:
            colors = {COLOR_LETTERS[color] for color in row["color_override"]}
        elif cost is not None:
            colors = {color for i, color in enumerate(COLORS) if cost["cost"][i]}
            additional = set(cost.get("monocolored_hybrid", ()))
            additional.update(
                color for pair in cost.get("hybrid", ()) for color in pair
            )
            colors.update(
                COLOR_LETTERS[color] for color in additional & COLOR_LETTERS.keys()
            )
        else:
            colors = set()
        category: Literal["land", "creature", "spell"] = (
            "land"
            if "Land" in types
            else "creature"
            if "Creature" in types
            else "spell"
        )
        cards[name] = DraftCard(
            colors=frozenset(colors),
            category=category,
            mana_value=cost["mana_value"] if cost is not None else 0,
            basic="basic" in row["supertypes"],
            land_mana_colors=_land_mana_colors(row["text_box"])
            if category == "land"
            else frozenset(),
        )
    if missing := names - cards.keys():
        raise ValueError(f"no eligible draft card profiles for {sorted(missing)}")
    return cards


@dataclass(frozen=True, slots=True)
class CardPool:
    name: str
    nonbasics: frozenset[str]
    decks: tuple[managym.Deck, ...]


def _main_frequencies(pools: Sequence[Pool]) -> Counter[str]:
    copies: Counter[str] = Counter()
    for pool in pools:
        copies.update(pool.human_build)
    return copies


def _color_bucket(card: DraftCard) -> str:
    if len(card.colors) == 1:
        return next(iter(card.colors))
    return "M" if card.colors else "C"


def _nested_order(
    cards: Mapping[str, DraftCard],
    frequency: Mapping[str, int],
) -> tuple[str, ...]:
    buckets: dict[str, deque[str]] = defaultdict(deque)
    nonbasics = sorted(
        (name for name, card in cards.items() if not card.basic),
        key=lambda name: (-frequency.get(name, 0), name),
    )
    for name in nonbasics:
        buckets[_color_bucket(cards[name])].append(name)
    ordered: list[str] = []
    while len(ordered) < len(nonbasics):
        for color in CARD_COLOR_CYCLE:
            if buckets[color]:
                ordered.append(buckets[color].popleft())
    return tuple(ordered)


def _replacement_order(
    name: str,
    allowed: frozenset[str],
    cards: Mapping[str, DraftCard],
    frequency: Mapping[str, int],
) -> tuple[str, ...]:
    old = cards[name]
    choices = [new for new in allowed if cards[new].category == old.category]
    if not choices:
        raise ValueError(f"nested pool has no {old.category} replacement for {name}")

    def color_change(new: str) -> int:
        candidate = cards[new]
        if old.category == "land":
            return len(candidate.land_mana_colors ^ old.land_mana_colors)
        return len(candidate.colors - old.colors)

    best = min(map(color_change, choices))
    return tuple(
        sorted(
            (new for new in choices if color_change(new) == best),
            key=lambda new: (
                abs(cards[new].mana_value - old.mana_value),
                -frequency.get(new, 0),
                new,
            ),
        )
    )


def _project(
    pool: Pool,
    allowed: frozenset[str],
    replacements: Mapping[str, tuple[str, ...]],
) -> managym.Deck:
    main = {name: n for name, n in pool.human_build.items() if name in allowed}
    for name in sorted(pool.human_build.keys() - allowed):
        choices = replacements[name]
        for _ in range(pool.human_build[name]):
            new = next(
                (choice for choice in choices if main.get(choice, 0) < 4), choices[0]
            )
            main[new] = main.get(new, 0) + 1
    sideboard = {
        name: count - main.get(name, 0)
        for name, count in pool.cards.items()
        if name in allowed and count > main.get(name, 0)
    }
    return managym.Deck(main, sideboard)


def nested_card_pools(
    pools: Sequence[Pool],
    cards: Mapping[str, DraftCard],
    sizes: tuple[int, int] = (90, 180),
) -> tuple[CardPool, ...]:
    """Rank once, then project onto two nested prefixes of the same vocabulary."""
    frequency = _main_frequencies(pools)
    order = _nested_order(cards, frequency)
    if not 0 < sizes[0] < sizes[1] < len(order):
        raise ValueError(
            "nested pool sizes must increase below the full nonbasic count"
        )
    basics = {name for name, card in cards.items() if card.basic}
    groups: list[CardPool] = []
    for size in sizes:
        nonbasics = frozenset(order[:size])
        allowed = nonbasics | basics
        replacements = {
            name: _replacement_order(name, nonbasics, cards, frequency)
            for name in frequency.keys() - allowed
        }
        groups.append(
            CardPool(
                f"cards-{size}",
                nonbasics,
                tuple(_project(pool, allowed, replacements) for pool in pools),
            )
        )
    groups.append(CardPool("full", frozenset(order), tuple(map(deck, pools))))
    return tuple(groups)


def _spell_colors(
    main: Mapping[str, int], cards: Mapping[str, DraftCard]
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for name, copies in main.items():
        if cards[name].category != "land":
            for color in cards[name].colors:
                counts[color] += copies
    return counts


def _guild_labels(color_counts: Sequence[Counter[str]]) -> tuple[str, ...]:
    pairs = [
        frozenset(sorted(counts, key=lambda c: (-counts[c], COLORS.index(c)))[:2])
        for counts in color_counts
    ]
    natural_counts = Counter(GUILDS[pair] for pair in pairs if len(pair) == 2)
    labels: list[str] = []
    for pair in pairs:
        if len(pair) == 2:
            labels.append(GUILDS[pair])
        else:
            # Fold one-color builds into the largest natural guild of that color.
            compatible = (guild for colors, guild in GUILDS.items() if pair <= colors)
            labels.append(
                min(compatible, key=lambda guild: (-natural_counts[guild], guild))
            )
    return tuple(labels)


def color_pair_cells(
    pools: Sequence[Pool],
    cards: Mapping[str, DraftCard],
) -> dict[str, tuple[Pool, ...]]:
    labels = _guild_labels([_spell_colors(pool.human_build, cards) for pool in pools])
    cells: dict[str, list[Pool]] = defaultdict(list)
    for label, pool in zip(labels, pools, strict=True):
        cells[label].append(pool)
    return {guild: tuple(cells[guild]) for guild in GUILDS.values() if cells[guild]}


@dataclass(frozen=True, slots=True)
class PoolAudit:
    nonbasic_vocabulary: tuple[str, ...]
    main_replaced_share: float
    main_unavailable_share: float
    duplicate_nonbasic_copy_share: float
    duplicate_main_list_share: float
    sideboard_copy_loss_share: float
    spell_curve_delta_per_deck: dict[int, float]
    land_source_delta_per_deck: dict[str, float]
    spell_color_share: dict[str, float]
    guild_share: dict[str, float]


def _spell_curve(
    mains: Sequence[Mapping[str, int]], cards: Mapping[str, DraftCard]
) -> Counter[int]:
    curve: Counter[int] = Counter()
    for main in mains:
        for name, copies in main.items():
            if cards[name].category != "land":
                curve[cards[name].mana_value] += copies
    return curve


def _land_sources(
    mains: Sequence[Mapping[str, int]], cards: Mapping[str, DraftCard]
) -> Counter[str]:
    sources: Counter[str] = Counter()
    for main in mains:
        for name, copies in main.items():
            card = cards[name]
            if card.category != "land":
                continue
            sources["lands"] += copies
            if not card.basic:
                sources["nonbasic"] += copies
            if len(card.land_mana_colors - {"C"}) > 1:
                sources["fixing"] += copies
            for color in card.land_mana_colors:
                sources[color] += copies
    return sources


def _delta[K: (str, int)](
    after: Counter[K], before: Counter[K], decks: int
) -> dict[K, float]:
    return {
        key: (after[key] - before[key]) / decks
        for key in sorted(after.keys() | before.keys())
    }


def projection_audit(
    pools: Sequence[Pool],
    groups: Sequence[CardPool],
    cards: Mapping[str, DraftCard],
) -> dict[str, PoolAudit]:
    originals = tuple(pool.human_build for pool in pools)
    base_curve = _spell_curve(originals, cards)
    base_sources = _land_sources(originals, cards)
    base_side = sum(sum(deck(pool).sideboard.values()) for pool in pools)
    deck_count = len(pools)
    audit: dict[str, PoolAudit] = {}
    for group in groups:
        mains = tuple(each.main for each in group.decks)
        main_copies = sum(sum(main.values()) for main in mains)
        nonbasic_copies = sum(
            count
            for main in mains
            for name, count in main.items()
            if not cards[name].basic
        )
        main_lists = Counter(tuple(sorted(main.items())) for main in mains)
        side_copies = sum(sum(each.sideboard.values()) for each in group.decks)
        color_counts = [_spell_colors(main, cards) for main in mains]
        colors: Counter[str] = Counter()
        for counts in color_counts:
            colors.update(counts)
        guilds = Counter(_guild_labels(color_counts))
        audit[group.name] = PoolAudit(
            nonbasic_vocabulary=tuple(sorted(group.nonbasics)),
            main_replaced_share=sum(
                max(count - original.get(name, 0), 0)
                for main, original in zip(mains, originals, strict=True)
                for name, count in main.items()
            )
            / main_copies,
            main_unavailable_share=sum(
                max(count - pool.cards.get(name, 0), 0)
                for main, pool in zip(mains, pools, strict=True)
                for name, count in main.items()
                if not cards[name].basic
            )
            / main_copies,
            duplicate_nonbasic_copy_share=sum(
                count - 1
                for main in mains
                for name, count in main.items()
                if not cards[name].basic
            )
            / max(nonbasic_copies, 1),
            duplicate_main_list_share=sum(
                count for count in main_lists.values() if count > 1
            )
            / deck_count,
            sideboard_copy_loss_share=(base_side - side_copies) / max(base_side, 1),
            spell_curve_delta_per_deck=_delta(
                _spell_curve(mains, cards), base_curve, deck_count
            ),
            land_source_delta_per_deck=_delta(
                _land_sources(mains, cards), base_sources, deck_count
            ),
            spell_color_share={
                color: colors[color] / max(colors.total(), 1) for color in COLORS
            },
            guild_share={
                guild: count / deck_count for guild, count in sorted(guilds.items())
            },
        )
    return audit


def guild_schedule(cells: Mapping[str, Sequence[Pool]]) -> DeckSchedule:
    groups = tuple(cells)
    early = {"GW", "BU", "BR"}
    allied = {"UW", "BU", "BR", "GR", "GW"}
    if not allied <= cells.keys():
        raise ValueError(f"guild ramp is missing {sorted(allied - cells.keys())}")
    return DeckSchedule(
        groups=groups,
        stages=(
            DeckStage(
                name="three-guilds",
                weights=tuple(float(g in early) for g in groups),
                updates=100,
            ),
            DeckStage(
                name="five-guilds",
                weights=tuple(float(g in allied) for g in groups),
                updates=100,
            ),
            DeckStage(
                name="natural-guilds",
                weights=tuple(float(len(cells[g])) for g in groups),
                updates=None,
            ),
        ),
        same_group_prob=0.0,
    )


def nested_schedule(groups: Sequence[CardPool]) -> DeckSchedule:
    return DeckSchedule(
        groups=tuple(group.name for group in groups),
        stages=tuple(
            DeckStage(
                name=group.name,
                weights=tuple(float(k == index) for k in range(len(groups))),
                updates=None if index == len(groups) - 1 else 100,
            )
            for index, group in enumerate(groups)
        ),
    )


class Config(tla_trophy.Config):
    arm: Arm
    updates: int = UPDATES
    checkpoint_every: int = CHECKPOINT_EVERY
    workers: int = 1
    threads: int = 1


def train(config: Config) -> None:
    if config.arm == "flat-full":
        tla_trophy.train_settings(tla_trophy.settings(config), config)
        return

    pools = playable("train")
    cards = draft_cards(pools)
    audit: dict[str, PoolAudit] = {}
    if config.arm == "jace-nested-pool":
        groups = nested_card_pools(pools, cards)
        schedule = nested_schedule(groups)
        source = UniformDecks(
            decks=tuple(each for group in groups for each in group.decks),
            entry_ids=tuple(
                f"{group.name}:{pool.id}" for group in groups for pool in pools
            ),
            group_sizes=tuple(len(group.decks) for group in groups),
            decklists="closed",
            sampling="uniform-independent-v1",
        )
        audit = projection_audit(pools, groups, cards)
    else:
        cells = color_pair_cells(pools, cards)
        schedule = guild_schedule(cells)
        source = UniformDecks(
            decks=tuple(deck(pool) for cell in cells.values() for pool in cell),
            entry_ids=tuple(
                f"{guild}:{pool.id}" for guild, cell in cells.items() for pool in cell
            ),
            group_sizes=tuple(map(len, cells.values())),
            decklists="closed",
            sampling="uniform-independent-v1",
        )
    settings = tla_trophy.settings(config, deck_source=source, deck_schedule=schedule)
    admit_execution(settings.device)
    with track(clocks=CLOCKS, config=config) as run:
        if audit:
            atomic_json(
                run.out / "deck-pool-audit.json",
                {name: asdict(row) for name, row in audit.items()},
            )
        self_play(settings, run, updates=config.updates)


def training_jobs(
    revision: str | None = None,
    hours: float = 20.0,
    usd_per_run: float = 4.0,
) -> list[TrainingJob[Config]]:
    preset = replace(
        MEDIUM,
        updates=UPDATES,
        checkpoint_every=CHECKPOINT_EVERY,
        max_hours=hours,
        max_usd=Decimal(str(usd_per_run)),
        max_attempts=4,
    )
    return [
        tla_trophy.training_job(
            arm,
            preset=preset,
            train=train,
            config=Config(arm=arm),
            smoke=tla_trophy.smoke_config(Config, arm=arm),
            revision=revision,
            seeds=SEEDS,
        )
        for arm in ARMS
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return held_out_jobs(
        state,
        populations=("TLA",),
        arms=ARMS,
        default_updates=UPDATES,
        ladder=(100, 200, 300, 400),
    )


def report() -> Report:
    return screen_report(("TLA",))
